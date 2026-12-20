//! Reuses the current cluster table, or freezes the same order for direct IDs.

mod inputs;
mod projection;
mod record;

pub(in crate::renderer) use record::Target;

use std::sync::Arc;

use engine_core::glam::Mat4;

use super::{ClusterPlan, Input, oracle, table::ClusterTable};
use crate::draw_list::Batch;
use crate::renderer::Renderer;
use crate::renderer::streaming::{PassPins, geometry::DrawMesh};
use crate::streaming::cluster::{ClusterMode, ClusterOptions, ClusterReason, ClusterStats};
use crate::streaming::geometry::ResidentCut;
use crate::streaming::session::{GeometryCandidate, ResidentLease};
use crate::visibility::{FramePlan, VisibilityReason};

const MAX_PAGES: usize = 3;
const MAX_CUT_PAGES: usize = 4096;
const MAX_SLOTS: u32 = 4096;
const MAX_TRIANGLES: u64 = 16_384;
const SLOT_BYTES: u64 = 176;
const MAX_SEQUENCE_BYTES: u64 = 1 << 20;

struct Frozen {
    table: Arc<ClusterTable>,
    arguments: Option<ResidentLease>,
    oracle: Option<Mat4>,
}

impl Renderer {
    fn freeze_visibility(
        &self,
        input: &Input<'_>,
        frame: &FramePlan,
        existing: Option<&ClusterPlan>,
        kind: impl Fn(&Renderer, &Batch) -> Option<bool>,
    ) -> Result<Frozen, VisibilityReason> {
        let cut = input
            .cut
            .filter(|cut| !cut.is_empty())
            .ok_or(VisibilityReason::NoCut)?;
        if cut.draw_page_count() > MAX_CUT_PAGES {
            return Err(VisibilityReason::Limit);
        }
        if let Some(existing) = existing {
            let (table, arguments, oracle) = existing.visibility_slots();
            return Ok(Frozen {
                table: table.clone(),
                arguments: arguments.cloned(),
                oracle,
            });
        }
        if self.cluster_options().mode() != ClusterMode::Direct {
            return Err(VisibilityReason::UnsupportedFrame);
        }
        let stream = self
            .streaming
            .as_deref()
            .ok_or(VisibilityReason::NoSession)?;
        let stamp = stream
            .cluster_selection(
                input.scene,
                input.output,
                input.view,
                frame.view_generation,
                input.samples,
                cut.epoch(),
            )
            .map_err(|_| VisibilityReason::Stale)?;
        if stamp.frame != frame.frame || stamp.attempt != frame.attempt || stamp.view != frame.view
        {
            return Err(VisibilityReason::Stale);
        }
        let options = ClusterOptions::new(ClusterMode::Direct)
            .with_limits(MAX_SLOTS, 1, 4 << 20)
            .map_err(|_| VisibilityReason::Limit)?;
        let table = self
            .cluster_table(
                input,
                stamp,
                options,
                false,
                kind,
                &mut ClusterStats::default(),
            )
            .map_err(|reason| match reason {
                ClusterReason::NoEligibleBatches | ClusterReason::IncompatibleFrame => {
                    VisibilityReason::UnsupportedFrame
                }
                ClusterReason::Budget => VisibilityReason::Budget,
                ClusterReason::Limit => VisibilityReason::Limit,
                _ => VisibilityReason::Stale,
            })?;
        Ok(Frozen {
            table,
            arguments: None,
            oracle: None,
        })
    }
}

impl Frozen {
    fn mode(&self) -> ClusterMode {
        if self.arguments.is_some() {
            ClusterMode::Indirect
        } else if self.oracle.is_some() {
            ClusterMode::CpuOracle
        } else {
            ClusterMode::Direct
        }
    }

    fn table_size(&self) -> Result<(u64, u32), VisibilityReason> {
        let slots = u32::try_from(self.table.slots.len())
            .ok()
            .filter(|slots| (1..=MAX_SLOTS).contains(slots))
            .ok_or(VisibilityReason::Limit)?;
        let words = self
            .table
            .pages
            .iter()
            .map(|meta| meta.range.index_count)
            .fold(slots, u32::max);
        if u64::from(words) * 4 > MAX_SEQUENCE_BYTES {
            return Err(VisibilityReason::Limit);
        }
        Ok((u64::from(slots) * SLOT_BYTES, words))
    }

    fn physical<'a>(
        &self,
        cut: &'a ResidentCut,
    ) -> Result<[Option<&'a GeometryCandidate>; MAX_PAGES], VisibilityReason> {
        let count = self.table.pages.len();
        if !(1..=MAX_PAGES).contains(&count) {
            return Err(VisibilityReason::Limit);
        }
        let mut pages = [None; MAX_PAGES];
        for (destination, meta) in pages.iter_mut().zip(&self.table.pages) {
            *destination = Some(inputs::page(cut, meta)?);
        }
        Ok(pages)
    }

    fn validate(
        &self,
        renderer: &Renderer,
        scene: &crate::Scene,
        cut: &ResidentCut,
        frame: &FramePlan,
        physical: &[Option<&GeometryCandidate>; MAX_PAGES],
    ) -> Result<(), VisibilityReason> {
        let table = &self.table;
        let vp = Mat4::from_cols_array(&frame.view_projection);
        if cut.epoch() != frame.cut_epoch
            || !vp.is_finite()
            || scene.id() != frame.scene
            || scene.revision() != frame.scene_revision
            || table.batches.len() != renderer.draw_batches.len()
            || table.slots.is_empty()
            || self.oracle.is_some_and(|oracle| oracle != vp)
        {
            return Err(VisibilityReason::Stale);
        }
        if let Some(arguments) = &self.arguments {
            let allocation = arguments.id();
            if allocation.owner != frame.frame.owner
                || allocation.device_generation != frame.frame.device_generation
                || arguments.bytes() < table.slots.len() as u64 * super::gpu::ARG_BYTES
                || !arguments
                    .downcast_resource::<wgpu::Buffer>()
                    .is_some_and(|buffer| buffer.usage().contains(wgpu::BufferUsages::INDIRECT))
            {
                return Err(VisibilityReason::Stale);
            }
        }
        let stream = renderer
            .streaming
            .as_deref()
            .ok_or(VisibilityReason::NoSession)?;
        let mut next_run = 0_u32;
        let mut next_slot = 0_u32;
        let mut triangles = 0_u64;
        for (actual, frozen) in renderer.draw_batches.iter().zip(&table.batches) {
            let batch = frozen.as_ref().ok_or(VisibilityReason::UnsupportedFrame)?;
            let material = table
                .materials
                .get(batch.material as usize)
                .ok_or(VisibilityReason::Stale)?;
            if actual.pipeline != material.pipeline
                || actual.material != material.handle.index()
                || batch.runs.start != next_run
                || batch.slots.start != next_slot
                || actual.immediates.is_some()
            {
                return Err(VisibilityReason::Stale);
            }
            let instance_end = actual
                .first_instance
                .checked_add(actual.instance_count)
                .ok_or(VisibilityReason::Limit)?;
            for run_index in batch.runs.clone() {
                let run = table
                    .runs
                    .get(run_index as usize)
                    .ok_or(VisibilityReason::Stale)?;
                let placement = table
                    .placements
                    .get(run.placement as usize)
                    .ok_or(VisibilityReason::Stale)?;
                if run.slots.start != next_slot
                    || run.slots.is_empty()
                    || placement.material != batch.material
                    || !(actual.first_instance..instance_end).contains(&placement.absolute_instance)
                    || ![
                        placement.tint.r,
                        placement.tint.g,
                        placement.tint.b,
                        placement.tint.a,
                    ]
                    .into_iter()
                    .all(f32::is_finite)
                {
                    return Err(VisibilityReason::Stale);
                }
                let live = scene
                    .placement(placement.key.node(), placement.ordinal)
                    .ok_or(VisibilityReason::Stale)?;
                if live.key != Some(placement.key)
                    || live.model != placement.model
                    || live.tint != placement.tint
                    || live.population_revision != Some(placement.population_revision)
                {
                    return Err(VisibilityReason::Stale);
                }
                let page = table
                    .pages
                    .get(run.page as usize)
                    .ok_or(VisibilityReason::Stale)?;
                if page.mesh.index() != actual.mesh {
                    return Err(VisibilityReason::Stale);
                }
                let candidate = physical
                    .get(run.page as usize)
                    .copied()
                    .flatten()
                    .ok_or(VisibilityReason::Stale)?;
                let positions = stream
                    .visibility_positions(candidate)
                    .ok_or(VisibilityReason::MissingProof)?;
                let projection =
                    projection::Projection::new(placement.model, vp, frame.allocation)?;
                for slot_index in run.slots.clone() {
                    let slot = table
                        .slots
                        .get(slot_index as usize)
                        .ok_or(VisibilityReason::Stale)?;
                    let meshlet = &slot.meshlet;
                    if slot.run != run_index
                        || meshlet.index_count == 0
                        || !meshlet.index_count.is_multiple_of(3)
                        || !meshlet.first_index.is_multiple_of(3)
                        || meshlet
                            .first_vertex
                            .checked_add(meshlet.vertex_count)
                            .is_none_or(|end| end > page.range.vertex_count)
                    {
                        return Err(VisibilityReason::Stale);
                    }
                    let end = meshlet
                        .first_index
                        .checked_add(meshlet.index_count)
                        .filter(|&end| end <= page.range.index_count)
                        .ok_or(VisibilityReason::Stale)?;
                    let indices = positions
                        .get(meshlet.first_index as usize..end as usize)
                        .ok_or(VisibilityReason::MissingProof)?;
                    triangles += u64::from(meshlet.index_count / 3);
                    if triangles > MAX_TRIANGLES {
                        return Err(VisibilityReason::Limit);
                    }
                    for triangle in indices.as_chunks::<3>().0 {
                        projection.triangle(triangle)?;
                    }
                }
                next_slot = run.slots.end;
            }
            if next_slot != batch.slots.end {
                return Err(VisibilityReason::Stale);
            }
            next_run = batch.runs.end;
        }
        if next_run as usize != table.runs.len() || next_slot as usize != table.slots.len() {
            return Err(VisibilityReason::Stale);
        }
        Ok(())
    }

    fn pack(&self, bytes: u64) -> Result<Vec<u8>, VisibilityReason> {
        let size = usize::try_from(bytes).map_err(|_| VisibilityReason::Limit)?;
        let mut packed = Vec::new();
        packed
            .try_reserve_exact(size)
            .map_err(|_| VisibilityReason::Budget)?;
        if packed.capacity() != size {
            return Err(VisibilityReason::Budget);
        }
        for slot in &self.table.slots {
            let run = &self.table.runs[slot.run as usize];
            let page = &self.table.pages[run.page as usize];
            let placement = &self.table.placements[run.placement as usize];
            let pbr = self.table.materials[placement.material as usize]
                .pbr
                .ok_or(VisibilityReason::Stale)?;
            let slab = u32::try_from(page.range.index_bytes.start / 4)
                .map_err(|_| VisibilityReason::Limit)?;
            add_words(
                &mut packed,
                placement.model.to_cols_array().map(f32::to_bits),
            );
            let tint = placement.tint;
            add_words(
                &mut packed,
                [tint.r, tint.g, tint.b, tint.a].map(f32::to_bits),
            );
            add_words(&mut packed, bytemuck::cast::<_, [u32; 16]>(pbr));
            let meshlet = slot.meshlet;
            add_words(
                &mut packed,
                [
                    run.page,
                    meshlet.first_index,
                    meshlet.index_count,
                    slab,
                    page.range.vertex_count,
                    page.range.index_count,
                    meshlet.first_vertex,
                    meshlet.vertex_count,
                ],
            );
        }
        if packed.len() != size {
            return Err(VisibilityReason::Stale);
        }
        Ok(packed)
    }

    fn pins(
        &self,
        renderer: &Renderer,
        cut: &ResidentCut,
        physical: &[Option<&GeometryCandidate>; MAX_PAGES],
    ) -> Result<PassPins, VisibilityReason> {
        let mut pins = PassPins::default();
        pins.geometry
            .try_reserve_exact(self.table.pages.len())
            .map_err(|_| VisibilityReason::Budget)?;
        pins.textures
            .try_reserve_exact(1)
            .map_err(|_| VisibilityReason::Budget)?;
        for (meta, candidate) in self.table.pages.iter().zip(physical) {
            let candidate = candidate.ok_or(VisibilityReason::Stale)?;
            let Some(DrawMesh::Paged(draw)) =
                DrawMesh::resolve(&renderer.mirrors, Some(cut), meta.mesh.index())
            else {
                return Err(VisibilityReason::Stale);
            };
            draw.pin(
                &mut pins,
                meta.cut_page as usize,
                candidate,
                meta.range.vertex_count,
                meta.range.index_count,
                true,
            )
            .map_err(|_| VisibilityReason::Stale)?;
        }
        Ok(pins)
    }

    fn work(&self) -> (u32, u64) {
        self.table
            .slots
            .iter()
            .enumerate()
            .filter(|&(index, _)| {
                self.oracle
                    .is_none_or(|vp| oracle::direct_args(&self.table, vp, index as u32)[1] != 0)
            })
            .fold((0, 0), |(calls, triangles), (_, slot)| {
                (
                    calls + 1,
                    triangles + u64::from(slot.meshlet.index_count / 3),
                )
            })
    }
}

fn add_words<const N: usize>(bytes: &mut Vec<u8>, words: [u32; N]) {
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
}
