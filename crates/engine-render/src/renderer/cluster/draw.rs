//! Main-pass consumption of the same frozen slots used by compute.

use std::sync::Arc;

use engine_core::glam::Mat4;

use super::resources::Execution;
use super::table::{BatchRange, ClusterTable};
use super::{gpu::ARG_BYTES, oracle};
use crate::draw_list::Batch;
use crate::error::RenderError;
use crate::renderer::mirrors::MaterialGpu;
use crate::renderer::streaming::{PassPins, geometry::PagedDraw, stream_error};
use crate::scene::Scene;
use crate::streaming::session::{ResidentLease, SessionError};
use crate::uniforms::INSTANCE_STRIDE;

pub(in crate::renderer) struct ClusterPlan {
    table: Arc<ClusterTable>,
    draw: Draw,
}

enum Draw {
    Oracle(Mat4),
    Indirect {
        execution: Execution,
        arguments: ResidentLease,
    },
}

pub(in crate::renderer) struct ClusterBatch<'a> {
    range: &'a BatchRange,
    table: &'a ClusterTable,
    draw: &'a Draw,
}

impl ClusterPlan {
    pub(super) fn visibility_slots(
        &self,
    ) -> (&Arc<ClusterTable>, Option<&ResidentLease>, Option<Mat4>) {
        match &self.draw {
            Draw::Oracle(vp) => (&self.table, None, Some(*vp)),
            Draw::Indirect { arguments, .. } => (&self.table, Some(arguments), None),
        }
    }

    pub(super) fn oracle(table: Arc<ClusterTable>, vp: Mat4) -> Self {
        Self {
            table,
            draw: Draw::Oracle(vp),
        }
    }

    pub(super) fn indirect(
        table: Arc<ClusterTable>,
        execution: Execution,
        arguments: ResidentLease,
    ) -> Self {
        Self {
            table,
            draw: Draw::Indirect {
                execution,
                arguments,
            },
        }
    }

    pub(in crate::renderer) fn batch(&self, index: usize) -> Option<ClusterBatch<'_>> {
        Some(ClusterBatch {
            range: self.table.batches.get(index)?.as_ref()?,
            table: &self.table,
            draw: &self.draw,
        })
    }

    pub(in crate::renderer) fn encode_compute(&self, encoder: &mut wgpu::CommandEncoder) {
        if let Draw::Indirect { execution, .. } = &self.draw {
            execution.encode_compute(encoder);
        }
    }

    pub(in crate::renderer) fn encode_copy(&self, encoder: &mut wgpu::CommandEncoder) {
        if let Draw::Indirect { execution, .. } = &self.draw {
            execution.encode_copy(encoder);
        }
    }
}

impl ClusterBatch<'_> {
    pub(in crate::renderer) fn validate_material(
        &self,
        scene: &Scene,
        batch: &Batch,
        material: &MaterialGpu,
    ) -> Result<(), RenderError> {
        let invalid = || stream_error(SessionError::StaleTarget);
        let sample = self
            .table
            .materials
            .get(self.range.material as usize)
            .ok_or_else(invalid)?;
        let source = scene
            .materials
            .get(sample.handle.index(), sample.handle.generation())
            .ok_or_else(invalid)?;
        if batch.pipeline != sample.pipeline
            || batch.material != sample.handle.index()
            || material.shader != sample.shader
            || material.cooked_shader() != sample.kind
            || source.revision != sample.revision
            || source.binding_revision != sample.binding_revision
            || source.material.pbr_params() != sample.pbr
        {
            return Err(invalid());
        }
        Ok(())
    }
}

impl PagedDraw<'_> {
    pub(in crate::renderer) fn encode_clusters(
        &self,
        plan: ClusterBatch<'_>,
        pass: &mut wgpu::RenderPass<'_>,
        instances: &wgpu::Buffer,
        pins: &mut PassPins,
        color: bool,
    ) -> Result<(u32, u64), RenderError> {
        let stale = || stream_error(SessionError::StaleTarget);
        let invalid = || stream_error(SessionError::InvalidResource);
        let table = plan.table;
        let (first, live_pages) = self.resolved_pages();
        let arguments = match plan.draw {
            Draw::Oracle(_) => None,
            Draw::Indirect { arguments, .. } => Some(
                arguments
                    .downcast_resource::<wgpu::Buffer>()
                    .ok_or_else(invalid)?,
            ),
        };
        let mut calls = 0_u32;
        let mut triangles = 0_u64;
        for run in table
            .runs
            .get(plan.range.runs.start as usize..plan.range.runs.end as usize)
            .ok_or_else(stale)?
        {
            let page = table.pages.get(run.page as usize).ok_or_else(stale)?;
            let index = page.cut_page as usize;
            let physical = index
                .checked_sub(first)
                .and_then(|relative| live_pages.get(relative))
                .ok_or_else(stale)?;
            let candidate = &physical.candidate;
            let lease = candidate.lease();
            let intent = candidate.intent();
            let target = intent.target();
            if page.topology != engine_core::PrimitiveTopology::TriangleList
                || page.layout.stride() != page.range.stride
                || !intent.current()
                || lease.id() != page.allocation
                || lease.key() != page.key
                || intent.epoch() != page.intent_epoch
                || target.binding_epoch != page.binding
                || target.logical_revision != page.revision
            {
                return Err(stale());
            }
            self.pin(
                pins,
                index,
                candidate,
                page.range.vertex_count,
                page.range.index_count,
                color,
            )?;
            let placement = table
                .placements
                .get(run.placement as usize)
                .ok_or_else(stale)?;
            if placement.material != plan.range.material {
                return Err(stale());
            }
            let instance_offset = u64::from(placement.absolute_instance) * INSTANCE_STRIDE;
            let instance_end = instance_offset + INSTANCE_STRIDE;
            if instance_end > instances.size() {
                return Err(invalid());
            }
            let buffer = lease
                .downcast_resource::<wgpu::Buffer>()
                .ok_or_else(invalid)?;
            pass.set_vertex_buffer(0, buffer.slice(page.range.vertex_bytes.clone()));
            pass.set_index_buffer(
                buffer.slice(page.range.index_bytes.clone()),
                wgpu::IndexFormat::Uint32,
            );
            pass.set_vertex_buffer(1, instances.slice(instance_offset..instance_end));
            for slot in run.slots.clone() {
                let meshlet = &table.slots.get(slot as usize).ok_or_else(stale)?.meshlet;
                match plan.draw {
                    Draw::Oracle(vp) => {
                        let [count, active, first, _, _] = oracle::direct_args(table, *vp, slot);
                        if active == 0 {
                            continue;
                        }
                        let end = first
                            .checked_add(count)
                            .filter(|&end| end <= page.range.index_count)
                            .ok_or_else(invalid)?;
                        pass.draw_indexed(first..end, 0, 0..1);
                    }
                    Draw::Indirect { .. } => {
                        let buffer = arguments.ok_or_else(invalid)?;
                        let offset = u64::from(slot) * ARG_BYTES;
                        if offset + ARG_BYTES > buffer.size() || !plan.range.slots.contains(&slot) {
                            return Err(invalid());
                        }
                        pass.draw_indexed_indirect(buffer, offset);
                    }
                }
                calls += 1;
                triangles += u64::from(meshlet.index_count / 3);
            }
        }
        pins.geometry_work[0] = pins.geometry_work[0].saturating_add(u64::from(calls));
        pins.geometry_work[1] = pins.geometry_work[1].saturating_add(triangles);
        Ok((calls, triangles))
    }
}
