//! Bounded immutable identities and ordered draw candidates.

mod freeze;
mod requests;

#[cfg(test)]
mod tests;

use std::mem::size_of;
use std::ops::Range;
use std::sync::Arc;

use engine_core::{
    Aabb, Color, PrimitiveTopology, VertexAttribute, VertexFormat, VertexLayout, VertexSemantic,
    glam::Mat4,
};

use super::super::lod::LodLevels;
use super::super::mirrors::Mirrors;
use super::super::streaming::SampledView;
use crate::draw_list::{Batch, DrawItem};
use crate::pipeline::CookedShaderKey;
use crate::streaming::ResourceKey;
use crate::streaming::cluster::{ClusterOptions, ClusterReason, FrameStamp, PlacementKey};
use crate::streaming::codec::NativeEncoding;
use crate::streaming::geometry::{GeometryRuntime, Meshlet, PageRange, ResidentCut};
use crate::streaming::manifest::Sampler;
use crate::streaming::session::{AllocationId, TableCharge};
use crate::streaming::texture::TextureRuntime;
use crate::{MaterialHandle, MeshHandle, PbrParams, Scene, ShaderHandle, TextureHandle};

pub(super) use freeze::matches_resident;
pub(crate) use requests::RequestDictionary;
pub(super) use requests::{FeedbackProjection, FeedbackRows};

pub(super) struct TableInput<'a> {
    pub(super) scene: &'a Scene,
    pub(super) draws: &'a [DrawItem],
    pub(super) batches: &'a [Batch],
    pub(super) mirrors: &'a Mirrors,
    pub(super) levels: &'a LodLevels,
    pub(super) cut: &'a ResidentCut,
    pub(super) geometry: &'a GeometryRuntime,
    pub(super) textures: &'a TextureRuntime,
    pub(super) sampled: &'a dyn Fn(TextureHandle) -> Option<SampledView<'a>>,
    pub(super) stamp: FrameStamp,
    pub(super) feedback: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TableCost {
    pub(super) cpu_bytes: u64,
    pub(super) resident_slots: u32,
    pub(super) max_feedback_rows: u32,
    pub(super) max_request_keys: u32,
    batches: usize,
    draws: usize,
    materials: usize,
    placements: usize,
    pages: usize,
    runs: usize,
    page_map: usize,
    max_request_refs: usize,
    resident_bytes: u64,
}

pub(super) struct ClusterTable {
    pub(super) batches: Vec<Option<BatchRange>>,
    pub(super) materials: Vec<MaterialSample>,
    pub(super) placements: Vec<TablePlacement>,
    pub(super) pages: Vec<TablePage>,
    pub(super) runs: Vec<TableRun>,
    pub(super) slots: Vec<ResidentSlot>,
    pub(super) feedback: Option<FeedbackRows>,
    _charge: TableCharge,
}

pub(super) struct BatchRange {
    pub(super) slots: Range<u32>,
    pub(super) runs: Range<u32>,
    pub(super) material: u32,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) struct TextureSample {
    pub(super) handle: TextureHandle,
    pub(super) sampler: Sampler,
    pub(super) key: ResourceKey,
    pub(super) allocation: AllocationId,
    pub(super) view_epoch: u64,
    pub(super) revision: u64,
    pub(super) encoding: NativeEncoding,
    pub(super) base: u32,
    pub(super) dimensions: [u32; 2],
}

#[derive(PartialEq)]
pub(super) struct MaterialSample {
    pub(super) handle: MaterialHandle,
    pub(super) pipeline: u32,
    pub(super) revision: u64,
    pub(super) binding_revision: u64,
    pub(super) shader: ShaderHandle,
    pub(super) kind: CookedShaderKey,
    pub(super) pbr: Option<PbrParams>,
    pub(super) textures: [Option<TextureSample>; 5],
}

pub(super) struct TablePlacement {
    pub(super) key: PlacementKey,
    pub(super) population_revision: u64,
    pub(super) draw: u32,
    pub(super) ordinal: u32,
    pub(super) absolute_instance: u32,
    pub(super) material: u32,
    pub(super) model: Mat4,
    pub(super) tint: Color,
    pub(super) cull: bool,
}

#[derive(PartialEq)]
pub(super) struct TablePage {
    pub(super) cut_page: u32,
    pub(super) mesh: MeshHandle,
    pub(super) binding: u64,
    pub(super) revision: u64,
    pub(super) key: ResourceKey,
    pub(super) intent_epoch: u64,
    pub(super) allocation: AllocationId,
    pub(super) node: u32,
    pub(super) range: PageRange,
    pub(super) topology: PrimitiveTopology,
    pub(super) layout: PageVertexLayout,
    pub(super) mesh_bounds: Aabb,
    pub(super) mesh_uv: Option<[f32; 2]>,
}

/// Exactly one of the two vertex layouts admitted by the cooked page parser.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PageVertexLayout {
    Standard,
    WithTangent,
}

impl PageVertexLayout {
    fn resolve(layout: &VertexLayout) -> Option<Self> {
        let known = match layout.stride {
            48 => Self::Standard,
            64 => Self::WithTangent,
            _ => return None,
        };
        (layout.attributes.as_slice() == known.attributes()).then_some(known)
    }

    pub(super) fn stride(self) -> u32 {
        match self {
            Self::Standard => 48,
            Self::WithTangent => 64,
        }
    }

    pub(super) fn attributes(self) -> &'static [VertexAttribute] {
        match self {
            Self::Standard => &COOKED_ATTRIBUTES[..4],
            Self::WithTangent => &COOKED_ATTRIBUTES,
        }
    }
}

const COOKED_ATTRIBUTES: [VertexAttribute; 5] = [
    VertexAttribute {
        semantic: VertexSemantic::Position,
        format: VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    VertexAttribute {
        semantic: VertexSemantic::Normal,
        format: VertexFormat::Float32x3,
        offset: 12,
        shader_location: 1,
    },
    VertexAttribute {
        semantic: VertexSemantic::TexCoord(0),
        format: VertexFormat::Float32x2,
        offset: 24,
        shader_location: 2,
    },
    VertexAttribute {
        semantic: VertexSemantic::Color(0),
        format: VertexFormat::Float32x4,
        offset: 32,
        shader_location: 3,
    },
    VertexAttribute {
        semantic: VertexSemantic::Tangent,
        format: VertexFormat::Float32x4,
        offset: 48,
        shader_location: 4,
    },
];

pub(super) struct TableRun {
    pub(super) placement: u32,
    pub(super) page: u32,
    pub(super) slots: Range<u32>,
}

#[derive(Clone, Copy)]
pub(super) struct ResidentSlot {
    pub(super) run: u32,
    pub(super) meshlet: Meshlet,
}

pub(super) fn count(
    input: &TableInput<'_>,
    limits: &ClusterOptions,
    eligible: &[bool],
) -> Result<TableCost, ClusterReason> {
    validate_input(input, eligible.len())?;
    let scan_limit = limits.max_slots() as usize * 4;
    if input.batches.len() > scan_limit
        || input.draws.len() > scan_limit
        || input.cut.draw_page_count() > limits.max_slots() as usize
    {
        return Err(ClusterReason::Limit);
    }
    let mut cost = TableCost {
        cpu_bytes: 0,
        resident_slots: 0,
        max_feedback_rows: 0,
        max_request_keys: 0,
        max_request_refs: 0,
        batches: input.batches.len(),
        draws: input.draws.len(),
        materials: 0,
        placements: 0,
        pages: 0,
        runs: 0,
        page_map: input.cut.draw_page_count(),
        resident_bytes: 0,
    };

    walk(input.draws, input.batches, |at, batch, _| {
        if !eligible[at] {
            return Ok(());
        }
        let layout = input
            .mirrors
            .paged_meshes
            .get(&batch.mesh)
            .ok_or(ClusterReason::StaleInput)?;
        let (_, pages) = input
            .cut
            .draw_pages(layout.handle)
            .ok_or(ClusterReason::StaleInput)?;
        let meshlets = input
            .cut
            .meshlet_count(layout.handle)
            .ok_or(ClusterReason::StaleInput)?;
        let placements = batch.instance_count as usize;
        cost.resident_slots = add_slots(
            cost.resident_slots,
            meshlets,
            batch.instance_count,
            limits.max_slots(),
        )?;
        cost.materials += 1;
        cost.placements += placements;
        cost.pages = (cost.pages + pages.len()).min(cost.page_map);
        cost.runs += pages.len() * placements;
        Ok(())
    })?;
    if cost.resident_slots == 0 {
        return Err(ClusterReason::NoEligibleBatches);
    }
    cost.resident_bytes = sum([
        charged_arc::<ClusterTable>(),
        array_bytes::<Option<BatchRange>>(cost.batches)?,
        array_bytes::<MaterialSample>(cost.materials)?,
        array_bytes::<TablePlacement>(cost.placements)?,
        array_bytes::<TablePage>(cost.pages)?,
        array_bytes::<TableRun>(cost.runs)?,
        array_bytes::<ResidentSlot>(cost.resident_slots as usize)?,
    ])?;
    cost.cpu_bytes = sum([cost.resident_bytes, array_bytes::<usize>(cost.page_map)?])?;
    if cost.cpu_bytes > limits.max_bytes() {
        return Err(ClusterReason::Limit);
    }
    if input.feedback {
        // A fanout overflow disables feedback for this frame. Keep resident
        // slots and their budgets independent from the unverified frontier.
        let rows = (limits.max_slots() - cost.resident_slots).min(limits.max_requests() * 2);
        let refs = limits.max_requests() as usize * 4;
        let keys = limits.max_requests();
        let extra = requests::bytes(rows as usize, refs, keys as usize)?;
        if rows != 0
            && let Some(total) = cost.cpu_bytes.checked_add(extra)
            && total <= limits.max_bytes()
        {
            cost.cpu_bytes = total;
            cost.max_feedback_rows = rows;
            cost.max_request_refs = refs;
            cost.max_request_keys = keys;
        }
    }
    Ok(cost)
}

pub(super) fn build(
    input: &TableInput<'_>,
    cost: TableCost,
    mut charge: TableCharge,
    eligible: &[bool],
) -> Result<Arc<ClusterTable>, ClusterReason> {
    validate_input(input, eligible.len())?;
    if charge.cpu_bytes() < cost.cpu_bytes {
        return Err(ClusterReason::Budget);
    }
    let mut table = freeze::resident(
        input,
        cost,
        eligible,
        charge
            .split(cost.resident_bytes)
            .map_err(|_| ClusterReason::Budget)?,
    )?;
    if cost.max_feedback_rows != 0 {
        table.feedback = requests::build(input, &table, cost, &mut charge)
            .ok()
            .flatten();
    }
    Ok(Arc::new(table))
}

fn validate_input(input: &TableInput<'_>, batches: usize) -> Result<(), ClusterReason> {
    if input.scene.id() != input.stamp.scene
        || input.scene.revision() != input.stamp.revision
        || input.scene.population_revision() != Some(input.stamp.population_revision)
        || input.cut.epoch() != input.stamp.cut
        || input.geometry.cut().epoch() != input.stamp.cut
        || input.batches.len() != batches
    {
        return Err(ClusterReason::StaleInput);
    }
    Ok(())
}

/// Consume the actual stable draw/instance order, including direct batches.
fn walk(
    draws: &[DrawItem],
    batches: &[Batch],
    mut visit: impl FnMut(usize, &Batch, Range<usize>) -> Result<(), ClusterReason>,
) -> Result<(), ClusterReason> {
    let mut start = 0;
    let mut prefix = 0_u32;
    for (index, batch) in batches.iter().enumerate() {
        if batch.first_instance != prefix || batch.instance_count == 0 {
            return Err(ClusterReason::StaleInput);
        }
        let mut end = start;
        let mut instances = 0_u32;
        let first = draws.get(start).ok_or(ClusterReason::StaleInput)?;
        while instances < batch.instance_count {
            let draw = draws.get(end).ok_or(ClusterReason::StaleInput)?;
            if draw.instances == 0
                || draw.immediates.then_some(draw.node) != batch.immediates
                || draw.pipeline != batch.pipeline
                || draw.material != batch.material
                || draw.mesh != batch.mesh
                || draw.blended != first.blended
                || draw.prepass != batch.prepass
                || draw.cull != batch.cull
                || (batch.immediates.is_some() && end != start)
            {
                return Err(ClusterReason::StaleInput);
            }
            instances = instances
                .checked_add(draw.instances)
                .ok_or(ClusterReason::Limit)?;
            end += 1;
        }
        if instances != batch.instance_count {
            return Err(ClusterReason::StaleInput);
        }
        visit(index, batch, start..end)?;
        prefix = prefix.checked_add(instances).ok_or(ClusterReason::Limit)?;
        start = end;
    }
    if start != draws.len() {
        return Err(ClusterReason::StaleInput);
    }
    Ok(())
}

fn add_slots(
    prior: u32,
    meshlets: usize,
    placements: u32,
    limit: u32,
) -> Result<u32, ClusterReason> {
    u64::try_from(meshlets)
        .ok()
        .and_then(|count| count.checked_mul(u64::from(placements)))
        .and_then(|count| count.checked_add(u64::from(prior)))
        .filter(|count| *count <= u64::from(limit))
        .map(|count| count as u32)
        .ok_or(ClusterReason::Limit)
}

fn vector<T>(count: usize) -> Result<Vec<T>, ClusterReason> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| ClusterReason::Budget)?;
    Ok(values)
}

fn array_bytes<T>(count: usize) -> Result<u64, ClusterReason> {
    count
        .checked_mul(size_of::<T>())
        .map(|bytes| bytes as u64)
        .ok_or(ClusterReason::Limit)
}

fn charged_arc<T>() -> u64 {
    // Both reference counters and the payload alignment are charged.
    (size_of::<T>() + 2 * size_of::<usize>() + std::mem::align_of::<T>() - 1) as u64
}

fn sum<const N: usize>(counts: [u64; N]) -> Result<u64, ClusterReason> {
    counts.into_iter().try_fold(0_u64, |sum, n| {
        sum.checked_add(n).ok_or(ClusterReason::Limit)
    })
}
