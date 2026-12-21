//! CPU planning for order-preserving frustum culling of static triangle lists.

use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::{Arc, Weak};

use engine_core::glam::Mat4;
use engine_core::{
    Indices, PrimitiveTopology, VertexAttribute, VertexFormat, VertexLayout, VertexSemantic,
};

use crate::draw_list::{Batch, DrawItem};
use crate::handle::ShaderHandle;
use crate::scene::{MeshEntry, MeshUsage, Scene};

const INDICES_PER_CHUNK: u32 = 256 * 3;
const MIN_INDICES: usize = 1024 * 3;
const MAX_CACHED_BATCHES: usize = 64;
const RELATIVE_ROUNDOFF: f64 = 8.0 * f32::EPSILON as f64;
const ABSOLUTE_ROUNDOFF: f64 = 8.0 * f32::MIN_POSITIVE as f64;
type Planes = [[f32; 4]; 6];

const COMPACT_POSITION: VertexAttribute = VertexAttribute {
    semantic: VertexSemantic::Position,
    format: VertexFormat::Float32x3,
    offset: 0,
    shader_location: 0,
};
const COMPACT_UV: VertexAttribute = VertexAttribute {
    semantic: VertexSemantic::TexCoord(0),
    format: VertexFormat::Float32x2,
    offset: 12,
    shader_location: 2,
};
const COMPACT_COLOR: VertexAttribute = VertexAttribute {
    semantic: VertexSemantic::Color(0),
    format: VertexFormat::Float32x4,
    offset: 12,
    shader_location: 3,
};
const COMPACT_COLOR_AFTER_UV: VertexAttribute = VertexAttribute {
    offset: 20,
    ..COMPACT_COLOR
};

/// The packer used by StaticUnlitMesh writes Position, then optional UV and
/// color. Match all attributes and their order, including the shader inputs.
fn is_compact_unlit_layout(layout: &VertexLayout) -> bool {
    matches!(
        (layout.stride, layout.attributes.as_slice()),
        (12, [COMPACT_POSITION])
            | (20, [COMPACT_POSITION, COMPACT_UV])
            | (28, [COMPACT_POSITION, COMPACT_COLOR])
            | (36, [COMPACT_POSITION, COMPACT_UV, COMPACT_COLOR_AFTER_UV])
    )
}

/// The GPU may flush a subnormal position or matrix coefficient to zero
/// before applying the projection, which can amplify the difference.
fn clip_scalar_is_safe(value: f32) -> bool {
    let magnitude = value.to_bits() & 0x7fff_ffff;
    magnitude == 0 || (0x0080_0000..0x7f80_0000).contains(&magnitude)
}

/// An envelope for arithmetic in the shader's two clip-space row products.
/// This includes cancellation before the clip test, such as at the far plane.
fn clip_roundoff(view_projection: &Mat4) -> [f64; 4] {
    std::array::from_fn(|axis| {
        let column = view_projection.col(axis).abs().to_array();
        column.into_iter().map(f64::from).sum::<f64>() * RELATIVE_ROUNDOFF
    })
}

#[derive(Clone, Copy)]
struct Bounds {
    min: [f32; 3],
    max: [f32; 3],
}

impl Bounds {
    const EMPTY: Self = Self {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };

    fn include(&mut self, point: [f32; 3]) {
        for (axis, value) in point.into_iter().enumerate() {
            self.min[axis] = self.min[axis].min(value);
            self.max[axis] = self.max[axis].max(value);
        }
    }

    fn intersects(self, planes: &Planes, roundoff: [f64; 4]) -> bool {
        let uncertainty = (0..3).fold(roundoff[3], |error, axis| {
            let extent = self.min[axis].abs().max(self.max[axis].abs());
            error + roundoff[axis] * f64::from(extent)
        });
        // If the shader's f32 arithmetic could overflow, retain the chunk.
        if uncertainty > f64::from(f32::MAX) * RELATIVE_ROUNDOFF {
            return true;
        }
        planes.iter().all(|plane| {
            let mut distance = f64::from(plane[3]);
            let mut magnitude = distance.abs();
            for (axis, normal) in plane[..3].iter().copied().enumerate() {
                let edge = if normal >= 0.0 {
                    self.max[axis]
                } else {
                    self.min[axis]
                };
                let term = f64::from(normal) * f64::from(edge);
                distance += term;
                magnitude += term.abs();
            }
            // Retain the clip boundary, including values that may flush to zero.
            distance >= -uncertainty - magnitude * RELATIVE_ROUNDOFF - ABSOLUTE_ROUNDOFF
        })
    }
}

pub(super) struct StaticRanges {
    index_count: u32,
    chunks: Vec<Bounds>,
    unlit_only: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum RangeError {
    InvalidIndexCount,
    InvalidVertex,
    InvalidFrustum,
    CapBelowRequiredDraws,
}

impl StaticRanges {
    /// Build from indices in the exact order used by the GPU. The positions
    /// and the frustum must be supplied in the same coordinate space.
    pub(super) fn build(
        indices: &[u32],
        position: impl FnMut(u32) -> Option<[f32; 3]>,
    ) -> Result<Self, RangeError> {
        Self::build_from_indices(indices.iter().copied(), position)
    }

    fn build_from_indices(
        mut indices: impl ExactSizeIterator<Item = u32>,
        mut position: impl FnMut(u32) -> Option<[f32; 3]>,
    ) -> Result<Self, RangeError> {
        let index_count =
            u32::try_from(indices.len()).map_err(|_| RangeError::InvalidIndexCount)?;
        if !index_count.is_multiple_of(3) {
            return Err(RangeError::InvalidIndexCount);
        }

        let mut chunks = Vec::with_capacity(index_count.div_ceil(INDICES_PER_CHUNK) as usize);
        while indices.len() != 0 {
            let mut bounds = Bounds::EMPTY;
            for index in indices.by_ref().take(INDICES_PER_CHUNK as usize) {
                let point = position(index)
                    .filter(|point| point.iter().copied().all(clip_scalar_is_safe))
                    .ok_or(RangeError::InvalidVertex)?;
                bounds.include(point);
            }
            chunks.push(bounds);
        }
        Ok(Self {
            index_count,
            chunks,
            unlit_only: false,
        })
    }

    pub(super) fn supports_shader(&self, shader: ShaderHandle) -> bool {
        if self.unlit_only {
            shader == ShaderHandle::UNLIT
        } else {
            shader.is_builtin()
        }
    }
}

pub(super) fn for_mesh(entry: &MeshEntry, standard: &VertexLayout) -> Option<Arc<StaticRanges>> {
    let data = entry.data.as_deref()?;
    let indices = data.indices.as_ref()?;
    if entry.info.usage != MeshUsage::Static
        || data.topology != PrimitiveTopology::TriangleList
        || indices.len() < MIN_INDICES
    {
        return None;
    }
    let unlit_only = &data.layout != standard;
    if unlit_only && !is_compact_unlit_layout(&data.layout) {
        return None;
    }
    let position = |index: u32| {
        let start = (index as usize).checked_mul(data.layout.stride as usize)?;
        data.vertex_data
            .get(start..start.checked_add(12)?)
            .map(bytemuck::pod_read_unaligned::<[f32; 3]>)
    };
    match indices {
        Indices::U16(_) => StaticRanges::build_from_indices(indices.iter(), position),
        Indices::U32(indices) => StaticRanges::build(indices, position),
    }
    .ok()
    .map(|mut ranges| {
        ranges.unlit_only = unlit_only;
        Arc::new(ranges)
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct DrawRange {
    pub(super) mesh: usize,
    pub(super) indices: Range<u32>,
}

struct Gap {
    after_run: usize,
    index_count: u32,
}

#[derive(Default)]
pub(super) struct RangeScratch {
    runs: Vec<DrawRange>,
    gaps: Vec<Gap>,
    keep_gap: Vec<bool>,
    result: Vec<DrawRange>,
}

impl RangeScratch {
    /// Return ranges in input mesh and index order. On error the caller can
    /// fall back to its full mesh draws. Meshes may be supplied with distinct
    /// local-space planes, or share world-space planes for identity transforms.
    pub(super) fn plan<'a>(
        &'a mut self,
        meshes: impl IntoIterator<Item = (&'a StaticRanges, &'a Planes)>,
        cap: usize,
        original_batches: usize,
        roundoff: [f64; 4],
    ) -> Result<&'a [DrawRange], RangeError> {
        self.runs.clear();
        self.gaps.clear();
        self.keep_gap.clear();
        self.result.clear();

        let mut candidate_count = 0;
        let mut visible_meshes = 0;
        for (mesh_id, (mesh, planes)) in meshes.into_iter().enumerate() {
            candidate_count += 1;
            if !planes
                .iter()
                .flatten()
                .all(|component| component.is_finite())
            {
                return Err(RangeError::InvalidFrustum);
            }

            let first_run = self.runs.len();
            for (i, bounds) in mesh.chunks.iter().enumerate() {
                if !bounds.intersects(planes, roundoff) {
                    continue;
                }
                let start = i as u32 * INDICES_PER_CHUNK;
                let end = start
                    .saturating_add(INDICES_PER_CHUNK)
                    .min(mesh.index_count);
                let run_count = self.runs.len();
                if run_count > first_run {
                    let last = &mut self.runs[run_count - 1];
                    if last.indices.end == start {
                        last.indices.end = end;
                        continue;
                    }
                    self.gaps.push(Gap {
                        after_run: run_count - 1,
                        index_count: start - last.indices.end,
                    });
                }
                self.runs.push(DrawRange {
                    mesh: mesh_id,
                    indices: start..end,
                });
            }
            visible_meshes += usize::from(self.runs.len() > first_run);
        }

        // Count fixed draws before table batching. Each replaced candidate
        // frees one original draw slot, including when all of its chunks miss.
        let fixed = original_batches.saturating_sub(candidate_count);
        let cap = cap
            .checked_sub(fixed)
            .filter(|&cap| cap >= visible_meshes)
            .ok_or(RangeError::CapBelowRequiredDraws)?;
        if self.runs.len() <= cap {
            self.result.extend(self.runs.iter().cloned());
            return Ok(&self.result);
        }

        // Each omitted gap separates two draws. Keep the largest gaps and
        // restore the rest for the fewest extra indices at this draw count.
        let keep_count = cap - visible_meshes;
        self.keep_gap.resize(self.runs.len(), false);
        if keep_count != 0 {
            self.gaps.select_nth_unstable_by(keep_count, |a, b| {
                b.index_count
                    .cmp(&a.index_count)
                    .then(a.after_run.cmp(&b.after_run))
            });
            for gap in &self.gaps[..keep_count] {
                self.keep_gap[gap.after_run] = true;
            }
        }

        for (i, run) in self.runs.iter().enumerate() {
            if let Some(last) = self
                .result
                .last_mut()
                .filter(|last| last.mesh == run.mesh && !self.keep_gap[i - 1])
            {
                last.indices.end = run.indices.end;
            } else {
                self.result.push(run.clone());
            }
        }
        Ok(&self.result)
    }
}

#[derive(PartialEq, Eq)]
struct PlanKey {
    cap: NonZeroUsize,
    original_batches: usize,
    view_projection: [u32; 16],
    planes: [[u32; 4]; 6],
}

pub(super) struct FrameRanges {
    cap: NonZeroUsize,
    scratch: RangeScratch,
    candidates: Vec<usize>,
    by_batch: Vec<Option<Range<usize>>>,
    cached_key: Option<PlanKey>,
    cached_sources: Vec<(usize, Weak<StaticRanges>)>,
    #[cfg(test)]
    plans: usize,
}

impl FrameRanges {
    pub(super) fn new(cap: NonZeroUsize) -> Self {
        Self {
            cap,
            scratch: RangeScratch::default(),
            candidates: Vec::new(),
            by_batch: Vec::new(),
            cached_key: None,
            cached_sources: Vec::new(),
            #[cfg(test)]
            plans: 0,
        }
    }

    pub(super) fn set_cap(&mut self, cap: NonZeroUsize) {
        if self.cap != cap {
            self.invalidate();
            self.cap = cap;
        }
    }

    pub(super) fn invalidate(&mut self) {
        self.cached_key = None;
        self.cached_sources.clear();
        self.by_batch.clear();
    }

    pub(super) fn prepare<'a>(
        &mut self,
        scene: &Scene,
        draws: &[DrawItem],
        batches: &[Batch],
        planes: &Planes,
        view_projection: &Mat4,
        mut candidate: impl FnMut(usize, &Batch) -> Option<&'a Arc<StaticRanges>>,
    ) {
        let mut items = draws.iter().peekable();
        let mut first_instance = 0;
        self.prepare_batches(batches, planes, view_projection, |position, batch| {
            while first_instance < batch.first_instance {
                first_instance += items.next()?.instances;
            }
            let item = items.peek()?;
            if first_instance != batch.first_instance
                || batch.instance_count != 1
                || batch.prepass.is_some()
                || batch.immediates.is_some()
                || item.blended
            {
                return None;
            }
            let node = scene.nodes.get_by_index(item.node)?;
            if node.cull
                && node.instances.is_none()
                && node.lod.is_none()
                && node.transform == Mat4::IDENTITY
            {
                candidate(position, batch)
            } else {
                None
            }
        });
    }

    fn prepare_batches<'a>(
        &mut self,
        batches: &[Batch],
        planes: &Planes,
        view_projection: &Mat4,
        mut candidate: impl FnMut(usize, &Batch) -> Option<&'a Arc<StaticRanges>>,
    ) {
        let projection = view_projection.to_cols_array();
        if !projection.into_iter().all(clip_scalar_is_safe)
            || !planes.iter().flatten().all(|value| value.is_finite())
        {
            self.invalidate();
            return;
        }

        let original_batches = batches.len();
        let sources = batches.iter().enumerate().filter_map(|(position, batch)| {
            candidate(position, batch).map(|bounds| (position, bounds))
        });
        if original_batches > MAX_CACHED_BATCHES {
            self.invalidate();
            self.plan_batches(
                original_batches,
                planes,
                clip_roundoff(view_projection),
                sources,
            );
            return;
        }

        let mut selected = [None; MAX_CACHED_BATCHES];
        let count = sources.zip(&mut selected).fold(0, |count, (source, slot)| {
            *slot = Some(source);
            count + 1
        });
        let sources = selected[..count].iter().flatten().copied();
        let key = PlanKey {
            cap: self.cap,
            original_batches,
            view_projection: projection.map(f32::to_bits),
            planes: planes.map(|plane| plane.map(f32::to_bits)),
        };
        if self.cached_key.as_ref() == Some(&key)
            && self.cached_sources.len() == count
            && self.cached_sources.iter().zip(sources.clone()).all(
                |((old_position, old_bounds), (position, bounds))| {
                    *old_position == position && Weak::ptr_eq(old_bounds, &Arc::downgrade(bounds))
                },
            )
        {
            return;
        }

        self.invalidate();
        if count != 0
            && self.plan_batches(
                original_batches,
                planes,
                clip_roundoff(view_projection),
                sources.clone(),
            )
        {
            self.cached_sources
                .extend(sources.map(|(position, bounds)| (position, Arc::downgrade(bounds))));
            self.cached_key = Some(key);
        }
    }

    fn plan_batches<'a>(
        &mut self,
        original_batches: usize,
        planes: &Planes,
        roundoff: [f64; 4],
        sources: impl Iterator<Item = (usize, &'a Arc<StaticRanges>)>,
    ) -> bool {
        #[cfg(test)]
        {
            self.plans += 1;
        }
        self.candidates.clear();
        let meshes = sources.map(|(position, bounds)| {
            self.candidates.push(position);
            (bounds.as_ref(), planes)
        });
        let Ok(ranges) = self
            .scratch
            .plan(meshes, self.cap.get(), original_batches, roundoff)
        else {
            return false;
        };
        self.by_batch.resize(original_batches, None);
        let mut offset = 0;
        for (source, &batch) in self.candidates.iter().enumerate() {
            let start = offset;
            while ranges.get(offset).is_some_and(|range| range.mesh == source) {
                offset += 1;
            }
            self.by_batch[batch] = Some(start..offset);
        }
        true
    }

    pub(super) fn batch(&self, position: usize) -> Option<&[DrawRange]> {
        let indices = self.by_batch.get(position)?.as_ref()?.clone();
        self.scratch.result.get(indices)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VISIBLE_X: Planes = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0; 4],
        [0.0; 4],
        [0.0; 4],
        [0.0; 4],
        [0.0; 4],
    ];

    fn mesh(full_chunks: &[u32], tail: &[u32]) -> StaticRanges {
        let indices: Vec<_> = full_chunks
            .iter()
            .flat_map(|&index| std::iter::repeat_n(index, INDICES_PER_CHUNK as usize))
            .chain(tail.iter().copied())
            .collect();
        StaticRanges::build(&indices, |index| match index {
            0 => Some([0.0; 3]),
            1 => Some([-1.0, 0.0, 0.0]),
            2 => Some([1.0, 0.0, 0.0]),
            _ => None,
        })
        .unwrap()
    }

    fn draw(mesh: usize, indices: Range<u32>) -> DrawRange {
        DrawRange { mesh, indices }
    }

    #[test]
    fn coalesces_adjacent_chunks_and_keeps_the_exact_tail_in_index_units() {
        let mesh = mesh(&[1, 2], &[0, 1, 1]);
        let mut scratch = RangeScratch::default();
        assert_eq!(
            scratch.plan([(&mesh, &VISIBLE_X)], 1, 0, [0.0; 4]).unwrap(),
            [draw(0, INDICES_PER_CHUNK..2 * INDICES_PER_CHUNK + 3)]
        );
    }

    #[test]
    fn fills_the_shortest_gap_first() {
        let mesh = mesh(&[2, 1, 1, 2, 1, 2], &[]);
        let mut scratch = RangeScratch::default();
        let n = INDICES_PER_CHUNK;
        assert_eq!(
            scratch.plan([(&mesh, &VISIBLE_X)], 2, 0, [0.0; 4]).unwrap(),
            [draw(0, 0..n), draw(0, 3 * n..6 * n)]
        );
        assert_eq!(
            scratch.plan([(&mesh, &VISIBLE_X)], 1, 0, [0.0; 4]).unwrap(),
            [draw(0, 0..6 * n)]
        );
    }

    #[test]
    fn never_merges_across_mesh_boundaries_and_rejects_insufficient_cap() {
        let hidden = mesh(&[1], &[]);
        let shown = mesh(&[2, 1, 2], &[]);
        let mut scratch = RangeScratch::default();
        let input = [
            (&shown, &VISIBLE_X),
            (&hidden, &VISIBLE_X),
            (&shown, &VISIBLE_X),
        ];
        assert_eq!(
            scratch.plan(input, 1, 0, [0.0; 4]),
            Err(RangeError::CapBelowRequiredDraws)
        );
        let n = 3 * INDICES_PER_CHUNK;
        assert_eq!(
            scratch.plan(input, 2, 0, [0.0; 4]).unwrap(),
            [draw(0, 0..n), draw(2, 0..n)]
        );
    }

    #[test]
    fn supports_empty_output_and_reuses_storage_across_views() {
        let shown = mesh(&[2, 1, 2], &[]);
        let hidden = mesh(&[1], &[]);
        let empty = mesh(&[], &[]);
        let mut scratch = RangeScratch::default();
        assert_eq!(
            scratch
                .plan([(&shown, &VISIBLE_X)], 1, 0, [0.0; 4])
                .unwrap()
                .len(),
            1
        );
        let capacity = (
            scratch.runs.capacity(),
            scratch.gaps.capacity(),
            scratch.keep_gap.capacity(),
            scratch.result.capacity(),
        );
        assert_eq!(
            scratch.plan(
                [(&hidden, &VISIBLE_X), (&empty, &VISIBLE_X)],
                0,
                0,
                [0.0; 4]
            ),
            Ok(&[][..])
        );
        assert_eq!(
            scratch
                .plan([(&shown, &VISIBLE_X)], 1, 0, [0.0; 4])
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            capacity,
            (
                scratch.runs.capacity(),
                scratch.gaps.capacity(),
                scratch.keep_gap.capacity(),
                scratch.result.capacity(),
            )
        );
    }

    #[test]
    fn rejects_invalid_indices_vertices_and_plane_components() {
        assert_eq!(
            StaticRanges::build(&[0, 0], |_| Some([0.0; 3])).err(),
            Some(RangeError::InvalidIndexCount)
        );
        assert_eq!(
            StaticRanges::build(&[0, 0, 1], |i| (i == 0).then_some([0.0; 3])).err(),
            Some(RangeError::InvalidVertex)
        );
        assert_eq!(
            StaticRanges::build(&[0; 3], |_| Some([f32::NAN; 3])).err(),
            Some(RangeError::InvalidVertex)
        );
        let shown = mesh(&[2], &[]);
        let mut invalid = VISIBLE_X;
        invalid[5][0] = f32::INFINITY;
        assert_eq!(
            RangeScratch::default().plan([(&shown, &invalid)], 1, 0, [0.0; 4]),
            Err(RangeError::InvalidFrustum)
        );
    }
    #[test]
    fn plans_both_gpu_index_widths_in_index_units() {
        let mut scene = Scene::new();
        let vertices = vec![
            engine_core::StandardVertex::new([1.0, 0.0, 0.0], [0.0; 3], [0.0; 2], [1.0; 4]),
            engine_core::StandardVertex::new([-1.0, 0.0, 0.0], [0.0; 3], [0.0; 2], [1.0; 4]),
        ];
        let n = INDICES_PER_CHUNK;
        let wide = (0..4 * n + 3)
            .map(|index| u32::from((n..4 * n).contains(&index)))
            .collect::<Vec<_>>();
        let narrow = wide.iter().map(|&value| value as u16).collect();
        for indices in [Indices::U16(narrow), Indices::U32(wide)] {
            let data =
                engine_core::MeshData::from_standard_vertices(vertices.clone(), Some(indices))
                    .unwrap();
            let handle = scene.add_mesh(data).unwrap();
            let entry = scene
                .meshes
                .get(handle.index(), handle.generation())
                .unwrap();
            let ranges = for_mesh(entry, &VertexLayout::standard()).unwrap();
            assert_eq!(
                RangeScratch::default().plan([(&*ranges, &VISIBLE_X)], 2, 0, [0.0; 4]),
                Ok([draw(0, 0..n), draw(0, 4 * n..4 * n + 3)].as_slice()),
            );
        }
    }

    #[test]
    fn unavailable_bounds_do_not_shift_results_to_another_batch() {
        let mut frame = FrameRanges::new(NonZeroUsize::new(3).unwrap());
        let hidden = Arc::new(mesh(&[1], &[]));
        let visible = Arc::new(mesh(&[2], &[]));
        let batches = [Batch {
            pipeline: 0,
            material: 0,
            mesh: 0,
            first_instance: 0,
            instance_count: 1,
            immediates: None,
            prepass: None,
            cull: false,
        }; 4];
        let candidates = [None, Some(&hidden), None, Some(&visible)];
        frame.prepare_batches(&batches, &VISIBLE_X, &Mat4::IDENTITY, |position, _| {
            candidates[position]
        });
        assert_eq!(frame.batch(0), None);
        assert_eq!(frame.batch(1), Some([].as_slice()));
        assert_eq!(frame.batch(2), None);
        assert_eq!(
            frame.batch(3),
            Some([draw(1, 0..INDICES_PER_CHUNK)].as_slice())
        );

        frame.set_cap(NonZeroUsize::new(1).unwrap());
        frame.prepare_batches(&batches, &VISIBLE_X, &Mat4::IDENTITY, |_, _| Some(&visible));
        assert!((0..batches.len()).all(|i| frame.batch(i).is_none()));
    }

    #[test]
    fn clip_roundoff_retains_uncertain_and_subnormal_boundary_chunks() {
        let mut bounds = Bounds::EMPTY;
        bounds.include([-f32::from_bits(1), 0.0, 0.0]);
        assert!(bounds.intersects(&VISIBLE_X, [0.0; 4]));

        let mut bounds = Bounds::EMPTY;
        bounds.include([-0.001, 0.0, 0.0]);
        assert!(!bounds.intersects(&VISIBLE_X, [0.0; 4]));
        let camera_with_large_clip_terms =
            Mat4::from_translation(engine_core::glam::Vec3::splat(4096.0));
        assert!(bounds.intersects(&VISIBLE_X, clip_roundoff(&camera_with_large_clip_terms)));
    }
    #[test]
    fn original_draws_consume_the_cap_before_chunked_draws() {
        let mut scene = Scene::new();
        let material = scene
            .add_material(crate::Material::unlit(engine_core::Color::WHITE))
            .unwrap();
        let mut node = || {
            let mesh = scene
                .add_mesh(engine_core::primitives::quad(engine_core::glam::Vec2::ONE))
                .unwrap();
            crate::Node::new(mesh, material)
        };
        let eligible = node();
        let small = node();
        let moved = node().with_transform(Mat4::from_translation(engine_core::glam::Vec3::X));
        let mut unculled = node();
        unculled.cull = false;
        let merged = node();
        let hidden = node();
        let small_mesh = small.mesh.index();
        let hidden_mesh = hidden.mesh.index();
        let draws: Vec<_> = [
            eligible,
            small,
            moved,
            unculled,
            merged.clone(),
            merged,
            hidden,
        ]
        .into_iter()
        .enumerate()
        .map(|(seq, node)| {
            let mesh = node.mesh.index();
            let node = scene.add_node(node).index();
            DrawItem {
                key: u64::from(mesh),
                seq: seq as u32,
                pipeline: 0,
                material: material.index(),
                mesh,
                node,
                instances: 1,
                blended: false,
                immediates: false,
                prepass: None,
                cull: false,
            }
        })
        .collect();
        let batches: Vec<_> = crate::draw_list::batches(&draws).collect();
        assert_eq!(batches.len(), 6);
        assert_eq!(batches[4].instance_count, 2);
        let visible = Arc::new(mesh(&[2, 1, 2], &[]));
        let hidden = Arc::new(mesh(&[1], &[]));
        let n = INDICES_PER_CHUNK;
        let mut frame = FrameRanges::new(NonZeroUsize::new(6).unwrap());
        for cap in [6, 5, 4, 3] {
            frame.set_cap(NonZeroUsize::new(cap).unwrap());
            frame.prepare(
                &scene,
                &draws,
                &batches,
                &VISIBLE_X,
                &Mat4::IDENTITY,
                |_, batch| {
                    if batch.mesh == hidden_mesh {
                        Some(&hidden)
                    } else if batch.mesh == small_mesh {
                        None
                    } else {
                        Some(&visible)
                    }
                },
            );
            assert!((1..=4).all(|batch| frame.batch(batch).is_none()));
            match cap {
                6 => {
                    assert_eq!(
                        frame.batch(0),
                        Some([draw(0, 0..n), draw(0, 2 * n..3 * n)].as_slice())
                    );
                    assert_eq!(frame.batch(5), Some([].as_slice()));
                }
                5 => {
                    assert_eq!(frame.batch(0), Some([draw(0, 0..3 * n)].as_slice()));
                    assert_eq!(frame.batch(5), Some([].as_slice()));
                }
                _ => {
                    assert_eq!(frame.batch(0), None);
                    assert_eq!(frame.batch(5), None);
                }
            }
        }

        frame.set_cap(NonZeroUsize::new(1).unwrap());
        frame.prepare_batches(&batches[..2], &VISIBLE_X, &Mat4::IDENTITY, |i, _| {
            (i == 0).then_some(&hidden)
        });
        assert_eq!(frame.batch(0), Some([].as_slice()));
        assert_eq!(frame.batch(1), None);
    }
    const SINGLE_BATCH: Batch = Batch {
        pipeline: 0,
        material: 0,
        mesh: 0,
        first_instance: 0,
        instance_count: 1,
        immediates: None,
        prepass: None,
        cull: false,
    };

    #[test]
    fn caches_identical_street_checkpoint_and_invalidates_view_bits() {
        use engine_core::glam::Vec3;
        use engine_core::{Camera, Frustum};

        let camera = Camera::perspective(46_f32.to_radians(), 0.3, 4500.0).looking_at(
            Vec3::new(151.0, 5.502_433, -208.0),
            Vec3::new(171.0, 3.202_433, -196.0),
            Vec3::Y,
        );
        let projection = camera.view_projection(1208.0 / 2624.0);
        let planes = Frustum::from_view_projection(&projection)
            .planes()
            .map(|plane| plane.to_array());
        let street = Arc::new(
            StaticRanges::build(&[0, 0, 0], |_| Some([171.0, 3.202_433, -196.0])).unwrap(),
        );
        let cap = NonZeroUsize::new(2).unwrap();
        let mut frame = FrameRanges::new(cap);
        let batches = [SINGLE_BATCH];
        let mut changed_matrix = projection.to_cols_array();
        changed_matrix[0] = f32::from_bits(changed_matrix[0].to_bits() ^ 1);
        let mut changed_planes = planes;
        changed_planes[0][3] = f32::from_bits(changed_planes[0][3].to_bits() ^ 1);
        let cases = [
            (projection, planes, 1),
            (projection, planes, 1),
            (Mat4::from_cols_array(&changed_matrix), planes, 2),
            (Mat4::from_cols_array(&changed_matrix), changed_planes, 3),
            (Mat4::from_cols_array(&changed_matrix), changed_planes, 3),
        ];
        for (projection, planes, expected_plans) in cases {
            let mut fresh = FrameRanges::new(cap);
            fresh.prepare_batches(&batches, &planes, &projection, |_, _| Some(&street));
            let mut calls = 0;
            frame.prepare_batches(&batches, &planes, &projection, |_, _| {
                calls += 1;
                Some(&street)
            });
            assert_eq!(calls, 1);
            assert_eq!(frame.plans, expected_plans);
            assert_eq!(frame.batch(0), fresh.batch(0));
            assert_eq!(frame.batch(0), Some([draw(0, 0..3)].as_slice()));
        }
    }

    #[test]
    fn cached_sources_track_order_fixed_batches_and_eligibility_changes() {
        let shown = Arc::new(mesh(&[2, 1, 2], &[]));
        let hidden = Arc::new(mesh(&[1], &[]));
        let replacement = Arc::new(mesh(&[2, 1, 2], &[]));
        let cap = NonZeroUsize::new(4).unwrap();
        let mut frame = FrameRanges::new(cap);
        let cases = [
            ([Some(&shown), Some(&hidden), None], 2, 1),
            ([Some(&shown), Some(&hidden), None], 2, 1),
            ([Some(&shown), Some(&hidden), None], 3, 2),
            ([Some(&hidden), Some(&shown), None], 3, 3),
            ([Some(&hidden), Some(&replacement), None], 3, 4),
            ([Some(&hidden), None, Some(&replacement)], 3, 5),
            ([None, None, None], 3, 5),
            ([Some(&hidden), None, Some(&replacement)], 3, 6),
        ];
        for (sources, batches, expected_plans) in cases {
            let batches = &[SINGLE_BATCH; 3][..batches];
            let mut fresh = FrameRanges::new(cap);
            fresh.prepare_batches(batches, &VISIBLE_X, &Mat4::IDENTITY, |position, _| {
                sources[position]
            });
            frame.prepare_batches(batches, &VISIBLE_X, &Mat4::IDENTITY, |position, _| {
                sources[position]
            });
            assert_eq!(frame.plans, expected_plans);
            for position in 0..batches.len() {
                assert_eq!(frame.batch(position), fresh.batch(position));
            }
        }
    }

    #[test]
    fn clears_cache_on_cap_change_explicit_invalidation_and_failed_plans() {
        let shown = Arc::new(mesh(&[2, 1, 2], &[]));
        let mut frame = FrameRanges::new(NonZeroUsize::new(2).unwrap());
        let batches = [SINGLE_BATCH; 2];
        let prepare = |frame: &mut FrameRanges| {
            frame.prepare_batches(&batches, &VISIBLE_X, &Mat4::IDENTITY, |position, _| {
                (position == 1).then_some(&shown)
            })
        };
        prepare(&mut frame);
        assert_eq!(frame.plans, 1);
        frame.set_cap(NonZeroUsize::new(2).unwrap());
        prepare(&mut frame);
        assert_eq!(frame.plans, 1);
        frame.set_cap(NonZeroUsize::new(1).unwrap());
        assert!(frame.cached_key.is_none());
        for expected_plans in [2, 3] {
            prepare(&mut frame);
            assert_eq!(frame.plans, expected_plans);
            assert!(frame.cached_key.is_none());
            assert!(frame.cached_sources.is_empty());
            assert_eq!(frame.batch(1), None);
        }

        frame.set_cap(NonZeroUsize::new(2).unwrap());
        prepare(&mut frame);
        assert!(frame.cached_key.is_some());
        frame.invalidate();
        assert!(frame.cached_sources.is_empty());
        assert_eq!(frame.batch(1), None);
        prepare(&mut frame);
        assert_eq!(frame.plans, 5);
        assert_eq!(
            frame.batch(1),
            Some([draw(0, 0..3 * INDICES_PER_CHUNK)].as_slice())
        );
    }

    #[test]
    fn over_limit_replans_without_retaining_bounds_or_changing_draw_cap() {
        let shown = Arc::new(mesh(&[2, 1, 2], &[]));
        let lifetime = Arc::downgrade(&shown);
        let mut frame = FrameRanges::new(NonZeroUsize::new(128).unwrap());
        frame.prepare_batches(&[SINGLE_BATCH], &VISIBLE_X, &Mat4::IDENTITY, |_, _| {
            Some(&shown)
        });
        assert_eq!(Arc::strong_count(&shown), 1);
        assert!(frame.cached_key.is_some());
        let batches = [SINGLE_BATCH; MAX_CACHED_BATCHES + 1];
        for expected_plans in [2, 3] {
            let mut calls = 0;
            frame.prepare_batches(&batches, &VISIBLE_X, &Mat4::IDENTITY, |position, _| {
                calls += 1;
                (position == MAX_CACHED_BATCHES).then_some(&shown)
            });
            assert_eq!(calls, batches.len());
            assert_eq!(frame.plans, expected_plans);
            assert!(frame.cached_key.is_none());
            assert!(frame.cached_sources.is_empty());
            assert_eq!(frame.batch(MAX_CACHED_BATCHES).unwrap().len(), 2);
        }
        frame.prepare_batches(&[SINGLE_BATCH], &VISIBLE_X, &Mat4::IDENTITY, |_, _| {
            Some(&shown)
        });
        drop(shown);
        assert!(lifetime.upgrade().is_none());
        frame.prepare_batches(&[SINGLE_BATCH], &VISIBLE_X, &Mat4::IDENTITY, |_, _| None);
        assert_eq!(frame.batch(0), None);
        assert!(frame.cached_sources.is_empty());
    }

    #[test]
    fn flush_to_zero_inputs_use_the_original_mesh_draw() {
        let subnormal = 1.0e-38_f32;
        assert!(subnormal.is_subnormal());
        for position in [[subnormal, 0.0, 0.0], [-subnormal, 0.0, 0.0]] {
            assert_eq!(
                StaticRanges::build(&[0; 3], |_| Some(position)).err(),
                Some(RangeError::InvalidVertex)
            );
        }
        let shown = Arc::new(StaticRanges::build(&[0; 3], |_| Some([-0.0, 0.0, 0.0])).unwrap());
        let mut frame = FrameRanges::new(NonZeroUsize::new(2).unwrap());
        let batches = [SINGLE_BATCH];
        for unsafe_coefficient in [subnormal, -subnormal, f32::INFINITY, f32::NAN] {
            frame.prepare_batches(&batches, &VISIBLE_X, &Mat4::IDENTITY, |_, _| Some(&shown));
            assert!(frame.cached_key.is_some());
            let mut matrix = Mat4::IDENTITY.to_cols_array();
            matrix[0] = unsafe_coefficient;
            frame.prepare_batches(
                &batches,
                &VISIBLE_X,
                &Mat4::from_cols_array(&matrix),
                |_, _| Some(&shown),
            );
            assert_eq!(frame.batch(0), None);
            assert!(frame.cached_key.is_none());
            assert!(frame.cached_sources.is_empty());
        }
        let mut invalid = VISIBLE_X;
        invalid[0][0] = f32::NAN;
        frame.prepare_batches(&batches, &invalid, &Mat4::IDENTITY, |_, _| Some(&shown));
        assert_eq!(frame.batch(0), None);
    }
    #[test]
    fn compact_unlit_layouts_match_the_packer_and_keep_index_units() {
        let n = INDICES_PER_CHUNK;
        let mut scene = Scene::new();
        let standard = VertexLayout::standard();
        for (keep_uv, keep_color, stride) in [
            (false, false, 12),
            (true, false, 20),
            (false, true, 28),
            (true, true, 36),
        ] {
            let mut builder = VertexLayout::builder()
                .attribute(VertexSemantic::Position, VertexFormat::Float32x3);
            if keep_uv {
                builder = builder.attribute(VertexSemantic::TexCoord(0), VertexFormat::Float32x2);
            }
            if keep_color {
                builder = builder.attribute(VertexSemantic::Color(0), VertexFormat::Float32x4);
            }
            let layout = builder.build().unwrap();
            assert_eq!(layout.stride, stride);
            let mut vertices = vec![0; 2 * stride as usize];
            for (point, x) in vertices
                .chunks_exact_mut(stride as usize)
                .zip([1.0f32, -1.0])
            {
                point[..4].copy_from_slice(&x.to_ne_bytes());
            }
            let wide: Vec<u32> = (0..4 * n + 3)
                .map(|index| u32::from((n..4 * n).contains(&index)))
                .collect();
            let narrow = wide.iter().map(|&index| index as u16).collect();
            for indices in [Indices::U16(narrow), Indices::U32(wide)] {
                let data = engine_core::MeshData::new(
                    layout.clone(),
                    vertices.clone(),
                    Some(indices),
                    PrimitiveTopology::TriangleList,
                )
                .unwrap();
                let handle = scene.add_mesh(data).unwrap();
                let entry = scene
                    .meshes
                    .get(handle.index(), handle.generation())
                    .unwrap();
                let bounds = for_mesh(entry, &standard).unwrap();
                assert!(bounds.supports_shader(ShaderHandle::UNLIT));
                assert!(!bounds.supports_shader(ShaderHandle::STANDARD));
                assert!(!bounds.supports_shader(ShaderHandle::PBR));
                assert!(!bounds.supports_shader(ShaderHandle::from_raw_parts(10, 1)));
                assert_eq!(
                    RangeScratch::default().plan([(&*bounds, &VISIBLE_X)], 2, 0, [0.0; 4]),
                    Ok([draw(0, 0..n), draw(0, 4 * n..4 * n + 3)].as_slice()),
                );
            }
        }

        let standard_bounds = mesh(&[2], &[]);
        for shader in [
            ShaderHandle::UNLIT,
            ShaderHandle::STANDARD,
            ShaderHandle::PBR,
        ] {
            assert!(standard_bounds.supports_shader(shader));
        }
        assert!(!standard_bounds.supports_shader(ShaderHandle::from_raw_parts(10, 1)));
    }

    #[test]
    fn compact_unlit_rejects_nearby_stride_format_semantics_order_and_offsets() {
        let layout = VertexLayout::builder()
            .attribute(VertexSemantic::Position, VertexFormat::Float32x3)
            .attribute(VertexSemantic::TexCoord(0), VertexFormat::Float32x2)
            .attribute(VertexSemantic::Color(0), VertexFormat::Float32x4)
            .build()
            .unwrap();
        let after = |alter: fn(&mut VertexLayout)| {
            let mut changed = layout.clone();
            alter(&mut changed);
            changed
        };
        for changed in [
            after(|changed| changed.stride += 4),
            after(|changed| changed.attributes[0].offset = 4),
            after(|changed| changed.attributes[1].offset = 16),
            after(|changed| changed.attributes[1].shader_location = 4),
            after(|changed| changed.attributes[1].semantic = VertexSemantic::Custom(7)),
            after(|changed| changed.attributes[2].semantic = VertexSemantic::Color(1)),
            after(|changed| changed.attributes[2].format = VertexFormat::Float32x3),
            after(|changed| changed.attributes.swap(1, 2)),
        ] {
            assert!(!is_compact_unlit_layout(&changed), "{changed:?}");
        }
    }
}
