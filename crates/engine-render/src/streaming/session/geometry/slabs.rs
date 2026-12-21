//! Shared physical backing for immutable logical geometry pages.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use super::{DualReservation, GeometryIntent, GeometryTarget, StreamSession};
use crate::streaming::session::textures::{FRAME_SLOT, delivery_headroom, has_room};
use crate::streaming::{Cost, ResourceKey};

pub(crate) const GEOMETRY_SLAB_PAGES: usize = 32;

#[derive(Clone, Copy, Debug, Default)]
struct SlotEnd {
    vertices: u64,
    indices: u32,
}

/// The checked, fixed layout of one mesh and source level. Cold slots have
/// exact sizes and the same offsets whether or not they have been uploaded.
#[derive(Debug)]
pub(crate) struct GeometrySlabPlan {
    target: GeometryTarget,
    first: ResourceKey,
    stride: u32,
    ends: [SlotEnd; GEOMETRY_SLAB_PAGES],
    len: usize,
}

impl GeometrySlabPlan {
    pub(crate) fn new(
        target: GeometryTarget,
        first: ResourceKey,
        stride: u32,
        pages: impl ExactSizeIterator<Item = (u64, u32)>,
    ) -> Option<Self> {
        let len = pages.len();
        if !(2..=GEOMETRY_SLAB_PAGES).contains(&len)
            || stride == 0
            || !stride.is_multiple_of(wgpu::VERTEX_ALIGNMENT as u32)
        {
            return None;
        }
        first.key.part.checked_add(len as u32 - 1)?;
        let mut prior = SlotEnd::default();
        let mut ends = [SlotEnd::default(); GEOMETRY_SLAB_PAGES];
        for ((vertex_bytes, indices), end) in pages.zip(&mut ends) {
            if vertex_bytes == 0
                || !vertex_bytes.is_multiple_of(u64::from(stride))
                || indices == 0
                || !indices.is_multiple_of(3)
            {
                return None;
            }
            let vertices = prior.vertices.checked_add(vertex_bytes)?;
            if vertices / u64::from(stride) > i32::MAX as u64 {
                return None;
            }
            *end = SlotEnd {
                vertices,
                indices: prior.indices.checked_add(indices)?,
            };
            prior = *end;
        }
        // The vertex count bound also bounds vertex bytes (stride is u32).
        prior.vertices.checked_add(u64::from(prior.indices) * 4)?;
        Some(Self {
            target,
            first,
            stride,
            ends,
            len,
        })
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.vertex_end() + u64::from(self.ends[self.len - 1].indices) * 4
    }

    fn vertex_end(&self) -> u64 {
        self.ends[self.len - 1].vertices
    }

    fn slot(&self, intent: &GeometryIntent) -> Option<usize> {
        let key = intent.key();
        let slot = key.key.part.checked_sub(self.first.key.part)? as usize;
        let mut expected = self.first;
        expected.key.part = key.key.part;
        let (stride, vertex_bytes, index_count) = intent.layout();
        if slot >= self.len
            || key != expected
            || intent.target() != self.target
            || stride != self.stride
        {
            return None;
        }
        let (start, end) = self.bounds(slot);
        (vertex_bytes == end.vertices - start.vertices
            && index_count == end.indices - start.indices)
            .then_some(slot)
    }

    fn bounds(&self, slot: usize) -> (SlotEnd, SlotEnd) {
        let start = slot
            .checked_sub(1)
            .map_or(SlotEnd::default(), |prev| self.ends[prev]);
        (start, self.ends[slot])
    }
}

pub(crate) struct GeometrySlab {
    buffer: wgpu::Buffer,
    _charge: DualReservation,
    plan: GeometrySlabPlan,
    occupied: AtomicU32,
}

impl GeometrySlab {
    pub(crate) fn bytes(&self) -> u64 {
        self.plan.bytes()
    }

    pub(crate) fn covers(&self, part: u32) -> bool {
        part.checked_sub(self.plan.first.key.part)
            .is_some_and(|slot| (slot as usize) < self.plan.len)
    }

    pub(crate) fn available(&self, part: u32) -> bool {
        self.covers(part)
            && self.occupied.load(Ordering::Acquire) & (1 << (part - self.plan.first.key.part)) == 0
    }

    pub(super) fn claim(self: &Arc<Self>, intent: &GeometryIntent) -> Option<GeometrySlabPage> {
        let slot = self.plan.slot(intent)?;
        let bit = 1 << slot;
        // A canceled logical intent can be retried while its old GPU receipt
        // is still alive. A fresh intent never replaces its still-live range.
        if self.occupied.fetch_or(bit, Ordering::AcqRel) & bit != 0 {
            return None;
        }
        Some(GeometrySlabPage {
            slab: Arc::clone(self),
            slot,
        })
    }
}

pub(super) struct GeometrySlabPage {
    pub(super) slab: Arc<GeometrySlab>,
    slot: usize,
}

impl GeometrySlabPage {
    pub(super) fn binding(&self) -> GeometryBinding<'_> {
        let slab = &self.slab;
        let plan = &slab.plan;
        let (start, end) = plan.bounds(self.slot);
        let index_start = plan.vertex_end();
        GeometryBinding {
            buffer: &slab.buffer,
            slab: Some(slab),
            vertices: start.vertices..end.vertices,
            slab_vertex_end: index_start,
            page_indices: index_start + u64::from(start.indices) * 4
                ..index_start + u64::from(end.indices) * 4,
            slab_indices: start.indices..end.indices,
            vertex_prefix: (start.vertices / u64::from(plan.stride)) as i32,
        }
    }
}

impl Drop for GeometrySlabPage {
    fn drop(&mut self) {
        self.slab
            .occupied
            .fetch_and(!(1 << self.slot), Ordering::Release);
    }
}

/// Byte ranges in the actual wgpu allocation. Slab indices address the vertex
/// binding from zero. Bind just the page's vertices and use -vertex_prefix
/// as base_vertex to preserve the page-local shader vertex_index.
pub(crate) struct GeometryBinding<'a> {
    pub(crate) buffer: &'a wgpu::Buffer,
    pub(crate) slab: Option<&'a GeometrySlab>,
    pub(crate) vertices: Range<u64>,
    pub(crate) slab_vertex_end: u64,
    pub(crate) page_indices: Range<u64>,
    pub(crate) slab_indices: Range<u32>,
    pub(crate) vertex_prefix: i32,
}

impl StreamSession {
    pub(crate) fn create_geometry_slab(
        &self,
        plan: GeometrySlabPlan,
        create: impl FnOnce(u64) -> wgpu::Buffer,
    ) -> Option<Arc<GeometrySlab>> {
        let bytes = plan.bytes();
        if self.device_generation() != Some(plan.target.device_generation)
            || bytes > self.limits.max_buffer_bytes
        {
            return None;
        }
        let cost = Cost {
            gpu: bytes,
            ..Cost::default()
        };
        let global = self
            .global
            .reserve_protecting(cost, delivery_headroom(&self.consumer))
            .ok()?;
        let charge = DualReservation {
            global,
            device: self.device.reserve(cost).ok()?,
        };
        if !has_room(&self.global, FRAME_SLOT) || !has_room(&self.device, FRAME_SLOT) {
            return None;
        }
        let buffer = create(bytes);
        if buffer.size() != bytes
            || !buffer.usage().contains(
                wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::VERTEX
                    | wgpu::BufferUsages::INDEX,
            )
        {
            return None;
        }
        Some(Arc::new(GeometrySlab {
            buffer,
            _charge: charge,
            plan,
            occupied: AtomicU32::new(0),
        }))
    }
}
