//! The main view's static spatial index. The original draw scan remains
//! authoritative for unindexed nodes and for frames with changing inputs.

use engine_core::glam::{Vec3, Vec4};
use engine_core::{Aabb, Frustum};

use super::Renderer;
use super::mirrors::{Mirrors, lookup};
use crate::{MeshUsage, Node, NodeHandle, Scene};

pub(crate) mod cells;
pub use cells::{CityCellError, CityCellGrid, CityCellSide, CityCellVisibility, CityCellWall};

const MIN_NODES: usize = 1024;
const LEAF_SIZE: usize = 16;
// Keep a newly stable population from spending several frames' CPU budget
// on one encode. This bounds both arena slots inspected and leaves split.
const SLOTS_PER_FRAME: usize = 4096;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Stamp {
    scene: u64,
    nodes: u64,
    resources: u64,
    stream: u64,
}

#[derive(Clone, Copy)]
struct Span {
    start: usize,
    end: usize,
    // The left child follows its parent. Zero marks a leaf.
    right: usize,
}

#[derive(Clone, Copy)]
struct Leaf {
    seq: u32,
    centre: Vec3,
}

impl Leaf {
    fn new(seq: u32, bounds: Aabb) -> Self {
        Self {
            seq,
            centre: bounds.min * 0.5 + bounds.max * 0.5,
        }
    }
}

pub(super) struct Candidate {
    pub seq: u32,
    pub handle: NodeHandle,
    /// The already tested world bounds. Fallback nodes have no cached bounds.
    pub bounds: Option<Aabb>,
}

#[derive(Default)]
pub(super) struct StaticIndex {
    stamp: Option<Stamp>,
    built: bool,
    next_slot: usize,
    // Index by original draw sequence, which can differ from the slot.
    handles: Vec<NodeHandle>,
    bounds: Vec<Aabb>,
    lods: Vec<NodeHandle>,
    fallback: Vec<u64>,
    visible: Vec<u64>,
    // The tree partitions this permutation of eligible draw sequences.
    order: Vec<u32>,
    split_scratch: Vec<Leaf>,
    roots: Vec<usize>,
    scene_union: Aabb,
    unions: Vec<Aabb>,
    spans: Vec<Span>,
    frustum: Option<Frustum>,
    culled: u32,
    cell_query: cells::Query,
    #[cfg(test)]
    pub(super) city_test_depth: Option<wgpu::Buffer>,
}

impl Renderer {
    /// Main-view cell visibility result from the last collected draw list.
    pub fn city_cell_visibility(&self) -> CityCellVisibility {
        self.static_index.cell_query.status()
    }

    pub(super) fn filter_city_cells(
        &mut self,
        scene: &Scene,
        view: &super::frame_encoding::FrameView,
        size: [u32; 2],
        supported: bool,
        stats: &mut super::RenderStats,
    ) {
        let supported = supported
            && view.frustum.is_some()
            && scene.cooked.is_none()
            && self.cluster.is_none()
            && self.visibility.is_none()
            && self.synced_scene == Some(scene.id())
            && self.synced_revision == scene.resource_revision
            && !self.mirrors.resource_sync_incomplete;
        let removed =
            self.static_index
                .cell_query
                .filter(scene, view, size, supported, &mut self.draws);
        stats.nodes_drawn -= removed;
        stats.nodes_culled += removed;
    }

    fn spatial_stamp(&self, scene: &Scene) -> Option<Stamp> {
        let nodes = scene.instance_data_revision()?;
        let resources = scene.resource_revision;
        let stream = self.mirrors.stream_epoch;
        (scene.node_count() >= MIN_NODES
            && u32::try_from(scene.node_count()).is_ok()
            && resources != 0
            && resources != u64::MAX
            && stream != u64::MAX
            && self.synced_scene == Some(scene.id())
            && self.synced_revision == resources
            && self.stream_epoch() == stream
            && !self.mirrors.resource_sync_incomplete)
            .then_some(Stamp {
                scene: scene.id(),
                nodes,
                resources,
                stream,
            })
    }

    pub(super) fn prepare_spatial(&mut self, scene: &Scene, frustum: Option<&Frustum>) {
        let Some(stamp) = self.spatial_stamp(scene) else {
            self.static_index.invalidate();
            return;
        };
        let spatial = &mut self.static_index;
        if spatial.stamp != Some(stamp) {
            spatial.invalidate();
            spatial.stamp = Some(stamp);
            return;
        }
        if !spatial.built && frustum.is_some() {
            spatial.build_step(scene, &self.mirrors);
        }
        if spatial.built {
            spatial.query(frustum);
        }
    }

    // A streaming admission can change the mirrors between two draw builds
    // in one frame. It cannot make a stamp stable for an additional frame.
    pub(super) fn recheck_spatial(&mut self, scene: &Scene) {
        if self.static_index.stamp != self.spatial_stamp(scene) {
            self.static_index.invalidate();
        }
    }

    // Verify the stamp at each consumer before indexing even when preparation
    // and draw collection are entered independently.
    pub(super) fn spatial_is_current(&self, scene: &Scene) -> bool {
        self.static_index
            .stamp
            .is_some_and(|stamp| self.spatial_stamp(scene) == Some(stamp))
    }
}

impl StaticIndex {
    pub(super) fn invalidate(&mut self) {
        self.stamp = None;
        self.built = false;
        self.next_slot = 0;
        self.frustum = None;
    }

    pub(super) fn lods(&self) -> Option<&[NodeHandle]> {
        self.built.then_some(&self.lods)
    }

    fn start_build(&mut self) {
        self.handles.clear();
        self.bounds.clear();
        self.lods.clear();
        self.order.clear();
        self.roots.clear();
        self.unions.clear();
        self.spans.clear();
        self.scene_union = Aabb::EMPTY;
        // Grow the bitset with the work, so dirty scenes avoid allocating it.
        self.fallback.clear();
        self.visible.clear();
    }

    fn build_step(&mut self, scene: &Scene, mirrors: &Mirrors) {
        if self.next_slot == 0 {
            self.start_build();
        }
        let mut leaves = std::mem::take(&mut self.split_scratch);
        leaves.clear();
        for _ in 0..SLOTS_PER_FRAME {
            if self.handles.len() == scene.node_count() {
                break;
            }
            let Ok(slot) = u32::try_from(self.next_slot) else {
                // A stamp cannot prove the scan complete if the arena's
                // addresses do not fit in handles.
                self.invalidate();
                self.split_scratch = leaves;
                return;
            };
            self.next_slot += 1;
            let Some(generation) = scene.nodes.live_generation(slot) else {
                continue;
            };
            let handle = NodeHandle::from_raw_parts(slot, generation);
            let Some(node) = scene.node(handle) else {
                self.invalidate();
                self.split_scratch = leaves;
                return;
            };
            let seq = self.handles.len();
            self.handles.push(handle);
            if node.lod.is_some() {
                self.lods.push(handle);
            }
            if seq.is_multiple_of(64) {
                self.fallback.push(0);
            }
            let bounds = eligible_bounds(scene, mirrors, node);
            self.bounds.push(bounds.unwrap_or(Aabb::EMPTY));
            if let Some(bounds) = bounds {
                leaves.push(Leaf::new(seq as u32, bounds));
            } else if node.visible {
                mark(&mut self.fallback, seq);
            }
        }
        if !leaves.is_empty() {
            let root = self.spans.len();
            self.roots.push(root);
            self.subdivide(&mut leaves, self.order.len());
            self.scene_union = self.scene_union.union(&self.unions[root]);
            self.order.extend(leaves.iter().map(|leaf| leaf.seq));
        }
        self.split_scratch = leaves;
        if self.handles.len() == scene.node_count() {
            self.visible.resize(self.fallback.len(), 0);
            self.built = true;
        }
    }

    fn subdivide(&mut self, leaves: &mut [Leaf], start: usize) {
        let bounds = leaves.iter().fold(Aabb::EMPTY, |aabb, leaf| {
            aabb.union(&self.bounds[leaf.seq as usize])
        });
        let index = self.spans.len();
        self.unions.push(bounds);
        self.spans.push(Span {
            start,
            end: start + leaves.len(),
            right: 0,
        });
        if leaves.len() > LEAF_SIZE {
            let axis = bounds.size().max_position();
            let half = leaves.len() / 2;
            leaves.select_nth_unstable_by(half, |a, b| a.centre[axis].total_cmp(&b.centre[axis]));
            let (left, right) = leaves.split_at_mut(half);
            self.subdivide(left, start);
            self.spans[index].right = self.spans.len();
            self.subdivide(right, start + half);
        }
    }

    fn query(&mut self, frustum: Option<&Frustum>) {
        if self.frustum.as_ref() == frustum {
            return;
        }
        self.frustum = None;
        let Some(frustum) = frustum.filter(|_| self.order.len() >= MIN_NODES) else {
            return;
        };
        let union = self.scene_union;
        let planes = frustum.planes();
        // Skip the query if an engine Frustum dot product on these coordinates
        // could overflow. This also rejects any nonfinite camera plane.
        let coordinate = f64::from(union.min.abs().max(union.max.abs()).max_element());
        if !planes.iter().all(|plane| {
            let [x, y, z, w] = plane.abs().to_array().map(f64::from);
            (x + y + z) * coordinate + w < f64::from(f32::MAX) * 0.5
        }) {
            return;
        }

        self.visible.copy_from_slice(&self.fallback);
        let mut intersecting = 0;
        if let Some(mask) = classify(union, &planes, 0b11_1111) {
            for index in 0..self.roots.len() {
                self.visit(self.roots[index], &planes, mask, &mut intersecting);
            }
        }
        self.culled = (self.order.len() - intersecting) as u32;
        self.frustum = Some(*frustum);
    }

    fn visit(&mut self, index: usize, planes: &[Vec4; 6], mask: u8, count: &mut usize) {
        let Some(mask) = classify(self.unions[index], planes, mask) else {
            return;
        };
        let Span { start, end, right } = self.spans[index];
        if mask == 0 {
            for &seq in &self.order[start..end] {
                mark(&mut self.visible, seq as usize);
            }
            *count += end - start;
        } else if right == 0 {
            for &seq in &self.order[start..end] {
                if classify(self.bounds[seq as usize], planes, mask).is_some() {
                    mark(&mut self.visible, seq as usize);
                    *count += 1;
                }
            }
        } else {
            self.visit(index + 1, planes, mask, count);
            self.visit(right, planes, mask, count);
        }
    }

    pub(super) fn candidates(
        &self,
        frustum: Option<&Frustum>,
    ) -> Option<(u32, impl Iterator<Item = Candidate> + '_)> {
        self.frustum.filter(|cached| Some(cached) == frustum)?;
        let candidates = self
            .visible
            .iter()
            .enumerate()
            .flat_map(move |(word, &bits)| {
                let mut bits = bits;
                std::iter::from_fn(move || {
                    if bits == 0 {
                        return None;
                    }
                    let seq = word * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let bounds = self.bounds[seq];
                    Some(Candidate {
                        seq: seq as u32,
                        handle: self.handles[seq],
                        bounds: (!bounds.is_empty()).then_some(bounds),
                    })
                })
            });
        Some((self.culled, candidates))
    }
}

fn eligible_bounds(scene: &Scene, mirrors: &Mirrors, node: &Node) -> Option<Aabb> {
    if !node.visible || !node.cull || node.instances.is_some() || node.lod.is_some() {
        return None;
    }
    let mesh = scene
        .meshes
        .get(node.mesh.index(), node.mesh.generation())?;
    if mesh.info.usage != MeshUsage::Static || !finite_bounds(mesh.info.bounds) {
        return None;
    }
    if mirrors
        .paged_meshes
        .get(&node.mesh.index())
        .is_some_and(|paged| paged.handle == node.mesh)
    {
        return None;
    }
    lookup(
        &mirrors.meshes,
        node.mesh.index(),
        node.mesh.generation(),
        |mesh| mesh.generation,
    )?;
    let material = lookup(
        &mirrors.materials,
        node.material.index(),
        node.material.generation(),
        |material| material.generation,
    )?;
    if !material.gpu.as_ref()?.shader.is_builtin() {
        return None;
    }
    let matrix = &node.transform;
    if !matrix.is_finite() || matrix.row(3) != Vec4::W {
        return None;
    }
    let bounds = mesh.info.bounds.transformed(matrix);
    finite_bounds(bounds).then_some(bounds)
}

fn finite_bounds(bounds: Aabb) -> bool {
    !bounds.is_empty() && bounds.min.is_finite() && bounds.max.is_finite()
}

fn mark(bits: &mut [u64], seq: usize) {
    bits[seq / 64] |= 1 << (seq % 64);
}

// Uses the same support corner and dot product as Frustum::intersects_aabb.
// A fully contained plane can be omitted in every descendant of the union.
fn classify(bounds: Aabb, planes: &[Vec4; 6], mut mask: u8) -> Option<u8> {
    let mut remaining = mask;
    while remaining != 0 {
        let index = remaining.trailing_zeros() as usize;
        let bit = 1 << index;
        remaining &= !bit;
        let plane = planes[index];
        let normal = plane.truncate();
        let positive = normal.cmpge(Vec3::ZERO);
        let outer = Vec3::select(positive, bounds.max, bounds.min);
        if normal.dot(outer) + plane.w < 0.0 {
            return None;
        }
        let inner = Vec3::select(positive, bounds.min, bounds.max);
        if normal.dot(inner) + plane.w >= 0.0 {
            mask &= !bit;
        }
    }
    Some(mask)
}

#[cfg(test)]
mod tests;
