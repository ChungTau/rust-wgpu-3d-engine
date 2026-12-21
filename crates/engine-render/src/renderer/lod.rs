//! Level-of-detail selection: one level per node and frame, shared by the
//! main draw list and the shadow casters.

use engine_core::glam::Vec3;

use super::Renderer;
use crate::Node;
use crate::handle::MeshHandle;
use crate::scene::{MeshUsage, Scene};

/// The level chosen for each node slot this frame: `(generation, stamp of
/// the node's [`Lod`](crate::Lod), level)`, `None` for slots whose node has
/// no `Lod`. Cleared when the renderer moves to another scene, whose slots
/// and generations are unrelated.
pub(super) type LodLevels = Vec<Option<(u32, u64, u16)>>;

/// Where a node's distance to the camera is measured from: the centre of
/// its own mesh's bounds under its transform, or its origin when those are
/// not known (instanced nodes, dynamic meshes, a missing mesh).
fn centre(scene: &Scene, node: &Node) -> Vec3 {
    scene
        .meshes
        .get(node.mesh.index(), node.mesh.generation())
        .filter(|entry| node.instances.is_none() && entry.info.usage == MeshUsage::Static)
        .map_or(node.transform.w_axis.truncate(), |entry| {
            entry.info.bounds.transformed(&node.transform).center()
        })
}

impl Renderer {
    /// Picks the frame's level of every node with levels of detail, from
    /// the previous frame's level (for the hysteresis) where the slot still
    /// holds the same node with the same levels.
    pub(super) fn select_lods(&mut self, scene: &Scene) {
        let camera = scene.camera().position();
        let bias = scene.lod_bias();
        let lods = if self.spatial_is_current(scene) {
            self.static_index.lods()
        } else {
            None
        };
        let levels = &mut self.lod_levels;
        if let Some(lods) = lods {
            for &handle in lods {
                let Some(node) = scene.node(handle) else {
                    continue;
                };
                let slot = handle.index() as usize;
                let Some(lod) = node.lod.as_ref() else {
                    if let Some(level) = levels.get_mut(slot) {
                        *level = None;
                    }
                    continue;
                };
                if levels.len() <= slot {
                    levels.resize(slot + 1, None);
                }
                let distance = camera.distance(centre(scene, node)) / bias;
                select_level(levels, slot, handle.generation(), lod, distance);
            }
            return;
        }
        for (index, generation, node) in scene.nodes.iter() {
            let slot = index as usize;
            if levels.len() <= slot {
                levels.resize(slot + 1, None);
            }
            let Some(lod) = &node.lod else {
                levels[slot] = None;
                continue;
            };
            let distance = camera.distance(centre(scene, node)) / bias;
            select_level(levels, slot, generation, lod, distance);
        }
    }
}

fn select_level(
    levels: &mut LodLevels,
    slot: usize,
    generation: u32,
    lod: &crate::Lod,
    distance: f32,
) {
    let stamp = lod.stamp();
    let previous = levels[slot]
        .filter(|(g, s, _)| *g == generation && *s == stamp)
        .map(|(_, _, level)| usize::from(level));
    let level = lod.select(distance, previous);
    levels[slot] = Some((generation, stamp, level.min(usize::from(u16::MAX)) as u16));
}

/// The mesh `node` (in slot `index`) is drawn with this frame, and its
/// level (0 for the node's own mesh); `None` when its level of detail hides
/// it.
pub(super) fn node_mesh(levels: &LodLevels, index: u32, node: &Node) -> Option<(MeshHandle, u16)> {
    let Some(lod) = &node.lod else {
        return Some((node.mesh, 0));
    };
    // Selected this frame for every node with levels (a slot without a
    // selection draws the node's own mesh).
    let level = levels
        .get(index as usize)
        .copied()
        .flatten()
        .map_or(0, |(_, _, level)| level);
    if lod.is_culled(usize::from(level)) {
        return None;
    }
    Some((lod.mesh(usize::from(level)).unwrap_or(node.mesh), level))
}
