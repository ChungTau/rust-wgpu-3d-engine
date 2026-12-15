//! Building the draw list: one item per visible node, with its pipeline
//! resolved through the per-material and global pipeline caches.

use super::mirrors::lookup;
use super::pipeline_cache::resolve_pipeline;
use super::{RenderStats, Renderer};
use engine_core::{Aabb, Frustum};

use crate::draw_list::{self, DrawItem};
use crate::error::RenderError;
use crate::pipeline::{PipelineKey, TargetKey};
use crate::scene::{MeshUsage, Scene};

impl Renderer {
    /// Builds the unsorted draw list (one item per visible node in view),
    /// for a target of `aspect` (width / height).
    pub(super) fn build_draws(
        &mut self,
        device: &wgpu::Device,
        scene: &Scene,
        target: TargetKey,
        aspect: f32,
        stats: &mut RenderStats,
    ) {
        self.draws.clear();
        let camera = scene.camera();
        let view = camera.view_matrix();
        let frustum = self
            .settings
            .frustum_culling
            .then(|| Frustum::from_view_projection(&camera.view_projection(aspect)));
        let mut new_errors: Vec<RenderError> = Vec::new();
        let Self {
            draws,
            mirrors,
            pipelines,
            core,
            ..
        } = self;
        let Some(core) = core.as_ref() else {
            return;
        };
        for (seq, (index, _generation, node)) in scene.nodes.iter().enumerate() {
            if !node.visible {
                continue;
            }
            let instances = node.instance_count() as u32;
            if instances == 0 {
                continue;
            }
            // World bounds of a node that draws its mesh once, from a mesh
            // whose bounds stay true (dynamic meshes change their vertices
            // without updating them).
            let entry = scene.meshes.get(node.mesh.index(), node.mesh.generation());
            let bounds: Option<Aabb> = match entry {
                Some(entry)
                    if node.instances.is_none()
                        && entry.info.usage == MeshUsage::Static
                        && !entry.info.bounds.is_empty() =>
                {
                    Some(entry.info.bounds.transformed(&node.transform))
                }
                _ => None,
            };
            let mesh_index = node.mesh.index();
            let Some(mesh) = lookup(&mirrors.meshes, mesh_index, node.mesh.generation(), |m| {
                m.generation
            }) else {
                stats.nodes_skipped += 1;
                continue;
            };
            let mesh_layout = mesh.mesh_layout;
            let material_index = node.material.index();
            let Some(Some(material)) =
                mirrors.materials.get_mut(material_index as usize).map(|m| {
                    m.as_mut()
                        .filter(|m| m.generation == node.material.generation())
                })
            else {
                stats.nodes_skipped += 1;
                continue;
            };
            let Some(gpu) = material.gpu.as_mut() else {
                stats.nodes_skipped += 1;
                continue;
            };
            // Only the built-in shaders are known to place the mesh with the
            // node's transform and the camera.
            if let (Some(frustum), Some(bounds), true) =
                (&frustum, &bounds, node.cull && gpu.shader.is_builtin())
            {
                if !frustum.intersects_aabb(bounds) {
                    stats.nodes_culled += 1;
                    continue;
                }
            }
            if gpu.pipelines_epoch != pipelines.epoch {
                gpu.pipelines.clear();
                gpu.pipelines_epoch = pipelines.epoch;
            }
            let cached = gpu
                .pipelines
                .iter()
                .find(|(layout, t, _)| *layout == mesh_layout && *t == target)
                .map(|(_, _, p)| *p);
            let pipeline = match cached {
                Some(p) => p,
                None => {
                    let key = PipelineKey {
                        shader: gpu.shader,
                        mesh_layout,
                        state: gpu.state,
                        group2: gpu.group2_key.clone(),
                        target,
                    };
                    let p = resolve_pipeline(
                        device,
                        core,
                        &mirrors.shaders,
                        pipelines,
                        key,
                        stats,
                        &mut new_errors,
                    );
                    gpu.pipelines.push((mesh_layout, target, p));
                    p
                }
            };
            let Some(pipeline) = pipeline else {
                stats.nodes_skipped += 1;
                continue;
            };
            // Immediate data must fit the shader's block (a shader without
            // one has room for none).
            let immediate_room = pipelines
                .entries
                .get(pipeline as usize)
                .map_or(0, |e| e.immediate_size as usize);
            if node
                .immediates
                .as_ref()
                .is_some_and(|data| data.len() > immediate_room)
            {
                stats.nodes_skipped += 1;
                continue;
            }
            let blended = gpu.state.blend.is_blended();
            let key = if blended {
                // Distance along the view direction to the centre of the
                // node's bounds (its origin when they are unknown).
                let centre = bounds.map_or(node.transform.w_axis, |b| b.center().extend(1.0));
                let centre = view * centre;
                draw_list::blended_key(-centre.z, pipeline)
            } else {
                draw_list::opaque_key(pipeline, material_index, mesh_index)
            };
            draws.push(DrawItem {
                key,
                seq: seq as u32,
                pipeline,
                material: material_index,
                mesh: mesh_index,
                node: index,
                instances,
                blended,
                immediates: node.immediates.is_some(),
            });
            stats.nodes_drawn += 1;
        }
        for e in new_errors {
            self.record(e);
        }
    }
}
