//! Building the draw list: one item per visible node, with its pipeline
//! resolved through the per-material and global pipeline caches.

use super::frame_encoding::FrameView;
use super::mirrors::{Mirrors, lookup};
use super::pipeline_cache::{DrawStage, Pipelines, prepare_pipelines, resolve_pipeline};
use super::precache::{Capture, PipelinePriority};
use super::{RenderStats, Renderer};
use super::{lod::LodLevels, shared::Core, spatial::Candidate};
use engine_core::Aabb;

use crate::draw_list::{self, DrawItem};
use crate::error::RenderError;
use crate::pipeline::{PipelineKey, TargetKey};
use crate::renderer::mirrors::MaterialGpu;
use crate::scene::decals::DecalDraw;
use crate::scene::{MeshUsage, Node, Scene};
use crate::streaming::geometry::ResidentCut;

/// Stands for a pipeline without an entry in the first pass of
/// [`Renderer::build_draws`]; never drawn.
const NEW_PIPELINE: u32 = u32::MAX;

impl Renderer {
    /// Builds the unsorted draw list (one item per visible node in view),
    /// for the target view, with the depth-only
    /// pipelines of the depth prepass when `prepass` is set.
    ///
    /// A first pass resolves every pipeline that already has an entry.
    /// If none is new (every frame but the first few), that pass is the
    /// draw list. Otherwise it noted the new keys, as if each new pipeline
    /// worked (so the depth-only variant of a new pipeline is noted too);
    /// they are compiled together, on several threads, and a second pass
    /// gives them their entries in the order the first one met them:
    /// entry indices (and so sort keys and batches), errors and statistics
    /// are those of creating each pipeline when it is first needed. A
    /// depth-only variant whose pipeline failed is dropped unused, as it
    /// would never have been created.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_draws(
        &mut self,
        device: &wgpu::Device,
        scene: &Scene,
        target: TargetKey,
        view: &FrameView,
        prepass: bool,
        cut: Option<&ResidentCut>,
        stats: &mut RenderStats,
    ) -> Result<(), crate::RenderError> {
        // Whatever an earlier build left (it panicked between compiling and
        // taking its pipelines) is not taken by this one.
        self.pipelines.discard_prepared();
        if let Some(capture) = &mut self.pipeline_capture {
            capture.scope(
                scene.id(),
                self.device_generation,
                self.settings.sample_count,
            );
        }
        let before = *stats;
        loop {
            let mut new_keys = Vec::new();
            self.collect_draws(
                device,
                scene,
                target,
                view,
                prepass,
                cut,
                stats,
                Some(&mut new_keys),
            );
            self.admit_material_pipelines(new_keys.len())?;
            if new_keys.is_empty() {
                return Ok(());
            }
            if let Some(cap) = self.resource_budget().material_pipelines {
                let remaining = cap.saturating_sub(self.pipelines.entries.len() + new_keys.len());
                self.pipelines.warm.before_draws(&new_keys, remaining);
            }
            if let Some(core) = self.core.as_ref() {
                prepare_pipelines(
                    device,
                    core,
                    &self.mirrors.shaders,
                    &mut self.pipelines,
                    new_keys,
                );
            }
            *stats = before;
            // A driver can reject a pipeline even when it accepted the
            // optional module and resource layout. Replan with ordinary
            // PBR in that case, including its regular pipeline admission.
            if self.baked.is_some()
                && self.pipelines.failed_baked_preparation()
                && self.fall_back_baked_pipelines()
            {
                self.fall_back_surface_pipelines();
                self.retain_warm_bindings(scene);
                self.pipelines.discard_prepared();
                continue;
            }
            if self.surface.is_some()
                && self.pipelines.failed_surface_preparation()
                && self.fall_back_surface_pipelines()
            {
                self.retain_warm_bindings(scene);
                self.pipelines.discard_prepared();
                continue;
            }
            break;
        }
        self.collect_draws(device, scene, target, view, prepass, cut, stats, None);
        self.pipelines.discard_prepared();
        Ok(())
    }

    /// One pass of [`Renderer::build_draws`]. With `new_keys`, a pipeline
    /// without an entry is not created: its key is added to `new_keys`
    /// (once) and the pass goes on as if it worked, without drawing.
    #[allow(clippy::too_many_arguments)]
    fn collect_draws(
        &mut self,
        device: &wgpu::Device,
        scene: &Scene,
        target: TargetKey,
        view: &FrameView,
        prepass: bool,
        cut: Option<&ResidentCut>,
        stats: &mut RenderStats,
        new_keys: Option<&mut Vec<PipelineKey>>,
    ) {
        self.draws.clear();
        // The depth prepass needs a depth buffer.
        let prepass = prepass && target.depth.is_some();
        let Some(core) = self.core.as_ref() else {
            return;
        };
        let indexed = self.spatial_is_current(scene);
        let collector = DrawCollector {
            device,
            scene,
            target,
            view,
            prepass,
            cut,
            stats,
            capture: new_keys
                .is_some()
                .then_some(self.pipeline_capture.as_deref_mut())
                .flatten(),
            new_keys,
            draws: &mut self.draws,
            mirrors: &mut self.mirrors,
            pipelines: &mut self.pipelines,
            core,
            lod_levels: &self.lod_levels,
        };
        let errors = match indexed
            .then(|| self.static_index.candidates(view.frustum.as_ref()))
            .flatten()
        {
            Some((culled, candidates)) => {
                collector.stats.nodes_culled += culled;
                collector.collect(candidates.filter_map(
                    |Candidate {
                         seq,
                         handle,
                         bounds,
                     }| {
                        let node = scene.node(handle)?;
                        Some((seq, handle.index(), node, bounds))
                    },
                ))
            }
            None => collector.collect(
                scene
                    .nodes
                    .iter()
                    .enumerate()
                    .map(|(seq, (index, _, node))| (seq as u32, index, node, None)),
            ),
        };
        for error in errors {
            self.record(error);
        }
    }
}

struct DrawCollector<'a, 'scene> {
    device: &'a wgpu::Device,
    scene: &'scene Scene,
    target: TargetKey,
    view: &'a FrameView,
    prepass: bool,
    cut: Option<&'a ResidentCut>,
    stats: &'a mut RenderStats,
    capture: Option<&'a mut Capture>,
    new_keys: Option<&'a mut Vec<PipelineKey>>,
    draws: &'a mut Vec<DrawItem>,
    mirrors: &'a mut Mirrors,
    pipelines: &'a mut Pipelines,
    core: &'a Core,
    lod_levels: &'a LodLevels,
}

impl<'scene> DrawCollector<'_, 'scene> {
    #[inline(never)]
    fn collect(
        self,
        nodes: impl Iterator<Item = (u32, u32, &'scene Node, Option<Aabb>)>,
    ) -> Vec<RenderError> {
        let Self {
            device,
            scene,
            target,
            view,
            prepass,
            cut,
            stats,
            mut capture,
            mut new_keys,
            draws,
            mirrors,
            pipelines,
            core,
            lod_levels,
        } = self;
        let mut new_errors = Vec::new();
        for (seq, index, node, indexed_bounds) in nodes {
            if !node.visible {
                continue;
            }
            let decal = scene.decal_draw(index, target.depth.is_some());
            let sorted_alpha = match decal {
                DecalDraw::Ordinary => false,
                DecalDraw::Hidden => continue,
                DecalDraw::Sorted {
                    receiver_mesh,
                    receiver_material,
                    texture,
                } => {
                    let receiver_ready = lookup(
                        &mirrors.meshes,
                        receiver_mesh.index(),
                        receiver_mesh.generation(),
                        |mesh| mesh.generation,
                    )
                    .is_some()
                        && lookup(
                            &mirrors.materials,
                            receiver_material.index(),
                            receiver_material.generation(),
                            |material| material.generation,
                        )
                        .is_some_and(|material| material.gpu.is_some());
                    let texture_ready = texture.is_none_or(|texture| {
                        lookup(
                            &mirrors.textures,
                            texture.index(),
                            texture.generation(),
                            |mirror| mirror.generation,
                        )
                        .is_some()
                    });
                    if !receiver_ready || !texture_ready {
                        continue;
                    }
                    target.oit
                }
            };
            let instances = node.instance_count() as u32;
            if instances == 0 {
                continue;
            }
            // The level of detail's mesh, unless it hides the node.
            let Some((mesh_handle, level)) = super::lod::node_mesh(lod_levels, index, node) else {
                stats.nodes_lod_culled += 1;
                continue;
            };
            // World bounds of a node that draws its mesh once, from a mesh
            // whose bounds stay true (dynamic meshes change their vertices
            // without updating them).
            let (static_bounds, bounds) = if let Some(bounds) = indexed_bounds {
                (true, Some(bounds))
            } else {
                let static_mesh = scene
                    .meshes
                    .get(mesh_handle.index(), mesh_handle.generation())
                    .filter(|entry| {
                        entry.info.usage == MeshUsage::Static && !entry.info.bounds.is_empty()
                    });
                let bounds = if node.instances.is_none() {
                    static_mesh.map(|entry| entry.info.bounds.transformed(&node.transform))
                } else {
                    None
                };
                (static_mesh.is_some(), bounds)
            };
            let mesh_index = mesh_handle.index();
            let ordinary = lookup(&mirrors.meshes, mesh_index, mesh_handle.generation(), |m| {
                m.generation
            });
            let mesh_layout = ordinary.map(|mesh| mesh.mesh_layout).or_else(|| {
                let paged = mirrors.paged_meshes.get(&mesh_index)?;
                if paged.handle != mesh_handle {
                    return None;
                }
                cut?.pages(paged.handle)?;
                Some(paged.layout)
            });
            let Some(mesh_layout) = mesh_layout else {
                stats.nodes_skipped += 1;
                continue;
            };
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
            if indexed_bounds.is_none()
                && let (Some(frustum), Some(bounds), true) =
                    (&view.frustum, &bounds, node.cull && gpu.shader.is_builtin())
                && !frustum.intersects_aabb(bounds)
            {
                stats.nodes_culled += 1;
                continue;
            }
            if gpu.pipelines_epoch != pipelines.epoch {
                gpu.pipelines.clear();
                gpu.pipelines_epoch = pipelines.epoch;
            }
            let prepass_eligible = gpu.prepass;
            if let Some(capture) = capture.as_deref_mut() {
                observe(
                    capture,
                    scene,
                    pipelines,
                    draw_key(gpu, mesh_layout, target, false, sorted_alpha),
                    prepass && prepass_eligible,
                    capture.priority,
                );
                if let Some(lod) = node.lod.as_ref() {
                    for level in lod
                        .levels()
                        .iter()
                        .skip(usize::from(level))
                        .take(capture.lookahead)
                    {
                        let mesh = level.mesh;
                        let candidate =
                            lookup(&mirrors.meshes, mesh.index(), mesh.generation(), |m| {
                                m.generation
                            })
                            .map(|m| m.mesh_layout)
                            .or_else(|| {
                                mirrors
                                    .paged_meshes
                                    .get(&mesh.index())
                                    .filter(|m| m.handle == mesh)
                                    .map(|m| m.layout)
                            });
                        if let Some(layout) = candidate {
                            observe(
                                capture,
                                scene,
                                pipelines,
                                draw_key(gpu, layout, target, false, sorted_alpha),
                                prepass && prepass_eligible,
                                PipelinePriority::Likely,
                            );
                        }
                    }
                }
            }
            let mut pipeline_for = |depth_only: bool| {
                let sorted_alpha = sorted_alpha && !depth_only;
                let cached = gpu
                    .pipelines
                    .iter()
                    .find(|(layout, t, d, sorted, _)| {
                        *layout == mesh_layout
                            && *t == target
                            && *d == depth_only
                            && *sorted == sorted_alpha
                    })
                    .map(|(_, _, _, _, p)| *p);
                if let Some(p) = cached {
                    return p;
                }
                let key = draw_key(gpu, mesh_layout, target, depth_only, sorted_alpha);
                let p = match (pipelines.find(&key), new_keys.as_deref_mut()) {
                    (Some(found), _) => found,
                    (None, Some(new_keys)) => {
                        if !new_keys.contains(&key) {
                            new_keys.push(key);
                        }
                        // Not cached: the second pass resolves it.
                        return Some(NEW_PIPELINE);
                    }
                    (None, None) => resolve_pipeline(
                        device,
                        core,
                        &mirrors.shaders,
                        pipelines,
                        key,
                        stats,
                        &mut new_errors,
                    ),
                };
                gpu.pipelines
                    .push((mesh_layout, target, depth_only, sorted_alpha, p));
                p
            };
            let Some(pipeline) = pipeline_for(false) else {
                stats.nodes_skipped += 1;
                continue;
            };
            // Without its depth-only variant the node is simply drawn by
            // the main pass alone.
            let prepass = if prepass && prepass_eligible {
                pipeline_for(true)
            } else {
                None
            };
            // A pass that found new pipelines is done over: the rest only
            // matters for the draw list.
            if new_keys.as_ref().is_some_and(|keys| !keys.is_empty()) {
                continue;
            }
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
            let unordered = pipelines
                .entries
                .get(pipeline as usize)
                .is_some_and(|e| e.stage == DrawStage::Accumulate);
            let key = if unordered {
                // Order-independent transparency: grouped by state.
                draw_list::unordered_blended_key(pipeline, material_index, mesh_index)
            } else if blended {
                // Distance along the view direction to the centre of the
                // node's bounds (its origin when they are unknown).
                let centre = bounds.map_or(node.transform.w_axis, |b| b.center().extend(1.0));
                let centre = view.view * centre;
                draw_list::blended_key(-centre.z, pipeline)
            } else {
                // A depth mask (depth written, no colour) occludes the other
                // opaque draws: it is drawn before all of them.
                let state = &gpu.state;
                let mask = state.depth_write && !state.color_write;
                draw_list::opaque_key(pipeline, material_index, mesh_index, mask)
            };
            draws.push(DrawItem {
                key,
                seq,
                pipeline,
                material: material_index,
                mesh: mesh_index,
                node: index,
                instances,
                blended,
                immediates: node.immediates.is_some(),
                prepass,
                cull: ordinary.is_some() && prepass.is_some() && node.cull && static_bounds,
            });
            stats.nodes_drawn += 1;
            stats.nodes_lod_reduced += u32::from(level > 0);
        }
        new_errors
    }
}

fn draw_key(
    gpu: &MaterialGpu,
    mesh_layout: u32,
    target: TargetKey,
    depth_only: bool,
    sorted_alpha: bool,
) -> PipelineKey {
    PipelineKey {
        shader: gpu.shader,
        cooked_shader: gpu.cooked_shader(),
        mesh_layout,
        state: gpu.state,
        group2: gpu.group2_key.clone(),
        target,
        depth_only,
        sorted_alpha,
    }
}

fn observe(
    capture: &mut Capture,
    scene: &Scene,
    pipelines: &Pipelines,
    mut key: PipelineKey,
    prepass: bool,
    priority: PipelinePriority,
) {
    if let Some(layout) = pipelines.mesh_layout(key.mesh_layout) {
        if prepass {
            capture.record(scene, key.clone(), layout, priority);
            key.depth_only = true;
            key.sorted_alpha = false;
        }
        capture.record(scene, key, layout, priority);
    }
}
