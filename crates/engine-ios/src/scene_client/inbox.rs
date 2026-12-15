//! The render thread's end of a scene: [`SceneInbox`], which owns the [`Scene`], applies the
//! commands in the order they were sent and maps the client's ids to the scene's handles.
use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::Arc;

use engine_render::{
    BufferHandle, LightHandle, Lod, LodLevel, Material, MaterialHandle, MeshHandle, Node,
    NodeHandle, RenderSettings, Scene, ShaderHandle, TextureHandle,
};

use super::shared::Shared;
use super::{
    BufferId, LightId, LodSpec, MaterialId, MaterialSpec, MeshId, NodeId, SceneCommand, SceneHooks,
    ShaderId, TextureId, MAX_QUEUED_ERRORS,
};

/// A placeholder handle that no scene ever issues (generation 0): every lookup misses.
fn stale<H>(make: fn(u32, u32) -> H) -> H {
    make(u32::MAX, 0)
}

/// The receiving end of a scene: the [`Scene`] itself, and the map from the client's ids to its
/// handles. Applies commands in the order they were sent.
#[derive(Debug)]
pub struct SceneInbox {
    pub(super) scene: Scene,
    pub(super) receiver: Receiver<SceneCommand>,
    pub(super) shared: Arc<Shared>,
    pub(super) meshes: HashMap<MeshId, MeshHandle>,
    pub(super) textures: HashMap<TextureId, TextureHandle>,
    pub(super) buffers: HashMap<BufferId, BufferHandle>,
    pub(super) shaders: HashMap<ShaderId, ShaderHandle>,
    pub(super) materials: HashMap<MaterialId, MaterialHandle>,
    pub(super) nodes: HashMap<NodeId, NodeHandle>,
    pub(super) lights: HashMap<LightId, LightHandle>,
    /// Commands taken from the channel.
    pub(super) received: u64,
    /// Errors not yet handed to the UI thread.
    pub(super) backlog: Vec<String>,
    /// Frame hooks applied but not yet taken by the painter (`Some(None)`: removed).
    pub(super) hooks: Option<Option<SceneHooks>>,
    /// Render settings applied but not yet taken by the painter.
    pub(super) settings: Option<RenderSettings>,
}

impl SceneInbox {
    /// Applies at most `limit` waiting commands, in order, and returns how many it applied.
    /// Never blocks.
    pub fn apply(&mut self, limit: usize) -> usize {
        let mut applied = 0;
        while applied < limit {
            match self.receiver.try_recv() {
                Ok(command) => {
                    self.received += 1;
                    applied += 1;
                    self.apply_one(command);
                }
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
            }
        }
        if applied > 0 {
            self.shared
                .commands_applied
                .fetch_add(applied as u64, Ordering::Relaxed);
        }
        self.hand_over_errors();
        applied
    }

    /// The frame hooks that the commands applied since the last call set: `Some(None)` if they
    /// removed them, `None` if they changed nothing.
    pub fn take_frame_hooks(&mut self) -> Option<Option<SceneHooks>> {
        self.hooks.take()
    }

    /// The render settings that the commands applied since the last call set, if any (the
    /// last of them).
    pub fn take_render_settings(&mut self) -> Option<RenderSettings> {
        self.settings.take()
    }

    /// The scene, as the commands applied so far made it.
    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    pub(crate) fn scene_mut(&mut self) -> &mut Scene {
        &mut self.scene
    }

    pub(crate) fn shared(&self) -> &Shared {
        &self.shared
    }

    /// How many commands were taken from the channel so far.
    pub fn received(&self) -> u64 {
        self.received
    }

    /// The scene handle of a mesh id.
    pub fn mesh_handle(&self, id: MeshId) -> Option<MeshHandle> {
        self.meshes.get(&id).copied()
    }

    /// The scene handle of a texture id.
    pub fn texture_handle(&self, id: TextureId) -> Option<TextureHandle> {
        self.textures.get(&id).copied()
    }

    /// The scene handle of a storage buffer id.
    pub fn buffer_handle(&self, id: BufferId) -> Option<BufferHandle> {
        self.buffers.get(&id).copied()
    }

    /// The scene handle of a shader id.
    pub fn shader_handle(&self, id: ShaderId) -> Option<ShaderHandle> {
        self.shaders.get(&id).copied()
    }

    /// The scene handle of a material id.
    pub fn material_handle(&self, id: MaterialId) -> Option<MaterialHandle> {
        self.materials.get(&id).copied()
    }

    /// The scene handle of a node id.
    pub fn node_handle(&self, id: NodeId) -> Option<NodeHandle> {
        self.nodes.get(&id).copied()
    }

    /// The scene handle of a local light id.
    pub fn light_handle(&self, id: LightId) -> Option<LightHandle> {
        self.lights.get(&id).copied()
    }

    /// Queues an error for the UI thread: handed over now if the queue is free, or later.
    pub(crate) fn report(&mut self, message: String) {
        if self.backlog.len() < MAX_QUEUED_ERRORS {
            self.backlog.push(message);
        } else {
            self.shared.errors_dropped.fetch_add(1, Ordering::Relaxed);
        }
        self.hand_over_errors();
    }

    fn hand_over_errors(&mut self) {
        self.shared.hand_over(&mut self.backlog);
    }

    fn material(&self, spec: &MaterialSpec) -> Material {
        let shader = self
            .shaders
            .get(&spec.shader)
            .copied()
            .unwrap_or(stale(ShaderHandle::from_raw_parts));
        let mut material = Material::custom(shader)
            .with_render_state(spec.render_state)
            .with_params(spec.params.clone());
        for (slot, texture) in spec.textures.iter().enumerate() {
            material.textures[slot] = texture.map(|id| {
                self.textures
                    .get(&id)
                    .copied()
                    .unwrap_or(stale(TextureHandle::from_raw_parts))
            });
        }
        material.buffers = spec
            .buffers
            .iter()
            .map(|id| {
                self.buffers
                    .get(id)
                    .copied()
                    .unwrap_or(stale(BufferHandle::from_raw_parts))
            })
            .collect();
        material
    }

    /// The scene's level of detail for `spec`: mesh ids become handles (a stale handle for an
    /// id that is gone, so that level is skipped like a missing mesh).
    fn lod(&self, spec: &LodSpec) -> Result<Lod, String> {
        let levels = spec
            .levels
            .iter()
            .map(|level| {
                let mesh = self
                    .meshes
                    .get(&level.mesh)
                    .copied()
                    .unwrap_or(stale(MeshHandle::from_raw_parts));
                LodLevel::new(mesh, level.distance)
            })
            .collect();
        let invalid = || "setting levels of detail: invalid distances".to_owned();
        let mut lod = Lod::new(levels).ok_or_else(invalid)?;
        if let Some(cull) = spec.cull_distance {
            lod = lod.with_cull_distance(cull).ok_or_else(invalid)?;
        }
        Ok(lod.with_hysteresis(spec.hysteresis))
    }

    fn apply_one(&mut self, command: SceneCommand) {
        let failed = |what: &str, error: &dyn fmt::Display| format!("{what}: {error}");
        let mesh = |inbox: &Self, id| {
            inbox
                .meshes
                .get(&id)
                .copied()
                .unwrap_or(stale(MeshHandle::from_raw_parts))
        };
        let material = |inbox: &Self, id| {
            inbox
                .materials
                .get(&id)
                .copied()
                .unwrap_or(stale(MaterialHandle::from_raw_parts))
        };
        let node = |inbox: &Self, id| {
            inbox
                .nodes
                .get(&id)
                .copied()
                .unwrap_or(stale(NodeHandle::from_raw_parts))
        };
        let result: Result<(), String> = match command {
            SceneCommand::CreateMesh { id, mesh, usage } => {
                match self.scene.add_mesh_with(mesh, usage) {
                    Ok(handle) => {
                        self.meshes.insert(id, handle);
                        Ok(())
                    }
                    Err(error) => Err(failed("creating a mesh", &error)),
                }
            }
            SceneCommand::UpdateMeshVertices {
                id,
                first_vertex,
                bytes,
            } => {
                let handle = mesh(self, id);
                self.scene
                    .update_mesh_vertices(handle, first_vertex, &bytes)
                    .map(|_| ())
                    .map_err(|error| failed("updating vertices", &error))
            }
            SceneCommand::DestroyMesh(id) => {
                let handle = self.meshes.remove(&id);
                self.scene
                    .remove_mesh(handle.unwrap_or(stale(MeshHandle::from_raw_parts)))
                    .map_err(|error| failed("destroying a mesh", &error))
            }
            SceneCommand::CreateTexture { id, image, options } => {
                match self.scene.add_texture(image, options) {
                    Ok(handle) => {
                        self.textures.insert(id, handle);
                        Ok(())
                    }
                    Err(error) => Err(failed("creating a texture", &error)),
                }
            }
            SceneCommand::DestroyTexture(id) => {
                let handle = self.textures.remove(&id);
                self.scene
                    .remove_texture(handle.unwrap_or(stale(TextureHandle::from_raw_parts)))
                    .map_err(|error| failed("destroying a texture", &error))
            }
            SceneCommand::CreateBuffer { id, bytes } => {
                let handle = self.scene.add_buffer(bytes);
                self.buffers.insert(id, handle);
                Ok(())
            }
            SceneCommand::UpdateBuffer { id, offset, bytes } => {
                let handle = self
                    .buffers
                    .get(&id)
                    .copied()
                    .unwrap_or(stale(BufferHandle::from_raw_parts));
                self.scene
                    .update_buffer(handle, offset, &bytes)
                    .map(|_| ())
                    .map_err(|error| failed("updating a buffer", &error))
            }
            SceneCommand::DestroyBuffer(id) => {
                let handle = self.buffers.remove(&id);
                self.scene
                    .remove_buffer(handle.unwrap_or(stale(BufferHandle::from_raw_parts)))
                    .map_err(|error| failed("destroying a buffer", &error))
            }
            SceneCommand::CreateShader { id, shader } => {
                let handle = self.scene.add_validated_shader(shader);
                self.shaders.insert(id, handle);
                Ok(())
            }
            SceneCommand::DestroyShader(id) => {
                let handle = self.shaders.remove(&id);
                self.scene
                    .remove_shader(handle.unwrap_or(stale(ShaderHandle::from_raw_parts)))
                    .map_err(|error| failed("destroying a shader", &error))
            }
            SceneCommand::CreateMaterial { id, spec } => {
                let made = self.material(&spec);
                match self.scene.add_material(made) {
                    Ok(handle) => {
                        self.materials.insert(id, handle);
                        Ok(())
                    }
                    Err(error) => Err(failed("creating a material", &error)),
                }
            }
            SceneCommand::SetMaterialColor { id, color } => {
                let handle = material(self, id);
                match self.scene.material_mut(handle) {
                    Some(material) => {
                        material.set_base_color(color);
                        Ok(())
                    }
                    None => Err("setting a material colour: no such material".to_owned()),
                }
            }
            SceneCommand::SetMaterialParams { id, params } => {
                let handle = material(self, id);
                match self.scene.material_mut(handle) {
                    Some(material) => {
                        material.params = params;
                        Ok(())
                    }
                    None => Err("setting material parameters: no such material".to_owned()),
                }
            }
            SceneCommand::DestroyMaterial(id) => {
                let handle = self.materials.remove(&id);
                self.scene
                    .remove_material(handle.unwrap_or(stale(MaterialHandle::from_raw_parts)))
                    .map_err(|error| failed("destroying a material", &error))
            }
            SceneCommand::CreateNode {
                id,
                mesh: mesh_id,
                material: material_id,
                transform,
            } => {
                let made = Node::new(mesh(self, mesh_id), material(self, material_id))
                    .with_transform(transform);
                let handle = self.scene.add_node(made);
                self.nodes.insert(id, handle);
                Ok(())
            }
            SceneCommand::SetNodeTransform { id, transform } => {
                let handle = node(self, id);
                self.scene
                    .set_node_transform(handle, transform)
                    .map(|_| ())
                    .map_err(|error| failed("moving a node", &error))
            }
            SceneCommand::SetNodeTint { id, tint } => self.edit_node(node(self, id), |node| {
                node.tint = tint;
            }),
            SceneCommand::SetNodeVisible { id, visible } => {
                self.edit_node(node(self, id), |node| node.visible = visible)
            }
            SceneCommand::SetNodeMaterial {
                id,
                material: material_id,
            } => {
                let material = material(self, material_id);
                self.edit_node(node(self, id), |node| node.material = material)
            }
            SceneCommand::SetNodeInstances { id, instances } => {
                self.edit_node(node(self, id), |node| node.instances = instances)
            }
            SceneCommand::SetNodeImmediates { id, immediates } => {
                self.edit_node(node(self, id), |node| node.immediates = immediates)
            }
            SceneCommand::SetNodeLod { id, lod } => match lod.map(|spec| self.lod(&spec)) {
                Some(Err(message)) => Err(message),
                Some(Ok(lod)) => self.edit_node(node(self, id), |node| node.lod = Some(lod)),
                None => self.edit_node(node(self, id), |node| node.lod = None),
            },
            SceneCommand::DestroyNode(id) => {
                let handle = self.nodes.remove(&id);
                self.scene
                    .remove_node(handle.unwrap_or(stale(NodeHandle::from_raw_parts)))
                    .map_err(|error| failed("destroying a node", &error))
            }
            SceneCommand::SetCamera(camera) => {
                self.scene.set_camera(camera);
                Ok(())
            }
            SceneCommand::SetDirectionalLight(light) => {
                self.scene.set_directional(light);
                Ok(())
            }
            SceneCommand::SetAmbientLight(light) => {
                self.scene.set_ambient(light);
                Ok(())
            }
            SceneCommand::CreateLight { id, light } => {
                let handle = self.scene.add_light(light);
                self.lights.insert(id, handle);
                Ok(())
            }
            SceneCommand::SetLight { id, light } => {
                let handle = self.lights.get(&id).copied();
                self.scene
                    .set_light(handle.unwrap_or(stale(LightHandle::from_raw_parts)), light)
                    .map(drop)
                    .map_err(|error| failed("updating a light", &error))
            }
            SceneCommand::DestroyLight(id) => {
                let handle = self.lights.remove(&id);
                self.scene
                    .remove_light(handle.unwrap_or(stale(LightHandle::from_raw_parts)))
                    .map_err(|error| failed("destroying a light", &error))
            }
            SceneCommand::SetClearColor(color) => {
                self.scene.set_clear_color(color);
                Ok(())
            }
            SceneCommand::SetAmbientOcclusion(occlusion) => {
                self.scene.set_ambient_occlusion(occlusion);
                Ok(())
            }
            SceneCommand::SetLodBias(bias) => {
                self.scene.set_lod_bias(bias);
                Ok(())
            }
            SceneCommand::SetRenderSettings(settings) => {
                self.settings = Some(settings);
                Ok(())
            }
            SceneCommand::RequestFrame => Ok(()),
            SceneCommand::SetFrameHooks(hooks) => {
                self.hooks = Some(hooks);
                Ok(())
            }
        };
        if let Err(message) = result {
            self.report(message);
        }
    }

    fn edit_node(
        &mut self,
        handle: NodeHandle,
        edit: impl FnOnce(&mut Node),
    ) -> Result<(), String> {
        match self.scene.node_mut(handle) {
            Some(node) => {
                edit(node);
                Ok(())
            }
            None => Err("editing a node: no such node".to_owned()),
        }
    }
}
