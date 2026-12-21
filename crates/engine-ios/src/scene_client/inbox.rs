//! The render thread's end of a scene: [`SceneInbox`], which owns the [`Scene`], applies the
//! commands in the order they were sent and maps the client's ids to the scene's handles.
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::Receiver;

use engine_render::{
    BufferHandle, LightHandle, Lod, LodLevel, Material, MaterialHandle, MeshHandle, Node,
    NodeHandle, RenderSettings, RendererProfile, Scene, SceneError, ShaderHandle, TextureHandle,
};

use super::shared::{Queued, Shared};
use super::{
    BufferId, LightId, LodSpec, MAX_QUEUED_ERRORS, MaterialId, MaterialSpec, MeshId, NodeId,
    SceneCommand, SceneHooks, ShaderId, TextureId,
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
    pub(super) receiver: Receiver<Queued>,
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
    /// A frame request ([`SceneCommand::RequestFrame`]) was applied since the painter last
    /// asked.
    pub(super) frame_requested: bool,
    /// Errors not yet handed to the UI thread.
    pub(super) backlog: Vec<String>,
    /// Frame hooks applied but not yet taken by the painter (`Some(None)`: removed).
    pub(super) hooks: Option<Option<SceneHooks>>,
    /// Render settings applied but not yet taken by the painter.
    pub(super) settings: Option<RenderSettings>,
    /// An upload budget change applied but not yet taken by the painter.
    pub(super) upload_budget: Option<Option<u64>>,
    pub(super) profile: Option<(u64, Box<RendererProfile>)>,
}

impl SceneInbox {
    /// Applies at most `limit` waiting commands, in order, and returns how many it applied.
    /// Never blocks.
    pub fn apply(&mut self, limit: usize) -> usize {
        self.apply_commands(limit, None, false).0
    }

    /// Applies commands in order up to `limit`, stopping after the command that takes the
    /// total payload bytes to `bytes` or more. A waiting command is always applied if
    /// `limit` is positive, even if that command alone exceeds the byte bound.
    pub fn apply_within(&mut self, limit: usize, bytes: u64) -> usize {
        self.apply_commands(limit, Some(bytes), false).0
    }

    /// Lets the painter account for payload bytes and adjust its allowance at an ordered
    /// budget change before applying the next command.
    #[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
    pub(crate) fn apply_until_upload_budget_change(
        &mut self,
        limit: usize,
        bytes: Option<u64>,
    ) -> (usize, u64) {
        self.apply_commands(limit, bytes, true)
    }

    fn apply_commands(
        &mut self,
        limit: usize,
        bytes: Option<u64>,
        stop_at_budget_change: bool,
    ) -> (usize, u64) {
        let mut applied = 0;
        let mut payload_bytes = 0u64;
        while applied < limit {
            let Ok(queued) = self.receiver.try_recv() else {
                break;
            };
            self.received += 1;
            applied += 1;
            payload_bytes = payload_bytes.saturating_add(queued.payload_bytes());
            let command = queued.open();
            let budget_changed = stop_at_budget_change
                && matches!(
                    command,
                    SceneCommand::SetUploadBudget(_) | SceneCommand::SetRendererProfile { .. }
                );
            self.apply_one(command);
            if budget_changed || bytes.is_some_and(|bytes| payload_bytes >= bytes) {
                break;
            }
        }
        if applied > 0 {
            self.shared
                .commands_applied
                .fetch_add(applied as u64, Ordering::Relaxed);
        }
        self.hand_over_errors();
        (applied, payload_bytes)
    }

    /// The frame hooks that the commands applied since the last call set: `Some(None)` if they
    /// removed them, `None` if they changed nothing.
    pub fn take_frame_hooks(&mut self) -> Option<Option<SceneHooks>> {
        self.hooks.take()
    }

    /// Whether a frame request ([`SceneClient::request_frame`]) was applied since the last
    /// call. A request is drawn even if nothing changed.
    ///
    /// [`SceneClient::request_frame`]: super::SceneClient::request_frame
    pub fn take_frame_request(&mut self) -> bool {
        std::mem::take(&mut self.frame_requested)
    }

    /// The render settings that the commands applied since the last call set, if any (the
    /// last of them).
    pub fn take_render_settings(&mut self) -> Option<RenderSettings> {
        self.settings.take()
    }

    /// The last upload budget change applied since the previous call. `Some(None)` clears it.
    #[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
    pub(crate) fn take_upload_budget(&mut self) -> Option<Option<u64>> {
        self.upload_budget.take()
    }

    /// The last ordered profile request applied by this inbox, if any.
    pub fn take_renderer_profile(&mut self) -> Option<(u64, RendererProfile)> {
        self.profile
            .take()
            .map(|(revision, profile)| (revision, *profile))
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
            SceneCommand::CreateTypedMaterial { id, spec } => spec
                .material(|texture| self.textures.get(&texture).copied())
                .map_err(|error| format!("creating a typed material: {error}"))
                .and_then(|material| {
                    let handle = self
                        .scene
                        .add_material(material)
                        .map_err(|error| failed("creating a typed material", &error))?;
                    self.materials.insert(id, handle);
                    Ok(())
                }),
            // The setters compare: an equal value leaves the scene's revision alone, so the
            // painter draws no frame for it.
            SceneCommand::SetMaterialColor { id, color } => {
                let handle = material(self, id);
                match self.scene.set_material_color(handle, color) {
                    Ok(_) => Ok(()),
                    Err(SceneError::StaleHandle) => {
                        Err("setting a material colour: no such material".to_owned())
                    }
                    Err(error) => Err(failed("setting a material colour", &error)),
                }
            }
            SceneCommand::SetMaterialParams { id, params } => {
                let handle = material(self, id);
                match self.scene.set_material_params(handle, params) {
                    Ok(_) => Ok(()),
                    Err(SceneError::StaleHandle) => {
                        Err("setting material parameters: no such material".to_owned())
                    }
                    Err(error) => Err(failed("setting material parameters", &error)),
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
            SceneCommand::SetNodeTint { id, tint } => {
                let handle = node(self, id);
                node_set(self.scene.set_node_tint(handle, tint))
            }
            SceneCommand::SetNodeVisible { id, visible } => {
                let handle = node(self, id);
                node_set(self.scene.set_node_visible(handle, visible))
            }
            SceneCommand::SetNodeCastsShadows { id, casts } => {
                let handle = node(self, id);
                node_set(self.scene.set_node_casts_shadows(handle, casts))
            }
            SceneCommand::SetNodeMaterial {
                id,
                material: material_id,
            } => {
                let (handle, material) = (node(self, id), material(self, material_id));
                node_set(self.scene.set_node_material(handle, material))
            }
            SceneCommand::SetNodeInstances { id, instances } => {
                // Replaced instances are freed here, on the render thread.
                let handle = node(self, id);
                node_set(self.scene.set_node_instances(handle, instances))
            }
            SceneCommand::SetNodeImmediates { id, immediates } => {
                let handle = node(self, id);
                node_set(self.scene.set_node_immediates(handle, immediates))
            }
            SceneCommand::SetNodeLod { id, lod } => match lod.map(|spec| self.lod(&spec)) {
                Some(Err(message)) => Err(message),
                Some(Ok(lod)) => self.set_node_lod(node(self, id), Some(lod)),
                None => self.set_node_lod(node(self, id), None),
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
            SceneCommand::SetRendererProfile { revision, profile } => {
                self.profile = Some((revision, profile));
                Ok(())
            }
            SceneCommand::SetUploadBudget(bytes) => {
                self.upload_budget = Some(bytes);
                Ok(())
            }
            SceneCommand::RequestFrame => {
                self.frame_requested = true;
                Ok(())
            }
            SceneCommand::SetFrameHooks(hooks) => {
                self.hooks = Some(hooks);
                Ok(())
            }
        };
        if let Err(message) = result {
            self.report(message);
        }
    }

    /// Sets a node's level of detail, changing the scene's revision only if the policy differs
    /// (like the scene's own node setters): an equal policy sent again draws nothing.
    fn set_node_lod(&mut self, handle: NodeHandle, lod: Option<Lod>) -> Result<(), String> {
        match self.scene.node(handle) {
            Some(node) if node.lod == lod => Ok(()),
            _ => self.edit_node(handle, |node| node.lod = lod),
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

/// The result of a node setter as the inbox reports it.
fn node_set(set: Result<bool, SceneError>) -> Result<(), String> {
    match set {
        Ok(_) => Ok(()),
        Err(SceneError::StaleHandle) => Err("editing a node: no such node".to_owned()),
        Err(error) => Err(format!("editing a node: {error}")),
    }
}

impl Drop for SceneInbox {
    /// What still waits in the channel is dropped with the inbox, on this thread, and no longer
    /// counts against the client's queue limit. A command sent while the inbox drops is dropped
    /// with the channel, or refused, and its count undone either way (see `Queued`).
    fn drop(&mut self) {
        // Each envelope taken is dropped at once, which undoes its count.
        while self.receiver.try_recv().is_ok() {}
    }
}
