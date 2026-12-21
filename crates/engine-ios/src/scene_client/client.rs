//! The UI thread's end of a scene: [`SceneClient`], which allocates ids, validates and sends,
//! and [`scene_channel`], which makes a client and its inbox.
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Sender, channel};

use engine_core::glam::Mat4;
use engine_core::{AmbientLight, Camera, Color, DirectionalLight, ImageData, LocalLight, MeshData};
use engine_render::shader::{MATERIAL_BUFFER_SLOTS, MAX_IMMEDIATE_SIZE, ValidatedShader};
use engine_render::streaming::{
    SourceId,
    geometry::{GeometryInfo, GeometryStats},
    manifest::AssetKey,
    texture::{ResidentInfo, TextureStats},
};
use engine_render::{
    AmbientOcclusion, EffectiveFeatures, FrameHooks, ImmediateData, InstanceTransform, Material,
    MeshUsage, RenderDiagnostics, RenderSettings, RendererProfile, ResourceRetention, Scene,
    SceneError, ShaderHandle, TextureOptions,
};

use super::command::{instance_bytes, mesh_bytes, queued, shader_bytes};
use super::ids::{Kind, allocate};
use super::shared::{Queued, Shared};
use super::validate::{argument, check_camera, check_light, data, finite_color, finite_matrix};
use super::{
    BufferId, ClientError, DEFAULT_QUEUE_LIMIT, LightId, LodSpec, MAX_BUFFER_SIZE,
    MAX_TEXTURE_SIZE, MaskMaterialSpec, MaterialId, MaterialSpec, MeshId, NodeId, PbrMaterialSpec,
    SceneCommand, SceneHooks, SceneInbox, SceneQueuePressure, SceneStats, ShaderId,
    StaticUnlitMesh, TextureId, TypedMaterialSpec,
};

/// What the client knows of a mesh.
#[derive(Clone, Copy, Debug)]
pub(super) struct MeshMeta {
    stride: u32,
    vertex_count: u32,
    dynamic: bool,
    unlit_only: bool,
}

/// What the client knows of a shader.
#[derive(Clone, Copy, Debug)]
struct ShaderMeta {
    params_size: Option<u32>,
    uses_group2: bool,
}

#[derive(Clone, Copy, Debug)]
struct MaterialMeta {
    shader: ShaderId,
    typed: bool,
}

const STATIC_UNLIT_MATERIAL: &str = "a packed static Unlit mesh requires a built-in Unlit material";

/// The UI thread's end of a scene: allocates ids, validates, and sends commands. `Send`, so it
/// can be created anywhere and moved to the UI thread; its methods take `&mut self` and never
/// block.
///
/// # The queue limit
///
/// Commands wait in a channel until the render thread applies them: every pass of the render
/// thread does, for every scene painter, attached or not (and a frame does too). The client
/// counts the bytes waiting ([`SceneStats::queued_bytes`]). A change that carries data (a mesh,
/// vertices, a texture, a storage buffer or a write to one, a shader source, instances or
/// immediate data) is refused with [`ClientError::Busy`] if it would take the bytes waiting
/// beyond the limit, [`DEFAULT_QUEUE_LIMIT`] unless [`set_queue_limit`](Self::set_queue_limit)
/// changed it; it is checked before anything changes, so nothing is sent, no id allocated and
/// the call can simply be made again later. A change larger than the limit by itself is
/// accepted when nothing waits, so it is never refused for good. Removals, small changes,
/// frame requests and frame hooks are never refused, so resources can always be released.
///
/// The render thread starts with the first view attached: until then nothing is applied, and
/// a scene loaded before that larger than the limit is refused with `Busy`. Raise the limit
/// for that (or `u64::MAX` for none).
#[derive(Debug)]
pub struct SceneClient {
    sender: Sender<Queued>,
    pub(super) shared: Arc<Shared>,
    /// Bytes of waiting commands beyond which a change with data is refused.
    queue_limit: u64,
    pub(super) meshes: HashMap<MeshId, MeshMeta>,
    textures: HashMap<TextureId, ()>,
    buffers: HashMap<BufferId, usize>,
    shaders: HashMap<ShaderId, ShaderMeta>,
    materials: HashMap<MaterialId, MaterialMeta>,
    pub(super) nodes: HashMap<NodeId, ()>,
    // Store the restriction only for opt-in nodes so ordinary node buckets keep their size.
    pub(super) unlit_nodes: HashSet<NodeId>,
    lights: HashMap<LightId, ()>,
    profile_request: Option<(u64, RendererProfile)>,
}

/// A scene's two ends: the inbox for the thread that draws it, the client for the UI thread.
pub fn scene_channel(retention: ResourceRetention) -> (SceneInbox, SceneClient) {
    let (sender, receiver) = channel();
    let shared = Arc::new(Shared::default());
    let mut scene = Scene::new();
    scene.set_retention(retention);
    let builtin = |shader: ShaderHandle| {
        let info = scene.shader_info(shader);
        ShaderMeta {
            params_size: info.and_then(|info| info.params_size),
            uses_group2: false,
        }
    };
    let shaders = HashMap::from([
        (ShaderId::UNLIT, builtin(ShaderHandle::UNLIT)),
        (ShaderId::STANDARD, builtin(ShaderHandle::STANDARD)),
        (ShaderId::PBR, builtin(ShaderHandle::PBR)),
    ]);
    let client = SceneClient {
        sender,
        shared: Arc::clone(&shared),
        queue_limit: DEFAULT_QUEUE_LIMIT,
        meshes: HashMap::new(),
        textures: HashMap::new(),
        buffers: HashMap::new(),
        shaders,
        materials: HashMap::new(),
        nodes: HashMap::new(),
        unlit_nodes: HashSet::new(),
        lights: HashMap::new(),
        profile_request: None,
    };
    let inbox = SceneInbox {
        scene,
        receiver,
        shared,
        meshes: HashMap::new(),
        textures: HashMap::new(),
        buffers: HashMap::new(),
        shaders: HashMap::from([
            (ShaderId::UNLIT, ShaderHandle::UNLIT),
            (ShaderId::STANDARD, ShaderHandle::STANDARD),
            (ShaderId::PBR, ShaderHandle::PBR),
        ]),
        materials: HashMap::new(),
        nodes: HashMap::new(),
        lights: HashMap::new(),
        received: 0,
        frame_requested: false,
        backlog: Vec::new(),
        hooks: None,
        settings: None,
        upload_budget: None,
        profile: None,
    };
    (inbox, client)
}

impl SceneClient {
    /// Counts the command as waiting and raises the request count, then sends. A disconnected
    /// inbox (its painter was dropped) takes nothing; the change is lost with the scene, and is
    /// not counted as waiting. The count is undone when the command is taken out or dropped,
    /// whichever end drops it ([`Queued`]).
    pub(super) fn send(&mut self, command: SceneCommand) {
        let invalidates_profile = matches!(
            command,
            SceneCommand::SetRendererProfile { .. }
                | SceneCommand::SetFrameHooks(_)
                | SceneCommand::SetAmbientOcclusion(_)
                | SceneCommand::SetRenderSettings(_)
                | SceneCommand::SetUploadBudget(_)
        );
        let queued = Queued::new(command, &self.shared);
        let previous = self.shared.requested.fetch_add(1, Ordering::AcqRel);
        if invalidates_profile && let Some(channel) = self.shared.profile.get() {
            channel.requested(previous.saturating_add(1));
        }
        // A refused envelope is dropped here, which undoes its count.
        let _ = self.sender.send(queued);
    }

    /// Whether a command with `payload` bytes of data fits under the queue limit (see the
    /// type's documentation); checked before anything changes.
    fn room(&self, payload: usize) -> Result<(), ClientError> {
        let queued_now = self.shared.queued_bytes.load(Ordering::Acquire);
        let fits = queued_now
            .checked_add(queued(payload))
            .is_some_and(|total| total <= self.queue_limit);
        if queued_now == 0 || fits {
            Ok(())
        } else {
            Err(ClientError::Busy {
                queued: queued_now,
                limit: self.queue_limit,
            })
        }
    }

    /// Whether a change that carries `payload` bytes would be admitted now: `Ok`, or the
    /// [`ClientError::Busy`] that [`create_mesh`](Self::create_mesh),
    /// [`create_texture`](Self::create_texture) and the other payload calls would return. Lets a
    /// caller ask before it builds the payload. The render thread only lowers the waiting
    /// count, so after `Ok` the same payload is not refused as `Busy` by a call made right after
    /// it on this thread.
    pub fn admits(&self, payload: usize) -> Result<(), ClientError> {
        self.room(payload)
    }

    /// Bytes of waiting commands beyond which a change that carries data is refused with
    /// [`ClientError::Busy`]; [`DEFAULT_QUEUE_LIMIT`] unless set, `u64::MAX` for no limit. See
    /// the type's documentation.
    pub fn set_queue_limit(&mut self, bytes: u64) {
        self.queue_limit = bytes;
    }

    /// The queue limit, in bytes.
    pub fn queue_limit(&self) -> u64 {
        self.queue_limit
    }

    /// Replaces the frame hooks of the painter that draws the scene; `None` removes them. They
    /// take effect in the order sent, after the commands sent before, and every call to them is
    /// made on the render thread, which also drops them.
    ///
    /// Hooks are restricted extensions by default: their `FrameContext` hands out
    /// `engine_render::ext` handles, none of which leads to the device or the queue. Hooks that
    /// call `unsafe` `FrameContext::trusted` (as `NativeMetalHooks` does) are trusted and must keep
    /// its contract: see the crate's documentation, "Extension tiers".
    pub fn set_frame_hooks(&mut self, hooks: Option<Box<dyn FrameHooks + Send>>) {
        self.send(SceneCommand::SetFrameHooks(hooks.map(SceneHooks)));
    }

    fn mesh(&self, id: MeshId) -> Result<MeshMeta, ClientError> {
        self.meshes
            .get(&id)
            .copied()
            .ok_or(ClientError::InvalidHandle("mesh"))
    }

    fn texture(&self, id: TextureId) -> Result<(), ClientError> {
        self.textures
            .get(&id)
            .copied()
            .ok_or(ClientError::InvalidHandle("texture"))
    }

    fn buffer(&self, id: BufferId) -> Result<usize, ClientError> {
        self.buffers
            .get(&id)
            .copied()
            .ok_or(ClientError::InvalidHandle("buffer"))
    }

    fn shader(&self, id: ShaderId) -> Result<ShaderMeta, ClientError> {
        self.shaders
            .get(&id)
            .copied()
            .ok_or(ClientError::InvalidHandle("shader"))
    }

    fn material(&self, id: MaterialId) -> Result<MaterialMeta, ClientError> {
        self.materials
            .get(&id)
            .copied()
            .ok_or(ClientError::InvalidHandle("material"))
    }

    fn node(&self, id: NodeId) -> Result<(), ClientError> {
        self.nodes
            .get(&id)
            .copied()
            .ok_or(ClientError::InvalidHandle("node"))
    }

    fn is_unlit_node(&self, id: NodeId) -> bool {
        !self.unlit_nodes.is_empty() && self.unlit_nodes.contains(&id)
    }

    /// Whether `id` is a live mesh of this client.
    pub fn has_mesh(&self, id: MeshId) -> bool {
        self.meshes.contains_key(&id)
    }

    /// Whether `id` is a live texture of this client.
    pub fn has_texture(&self, id: TextureId) -> bool {
        self.textures.contains_key(&id)
    }

    /// Whether `id` is a live storage buffer of this client.
    pub fn has_buffer(&self, id: BufferId) -> bool {
        self.buffers.contains_key(&id)
    }

    /// Whether `id` is a live shader of this client (the built-in ones always are).
    pub fn has_shader(&self, id: ShaderId) -> bool {
        self.shaders.contains_key(&id)
    }

    /// Whether `id` is a live material of this client.
    pub fn has_material(&self, id: MaterialId) -> bool {
        self.materials.contains_key(&id)
    }

    /// Whether `id` is a live node of this client.
    pub fn has_node(&self, id: NodeId) -> bool {
        self.nodes.contains_key(&id)
    }

    /// Whether `id` is a live local light of this client.
    pub fn has_light(&self, id: LightId) -> bool {
        self.lights.contains_key(&id)
    }

    /// Adds a mesh. Its layout and data are validated here.
    pub fn create_mesh(&mut self, mesh: MeshData, usage: MeshUsage) -> Result<MeshId, ClientError> {
        self.enqueue_mesh(mesh, usage, false)
    }

    /// Adds packed static geometry for nodes managed by this client. Their material must use
    /// built-in Unlit, vertex updates are refused, and a packed level of detail requires a packed
    /// base mesh. The node keeps its material restriction until it is destroyed.
    ///
    /// Frame hooks and other scenes using these bytes directly must read the actual layout.
    /// The packed data omits normals and can also omit UVs or colours.
    pub fn create_static_unlit_mesh(
        &mut self,
        mesh: StaticUnlitMesh,
    ) -> Result<MeshId, ClientError> {
        self.enqueue_mesh(mesh.into_mesh(), MeshUsage::Static, true)
    }

    fn enqueue_mesh(
        &mut self,
        mesh: MeshData,
        usage: MeshUsage,
        unlit_only: bool,
    ) -> Result<MeshId, ClientError> {
        Scene::validate_mesh(&mesh).map_err(data)?;
        self.room(mesh_bytes(&mesh))?;
        let id = MeshId(allocate(Kind::Mesh));
        let meta = MeshMeta {
            stride: mesh.layout.stride,
            vertex_count: mesh.vertex_count,
            dynamic: usage == MeshUsage::Dynamic,
            unlit_only,
        };
        self.meshes.insert(id, meta);
        self.send(SceneCommand::CreateMesh { id, mesh, usage });
        Ok(id)
    }

    /// Overwrites whole vertices of a dynamic mesh, from `first_vertex` on.
    pub fn update_mesh_vertices(
        &mut self,
        id: MeshId,
        first_vertex: u32,
        bytes: Vec<u8>,
    ) -> Result<(), ClientError> {
        self.check_update_mesh_vertices(id, first_vertex, bytes.len())?;
        if !bytes.is_empty() {
            self.send(SceneCommand::UpdateMeshVertices {
                id,
                first_vertex,
                bytes,
            });
        }
        Ok(())
    }

    /// Checks whether a vertex update of `len` bytes would succeed without needing the bytes.
    pub fn check_update_mesh_vertices(
        &self,
        id: MeshId,
        first_vertex: u32,
        len: usize,
    ) -> Result<(), ClientError> {
        let meta = self.mesh(id)?;
        if !meta.dynamic {
            return Err(argument("the mesh was not created dynamic"));
        }
        let stride = u64::from(meta.stride);
        let byte_len = len as u64;
        if !byte_len.is_multiple_of(stride) {
            return Err(argument(format!(
                "{len} bytes are not whole vertices of {stride} bytes"
            )));
        }
        let vertices = byte_len / stride;
        if first_vertex > meta.vertex_count
            || vertices > u64::from(meta.vertex_count - first_vertex)
        {
            return Err(argument(format!(
                "vertices {first_vertex}.. ({vertices} of them) exceed the mesh's {}",
                meta.vertex_count
            )));
        }
        self.room_for_update(len)
    }

    /// Removes a mesh. Nodes that still draw it draw nothing.
    pub fn destroy_mesh(&mut self, id: MeshId) -> Result<(), ClientError> {
        self.meshes
            .remove(&id)
            .ok_or(ClientError::InvalidHandle("mesh"))?;
        self.send(SceneCommand::DestroyMesh(id));
        Ok(())
    }

    /// Adds a texture. Mipmaps, if asked for, are made on the render thread.
    pub fn create_texture(
        &mut self,
        image: ImageData,
        options: TextureOptions,
    ) -> Result<TextureId, ClientError> {
        image.validate().map_err(data)?;
        if image.width > MAX_TEXTURE_SIZE || image.height > MAX_TEXTURE_SIZE {
            return Err(data(format!(
                "{}x{} exceeds {MAX_TEXTURE_SIZE} pixels per side",
                image.width, image.height
            )));
        }
        self.room(image.pixels.len())?;
        let id = TextureId(allocate(Kind::Texture));
        self.textures.insert(id, ());
        self.send(SceneCommand::CreateTexture { id, image, options });
        Ok(id)
    }

    /// Removes a texture. Materials that still use it sample white.
    pub fn destroy_texture(&mut self, id: TextureId) -> Result<(), ClientError> {
        self.textures
            .remove(&id)
            .ok_or(ClientError::InvalidHandle("texture"))?;
        self.send(SceneCommand::DestroyTexture(id));
        Ok(())
    }

    /// Adds an application storage buffer: a non-zero multiple of 4 bytes, at most
    /// [`MAX_BUFFER_SIZE`].
    pub fn create_buffer(&mut self, bytes: Vec<u8>) -> Result<BufferId, ClientError> {
        let len = bytes.len();
        if len == 0 || !len.is_multiple_of(4) || len > MAX_BUFFER_SIZE {
            return Err(argument(format!(
                "a buffer of {len} bytes: a non-zero multiple of 4, at most {MAX_BUFFER_SIZE}"
            )));
        }
        self.room(len)?;
        let id = BufferId(allocate(Kind::Buffer));
        self.buffers.insert(id, len);
        self.send(SceneCommand::CreateBuffer { id, bytes });
        Ok(id)
    }

    /// Overwrites part of a storage buffer; offset and length are multiples of 4.
    pub fn update_buffer(
        &mut self,
        id: BufferId,
        offset: u64,
        bytes: Vec<u8>,
    ) -> Result<(), ClientError> {
        self.check_update_buffer(id, offset, bytes.len())?;
        if !bytes.is_empty() {
            self.send(SceneCommand::UpdateBuffer { id, offset, bytes });
        }
        Ok(())
    }

    /// Checks whether a buffer update of `len` bytes would succeed without needing the bytes.
    pub fn check_update_buffer(
        &self,
        id: BufferId,
        offset: u64,
        len: usize,
    ) -> Result<(), ClientError> {
        let size = self.buffer(id)? as u64;
        if !offset.is_multiple_of(4) || !len.is_multiple_of(4) {
            return Err(argument("offset and length must be multiples of 4"));
        }
        if offset.checked_add(len as u64).is_none_or(|end| end > size) {
            return Err(argument(format!(
                "{len} bytes at {offset} exceed the buffer's {size}"
            )));
        }
        self.room_for_update(len)
    }

    /// Clears and empty writes need no room after the handle and any range were checked.
    fn room_for_update(&self, len: usize) -> Result<(), ClientError> {
        if len == 0 {
            return Ok(());
        }
        self.room(len)
    }

    /// Removes a storage buffer.
    pub fn destroy_buffer(&mut self, id: BufferId) -> Result<(), ClientError> {
        self.buffers
            .remove(&id)
            .ok_or(ClientError::InvalidHandle("buffer"))?;
        self.send(SceneCommand::DestroyBuffer(id));
        Ok(())
    }

    /// Validates a WGSL material shader here, with the same checks as
    /// [`Scene::add_shader`], and registers it.
    pub fn create_shader(&mut self, name: &str, wgsl: &str) -> Result<ShaderId, ClientError> {
        let shader = ValidatedShader::new(name, wgsl).map_err(ClientError::Shader)?;
        self.room(shader_bytes(&shader))?;
        Ok(self.register_shader(shader))
    }

    /// **Experimental.** Validates the WGSL here and registers a shader whose fragment stage is
    /// the MSL `msl` (see [`ValidatedShader::with_msl_fragment`]). The host's device enables
    /// passthrough shaders, when Metal offers them, only in builds with this feature. Where it
    /// does not (the iOS simulator), the shader is registered here, and the render thread
    /// reports it once and skips its materials; the C ABI and Swift refuse it up front there
    /// (`W3D_STATUS_UNSUPPORTED`, `w3d_library_capabilities`). Like every change that carries
    /// data it can be refused with [`ClientError::Busy`].
    ///
    /// # Safety
    ///
    /// Nothing checks the MSL. A fragment stage that does not compile is **not** a safety
    /// violation: the render thread reports the failure through [`poll_error`](Self::poll_error)
    /// and skips the materials that use the shader. The caller must guarantee the rest, as for
    /// [`ValidatedShader::with_msl_fragment`]:
    ///
    /// * the fragment entry point matches the WGSL vertex stage's output and the engine's
    ///   resource slots;
    /// * every resource access stays within the range bound to it;
    /// * the source is trusted: it runs on the GPU as native code.
    ///
    /// Requires the `experimental-metal` feature; outside the semver guarantees.
    #[cfg(feature = "experimental-metal")]
    pub unsafe fn create_shader_with_msl_fragment(
        &mut self,
        name: &str,
        wgsl: &str,
        msl: &str,
    ) -> Result<ShaderId, ClientError> {
        // SAFETY: the caller's guarantee about `msl` is passed on unchanged.
        let shader = unsafe { ValidatedShader::with_msl_fragment(name, wgsl, msl) }
            .map_err(ClientError::Shader)?;
        self.room(shader_bytes(&shader))?;
        Ok(self.register_shader(shader))
    }

    fn register_shader(&mut self, shader: ValidatedShader) -> ShaderId {
        let id = ShaderId(allocate(Kind::Shader));
        let meta = ShaderMeta {
            params_size: shader.info().params_size,
            uses_group2: shader.info().uses_group2,
        };
        self.shaders.insert(id, meta);
        self.send(SceneCommand::CreateShader { id, shader });
        id
    }

    /// Removes a registered shader. The built-in ones cannot be removed.
    pub fn destroy_shader(&mut self, id: ShaderId) -> Result<(), ClientError> {
        if id.is_builtin() {
            return Err(argument("the built-in shaders cannot be destroyed"));
        }
        self.shaders
            .remove(&id)
            .ok_or(ClientError::InvalidHandle("shader"))?;
        self.send(SceneCommand::DestroyShader(id));
        Ok(())
    }

    /// Adds a material: its resources must be live, its parameter block within the limits and
    /// large enough for its shader, and a shader that reads `@group(2)` needs buffers.
    pub fn create_material(&mut self, spec: MaterialSpec) -> Result<MaterialId, ClientError> {
        if spec.shader == ShaderId::PBR {
            return Err(argument(
                "the built-in PBR shader requires typed material parameters",
            ));
        }
        let shader = self.shader(spec.shader)?;
        for texture in spec.textures.iter().flatten() {
            self.texture(*texture)?;
        }
        for buffer in &spec.buffers {
            self.buffer(*buffer)?;
        }
        if spec.buffers.len() > MATERIAL_BUFFER_SLOTS {
            return Err(argument(format!(
                "{} storage buffers (at most {MATERIAL_BUFFER_SLOTS})",
                spec.buffers.len()
            )));
        }
        Self::check_params(&spec.params, shader)?;
        if shader.uses_group2 && spec.buffers.is_empty() {
            return Err(data(
                "the shader reads @group(2) but the material binds no buffers",
            ));
        }
        let id = MaterialId(allocate(Kind::Material));
        self.materials.insert(
            id,
            MaterialMeta {
                shader: spec.shader,
                typed: false,
            },
        );
        self.send(SceneCommand::CreateMaterial { id, spec });
        Ok(id)
    }

    /// Creates a metallic-roughness material with checked factors and texture IDs.
    pub fn create_pbr_material(
        &mut self,
        spec: PbrMaterialSpec,
    ) -> Result<MaterialId, ClientError> {
        self.create_typed_material(TypedMaterialSpec::Pbr(spec))
    }

    /// Creates an opaque Standard material using the specified alpha cutoff.
    pub fn create_mask_material(
        &mut self,
        spec: MaskMaterialSpec,
    ) -> Result<MaterialId, ClientError> {
        self.create_typed_material(TypedMaterialSpec::Mask(spec))
    }

    fn create_typed_material(
        &mut self,
        spec: TypedMaterialSpec,
    ) -> Result<MaterialId, ClientError> {
        spec.validate().map_err(argument)?;
        for texture in spec.textures().into_iter().flatten() {
            self.texture(texture)?;
        }
        self.room(spec.parameter_bytes())?;
        let id = MaterialId(allocate(Kind::Material));
        self.materials.insert(
            id,
            MaterialMeta {
                shader: spec.shader(),
                typed: true,
            },
        );
        self.send(SceneCommand::CreateTypedMaterial { id, spec });
        Ok(id)
    }

    fn check_params(params: &[u8], shader: ShaderMeta) -> Result<(), ClientError> {
        let mut probe = Material::custom(ShaderHandle::UNLIT);
        probe.params = params.to_vec();
        probe.validate().map_err(data)?;
        if let Some(size) = shader.params_size
            && (params.len() as u32) < size
        {
            return Err(data(format!(
                "the shader reads {size} parameter bytes but the material has {}",
                params.len()
            )));
        }
        Ok(())
    }

    /// Replaces the base colour of a built-in material.
    pub fn set_material_color(&mut self, id: MaterialId, color: Color) -> Result<(), ClientError> {
        let meta = self.material(id)?;
        if !meta.shader.is_builtin() {
            return Err(argument("only built-in materials have a base colour"));
        }
        if !finite_color(color) {
            return Err(argument("the colour is not finite"));
        }
        if meta.typed && !super::materials::valid_color(color) {
            return Err(argument("the material colour is invalid"));
        }
        self.send(SceneCommand::SetMaterialColor { id, color });
        Ok(())
    }

    /// Replaces the uniform block of a custom material, with the rules of its creation.
    pub fn set_material_params(
        &mut self,
        id: MaterialId,
        params: Vec<u8>,
    ) -> Result<(), ClientError> {
        let shader = self.material(id)?.shader;
        if shader.is_builtin() {
            return Err(argument("built-in materials take a colour, not parameters"));
        }
        // A destroyed shader takes no checks: the material draws nothing anyway.
        let meta = self.shaders.get(&shader).copied().unwrap_or(ShaderMeta {
            params_size: None,
            uses_group2: false,
        });
        Self::check_params(&params, meta)?;
        self.send(SceneCommand::SetMaterialParams { id, params });
        Ok(())
    }

    /// Removes a material. Nodes that still use it draw nothing.
    pub fn destroy_material(&mut self, id: MaterialId) -> Result<(), ClientError> {
        self.materials
            .remove(&id)
            .ok_or(ClientError::InvalidHandle("material"))?;
        self.send(SceneCommand::DestroyMaterial(id));
        Ok(())
    }

    /// Adds a node that draws `mesh` with `material` at `transform`.
    pub fn create_node(
        &mut self,
        mesh: MeshId,
        material: MaterialId,
        transform: Mat4,
    ) -> Result<NodeId, ClientError> {
        let mesh_meta = self.mesh(mesh)?;
        let material_meta = self.material(material)?;
        if mesh_meta.unlit_only && material_meta.shader != ShaderId::UNLIT {
            return Err(argument(STATIC_UNLIT_MATERIAL));
        }
        if !finite_matrix(&transform) {
            return Err(argument("the transform is not finite"));
        }
        let id = NodeId(allocate(Kind::Node));
        self.nodes.insert(id, ());
        if mesh_meta.unlit_only {
            self.unlit_nodes.insert(id);
        }
        self.send(SceneCommand::CreateNode {
            id,
            mesh,
            material,
            transform,
        });
        Ok(id)
    }

    /// Moves a node.
    pub fn set_node_transform(&mut self, id: NodeId, transform: Mat4) -> Result<(), ClientError> {
        self.node(id)?;
        if !finite_matrix(&transform) {
            return Err(argument("the transform is not finite"));
        }
        self.send(SceneCommand::SetNodeTransform { id, transform });
        Ok(())
    }

    /// Tints a node.
    pub fn set_node_tint(&mut self, id: NodeId, tint: Color) -> Result<(), ClientError> {
        self.node(id)?;
        if !finite_color(tint) {
            return Err(argument("the tint is not finite"));
        }
        self.send(SceneCommand::SetNodeTint { id, tint });
        Ok(())
    }

    /// Shows or hides a node.
    pub fn set_node_visible(&mut self, id: NodeId, visible: bool) -> Result<(), ClientError> {
        self.node(id)?;
        self.send(SceneCommand::SetNodeVisible { id, visible });
        Ok(())
    }

    /// Sets whether a node casts directional and local-light shadows.
    pub fn set_node_casts_shadows(&mut self, id: NodeId, casts: bool) -> Result<(), ClientError> {
        self.node(id)?;
        self.send(SceneCommand::SetNodeCastsShadows { id, casts });
        Ok(())
    }

    /// Changes the material drawn by a node.
    pub fn set_node_material(
        &mut self,
        id: NodeId,
        material: MaterialId,
    ) -> Result<(), ClientError> {
        self.node(id)?;
        let material_meta = self.material(material)?;
        if material_meta.shader != ShaderId::UNLIT && self.is_unlit_node(id) {
            return Err(argument(STATIC_UNLIT_MATERIAL));
        }
        self.send(SceneCommand::SetNodeMaterial { id, material });
        Ok(())
    }

    /// Draws a node once per instance, or (`None`) once, not instanced.
    pub fn set_node_instances(
        &mut self,
        id: NodeId,
        instances: Option<Vec<InstanceTransform>>,
    ) -> Result<(), ClientError> {
        let all = instances.as_deref().unwrap_or_default();
        self.check_node_instances(id, all.len(), || {
            if all
                .iter()
                .all(|i| finite_matrix(&i.transform) && finite_color(i.tint))
            {
                Ok(())
            } else {
                Err(argument("an instance is not finite"))
            }
        })?;
        self.send(SceneCommand::SetNodeInstances { id, instances });
        Ok(())
    }

    /// Checks whether the node exists and `count` instances fit in the queue.
    pub fn check_set_node_instances(&self, id: NodeId, count: usize) -> Result<(), ClientError> {
        self.check_node_instances(id, count, || Ok(()))
    }

    fn check_node_instances(
        &self,
        id: NodeId,
        count: usize,
        validate: impl FnOnce() -> Result<(), ClientError>,
    ) -> Result<(), ClientError> {
        self.node(id)?;
        validate()?;
        // A Vec's byte size cannot exceed isize::MAX. Check the count before it has a Vec.
        let bytes = instance_bytes(count);
        if bytes > isize::MAX as usize {
            return Err(argument("too many instances"));
        }
        self.room_for_update(bytes)
    }

    /// Sets a node's immediate data, the bytes of its shader's `var<immediate>` block, or
    /// (`None`) clears it. See [`Node::immediates`](engine_render::Node::immediates).
    pub fn set_node_immediates(
        &mut self,
        id: NodeId,
        immediates: Option<ImmediateData>,
    ) -> Result<(), ClientError> {
        self.check_set_node_immediates(id, immediates.as_ref().map_or(0, ImmediateData::len))?;
        self.send(SceneCommand::SetNodeImmediates { id, immediates });
        Ok(())
    }

    /// Checks whether the node exists and `len` bytes of immediate data would be admitted.
    /// A length of zero clears the data.
    pub fn check_set_node_immediates(&self, id: NodeId, len: usize) -> Result<(), ClientError> {
        self.node(id)?;
        if !len.is_multiple_of(4) || len > MAX_IMMEDIATE_SIZE as usize {
            return Err(argument(
                SceneError::InvalidImmediateData { len }.to_string(),
            ));
        }
        self.room_for_update(len)
    }

    /// Sets a node's levels of detail, or (`None`) clears them. Every level's mesh must be a live
    /// mesh of this client; the distances must be positive, finite and strictly increasing, and
    /// a cull distance finite and beyond the last level's. A level whose mesh is destroyed later
    /// leaves the node skipped while that level is chosen, as a destroyed mesh of the node
    /// itself does. See [`Lod`](engine_render::Lod) for how a level is chosen.
    pub fn set_node_lod(&mut self, id: NodeId, lod: Option<LodSpec>) -> Result<(), ClientError> {
        self.node(id)?;
        if let Some(lod) = &lod {
            for level in &lod.levels {
                if self.mesh(level.mesh)?.unlit_only && !self.is_unlit_node(id) {
                    return Err(argument(
                        "a packed static Unlit level requires a packed base mesh",
                    ));
                }
            }
            let positive = lod
                .levels
                .iter()
                .all(|level| level.distance.is_finite() && level.distance > 0.0);
            let increasing = lod
                .levels
                .windows(2)
                .all(|pair| pair[0].distance < pair[1].distance);
            if !positive || !increasing {
                return Err(argument(
                    "level distances must be positive, finite and strictly increasing",
                ));
            }
            let last = lod.levels.last().map_or(0.0, |level| level.distance);
            if lod
                .cull_distance
                .is_some_and(|cull| !cull.is_finite() || cull <= last)
            {
                return Err(argument(
                    "the cull distance must be finite and beyond the last level's",
                ));
            }
        }
        self.send(SceneCommand::SetNodeLod { id, lod });
        Ok(())
    }

    /// Removes a node.
    pub fn destroy_node(&mut self, id: NodeId) -> Result<(), ClientError> {
        self.nodes
            .remove(&id)
            .ok_or(ClientError::InvalidHandle("node"))?;
        self.unlit_nodes.remove(&id);
        self.send(SceneCommand::DestroyNode(id));
        Ok(())
    }

    /// Replaces the camera.
    pub fn set_camera(&mut self, camera: Camera) -> Result<(), ClientError> {
        check_camera(&camera)?;
        self.send(SceneCommand::SetCamera(camera));
        Ok(())
    }

    /// Replaces the directional light.
    pub fn set_directional_light(&mut self, light: DirectionalLight) -> Result<(), ClientError> {
        let ok = light.direction.is_finite()
            && finite_color(light.color)
            && light.intensity.is_finite()
            && light.intensity >= 0.0;
        if !ok {
            return Err(argument("the light must be finite, with intensity >= 0"));
        }
        self.send(SceneCommand::SetDirectionalLight(light));
        Ok(())
    }

    /// Adds a local (point or spot) light. The position must be finite, the colour and the
    /// intensity finite and not negative, and the range positive and finite (the host's lights
    /// are bounded, so tiled lighting and frustum culling can skip them where they cannot
    /// reach); a spot light's direction must be finite and non-zero (it is normalised here) and
    /// its angles finite with `0 <= inner <= outer <= pi/2`. Any number may be added; each frame
    /// shades with the nearest [`MAX_LOCAL_LIGHTS`](engine_render::MAX_LOCAL_LIGHTS) of those
    /// that reach the view, or [`MAX_TILED_LIGHTS`](engine_render::MAX_TILED_LIGHTS) with tiled
    /// lighting. See [`Scene::add_light`].
    pub fn create_light(&mut self, light: LocalLight) -> Result<LightId, ClientError> {
        let light = check_light(&light)?;
        let id = LightId(allocate(Kind::Light));
        self.lights.insert(id, ());
        self.send(SceneCommand::CreateLight { id, light });
        Ok(id)
    }

    /// Replaces a local light, with the checks of [`create_light`](Self::create_light).
    pub fn set_light(&mut self, id: LightId, light: LocalLight) -> Result<(), ClientError> {
        if !self.lights.contains_key(&id) {
            return Err(ClientError::InvalidHandle("light"));
        }
        let light = check_light(&light)?;
        self.send(SceneCommand::SetLight { id, light });
        Ok(())
    }

    /// Removes a local light.
    pub fn destroy_light(&mut self, id: LightId) -> Result<(), ClientError> {
        self.lights
            .remove(&id)
            .ok_or(ClientError::InvalidHandle("light"))?;
        self.send(SceneCommand::DestroyLight(id));
        Ok(())
    }

    /// Replaces the ambient light.
    pub fn set_ambient_light(&mut self, light: AmbientLight) -> Result<(), ClientError> {
        let ok = finite_color(light.color) && light.intensity.is_finite() && light.intensity >= 0.0;
        if !ok {
            return Err(argument("the light must be finite, with intensity >= 0"));
        }
        self.send(SceneCommand::SetAmbientLight(light));
        Ok(())
    }

    /// Replaces the clear colour (linear RGBA).
    pub fn set_clear_color(&mut self, color: Color) -> Result<(), ClientError> {
        if !finite_color(color) {
            return Err(argument("the colour is not finite"));
        }
        self.send(SceneCommand::SetClearColor(color));
        Ok(())
    }

    /// Replaces the screen-space ambient occlusion; `None` turns it off. The radius must be
    /// positive and finite, the intensity within 0..=4 (0 is off) and the bias non-negative and
    /// finite. See [`Scene::set_ambient_occlusion`].
    pub fn set_ambient_occlusion(
        &mut self,
        occlusion: Option<AmbientOcclusion>,
    ) -> Result<(), ClientError> {
        let valid = |o: &AmbientOcclusion| {
            o.radius.is_finite()
                && o.radius > 0.0
                && (0.0..=4.0).contains(&o.intensity)
                && o.bias.is_finite()
                && o.bias >= 0.0
        };
        if occlusion.as_ref().is_some_and(|o| !valid(o)) {
            return Err(argument(
                "ambient occlusion: radius > 0, intensity 0..=4 and bias >= 0, all finite",
            ));
        }
        self.send(SceneCommand::SetAmbientOcclusion(occlusion));
        Ok(())
    }

    /// Replaces the scene's level-of-detail bias: the camera's distance to each node is divided
    /// by it before levels are chosen, so 2 keeps finer levels twice as far away and 0.5 switches
    /// to coarser ones at half the distance. It must be positive and finite; 1 is the default.
    /// See [`Scene::set_lod_bias`].
    pub fn set_lod_bias(&mut self, bias: f32) -> Result<(), ClientError> {
        if !bias.is_finite() || bias <= 0.0 {
            return Err(argument(
                "the level-of-detail bias must be positive and finite",
            ));
        }
        self.send(SceneCommand::SetLodBias(bias));
        Ok(())
    }

    /// Replaces the settings of the renderer that draws the scene, from the next frame it
    /// encodes on (the painter's [`ScenePainterConfig::render`](super::ScenePainterConfig) gave
    /// the first ones). Attachments and pipelines are re-created as needed; the scene is kept.
    /// The sample count must not be 0.
    pub fn set_render_settings(&mut self, settings: RenderSettings) -> Result<(), ClientError> {
        if settings.sample_count == 0 {
            return Err(argument("the sample count must be at least 1"));
        }
        self.send(SceneCommand::SetRenderSettings(settings));
        Ok(())
    }

    /// Queues one validated renderer profile. The returned revision identifies the
    /// request in `render_diagnostics`; the host may refuse an unsupported budget.
    pub fn set_renderer_profile(&mut self, profile: RendererProfile) -> Result<u64, ClientError> {
        profile
            .validate()
            .map_err(|error| argument(error.to_string()))?;
        self.room(size_of::<RendererProfile>())?;
        let revision = self
            .profile_request
            .map_or(0, |(revision, _)| revision)
            .checked_add(1)
            .ok_or_else(|| argument(engine_render::ProfileError::RevisionExhausted.to_string()))?;
        self.shared.profile.get_or_init(Box::default);
        self.profile_request = Some((revision, profile));
        self.send(SceneCommand::SetRendererProfile {
            revision,
            profile: Box::new(profile),
        });
        Ok(revision)
    }

    /// Returns the current profile request and matching evidence received from the painter.
    /// Reads no renderer resources and never waits on the render thread.
    pub fn render_diagnostics(&self) -> Option<RenderDiagnostics> {
        let (revision, profile) = self.profile_request?;
        self.shared
            .profile
            .get()
            .and_then(|channel| channel.read(revision))
            .or_else(|| Some(RenderDiagnostics::pending(revision, profile)))
    }

    /// Facts about the current device, once a profile report has observed it.
    pub fn renderer_capabilities(&self) -> Option<engine_render::RendererCapabilities> {
        self.render_diagnostics()?.capabilities
    }

    /// Sets an optional upload budget, in bytes, for the painter that draws the scene.
    /// The change takes effect in command order. `None` (the default) disables the budget.
    /// The painter applies a prefix of the waiting commands per frame, including the command
    /// that reaches the budget. Deferred writes from dropped frames reduce the allowance.
    pub fn set_upload_budget(&mut self, bytes: Option<u64>) {
        self.send(SceneCommand::SetUploadBudget(bytes));
    }

    /// Asks for one more frame without changing anything. Unlike a change that leaves the scene
    /// as it was, a request is always drawn.
    pub fn request_frame(&mut self) {
        self.send(SceneCommand::RequestFrame);
    }

    /// Whether every change and request sent so far was drawn by an admitted frame, or (for a
    /// change that left the scene as the last admitted frame drew it) needs no frame.
    pub fn is_idle(&self) -> bool {
        let requested = self.shared.requested.load(Ordering::Acquire);
        self.shared.satisfied.load(Ordering::Acquire) >= requested
    }

    /// The counters, as last published.
    pub fn stats(&self) -> SceneStats {
        self.shared.stats()
    }

    /// Looks up one logical cooked texture in the last coherent render-thread snapshot.
    pub fn cooked_texture_info(
        &self,
        source: SourceId,
        key: AssetKey,
        index: u32,
    ) -> Option<ResidentInfo> {
        self.shared.cooked_texture_info(source, key, index)
    }

    /// Cooked feature, residency and accounting diagnostics last published by the painter.
    pub fn texture_stats(&self) -> Option<TextureStats> {
        self.shared.texture_stats()
    }

    /// Looks up a paged mesh in the painter's latest diagnostics snapshot.
    ///
    /// The snapshot covers at most 4,096 meshes in source, asset, revision, and mesh order.
    pub fn cooked_geometry_info(
        &self,
        source: SourceId,
        key: AssetKey,
        mesh: u32,
    ) -> Option<GeometryInfo> {
        self.shared.cooked_geometry_info(source, key, mesh)
    }

    /// Current-generation geometry diagnostics last published by the painter.
    pub fn geometry_stats(&self) -> Option<GeometryStats> {
        self.shared.geometry_stats()
    }

    /// Starts recording queued envelopes and retained bytes once the queue is empty.
    /// Returns `false` if commands still wait, or `true` if tracking is already enabled.
    /// Tracking lasts for this channel and does not affect admission or upload budgets.
    pub fn enable_queue_pressure(&mut self) -> bool {
        self.shared.enable_queue_pressure()
    }

    /// Queue pressure, if [`enable_queue_pressure`](Self::enable_queue_pressure) succeeded.
    pub fn queue_pressure(&self) -> Option<SceneQueuePressure> {
        self.shared.queue_pressure()
    }

    /// Takes the oldest error that the render thread queued, if any.
    pub fn poll_error(&self) -> Option<String> {
        self.shared.pop_error()
    }

    /// What the last frame the render thread encoded ran, as it published it: each optional
    /// feature's status (in effect, or why not although requested) and the MSAA sample count
    /// requested and in use (see
    /// [`Renderer::effective_features`](engine_render::Renderer::effective_features)).
    ///
    /// `None` until a frame was encoded, and again from the moment the render thread applies
    /// new render settings ([`SceneClient::set_render_settings`]) or frame hooks
    /// ([`SceneClient::set_frame_hooks`]), drops frame hooks after their error
    /// ([`RenderError::Hook`](engine_render::RenderError::Hook)), loses its device, or gives up
    /// the writes of dropped frames over its limit (the renderer starts over, as after a loss),
    /// until it encodes the next frame: never the report of other settings, hooks or device. A
    /// frame that fails for another reason keeps the report of the last frame encoded, as
    /// [`Renderer::effective_features`](engine_render::Renderer::effective_features) does. Settings sent but not applied yet still show
    /// the previous report: compare [`EffectiveFeatures::requested`] with what was sent to tell.
    /// Reads one atomic; any thread that holds the client may call it.
    pub fn effective_features(&self) -> Option<EffectiveFeatures> {
        self.shared.features()
    }
}
