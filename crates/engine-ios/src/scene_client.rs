//! The UI thread's side of a scene drawn through the host: ids, commands, the client that sends
//! them and the inbox that applies them.
//!
//! A [`SceneClient`] lives on the UI thread. It allocates the id of every resource it creates
//! itself, so a creation returns at once, without waiting for the render thread; it validates
//! everything that can be validated on the CPU (mesh layouts and data, image sizes, material
//! limits, WGSL) before it sends anything, so that such errors reach the caller synchronously;
//! and it sends one [`SceneCommand`] per change over an unbounded channel, which never blocks and
//! shares no lock with the render thread.
//!
//! A [`SceneInbox`] owns the [`Scene`] and the receiving end. It applies the commands in the
//! order they were sent and maps the client's ids to the scene's handles. What can only fail
//! there is queued for the UI thread ([`SceneClient::poll_error`]): a mutex-guarded queue that
//! the render thread only ever `try_lock`s, keeping what it could not hand over for later.
//!
//! On Apple platforms [`ScenePainter`](crate::ScenePainter) wraps an inbox and draws it. The
//! client and the inbox themselves are platform independent and tested everywhere.
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};

use engine_core::glam::Mat4;
use engine_core::{AmbientLight, Camera, Color, DirectionalLight, ImageData, MeshData, Projection};
use engine_render::shader::{ValidatedShader, MATERIAL_BUFFER_SLOTS, MATERIAL_TEXTURE_SLOTS};
use engine_render::{
    BufferHandle, InstanceTransform, Material, MaterialHandle, MeshHandle, MeshUsage, Node,
    NodeHandle, RenderSettings, RenderState, ResourceRetention, Scene, ShaderError, ShaderHandle,
    StandardParams, TextureHandle, TextureOptions,
};

/// The largest texture side accepted on the UI thread. A device may support less; the render
/// thread reports that through the error queue.
pub const MAX_TEXTURE_SIZE: u32 = 16_384;
/// The largest application storage buffer accepted, in bytes (the guaranteed binding size).
pub const MAX_BUFFER_SIZE: usize = 128 << 20;
/// How many errors wait for the UI thread at most; later ones are counted as dropped.
pub const MAX_QUEUED_ERRORS: usize = 64;

/// Bits of an id that hold its kind.
const KIND_SHIFT: u32 = 56;
/// The counter behind every id of the process: ids are never reused, and ids of different
/// clients never collide.
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// What an id names, kept in its top byte so that an id of one kind is never taken for another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
enum Kind {
    Mesh = 1,
    Texture = 2,
    Buffer = 3,
    Shader = 4,
    Material = 5,
    Node = 6,
}

fn allocate(kind: Kind) -> u64 {
    let counter = NEXT_ID.fetch_add(1, Ordering::Relaxed) & ((1 << KIND_SHIFT) - 1);
    ((kind as u64) << KIND_SHIFT) | counter
}

macro_rules! define_id {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        ///
        /// Allocated by a [`SceneClient`], never 0 and never reused within the process. Only the
        /// client that allocated it accepts it.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(u64);

        impl $name {
            /// The raw value, for foreign interfaces.
            pub const fn get(self) -> u64 {
                self.0
            }

            /// An id from a raw value. One that no client allocated is simply unknown.
            pub const fn from_raw(raw: u64) -> Self {
                Self(raw)
            }
        }
    };
}

define_id!(
    /// Names a mesh of a scene.
    MeshId
);
define_id!(
    /// Names a texture of a scene.
    TextureId
);
define_id!(
    /// Names an application storage buffer of a scene.
    BufferId
);
define_id!(
    /// Names a shader of a scene.
    ShaderId
);
define_id!(
    /// Names a material of a scene.
    MaterialId
);
define_id!(
    /// Names a node of a scene.
    NodeId
);

impl ShaderId {
    /// The built-in unlit shader, in every scene.
    pub const UNLIT: Self = Self(0xFFFF_FFFF_0000_0001);
    /// The built-in lit shader, in every scene.
    pub const STANDARD: Self = Self(0xFFFF_FFFF_0000_0002);

    /// Whether this is one of the built-in shaders.
    pub const fn is_builtin(self) -> bool {
        self.0 == Self::UNLIT.0 || self.0 == Self::STANDARD.0
    }
}

/// A material, as the client describes it: resources by id.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialSpec {
    /// The shader: a built-in one for the built-in materials.
    pub shader: ShaderId,
    /// Fixed-function state.
    pub render_state: RenderState,
    /// The uniform block (`@group(1) @binding(0)`): at most 256 bytes, a multiple of 16.
    pub params: Vec<u8>,
    /// Texture slots; built-in materials use slot 0 as the base colour texture.
    pub textures: [Option<TextureId>; MATERIAL_TEXTURE_SLOTS],
    /// Application storage buffers, bound in `@group(2)`.
    pub buffers: Vec<BufferId>,
}

impl MaterialSpec {
    fn builtin(shader: ShaderId, color: Color) -> Self {
        Self {
            shader,
            render_state: RenderState::default(),
            params: Material::custom(ShaderHandle::STANDARD)
                .with_params_pod(&StandardParams::new(color))
                .params,
            textures: [None; MATERIAL_TEXTURE_SLOTS],
            buffers: Vec::new(),
        }
    }

    /// The built-in lit material with a base colour, opaque.
    pub fn lit(color: Color) -> Self {
        Self::builtin(ShaderId::STANDARD, color)
    }

    /// The built-in unlit material with a base colour, opaque.
    pub fn unlit(color: Color) -> Self {
        Self::builtin(ShaderId::UNLIT, color)
    }

    /// A material of a shader registered with [`SceneClient::create_shader`], without
    /// parameters.
    pub fn custom(shader: ShaderId) -> Self {
        Self {
            shader,
            render_state: RenderState::default(),
            params: Vec::new(),
            textures: [None; MATERIAL_TEXTURE_SLOTS],
            buffers: Vec::new(),
        }
    }
}

/// One change to a scene, sent by a [`SceneClient`] and applied by a [`SceneInbox`] in the
/// order sent. Every id in a command was valid on the UI thread when it was sent.
#[derive(Debug)]
pub enum SceneCommand {
    /// Adds a mesh.
    CreateMesh {
        /// Its id.
        id: MeshId,
        /// The geometry, validated.
        mesh: MeshData,
        /// How it changes.
        usage: MeshUsage,
    },
    /// Overwrites whole vertices of a dynamic mesh.
    UpdateMeshVertices {
        /// The mesh.
        id: MeshId,
        /// The first vertex written.
        first_vertex: u32,
        /// Whole vertices in the mesh's layout.
        bytes: Vec<u8>,
    },
    /// Removes a mesh.
    DestroyMesh(MeshId),
    /// Adds a texture.
    CreateTexture {
        /// Its id.
        id: TextureId,
        /// The pixels, validated.
        image: ImageData,
        /// Mipmaps and sampling.
        options: TextureOptions,
    },
    /// Removes a texture.
    DestroyTexture(TextureId),
    /// Adds an application storage buffer.
    CreateBuffer {
        /// Its id.
        id: BufferId,
        /// Its contents.
        bytes: Vec<u8>,
    },
    /// Overwrites part of a storage buffer.
    UpdateBuffer {
        /// The buffer.
        id: BufferId,
        /// The first byte written.
        offset: u64,
        /// The bytes.
        bytes: Vec<u8>,
    },
    /// Removes a storage buffer.
    DestroyBuffer(BufferId),
    /// Registers a validated shader.
    CreateShader {
        /// Its id.
        id: ShaderId,
        /// The shader.
        shader: ValidatedShader,
    },
    /// Removes a shader.
    DestroyShader(ShaderId),
    /// Adds a material.
    CreateMaterial {
        /// Its id.
        id: MaterialId,
        /// What it is.
        spec: MaterialSpec,
    },
    /// Replaces the base colour of a built-in material.
    SetMaterialColor {
        /// The material.
        id: MaterialId,
        /// Linear RGBA.
        color: Color,
    },
    /// Replaces the uniform block of a custom material.
    SetMaterialParams {
        /// The material.
        id: MaterialId,
        /// The block.
        params: Vec<u8>,
    },
    /// Removes a material.
    DestroyMaterial(MaterialId),
    /// Adds a node.
    CreateNode {
        /// Its id.
        id: NodeId,
        /// What it draws.
        mesh: MeshId,
        /// How.
        material: MaterialId,
        /// Where.
        transform: Mat4,
    },
    /// Moves a node.
    SetNodeTransform {
        /// The node.
        id: NodeId,
        /// The model matrix.
        transform: Mat4,
    },
    /// Tints a node.
    SetNodeTint {
        /// The node.
        id: NodeId,
        /// Linear RGBA.
        tint: Color,
    },
    /// Shows or hides a node.
    SetNodeVisible {
        /// The node.
        id: NodeId,
        /// Shown.
        visible: bool,
    },
    /// Changes a node's material.
    SetNodeMaterial {
        /// The node.
        id: NodeId,
        /// The material.
        material: MaterialId,
    },
    /// Makes a node instanced, or (`None`) not.
    SetNodeInstances {
        /// The node.
        id: NodeId,
        /// The instances.
        instances: Option<Vec<InstanceTransform>>,
    },
    /// Removes a node.
    DestroyNode(NodeId),
    /// Replaces the camera.
    SetCamera(Camera),
    /// Replaces the directional light.
    SetDirectionalLight(DirectionalLight),
    /// Replaces the ambient light.
    SetAmbientLight(AmbientLight),
    /// Replaces the clear colour (linear).
    SetClearColor(Color),
    /// Changes nothing; asks for one more frame.
    RequestFrame,
}

/// Why the client refused a change. Nothing was sent.
#[derive(Clone, Debug, PartialEq)]
pub enum ClientError {
    /// The id is not one of this client's live resources of that kind.
    InvalidHandle(&'static str),
    /// A value is out of range or inconsistent.
    InvalidArgument(String),
    /// Mesh, image or material data failed validation.
    InvalidData(String),
    /// The WGSL source failed validation.
    Shader(ShaderError),
}

impl fmt::Display for ClientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHandle(kind) => write!(f, "not a live {kind} of this scene"),
            Self::InvalidArgument(message) => write!(f, "invalid argument: {message}"),
            Self::InvalidData(message) => write!(f, "invalid data: {message}"),
            Self::Shader(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for ClientError {}

fn argument(message: impl Into<String>) -> ClientError {
    ClientError::InvalidArgument(message.into())
}

fn data(message: impl fmt::Display) -> ClientError {
    ClientError::InvalidData(message.to_string())
}

/// The settings of a scene drawn through the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ScenePainterConfig {
    /// MSAA and depth.
    pub render: RenderSettings,
    /// Whether mesh and texture bytes are kept after their upload (so that a new device after a
    /// loss can be given them again).
    pub retention: ResourceRetention,
}

/// Counters of a scene drawn through the host, as last published by the render thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SceneStats {
    /// Frames encoded, whether submitted or dropped.
    pub frames_encoded: u64,
    /// Encoded frames that were dropped instead of submitted.
    pub frames_dropped: u64,
    /// Commands applied to the scene.
    pub commands_applied: u64,
    /// Errors handed to the UI thread's queue.
    pub errors_queued: u64,
    /// Errors dropped because the queue was full.
    pub errors_dropped: u64,
    /// Bytes written to the GPU by admitted frames.
    pub upload_bytes_total: u64,
    /// Bytes of dropped frames that were kept and written with a later frame.
    pub deferred_bytes_total: u64,
    /// Draw calls of the last frame.
    pub draw_calls: u32,
    /// Instances of the last frame.
    pub instances: u32,
    /// Triangles of the last frame.
    pub triangles: u64,
    /// Nodes drawn by the last frame.
    pub nodes_drawn: u32,
    /// The MSAA sample count in use.
    pub sample_count: u32,
    /// Live GPU meshes.
    pub gpu_meshes: u32,
    /// Live GPU textures.
    pub gpu_textures: u32,
    /// Live GPU storage buffers.
    pub gpu_buffers: u32,
    /// Compiled shader modules.
    pub gpu_shaders: u32,
    /// Realised materials.
    pub gpu_materials: u32,
    /// Cached render pipelines.
    pub gpu_pipelines: u32,
    /// Length of the renderer's mirror tables (bounded under churn).
    pub gpu_mirror_slots: u32,
    /// Commands sent, plus frame requests.
    pub requested: u64,
    /// Of those, the ones that an admitted frame drew.
    pub satisfied: u64,
}

/// Shared between a client and its inbox (or painter): atomics, and the error queue.
#[derive(Debug, Default)]
pub(crate) struct Shared {
    /// Commands and frame requests sent; raised before each send.
    pub(crate) requested: AtomicU64,
    /// Of those, the ones covered by the last admitted frame.
    pub(crate) satisfied: AtomicU64,
    pub(crate) frames_encoded: AtomicU64,
    pub(crate) frames_dropped: AtomicU64,
    pub(crate) commands_applied: AtomicU64,
    pub(crate) errors_queued: AtomicU64,
    pub(crate) errors_dropped: AtomicU64,
    pub(crate) upload_bytes: AtomicU64,
    pub(crate) deferred_bytes: AtomicU64,
    pub(crate) draw_calls: AtomicU64,
    pub(crate) instances: AtomicU64,
    pub(crate) triangles: AtomicU64,
    pub(crate) nodes_drawn: AtomicU64,
    pub(crate) sample_count: AtomicU64,
    pub(crate) gpu: [AtomicU64; 7],
    errors: Mutex<VecDeque<String>>,
}

fn load(value: &AtomicU64) -> u64 {
    value.load(Ordering::Relaxed)
}

fn load32(value: &AtomicU64) -> u32 {
    u32::try_from(load(value)).unwrap_or(u32::MAX)
}

impl Shared {
    fn stats(&self) -> SceneStats {
        SceneStats {
            frames_encoded: load(&self.frames_encoded),
            frames_dropped: load(&self.frames_dropped),
            commands_applied: load(&self.commands_applied),
            errors_queued: load(&self.errors_queued),
            errors_dropped: load(&self.errors_dropped),
            upload_bytes_total: load(&self.upload_bytes),
            deferred_bytes_total: load(&self.deferred_bytes),
            draw_calls: load32(&self.draw_calls),
            instances: load32(&self.instances),
            triangles: load(&self.triangles),
            nodes_drawn: load32(&self.nodes_drawn),
            sample_count: load32(&self.sample_count),
            gpu_meshes: load32(&self.gpu[0]),
            gpu_textures: load32(&self.gpu[1]),
            gpu_buffers: load32(&self.gpu[2]),
            gpu_shaders: load32(&self.gpu[3]),
            gpu_materials: load32(&self.gpu[4]),
            gpu_pipelines: load32(&self.gpu[5]),
            gpu_mirror_slots: load32(&self.gpu[6]),
            requested: self.requested.load(Ordering::Acquire),
            satisfied: self.satisfied.load(Ordering::Acquire),
        }
    }

    /// Render thread: hands `backlog` over if the UI thread is not reading the queue just now.
    fn hand_over(&self, backlog: &mut Vec<String>) {
        if backlog.is_empty() {
            return;
        }
        let Ok(mut queue) = self.errors.try_lock() else {
            return;
        };
        for message in backlog.drain(..) {
            if queue.len() < MAX_QUEUED_ERRORS {
                queue.push_back(message);
                self.errors_queued.fetch_add(1, Ordering::Relaxed);
            } else {
                self.errors_dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// UI thread: the oldest error. The lock is held for one pop.
    fn pop_error(&self) -> Option<String> {
        self.errors
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .pop_front()
    }
}

/// What the client knows of a mesh.
#[derive(Clone, Copy, Debug)]
struct MeshMeta {
    stride: u32,
    vertex_count: u32,
    dynamic: bool,
}

/// What the client knows of a shader.
#[derive(Clone, Copy, Debug)]
struct ShaderMeta {
    params_size: Option<u32>,
    uses_group2: bool,
}

fn finite(values: &[f32]) -> bool {
    values.iter().all(|value| value.is_finite())
}

fn finite_color(color: Color) -> bool {
    finite(&[color.r, color.g, color.b, color.a])
}

fn finite_matrix(matrix: &Mat4) -> bool {
    finite(&matrix.to_cols_array())
}

/// Checks what a camera's projection needs to be usable.
fn check_camera(camera: &Camera) -> Result<(), ClientError> {
    let t = &camera.transform;
    let placed = t.translation.is_finite() && t.rotation.is_finite() && t.scale.is_finite();
    if !placed {
        return Err(argument("the camera transform is not finite"));
    }
    match camera.projection {
        Projection::Perspective { fov_y, near, far } => {
            let ok = finite(&[fov_y, near, far])
                && fov_y > 0.0
                && fov_y < std::f32::consts::PI
                && near > 0.0
                && far > near;
            ok.then_some(())
                .ok_or_else(|| argument("perspective: 0 < fov_y < pi and 0 < near < far"))
        }
        Projection::Orthographic { height, near, far } => {
            let ok = finite(&[height, near, far]) && height > 0.0 && far > near;
            ok.then_some(())
                .ok_or_else(|| argument("orthographic: height > 0 and near < far"))
        }
    }
}

/// A placeholder handle that no scene ever issues (generation 0): every lookup misses.
fn stale<H>(make: fn(u32, u32) -> H) -> H {
    make(u32::MAX, 0)
}

/// The UI thread's end of a scene: allocates ids, validates, and sends commands. `Send`, so it
/// can be created anywhere and moved to the UI thread; its methods take `&mut self` and never
/// block.
#[derive(Debug)]
pub struct SceneClient {
    sender: Sender<SceneCommand>,
    shared: Arc<Shared>,
    meshes: HashMap<MeshId, MeshMeta>,
    textures: HashMap<TextureId, ()>,
    buffers: HashMap<BufferId, usize>,
    shaders: HashMap<ShaderId, ShaderMeta>,
    materials: HashMap<MaterialId, ShaderId>,
    nodes: HashMap<NodeId, ()>,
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
    ]);
    let client = SceneClient {
        sender,
        shared: Arc::clone(&shared),
        meshes: HashMap::new(),
        textures: HashMap::new(),
        buffers: HashMap::new(),
        shaders,
        materials: HashMap::new(),
        nodes: HashMap::new(),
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
        ]),
        materials: HashMap::new(),
        nodes: HashMap::new(),
        received: 0,
        backlog: Vec::new(),
    };
    (inbox, client)
}

impl SceneClient {
    /// Raises the request count, then sends. A disconnected inbox (its painter was dropped)
    /// takes nothing; the change is lost with the scene.
    fn send(&mut self, command: SceneCommand) {
        self.shared.requested.fetch_add(1, Ordering::AcqRel);
        let _ = self.sender.send(command);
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

    fn material(&self, id: MaterialId) -> Result<ShaderId, ClientError> {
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

    /// Adds a mesh. Its layout and data are validated here.
    pub fn create_mesh(&mut self, mesh: MeshData, usage: MeshUsage) -> Result<MeshId, ClientError> {
        Scene::validate_mesh(&mesh).map_err(data)?;
        let id = MeshId(allocate(Kind::Mesh));
        let meta = MeshMeta {
            stride: mesh.layout.stride,
            vertex_count: mesh.vertex_count,
            dynamic: usage == MeshUsage::Dynamic,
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
        let meta = self.mesh(id)?;
        if !meta.dynamic {
            return Err(argument("the mesh was not created dynamic"));
        }
        let stride = u64::from(meta.stride);
        let len = bytes.len() as u64;
        if !len.is_multiple_of(stride) {
            return Err(argument(format!(
                "{len} bytes are not whole vertices of {stride} bytes"
            )));
        }
        let end = u64::from(first_vertex) * stride + len;
        if end > u64::from(meta.vertex_count) * stride {
            return Err(argument(format!(
                "vertices {first_vertex}.. ({} of them) exceed the mesh's {}",
                len / stride,
                meta.vertex_count
            )));
        }
        if !bytes.is_empty() {
            self.send(SceneCommand::UpdateMeshVertices {
                id,
                first_vertex,
                bytes,
            });
        }
        Ok(())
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
        let size = self.buffer(id)? as u64;
        let len = bytes.len() as u64;
        if !offset.is_multiple_of(4) || !len.is_multiple_of(4) {
            return Err(argument("offset and length must be multiples of 4"));
        }
        if offset.checked_add(len).is_none_or(|end| end > size) {
            return Err(argument(format!(
                "{len} bytes at {offset} exceed the buffer's {size}"
            )));
        }
        if !bytes.is_empty() {
            self.send(SceneCommand::UpdateBuffer { id, offset, bytes });
        }
        Ok(())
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
        let id = ShaderId(allocate(Kind::Shader));
        let meta = ShaderMeta {
            params_size: shader.info().params_size,
            uses_group2: shader.info().uses_group2,
        };
        self.shaders.insert(id, meta);
        self.send(SceneCommand::CreateShader { id, shader });
        Ok(id)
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
        self.materials.insert(id, spec.shader);
        self.send(SceneCommand::CreateMaterial { id, spec });
        Ok(id)
    }

    fn check_params(params: &[u8], shader: ShaderMeta) -> Result<(), ClientError> {
        let mut probe = Material::custom(ShaderHandle::UNLIT);
        probe.params = params.to_vec();
        probe.validate().map_err(data)?;
        if let Some(size) = shader.params_size {
            if (params.len() as u32) < size {
                return Err(data(format!(
                    "the shader reads {size} parameter bytes but the material has {}",
                    params.len()
                )));
            }
        }
        Ok(())
    }

    /// Replaces the base colour of a built-in material.
    pub fn set_material_color(&mut self, id: MaterialId, color: Color) -> Result<(), ClientError> {
        if !self.material(id)?.is_builtin() {
            return Err(argument("only built-in materials have a base colour"));
        }
        if !finite_color(color) {
            return Err(argument("the colour is not finite"));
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
        let shader = self.material(id)?;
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
        self.mesh(mesh)?;
        self.material(material)?;
        if !finite_matrix(&transform) {
            return Err(argument("the transform is not finite"));
        }
        let id = NodeId(allocate(Kind::Node));
        self.nodes.insert(id, ());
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

    /// Changes a node's material.
    pub fn set_node_material(
        &mut self,
        id: NodeId,
        material: MaterialId,
    ) -> Result<(), ClientError> {
        self.node(id)?;
        self.material(material)?;
        self.send(SceneCommand::SetNodeMaterial { id, material });
        Ok(())
    }

    /// Draws a node once per instance, or (`None`) once, not instanced.
    pub fn set_node_instances(
        &mut self,
        id: NodeId,
        instances: Option<Vec<InstanceTransform>>,
    ) -> Result<(), ClientError> {
        self.node(id)?;
        let finite_instance =
            |i: &InstanceTransform| finite_matrix(&i.transform) && finite_color(i.tint);
        if instances
            .as_ref()
            .is_some_and(|all| !all.iter().all(finite_instance))
        {
            return Err(argument("an instance is not finite"));
        }
        self.send(SceneCommand::SetNodeInstances { id, instances });
        Ok(())
    }

    /// Removes a node.
    pub fn destroy_node(&mut self, id: NodeId) -> Result<(), ClientError> {
        self.nodes
            .remove(&id)
            .ok_or(ClientError::InvalidHandle("node"))?;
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

    /// Asks for one more frame without changing anything.
    pub fn request_frame(&mut self) {
        self.send(SceneCommand::RequestFrame);
    }

    /// Whether an admitted frame has drawn every change and request sent so far.
    pub fn is_idle(&self) -> bool {
        let requested = self.shared.requested.load(Ordering::Acquire);
        self.shared.satisfied.load(Ordering::Acquire) >= requested
    }

    /// The counters, as last published.
    pub fn stats(&self) -> SceneStats {
        self.shared.stats()
    }

    /// Takes the oldest error that the render thread queued, if any.
    pub fn poll_error(&self) -> Option<String> {
        self.shared.pop_error()
    }
}

/// The receiving end of a scene: the [`Scene`] itself, and the map from the client's ids to its
/// handles. Applies commands in the order they were sent.
#[derive(Debug)]
pub struct SceneInbox {
    scene: Scene,
    receiver: Receiver<SceneCommand>,
    shared: Arc<Shared>,
    meshes: HashMap<MeshId, MeshHandle>,
    textures: HashMap<TextureId, TextureHandle>,
    buffers: HashMap<BufferId, BufferHandle>,
    shaders: HashMap<ShaderId, ShaderHandle>,
    materials: HashMap<MaterialId, MaterialHandle>,
    nodes: HashMap<NodeId, NodeHandle>,
    /// Commands taken from the channel.
    received: u64,
    /// Errors not yet handed to the UI thread.
    backlog: Vec<String>,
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
            SceneCommand::SetClearColor(color) => {
                self.scene.set_clear_color(color);
                Ok(())
            }
            SceneCommand::RequestFrame => Ok(()),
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

#[cfg(test)]
#[path = "scene_client_tests.rs"]
mod tests;
