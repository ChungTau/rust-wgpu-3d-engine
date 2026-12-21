//! [`SceneCommand`]: one change to a scene, as it crosses the channel from the client to the
//! inbox.
use std::mem::{size_of, size_of_val};

use engine_core::glam::Mat4;
use engine_core::{
    AmbientLight, Camera, Color, DirectionalLight, ImageData, Indices, LocalLight, MeshData,
};
use engine_render::shader::ValidatedShader;
use engine_render::{
    AmbientOcclusion, FrameHooks, ImmediateData, InstanceTransform, MeshUsage, RenderSettings,
    RendererProfile, TextureOptions,
};

use super::{
    BufferId, LightId, LodLevelSpec, LodSpec, MaterialId, MaterialSpec, MeshId, NodeId, ShaderId,
    TextureId, TypedMaterialSpec,
};
#[cfg(doc)]
use super::{SceneClient, SceneInbox};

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
    /// Adds a built-in material with checked canonical parameters.
    CreateTypedMaterial {
        /// Its id.
        id: MaterialId,
        /// Typed material parameters and texture IDs.
        spec: TypedMaterialSpec,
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
    /// Enables or disables shadow casting for a node.
    SetNodeCastsShadows {
        /// The node.
        id: NodeId,
        /// Whether the node casts shadows.
        casts: bool,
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
    /// Sets or (`None`) clears a node's immediate data.
    SetNodeImmediates {
        /// The node.
        id: NodeId,
        /// The bytes.
        immediates: Option<ImmediateData>,
    },
    /// Sets or (`None`) clears a node's levels of detail.
    SetNodeLod {
        /// The node.
        id: NodeId,
        /// The levels, validated.
        lod: Option<LodSpec>,
    },
    /// Removes a node.
    DestroyNode(NodeId),
    /// Replaces the camera.
    SetCamera(Camera),
    /// Replaces the directional light.
    SetDirectionalLight(DirectionalLight),
    /// Replaces the ambient light.
    SetAmbientLight(AmbientLight),
    /// Adds a local light.
    CreateLight {
        /// The id the client allocated.
        id: LightId,
        /// The light, validated.
        light: LocalLight,
    },
    /// Replaces a local light.
    SetLight {
        /// The light's id.
        id: LightId,
        /// The light, validated.
        light: LocalLight,
    },
    /// Removes a local light.
    DestroyLight(LightId),
    /// Replaces the clear colour (linear).
    SetClearColor(Color),
    /// Replaces the screen-space ambient occlusion; `None` turns it off.
    SetAmbientOcclusion(Option<AmbientOcclusion>),
    /// Replaces the scene's level-of-detail bias (see `Scene::set_lod_bias`).
    SetLodBias(f32),
    /// Replaces the settings of the renderer that draws the scene, from the next frame on.
    SetRenderSettings(RenderSettings),
    /// Installs a renderer profile at an ordered command boundary.
    SetRendererProfile {
        /// Request revision assigned by the scene client.
        revision: u64,
        /// Validated application profile.
        profile: Box<RendererProfile>,
    },
    /// Sets or clears the painter's per-frame upload budget.
    SetUploadBudget(Option<u64>),
    /// Changes nothing; asks for one more frame.
    RequestFrame,
    /// Replaces the frame hooks of the painter that draws the scene; `None` removes them. The
    /// hooks replaced are dropped on the render thread.
    SetFrameHooks(Option<SceneHooks>),
}

impl SceneCommand {
    /// Bytes of data the command owns besides itself: vertices and indices, pixels, buffer
    /// contents, shader sources, parameter blocks, instances, immediate data and levels of
    /// detail. What a client counts against its queue limit
    /// ([`SceneClient::set_queue_limit`]), with the command's own size.
    pub fn payload_bytes(&self) -> u64 {
        let bytes = match self {
            Self::CreateMesh { mesh, .. } => mesh_bytes(mesh),
            Self::UpdateMeshVertices { bytes, .. }
            | Self::CreateBuffer { bytes, .. }
            | Self::UpdateBuffer { bytes, .. } => bytes.len(),
            Self::CreateTexture { image, .. } => image.pixels.len(),
            Self::CreateShader { shader, .. } => shader_bytes(shader),
            Self::CreateMaterial { spec, .. } => material_bytes(spec),
            Self::CreateTypedMaterial { spec, .. } => spec.parameter_bytes(),
            Self::SetMaterialParams { params, .. } => params.len(),
            Self::SetRendererProfile { .. } => size_of::<RendererProfile>(),
            Self::SetNodeInstances { instances, .. } => instances
                .as_ref()
                .map_or(0, |all| instance_bytes(all.len())),
            Self::SetNodeImmediates { immediates, .. } => {
                immediates.as_ref().map_or(0, ImmediateData::len)
            }
            Self::SetNodeLod { lod, .. } => lod
                .as_ref()
                .map_or(0, |lod| lod.levels.len() * size_of::<LodLevelSpec>()),
            _ => 0,
        };
        bytes as u64
    }

    /// Directly retained payload allocations for pressure diagnostics. The admission and
    /// upload budget continue to use the logical lengths from `payload_bytes`.
    pub(super) fn retained_payload_bytes(&self) -> usize {
        match self {
            Self::CreateMesh { mesh, .. } => {
                let indices = match &mesh.indices {
                    Some(Indices::U16(indices)) => vec_bytes(indices),
                    Some(Indices::U32(indices)) => vec_bytes(indices),
                    None => 0,
                };
                vec_bytes(&mesh.vertex_data) + vec_bytes(&mesh.layout.attributes) + indices
            }
            Self::UpdateMeshVertices { bytes, .. }
            | Self::CreateBuffer { bytes, .. }
            | Self::UpdateBuffer { bytes, .. } => vec_bytes(bytes),
            Self::CreateTexture { image, .. } => vec_bytes(&image.pixels),
            Self::CreateShader { shader, .. } => {
                let info = shader.info();
                shader_bytes(shader)
                    + info.name.capacity()
                    + info.vertex_entry.capacity()
                    + info.fragment_entry.as_ref().map_or(0, String::capacity)
                    + vec_bytes(&info.vertex_inputs)
                    + vec_bytes(&info.storage_bindings)
            }
            Self::CreateMaterial { spec, .. } => vec_bytes(&spec.params) + vec_bytes(&spec.buffers),
            Self::SetMaterialParams { params, .. } => vec_bytes(params),
            Self::SetRendererProfile { .. } => size_of::<RendererProfile>(),
            Self::SetNodeInstances { instances, .. } => instances.as_ref().map_or(0, vec_bytes),
            Self::SetNodeImmediates { immediates, .. } => {
                immediates.as_ref().map_or(0, ImmediateData::len)
            }
            Self::SetNodeLod { lod, .. } => lod.as_ref().map_or(0, |lod| vec_bytes(&lod.levels)),
            Self::SetFrameHooks(hooks) => hooks.as_ref().map_or(0, |hooks| size_of_val(&*hooks.0)),
            Self::DestroyMesh(_)
            | Self::DestroyTexture(_)
            | Self::DestroyBuffer(_)
            | Self::DestroyShader(_)
            | Self::CreateTypedMaterial { .. }
            | Self::SetMaterialColor { .. }
            | Self::DestroyMaterial(_)
            | Self::CreateNode { .. }
            | Self::SetNodeTransform { .. }
            | Self::SetNodeTint { .. }
            | Self::SetNodeVisible { .. }
            | Self::SetNodeCastsShadows { .. }
            | Self::SetNodeMaterial { .. }
            | Self::DestroyNode(_)
            | Self::SetCamera(_)
            | Self::SetDirectionalLight(_)
            | Self::SetAmbientLight(_)
            | Self::CreateLight { .. }
            | Self::SetLight { .. }
            | Self::DestroyLight(_)
            | Self::SetClearColor(_)
            | Self::SetAmbientOcclusion(_)
            | Self::SetLodBias(_)
            | Self::SetRenderSettings(_)
            | Self::SetUploadBudget(_)
            | Self::RequestFrame => 0,
        }
    }

    /// What the command takes up while it waits: its own size and its payload.
    pub(super) fn queued_bytes(&self) -> u64 {
        queued(self.payload_bytes() as usize)
    }
}

fn vec_bytes<T>(values: &Vec<T>) -> usize {
    values.capacity() * size_of::<T>()
}

/// The queued size of a command with `payload` bytes of payload.
pub(super) fn queued(payload: usize) -> u64 {
    (size_of::<SceneCommand>() + payload) as u64
}

pub(super) fn mesh_bytes(mesh: &MeshData) -> usize {
    let indices = match &mesh.indices {
        Some(Indices::U16(indices)) => indices.len() * 2,
        Some(Indices::U32(indices)) => indices.len() * 4,
        None => 0,
    };
    mesh.vertex_data.len() + indices
}

pub(super) fn shader_bytes(shader: &ValidatedShader) -> usize {
    shader.source().len() + shader.msl_fragment().map_or(0, str::len)
}

fn material_bytes(spec: &MaterialSpec) -> usize {
    spec.params.len() + spec.buffers.len() * size_of::<BufferId>()
}

pub(super) fn instance_bytes(count: usize) -> usize {
    count.saturating_mul(size_of::<InstanceTransform>())
}

/// Frame hooks on their way to the render thread, where every call to them is made.
pub struct SceneHooks(pub Box<dyn FrameHooks + Send>);

impl std::fmt::Debug for SceneHooks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SceneHooks").finish_non_exhaustive()
    }
}
