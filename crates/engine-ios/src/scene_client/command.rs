//! [`SceneCommand`]: one change to a scene, as it crosses the channel from the client to the
//! inbox.
use engine_core::glam::Mat4;
use engine_core::{AmbientLight, Camera, Color, DirectionalLight, ImageData, LocalLight, MeshData};
use engine_render::shader::ValidatedShader;
use engine_render::{
    AmbientOcclusion, FrameHooks, ImmediateData, InstanceTransform, MeshUsage, RenderSettings,
    TextureOptions,
};

use super::{
    BufferId, LightId, LodSpec, MaterialId, MaterialSpec, MeshId, NodeId, ShaderId, TextureId,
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
    /// Changes nothing; asks for one more frame.
    RequestFrame,
    /// Replaces the frame hooks of the painter that draws the scene; `None` removes them. The
    /// hooks replaced are dropped on the render thread.
    SetFrameHooks(Option<SceneHooks>),
}

/// Frame hooks on their way to the render thread, where every call to them is made.
pub struct SceneHooks(pub Box<dyn FrameHooks + Send>);

impl std::fmt::Debug for SceneHooks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SceneHooks").finish_non_exhaustive()
    }
}
