//! What a caller describes: [`MaterialSpec`], a material by resource ids, [`LodSpec`], a node's
//! levels of detail by mesh ids, and [`ScenePainterConfig`], the settings of a scene drawn
//! through the host.
use engine_core::Color;
use engine_render::shader::MATERIAL_TEXTURE_SLOTS;
use engine_render::{
    Material, RenderSettings, RenderState, ResourceRetention, ShaderHandle, StandardParams,
    DEFAULT_LOD_HYSTERESIS,
};

#[cfg(doc)]
use super::SceneClient;
use super::{BufferId, MeshId, ShaderId, TextureId};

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

/// One coarser level of detail of a node, as the client describes it: a mesh by id, used from a
/// camera distance on. See [`LodLevel`](engine_render::LodLevel).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LodLevelSpec {
    /// The mesh drawn at this level: a live mesh of the same client, any vertex layout.
    pub mesh: MeshId,
    /// Distance from the camera, in world units, from which this level is used.
    pub distance: f32,
}

impl LodLevelSpec {
    /// The level drawing `mesh` from `distance` on.
    pub fn new(mesh: MeshId, distance: f32) -> Self {
        Self { mesh, distance }
    }
}

/// A node's levels of detail, as the client describes them: meshes by id. The render thread
/// turns it into a [`Lod`](engine_render::Lod), which describes how a level is chosen.
#[derive(Clone, Debug, PartialEq)]
pub struct LodSpec {
    /// The levels after the node's own mesh, by strictly increasing, positive distance.
    pub levels: Vec<LodLevelSpec>,
    /// The distance from which the node is hidden, beyond the last level's; `None` never hides
    /// it.
    pub cull_distance: Option<f32>,
    /// How much closer than a boundary the node must come to return to a finer level, as a
    /// fraction of the boundary (clamped to 0..=0.5; NaN is 0).
    pub hysteresis: f32,
}

impl LodSpec {
    /// The levels, without a cull distance, with [`DEFAULT_LOD_HYSTERESIS`].
    pub fn new(levels: Vec<LodLevelSpec>) -> Self {
        Self {
            levels,
            cull_distance: None,
            hysteresis: DEFAULT_LOD_HYSTERESIS,
        }
    }

    /// Hides the node from `distance` on.
    #[must_use]
    pub fn with_cull_distance(mut self, distance: f32) -> Self {
        self.cull_distance = Some(distance);
        self
    }

    /// Sets the hysteresis fraction.
    #[must_use]
    pub fn with_hysteresis(mut self, hysteresis: f32) -> Self {
        self.hysteresis = hysteresis;
        self
    }
}

/// The settings of a scene drawn through the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ScenePainterConfig {
    /// The renderer's settings at the first frame: MSAA, depth, and the optional passes
    /// (depth prepass, occlusion culling, tiled lighting, order-independent transparency).
    /// [`SceneClient::set_render_settings`] changes them later.
    pub render: RenderSettings,
    /// Whether mesh and texture bytes are kept after their upload (so that a new device after a
    /// loss can be given them again).
    pub retention: ResourceRetention,
}
