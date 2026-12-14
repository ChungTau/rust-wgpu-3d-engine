//! What a caller describes: [`MaterialSpec`], a material by resource ids, and
//! [`ScenePainterConfig`], the settings of a scene drawn through the host.
use engine_core::Color;
use engine_render::shader::MATERIAL_TEXTURE_SLOTS;
use engine_render::{
    Material, RenderSettings, RenderState, ResourceRetention, ShaderHandle, StandardParams,
};

#[cfg(doc)]
use super::SceneClient;
use super::{BufferId, ShaderId, TextureId};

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

/// The settings of a scene drawn through the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ScenePainterConfig {
    /// MSAA and depth.
    pub render: RenderSettings,
    /// Whether mesh and texture bytes are kept after their upload (so that a new device after a
    /// loss can be given them again).
    pub retention: ResourceRetention,
}
