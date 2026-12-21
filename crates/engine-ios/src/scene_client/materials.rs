//! Typed material creation before the client's texture IDs are resolved on the render thread.

use engine_core::Color;
use engine_render::{
    BlendMode, Material, PbrMaterial, PbrParams, RenderState, StandardParams, TextureHandle,
};

use super::{ShaderId, TextureId};

/// Built-in metallic-roughness material. Texture slots use the same order as
/// [`PbrMaterial`]. Linear colour factors may exceed one for HDR.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PbrMaterialSpec {
    /// Linear RGBA base colour.
    pub base_color: Color,
    /// Metallic factor in 0..=1.
    pub metallic: f32,
    /// Perceptual roughness in 0..=1.
    pub roughness: f32,
    /// Linear emissive RGB.
    pub emissive: Color,
    /// Finite scale of the tangent-space normal's X and Y.
    pub normal_scale: f32,
    /// Occlusion factor in 0..=1.
    pub occlusion_strength: f32,
    /// Optional strictly positive alpha-test cutoff, at most 1. Requires opaque blending.
    pub alpha_cutoff: Option<f32>,
    /// Base colour, metallic-roughness, normal and occlusion texture IDs.
    pub textures: [Option<TextureId>; 4],
    /// Fixed-function state.
    pub render_state: RenderState,
}

impl PbrMaterialSpec {
    /// An opaque dielectric with roughness 0.5.
    pub fn new(base_color: Color) -> Self {
        let pbr = PbrMaterial::new(base_color);
        Self {
            base_color,
            metallic: pbr.metallic,
            roughness: pbr.roughness,
            emissive: pbr.emissive,
            normal_scale: pbr.normal_scale,
            occlusion_strength: pbr.occlusion_strength,
            alpha_cutoff: None,
            textures: [None; 4],
            render_state: RenderState::default(),
        }
    }
}

/// Built-in Standard material with an opaque alpha test. The cutoff affects colour
/// and shadow casters using the same base colour, texture and tint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaskMaterialSpec {
    /// Linear RGBA base colour.
    pub base_color: Color,
    /// Strictly positive alpha-test cutoff, at most 1.
    pub alpha_cutoff: f32,
    /// Base colour texture. Omit it to use colour and tint alone.
    pub texture: Option<TextureId>,
    /// Fixed-function state. Blending must remain opaque.
    pub render_state: RenderState,
}

impl MaskMaterialSpec {
    /// An opaque Standard material masked at `alpha_cutoff`.
    pub fn new(base_color: Color, alpha_cutoff: f32) -> Self {
        Self {
            base_color,
            alpha_cutoff,
            texture: None,
            render_state: RenderState::default(),
        }
    }
}

/// Canonical built-in material parameters carried by the ordered scene inbox.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TypedMaterialSpec {
    /// Standard with an opaque alpha test.
    Mask(MaskMaterialSpec),
    /// Metallic-roughness PBR.
    Pbr(PbrMaterialSpec),
}

pub(super) fn valid_color(color: Color) -> bool {
    let [r, g, b, a] = color.to_array();
    [r, g, b].into_iter().all(|c| c.is_finite() && c >= 0.0) && (0.0..=1.0).contains(&a)
}

impl TypedMaterialSpec {
    pub(super) fn shader(self) -> ShaderId {
        match self {
            Self::Mask(_) => ShaderId::STANDARD,
            Self::Pbr(_) => ShaderId::PBR,
        }
    }

    pub(super) fn textures(self) -> [Option<TextureId>; 4] {
        match self {
            Self::Mask(spec) => [spec.texture, None, None, None],
            Self::Pbr(spec) => spec.textures,
        }
    }

    pub(super) fn parameter_bytes(self) -> usize {
        match self {
            Self::Mask(_) => size_of::<StandardParams>(),
            Self::Pbr(_) => size_of::<PbrParams>(),
        }
    }

    pub(super) fn validate(self) -> Result<(), &'static str> {
        match self {
            Self::Mask(spec) => {
                validate_shape(spec.base_color, Some(spec.alpha_cutoff), spec.render_state)
            }
            Self::Pbr(spec) => {
                validate_shape(spec.base_color, spec.alpha_cutoff, spec.render_state)?;
                if !valid_color(spec.emissive)
                    || !spec.normal_scale.is_finite()
                    || [spec.metallic, spec.roughness, spec.occlusion_strength]
                        .into_iter()
                        .any(|factor| !(0.0..=1.0).contains(&factor))
                {
                    return Err("invalid PBR factors");
                }
                Ok(())
            }
        }
    }

    pub(super) fn material(
        self,
        find_texture: impl Fn(TextureId) -> Option<TextureHandle>,
    ) -> Result<Material, &'static str> {
        self.validate()?;
        let texture = |id: Option<TextureId>| {
            id.map(|id| find_texture(id).ok_or("no such texture"))
                .transpose()
        };
        match self {
            Self::Mask(spec) => {
                let mut material = Material::lit(spec.base_color)
                    .with_render_state(spec.render_state)
                    .with_alpha_cutoff(spec.alpha_cutoff);
                material.textures[0] = texture(spec.texture)?;
                Ok(material)
            }
            Self::Pbr(spec) => {
                let [base, metallic_roughness, normal, occlusion] = spec.textures;
                let material = PbrMaterial {
                    base_color: spec.base_color,
                    emissive: spec.emissive,
                    metallic: spec.metallic,
                    roughness: spec.roughness,
                    normal_scale: spec.normal_scale,
                    occlusion_strength: spec.occlusion_strength,
                    alpha_cutoff: spec.alpha_cutoff.unwrap_or(0.0),
                    base_color_texture: texture(base)?,
                    metallic_roughness_texture: texture(metallic_roughness)?,
                    normal_texture: texture(normal)?,
                    occlusion_texture: texture(occlusion)?,
                };
                Ok(material
                    .into_material()
                    .with_render_state(spec.render_state))
            }
        }
    }
}

fn validate_shape(
    color: Color,
    cutoff: Option<f32>,
    render_state: RenderState,
) -> Result<(), &'static str> {
    if !valid_color(color) {
        return Err("invalid material colour");
    }
    if let Some(cutoff) = cutoff
        && (!(cutoff > 0.0 && cutoff <= 1.0) || render_state.blend != BlendMode::Opaque)
    {
        return Err("alpha masking requires opaque blending and a cutoff in (0, 1]");
    }
    if render_state.blend == BlendMode::Programmable {
        return Err("built-in materials do not provide a programmable blend shader");
    }
    Ok(())
}
