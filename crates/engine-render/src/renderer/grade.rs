//! Display-linear colour grading using an ordinary validated scene texture.

use engine_core::PixelFormat;

use super::mirrors::{Mirrors, TextureMirror, lookup};
use crate::handle::{Scoped, TextureHandle};
use crate::scene::Scene;

const MAX_LUT_EDGE: u32 = 32;

/// Why a requested scene texture could not become a colour-grading LUT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ColorGradeError {
    /// The handle belongs to another scene or has been removed.
    StaleTexture,
    /// Expected an N²-by-N texture with one mip and N from 2 to 32.
    InvalidShape,
    /// Expected linear RGBA8 or RGBA16Float.
    InvalidFormat,
    /// Float texels must be finite and each component must be in 0..=1.
    InvalidTexels,
    /// The CPU texels needed to validate this revision were released.
    PixelsUnavailable,
}

impl std::fmt::Display for ColorGradeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::StaleTexture => "the LUT texture is stale or belongs to a different scene",
            Self::InvalidShape => {
                "the LUT must be a one-mip N² by N strip with an edge from 2 to 32"
            }
            Self::InvalidFormat => "the LUT must be linear RGBA8 or RGBA16Float",
            Self::InvalidTexels => "the LUT contains a non-finite or out-of-range component",
            Self::PixelsUnavailable => "the CPU copies of the LUT texels were released",
        })
    }
}

impl std::error::Error for ColorGradeError {}

/// Colour grading decision in the renderer's last frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ColorGradeStatus {
    /// The scene did not request a LUT.
    #[default]
    Disabled,
    /// The tone mapper sampled the validated LUT.
    Applied,
    /// The renderer's tone mapping is disabled.
    ToneMappingDisabled,
    /// Application hooks own the final transform.
    CustomOutput,
    /// The device cannot filter the LUT or bind the additional texture.
    UnsupportedDevice,
    /// The requested texture was removed or has no available GPU copy.
    TextureUnavailable,
    /// The texture changed and needs to be validated again.
    TextureChanged,
}

/// Applied grading and its logical scene texture cost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColorGradeReport {
    /// Why the LUT was applied or bypassed.
    pub status: ColorGradeStatus,
    /// Logical bytes sampled, already included in scene texture accounting.
    pub texture_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GradeBinding {
    pub(crate) texture: TextureHandle,
    revision: u64,
}

impl Scene {
    /// Applies a validated LUT to the built-in tone mapper, or clears grading.
    ///
    /// Supply a linear N²-by-N strip with no mipmaps. Each horizontal tile
    /// is one blue slice, laid out in increasing blue order. Red increases
    /// across each tile and green increases down its rows. The RGBA8 or
    /// RGBA16Float texels hold display-linear RGB in 0..=1. LUT alpha is
    /// ignored. Output alpha comes from the scene colour.
    ///
    /// Updating the texture invalidates the validated revision. Call this
    /// method again with the handle to validate its replacement texels.
    pub fn set_color_grade_lut(
        &mut self,
        texture: Option<Scoped<TextureHandle>>,
    ) -> Result<bool, ColorGradeError> {
        let Some(texture) = texture else {
            let changed = self.color_grade.take().is_some();
            if changed {
                self.mark_changed();
            }
            return Ok(changed);
        };
        let texture = self
            .resolve(texture)
            .map_err(|_| ColorGradeError::StaleTexture)?;
        let entry = self
            .textures
            .get(texture.index(), texture.generation())
            .ok_or(ColorGradeError::StaleTexture)?;
        let binding = GradeBinding {
            texture,
            revision: entry.revision,
        };
        if self.color_grade == Some(binding) {
            return Ok(false);
        }
        let info = entry.info;
        if !(2..=MAX_LUT_EDGE).contains(&info.height)
            || info.width != info.height * info.height
            || info.mip_level_count != 1
        {
            return Err(ColorGradeError::InvalidShape);
        }
        match info.format {
            PixelFormat::Rgba8Unorm => {}
            PixelFormat::Rgba16Float => {
                let pixels = self
                    .texture(texture)
                    .ok_or(ColorGradeError::PixelsUnavailable)?;
                if !pixels.pixels.as_chunks::<2>().0.iter().all(|&bytes| {
                    let value = engine_core::half::f16_bits_to_f32(u16::from_le_bytes(bytes));
                    (0.0..=1.0).contains(&value)
                }) {
                    return Err(ColorGradeError::InvalidTexels);
                }
            }
            _ => return Err(ColorGradeError::InvalidFormat),
        }
        self.color_grade = Some(binding);
        self.mark_changed();
        Ok(true)
    }

    /// Currently requested LUT. A removed or updated texture remains
    /// requested until the caller clears or revalidates the selection.
    pub fn color_grade_lut(&self) -> Option<Scoped<TextureHandle>> {
        self.color_grade.map(|binding| self.scoped(binding.texture))
    }

    /// Sets linear HDR exposure in photographic stops relative to unity.
    ///
    /// The built-in tone mapper applies it before the rendering curve.
    /// Finite values from −16 to +16 are accepted, with +1 doubling exposure.
    /// Returns whether exposure changed.
    pub fn set_exposure_stops(&mut self, stops: f32) -> bool {
        (-16.0..=16.0).contains(&stops) && self.set_exposure(stops.exp2())
    }
}

pub(super) fn select(
    scene: &Scene,
    mirrors: &Mirrors,
    device: &wgpu::Device,
    tone_mapping: bool,
    custom_output: bool,
) -> Result<TextureHandle, ColorGradeStatus> {
    let binding = scene.color_grade.ok_or(ColorGradeStatus::Disabled)?;
    if custom_output {
        return Err(ColorGradeStatus::CustomOutput);
    }
    if !tone_mapping {
        return Err(ColorGradeStatus::ToneMappingDisabled);
    }
    let texture = binding.texture;
    let entry = scene
        .textures
        .get(texture.index(), texture.generation())
        .ok_or(ColorGradeStatus::TextureUnavailable)?;
    if binding.revision != entry.revision {
        return Err(ColorGradeStatus::TextureChanged);
    }
    let limits = device.limits();
    let format = crate::texture::texture_format(entry.info.format);
    let capabilities = format.guaranteed_format_features(device.features());
    if limits.max_sampled_textures_per_shader_stage < 3
        || limits.max_bindings_per_bind_group < 5
        || entry.info.width > limits.max_texture_dimension_2d
        || !capabilities
            .flags
            .contains(wgpu::TextureFormatFeatureFlags::FILTERABLE)
    {
        return Err(ColorGradeStatus::UnsupportedDevice);
    }
    if texture_mirror(mirrors, texture).is_none_or(|texture| texture.revision != binding.revision) {
        return Err(ColorGradeStatus::TextureUnavailable);
    }
    Ok(texture)
}

pub(super) fn texture_mirror(mirrors: &Mirrors, handle: TextureHandle) -> Option<&TextureMirror> {
    lookup(
        &mirrors.textures,
        handle.index(),
        handle.generation(),
        |texture| texture.generation,
    )
}

impl super::Renderer {
    /// The latest grading decision, including any per-frame fallback.
    pub fn color_grade_report(&self) -> ColorGradeReport {
        self.color_grade_report
    }
}
