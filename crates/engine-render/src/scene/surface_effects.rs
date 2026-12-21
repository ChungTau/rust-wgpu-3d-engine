//! Opt-in effect requests; settings are independent of material parameter layout.

use std::collections::BTreeMap;

use engine_core::Color;

use super::Scene;
use crate::{MaterialHandle, Scoped};

/// Optional surface effects. The default uses the original material shaders.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SurfaceEffects {
    /// Geometric and normal-map variance filtering for PBR highlights.
    pub specular_aa: Option<SpecularAa>,
    /// Exponential height fog on built-in lit surfaces.
    pub height_fog: Option<HeightFog>,
}

/// Screen-space specular antialiasing parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpecularAa {
    /// Normal derivative variance scale in [0, 8].
    pub strength: f32,
    /// Maximum variance added to the GGX squared alpha, in [0, 1].
    pub max_variance: f32,
}

impl Default for SpecularAa {
    fn default() -> Self {
        Self {
            strength: 0.25,
            max_variance: 0.2,
        }
    }
}

/// Exponential density in world units, referenced to a horizontal plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeightFog {
    /// Linear in-scattered RGB. Alpha is ignored.
    pub color: Color,
    /// Density at the reference plane, in [0, 100].
    pub density: f32,
    /// Density falloff above the plane per world unit, in [0, 100].
    /// Zero produces homogeneous fog.
    pub falloff: f32,
    /// World-space Y coordinate of the density reference plane.
    pub reference_height: f32,
}

/// Source requested for light transmitted through thin glass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GlassRefraction {
    /// Composite the reflection over the sorted framebuffer using Fresnel.
    #[default]
    None,
    /// Sample the environment along the Snell-refracted direction.
    Environment,
    /// Request refraction of already-rendered opaque scene color.
    SceneColor,
}

/// Thin dielectric optical parameters, applied to a straight-alpha PBR material.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThinGlass {
    /// Index of refraction relative to air, in [1, 3].
    pub index_of_refraction: f32,
    /// Requested transmission path.
    pub refraction: GlassRefraction,
}

impl Default for ThinGlass {
    fn default() -> Self {
        Self {
            index_of_refraction: 1.5,
            refraction: GlassRefraction::None,
        }
    }
}

/// A surface effect request failed validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceEffectError {
    /// Invalid, nonfinite or out-of-range parameters.
    InvalidSettings,
    /// The material handle is stale or belongs to another scene.
    StaleMaterial,
    /// The bounded per-scene glass request table is full.
    GlassLimit,
}

impl std::fmt::Display for SurfaceEffectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let message = match self {
            Self::InvalidSettings => "invalid surface effect settings",
            Self::StaleMaterial => "stale or foreign surface effect material",
            Self::GlassLimit => "thin glass material limit exceeded",
        };
        f.write_str(message)
    }
}

impl std::error::Error for SurfaceEffectError {}

pub(crate) const MAX_GLASS: usize = 256;

#[derive(Default)]
pub(crate) struct SurfaceRequests {
    pub(crate) lighting: SurfaceEffects,
    pub(crate) glass: BTreeMap<MaterialHandle, ThinGlass>,
}

impl SurfaceRequests {
    pub(crate) fn active(&self) -> bool {
        self.lighting != SurfaceEffects::default() || !self.glass.is_empty()
    }
}

impl Scene {
    /// Sets independent antialiasing and fog requests. Built-in PBR
    /// supports both. Built-in Standard supports fog, and sky/custom shaders
    /// keep their own shading.
    pub fn set_surface_effects(
        &mut self,
        settings: SurfaceEffects,
    ) -> Result<bool, SurfaceEffectError> {
        if settings.specular_aa.is_some_and(|aa| {
            !(0.0..=8.0).contains(&aa.strength) || !(0.0..=1.0).contains(&aa.max_variance)
        }) || settings.height_fog.is_some_and(|fog| {
            !(0.0..=100.0).contains(&fog.density)
                || !(0.0..=100.0).contains(&fog.falloff)
                || !(-1e8..=1e8).contains(&fog.reference_height)
                || [fog.color.r, fog.color.g, fog.color.b]
                    .into_iter()
                    .any(|c| !(0.0..=65504.0).contains(&c))
        }) {
            return Err(SurfaceEffectError::InvalidSettings);
        }
        if self.surface_effects() == settings {
            return Ok(false);
        }
        self.surface_effects
            .get_or_insert_with(Default::default)
            .lighting = settings;
        self.bump_resource();
        Ok(true)
    }

    /// The currently requested surface effects.
    pub fn surface_effects(&self) -> SurfaceEffects {
        self.surface_effects
            .as_ref()
            .map_or_else(Default::default, |requests| requests.lighting)
    }

    /// Sets or clears thin glass on an existing material. Use a built-in
    /// PBR material with depth testing and straight-alpha blending, e.g.
    /// a PBR base color with alpha below one. The material keeps its user
    /// params, texture slots, and ordinary blending and depth behavior.
    /// Inspect the renderer report for unsupported draw combinations.
    pub fn set_thin_glass(
        &mut self,
        material: Scoped<MaterialHandle>,
        settings: Option<ThinGlass>,
    ) -> Result<bool, SurfaceEffectError> {
        let handle = self
            .resolve(material)
            .map_err(|_| SurfaceEffectError::StaleMaterial)?;
        self.material(handle)
            .ok_or(SurfaceEffectError::StaleMaterial)?;
        if settings.is_some_and(|glass| !(1.0..=3.0).contains(&glass.index_of_refraction)) {
            return Err(SurfaceEffectError::InvalidSettings);
        }
        if self.thin_glass(handle) == settings {
            return Ok(false);
        }
        let requests = self.surface_effects.get_or_insert_with(Default::default);
        if let Some(glass) = settings {
            if !requests.glass.contains_key(&handle) && requests.glass.len() >= MAX_GLASS {
                return Err(SurfaceEffectError::GlassLimit);
            }
            requests.glass.insert(handle, glass);
        } else {
            requests.glass.remove(&handle);
        }
        self.bump_resource();
        Ok(true)
    }

    /// The glass request for a material from this scene.
    pub fn thin_glass(&self, material: MaterialHandle) -> Option<ThinGlass> {
        self.surface_effects.as_ref()?.glass.get(&material).copied()
    }

    pub(crate) fn has_surface_effects(&self) -> bool {
        self.surface_effects
            .as_ref()
            .is_some_and(|requests| requests.active())
    }

    pub(crate) fn wants_glass_probes(&self) -> bool {
        self.surface_effects.as_ref().is_some_and(|requests| {
            requests.glass.keys().any(|&handle| {
                self.material(handle).is_some_and(|material| {
                    material.shader == crate::ShaderHandle::PBR
                        && material.render_state.blend == crate::BlendMode::AlphaBlend
                        && material.render_state.depth_test
                        && material.raw_bind_group.is_none()
                        && material.buffers.is_empty()
                        && self.cooked_material(handle).is_none()
                })
            })
        }) && self
            .baked_lighting_asset()
            .is_some_and(|asset| !asset.data().probes.is_empty())
    }
}
