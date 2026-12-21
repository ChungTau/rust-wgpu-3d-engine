//! The scene's camera, lights, clear colour, exposure and shadow settings.

use engine_core::{AmbientLight, Camera, Color, DirectionalLight, SkyGradient};

use super::Scene;
use crate::handle::TextureHandle;

/// Glow around bright parts of the image ("bloom").
///
/// Needs high dynamic range: it applies only while
/// [`RenderSettings::tone_mapping`](crate::RenderSettings::tone_mapping) is
/// not [`ToneMapping::None`](crate::ToneMapping::None). Before tone mapping,
/// the renderer takes the part of each pixel's colour (times the scene's
/// exposure) above `threshold`, blurs it at several scales and adds
/// `intensity` times the result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bloom {
    /// Fraction of the bright part that is added back, blurred: 0 adds
    /// nothing, 1 adds as much light as was above the threshold.
    pub intensity: f32,
    /// Brightness (the largest channel, after exposure) where bloom starts.
    pub threshold: f32,
    /// Width of the soft transition below `threshold`, 0 for a hard cut.
    pub knee: f32,
    /// Scale of the blur filter between levels, 0.25 to 4.
    pub radius: f32,
}

impl Default for Bloom {
    /// Intensity 0.1, threshold 1, knee 0.5, radius 1.
    fn default() -> Self {
        Self {
            intensity: 0.1,
            threshold: 1.0,
            knee: 0.5,
            radius: 1.0,
        }
    }
}

impl Bloom {
    pub(crate) fn is_valid(&self) -> bool {
        [self.intensity, self.threshold, self.knee]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
            && (0.25..=4.0).contains(&self.radius)
    }
}

/// Screen-space ambient occlusion: darkens the ambient and environment
/// light where nearby surfaces block it (creases, contact with the ground,
/// the inside of corners). Direct light from the directional and local
/// lights is not affected.
///
/// Needs a depth buffer
/// ([`RenderSettings::depth_format`](crate::RenderSettings::depth_format)).
/// The occlusion is computed from the depth of the depth prepass, which runs
/// for it whether or not
/// [`RenderSettings::depth_prepass`](crate::RenderSettings::depth_prepass)
/// is set, so only nodes that take part in the prepass (built-in shader,
/// opaque, no alpha cutoff) cast occlusion; it is applied to the surface the
/// prepass saw at each pixel, by the standard and PBR shaders and by custom
/// shaders that call `screen_ambient_occlusion` from the prelude.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmbientOcclusion {
    /// World-space distance within which surfaces occlude each other.
    pub radius: f32,
    /// Strength: 0 turns the effect off, 1 is the reference strength, up to
    /// 4.
    pub intensity: f32,
    /// World-space distance a surface must rise above the tangent plane
    /// before it occludes, against self-occlusion of flat and curved
    /// surfaces.
    pub bias: f32,
}

impl Default for AmbientOcclusion {
    /// Radius 0.5, intensity 1, bias 0.02.
    fn default() -> Self {
        Self {
            radius: 0.5,
            intensity: 1.0,
            bias: 0.02,
        }
    }
}

impl AmbientOcclusion {
    fn is_valid(&self) -> bool {
        self.radius.is_finite()
            && self.radius > 0.0
            && (0.0..=4.0).contains(&self.intensity)
            && self.bias.is_finite()
            && self.bias >= 0.0
    }
}

/// Where an [`Environment`]'s light comes from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EnvironmentSource {
    /// A scene texture holding an equirectangular image of linear radiance
    /// (see [`engine_core::environment`] for the mapping). Use
    /// [`PixelFormat::Rgba16Float`](engine_core::PixelFormat::Rgba16Float)
    /// for high dynamic range; sRGB textures are decoded. Add it with
    /// mipmaps: they are used to filter it into the environment cube.
    Equirect(TextureHandle),
    /// A procedural sky.
    Gradient(SkyGradient),
}

/// Image-based lighting and a skybox from one source.
///
/// The renderer turns the source into a cube map, filters it for glossy
/// reflections and projects its diffuse light onto spherical harmonics. The
/// standard and PBR shaders add the environment's diffuse light (and PBR its
/// specular reflections) to the ambient light; with `skybox`, the
/// environment is drawn where no geometry covers the view. The work is done
/// again only when the environment or its texture changes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Environment {
    /// The light's source.
    pub source: EnvironmentSource,
    /// Multiplies the source's radiance, for lighting and skybox alike.
    pub intensity: f32,
    /// Whether to draw the environment behind the scene, instead of the
    /// clear colour.
    pub skybox: bool,
    /// Face size of the environment cube in texels, 16 to 2048: the
    /// skybox's resolution. Memory is about `cube_size² × 64` bytes. The
    /// glossy reflections use a smaller cube of at most 128.
    pub cube_size: u32,
}

impl Environment {
    /// `source` at intensity 1 with a skybox and a 256 cube.
    pub fn new(source: EnvironmentSource) -> Self {
        Self {
            source,
            intensity: 1.0,
            skybox: true,
            cube_size: 256,
        }
    }

    fn is_valid(&self) -> bool {
        self.intensity.is_finite()
            && self.intensity >= 0.0
            && (16..=2048).contains(&self.cube_size)
            && match &self.source {
                EnvironmentSource::Equirect(_) => true,
                EnvironmentSource::Gradient(sky) => sky.is_valid(),
            }
    }
}

/// How the directional light's shadows are fitted and biased. Shadows are
/// drawn only when
/// [`RenderSettings::shadow_map_size`](crate::RenderSettings::shadow_map_size)
/// is not 0.
///
/// The part of the camera's view nearer than `distance` is cut into
/// `cascades` slices by depth, near slices shorter than far ones, and each
/// slice gets a layer of the shadow map: a square around a sphere holding
/// the slice, seen along the light. Near surfaces thus get finer texels
/// than far ones. Casters up to twice the radius of the whole distance's
/// sphere further towards the light still cast. The biases are in texels of
/// each cascade, so they scale with the area it covers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowSettings {
    /// Farthest distance from the camera, along its view direction, at
    /// which surfaces receive shadows (also limited by the camera's far
    /// plane). Smaller distances give sharper shadows.
    pub distance: f32,
    /// Number of cascades, 1 to [`MAX_SHADOW_CASCADES`](crate::MAX_SHADOW_CASCADES).
    /// Each is a layer of the shadow map, so memory and shadow-pass work grow
    /// with it.
    pub cascades: u32,
    /// Where the cascades split, from 0 (even lengths) to 1 (lengths growing
    /// geometrically from the camera's near plane).
    pub split_lambda: f32,
    /// Fraction of each cascade, at its far end, blended into the next one
    /// to hide the seam (0 to 0.5).
    pub cascade_blend: f32,
    /// Depth bias, in texels of depth: removes self-shadowing ("acne") on
    /// lit surfaces. Too large detaches shadows from their casters.
    pub depth_bias: f32,
    /// Offset of the shadow lookup along the surface normal, in texels:
    /// removes acne on surfaces at grazing angles to the light.
    pub normal_bias: f32,
}

impl Default for ShadowSettings {
    /// Distance 20, 3 cascades, split lambda 0.75, blend 0.1, depth bias 1
    /// texel, normal bias 1.5 texels.
    fn default() -> Self {
        Self {
            distance: 20.0,
            cascades: 3,
            split_lambda: 0.75,
            cascade_blend: 0.1,
            depth_bias: 1.0,
            normal_bias: 1.5,
        }
    }
}

impl ShadowSettings {
    pub(crate) fn is_valid(&self) -> bool {
        self.distance.is_finite()
            && self.distance > 0.0
            && (1..=crate::MAX_SHADOW_CASCADES as u32).contains(&self.cascades)
            && (0.0..=1.0).contains(&self.split_lambda)
            && (0.0..=0.5).contains(&self.cascade_blend)
            && self.depth_bias.is_finite()
            && self.depth_bias >= 0.0
            && self.normal_bias.is_finite()
            && self.normal_bias >= 0.0
    }
}

impl Scene {
    /// The camera.
    #[inline]
    pub fn camera(&self) -> &Camera {
        &self.camera
    }

    /// Mutable camera. Always marks the scene changed (bumps the
    /// revision), whether or not the caller changes anything; prefer
    /// [`Scene::set_camera`] in code that runs every tick.
    pub fn camera_mut(&mut self) -> &mut Camera {
        self.bump();
        &mut self.camera
    }

    /// Replaces the camera. Returns whether it changed.
    pub fn set_camera(&mut self, camera: Camera) -> bool {
        if self.camera == camera {
            return false;
        }
        self.camera = camera;
        self.bump();
        true
    }

    /// The ambient light.
    #[inline]
    pub fn ambient(&self) -> &AmbientLight {
        &self.ambient
    }

    /// Replaces the ambient light. Returns whether it changed.
    pub fn set_ambient(&mut self, ambient: AmbientLight) -> bool {
        if self.ambient == ambient {
            return false;
        }
        self.ambient = ambient;
        self.bump();
        true
    }

    /// The directional light.
    #[inline]
    pub fn directional(&self) -> &DirectionalLight {
        &self.directional
    }

    /// Replaces the directional light. Returns whether it changed.
    pub fn set_directional(&mut self, light: DirectionalLight) -> bool {
        if self.directional == light {
            return false;
        }
        self.directional = light;
        self.bump();
        true
    }

    /// The colour the target is cleared to (linear).
    #[inline]
    pub fn clear_color(&self) -> Color {
        self.clear_color
    }

    /// Sets the clear colour (linear). Returns whether it changed.
    pub fn set_clear_color(&mut self, color: Color) -> bool {
        if self.clear_color == color {
            return false;
        }
        self.clear_color = color;
        self.bump();
        true
    }

    /// The exposure: the factor linear scene colours are multiplied by
    /// before tone mapping. 1 by default. It has an effect only when
    /// [`RenderSettings::tone_mapping`](crate::RenderSettings::tone_mapping)
    /// is on.
    #[inline]
    pub fn exposure(&self) -> f32 {
        self.exposure
    }

    /// Sets the exposure (see [`Scene::exposure`]); photographic stops are
    /// `2f32.powf(ev)`. Returns whether it changed. A negative or non-finite
    /// value is ignored (returns `false`).
    pub fn set_exposure(&mut self, exposure: f32) -> bool {
        if !exposure.is_finite() || exposure < 0.0 || self.exposure == exposure {
            return false;
        }
        self.exposure = exposure;
        self.bump();
        true
    }

    /// Divides the distances that select levels of detail
    /// ([`Lod`](crate::Lod)): above 1 keeps finer levels farther away, below
    /// 1 switches to coarser ones sooner. 1 by default.
    #[inline]
    pub fn lod_bias(&self) -> f32 {
        self.lod_bias
    }

    /// Sets the level-of-detail bias (see [`Scene::lod_bias`]). Returns
    /// whether it changed; a value that is not positive and finite is
    /// ignored.
    pub fn set_lod_bias(&mut self, bias: f32) -> bool {
        if !bias.is_finite() || bias <= 0.0 || self.lod_bias == bias {
            return false;
        }
        self.lod_bias = bias;
        self.bump();
        true
    }

    /// The bloom, if any (none by default).
    #[inline]
    pub fn bloom(&self) -> Option<&Bloom> {
        self.bloom.as_ref()
    }

    /// Replaces the bloom (`None` turns it off). Returns whether it changed;
    /// a bloom with a negative or non-finite value or a radius outside
    /// 0.25..=4 is ignored.
    pub fn set_bloom(&mut self, bloom: Option<Bloom>) -> bool {
        if bloom.is_some_and(|b| !b.is_valid()) || self.bloom == bloom {
            return false;
        }
        self.bloom = bloom;
        self.bump();
        true
    }

    /// The ambient occlusion, if any (none by default).
    #[inline]
    pub fn ambient_occlusion(&self) -> Option<&AmbientOcclusion> {
        self.ambient_occlusion.as_ref()
    }

    /// Replaces the ambient occlusion (`None` turns it off). Returns whether
    /// it changed; one with a radius that is not positive and finite, an
    /// intensity outside 0..=4 or a negative or non-finite bias is ignored.
    pub fn set_ambient_occlusion(&mut self, occlusion: Option<AmbientOcclusion>) -> bool {
        if occlusion.is_some_and(|o| !o.is_valid()) || self.ambient_occlusion == occlusion {
            return false;
        }
        self.ambient_occlusion = occlusion;
        self.bump();
        true
    }

    /// The environment, if any.
    #[inline]
    pub fn environment(&self) -> Option<&Environment> {
        self.environment.as_ref()
    }

    /// Replaces the environment (`None` removes it). Returns whether it
    /// changed. An environment with a negative or non-finite intensity, a
    /// cube size outside 16..=2048, an invalid gradient or a texture the
    /// scene does not hold is ignored. If its texture is removed later, the
    /// scene is drawn without an environment.
    pub fn set_environment(&mut self, environment: Option<Environment>) -> bool {
        if let Some(e) = &environment {
            let texture_ok = match e.source {
                EnvironmentSource::Equirect(t) => self.texture_info(t).is_some(),
                EnvironmentSource::Gradient(_) => true,
            };
            if !e.is_valid() || !texture_ok {
                return false;
            }
        }
        if self.environment == environment {
            return false;
        }
        let source_changed = self.environment.map(|e| e.source) != environment.map(|e| e.source);
        self.environment = environment;
        if source_changed {
            self.bump_resource();
        } else {
            self.bump();
        }
        true
    }

    /// The shadow settings.
    #[inline]
    pub fn shadows(&self) -> &ShadowSettings {
        &self.shadows
    }

    /// Replaces the shadow settings. Returns whether they changed; settings
    /// with a non-finite or negative field, or a distance of 0, are ignored.
    pub fn set_shadows(&mut self, shadows: ShadowSettings) -> bool {
        if !shadows.is_valid() || self.shadows == shadows {
            return false;
        }
        self.shadows = shadows;
        self.bump();
        true
    }
}
