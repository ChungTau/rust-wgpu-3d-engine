//! The scene's camera, lights, clear colour, exposure and shadow settings.

use engine_core::{AmbientLight, Camera, Color, DirectionalLight};

use super::Scene;

/// How the directional light's shadows are fitted and biased. Shadows are
/// drawn only when
/// [`RenderSettings::shadow_map_size`](crate::RenderSettings::shadow_map_size)
/// is not 0.
///
/// The shadow map covers a sphere around the part of the camera's view
/// nearer than `distance`, seen along the light. Casters up to twice that
/// sphere's radius further towards the light still cast into it. The
/// biases are in shadow-map texels, so they scale with the area covered.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowSettings {
    /// Farthest distance from the camera at which surfaces receive shadows
    /// (also limited by the camera's far plane). Smaller distances give
    /// sharper shadows.
    pub distance: f32,
    /// Depth bias, in texels of depth: removes self-shadowing ("acne") on
    /// lit surfaces. Too large detaches shadows from their casters.
    pub depth_bias: f32,
    /// Offset of the shadow lookup along the surface normal, in texels:
    /// removes acne on surfaces at grazing angles to the light.
    pub normal_bias: f32,
}

impl Default for ShadowSettings {
    /// Distance 20, depth bias 1 texel, normal bias 1.5 texels.
    fn default() -> Self {
        Self {
            distance: 20.0,
            depth_bias: 1.0,
            normal_bias: 1.5,
        }
    }
}

impl ShadowSettings {
    fn is_valid(&self) -> bool {
        self.distance.is_finite()
            && self.distance > 0.0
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
