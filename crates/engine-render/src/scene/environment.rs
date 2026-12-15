//! The scene's camera, lights, clear colour and exposure.

use engine_core::{AmbientLight, Camera, Color, DirectionalLight};

use super::Scene;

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
}
