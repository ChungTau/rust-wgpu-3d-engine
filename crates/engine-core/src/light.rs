//! Plain-data light descriptions.
//!
//! These types carry no behaviour beyond small helpers; the renderer decides
//! how to shade with them.

use glam::Vec3;

use crate::color::Color;

/// A light infinitely far away, shining in a single direction (sunlight).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionalLight {
    /// The direction the light *travels* in (from the light towards the
    /// scene), in world space. Should be unit length; see
    /// [`DirectionalLight::new`].
    pub direction: Vec3,
    /// Linear colour of the light.
    pub color: Color,
    /// Intensity multiplier applied to `color`.
    pub intensity: f32,
}

impl Default for DirectionalLight {
    /// White light of intensity 1 shining down and slightly away from the
    /// default camera, so lit faces of objects at the origin face the viewer.
    fn default() -> Self {
        Self::new(Vec3::new(-0.4, -1.0, -0.6), Color::WHITE, 1.0)
    }
}

impl DirectionalLight {
    /// Creates a directional light, normalising `direction`. A zero
    /// direction is replaced by straight down (−Y).
    pub fn new(direction: Vec3, color: Color, intensity: f32) -> Self {
        Self {
            direction: direction.try_normalize().unwrap_or(Vec3::NEG_Y),
            color,
            intensity,
        }
    }

    /// The unit vector pointing from a surface *towards* the light (the `L`
    /// vector of shading equations).
    #[inline]
    pub fn direction_to_light(&self) -> Vec3 {
        -self.direction.normalize_or_zero()
    }

    /// `color.rgb * intensity`.
    #[inline]
    pub fn scaled_color(&self) -> Vec3 {
        self.color.rgb_vec3() * self.intensity
    }
}

/// Uniform ambient light applied to every surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmbientLight {
    /// Linear colour of the light.
    pub color: Color,
    /// Intensity multiplier applied to `color`.
    pub intensity: f32,
}

impl Default for AmbientLight {
    /// Dim white ambient light (intensity 0.1).
    fn default() -> Self {
        Self {
            color: Color::WHITE,
            intensity: 0.1,
        }
    }
}

impl AmbientLight {
    /// Creates an ambient light.
    #[inline]
    pub const fn new(color: Color, intensity: f32) -> Self {
        Self { color, intensity }
    }

    /// `color.rgb * intensity`.
    #[inline]
    pub fn scaled_color(&self) -> Vec3 {
        self.color.rgb_vec3() * self.intensity
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::*;

    #[test]
    fn defaults_are_sensible() {
        let sun = DirectionalLight::default();
        assert_f32(sun.direction.length(), 1.0, EPS);
        assert!(sun.direction.y < 0.0, "default light shines downwards");
        // Faces pointing towards the default camera (+Z) are lit.
        assert!(Vec3::Z.dot(sun.direction_to_light()) > 0.0);
        assert_eq!(sun.color, Color::WHITE);
        assert_eq!(sun.intensity, 1.0);
        let ambient = AmbientLight::default();
        assert!(ambient.intensity > 0.0 && ambient.intensity < 1.0);
    }

    #[test]
    fn new_normalizes_direction() {
        let l = DirectionalLight::new(Vec3::new(0.0, -10.0, 0.0), Color::RED, 2.0);
        assert_vec3(l.direction, Vec3::NEG_Y, EPS);
        assert_vec3(l.direction_to_light(), Vec3::Y, EPS);
        assert_vec3(l.scaled_color(), Vec3::new(2.0, 0.0, 0.0), EPS);
        assert_vec3(
            DirectionalLight::new(Vec3::ZERO, Color::WHITE, 1.0).direction,
            Vec3::NEG_Y,
            EPS,
        );
        let a = AmbientLight::new(Color::GRAY, 0.5);
        assert_vec3(a.scaled_color(), Vec3::splat(0.25), EPS);
    }
}
