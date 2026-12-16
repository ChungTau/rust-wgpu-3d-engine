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

/// The cone of a spot light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpotCone {
    /// The direction the cone points in (from the light into the scene), in
    /// world space. Should be unit length; see [`LocalLight::spot`].
    pub direction: Vec3,
    /// Half-angle in radians inside which the light is at full strength.
    pub inner_angle: f32,
    /// Half-angle in radians outside which the light is dark. The light
    /// fades between the two angles.
    pub outer_angle: f32,
}

/// A light at a point in the scene: a point light, shining in every
/// direction, or a spot light, shining in a cone.
///
/// The light falls off with the inverse square of the distance, so
/// `intensity` is its strength at distance 1, in the units of
/// [`DirectionalLight::intensity`]. A positive `range` also fades it
/// smoothly to zero at that distance (the window
/// `clamp(1 - (d / range)^4, 0, 1)^2` recommended for glTF's
/// `KHR_lights_punctual`), which bounds the space the light can reach; a
/// `range` of 0 means unbounded.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalLight {
    /// World-space position.
    pub position: Vec3,
    /// Linear colour of the light.
    pub color: Color,
    /// Intensity multiplier applied to `color`, at distance 1.
    pub intensity: f32,
    /// Distance at which the light has faded to zero; 0 for unbounded.
    pub range: f32,
    /// The cone of a spot light; `None` for a point light.
    pub spot: Option<SpotCone>,
    /// Whether the light casts shadows (false by default; see
    /// [`LocalLight::with_shadows`]). The renderer needs a local shadow map
    /// size for them.
    pub shadows: bool,
}

/// The distance below which [`LocalLight::attenuation`] stops growing
/// (1 cm at one unit per metre), so surfaces at the light do not blow up.
pub const LOCAL_LIGHT_MIN_DISTANCE: f32 = 0.01;

impl LocalLight {
    /// A point light of unbounded range.
    pub fn point(position: Vec3, color: Color, intensity: f32) -> Self {
        Self {
            position,
            color,
            intensity,
            range: 0.0,
            spot: None,
            shadows: false,
        }
    }

    /// A spot light of unbounded range pointing in `direction` (normalised;
    /// a zero direction is replaced by straight down). The angles are
    /// half-angles in radians, clamped to `0 <= inner <= outer <= π/2`.
    pub fn spot(
        position: Vec3,
        direction: Vec3,
        color: Color,
        intensity: f32,
        inner_angle: f32,
        outer_angle: f32,
    ) -> Self {
        let outer = outer_angle.clamp(0.0, std::f32::consts::FRAC_PI_2);
        Self {
            position,
            color,
            intensity,
            range: 0.0,
            spot: Some(SpotCone {
                direction: direction.try_normalize().unwrap_or(Vec3::NEG_Y),
                inner_angle: inner_angle.clamp(0.0, outer),
                outer_angle: outer,
            }),
            shadows: false,
        }
    }

    /// Returns the light with `shadows` set.
    #[must_use]
    pub fn with_shadows(mut self, shadows: bool) -> Self {
        self.shadows = shadows;
        self
    }

    /// Returns the light with `range` set (negative values mean 0).
    #[must_use]
    pub fn with_range(mut self, range: f32) -> Self {
        self.range = range.max(0.0);
        self
    }

    /// `color.rgb * intensity`.
    #[inline]
    pub fn scaled_color(&self) -> Vec3 {
        self.color.rgb_vec3() * self.intensity
    }

    /// Whether every field is finite (lights that are not are ignored by
    /// the renderer).
    pub fn is_finite(&self) -> bool {
        let spot = self.spot.is_none_or(|c| {
            c.direction.is_finite() && c.inner_angle.is_finite() && c.outer_angle.is_finite()
        });
        self.position.is_finite()
            && self.color.rgb_vec3().is_finite()
            && self.intensity.is_finite()
            && self.range.is_finite()
            && spot
    }

    /// Distance falloff at `distance`: the inverse square, clamped at
    /// [`LOCAL_LIGHT_MIN_DISTANCE`], times the range window.
    pub fn attenuation(&self, distance: f32) -> f32 {
        let d = distance.max(LOCAL_LIGHT_MIN_DISTANCE);
        let window = if self.range > 0.0 {
            let x = (distance / self.range).powi(4);
            (1.0 - x).clamp(0.0, 1.0).powi(2)
        } else {
            1.0
        };
        window / (d * d)
    }

    /// The spot cone's `(scale, offset)`: the cone factor is
    /// `clamp(cos θ × scale + offset, 0, 1)²`, where θ is the angle from
    /// the cone's axis. `(0, 1)` for point lights.
    pub fn cone_scale_offset(&self) -> (f32, f32) {
        match self.spot {
            None => (0.0, 1.0),
            Some(cone) => {
                let cos_outer = cone.outer_angle.cos();
                let cos_inner = cone.inner_angle.cos();
                let scale = 1.0 / (cos_inner - cos_outer).max(1e-3);
                (scale, -cos_outer * scale)
            }
        }
    }

    /// The spot cone's factor for a surface at `point` (1 for point lights).
    pub fn cone_factor(&self, point: Vec3) -> f32 {
        let Some(cone) = self.spot else {
            return 1.0;
        };
        let (scale, offset) = self.cone_scale_offset();
        let to_point = (point - self.position).normalize_or_zero();
        let cos = cone.direction.dot(to_point);
        (cos * scale + offset).clamp(0.0, 1.0).powi(2)
    }

    /// `scaled_color × attenuation × cone_factor` at `point`: the light
    /// reaching a surface there, before the `N·L` term.
    pub fn radiance_at(&self, point: Vec3) -> Vec3 {
        self.scaled_color()
            * self.attenuation(point.distance(self.position))
            * self.cone_factor(point)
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

    #[test]
    fn local_lights_fall_off_and_fade() {
        let p = LocalLight::point(Vec3::ZERO, Color::WHITE, 4.0);
        assert_f32(p.attenuation(1.0), 1.0, EPS);
        assert_f32(p.attenuation(2.0), 0.25, EPS);
        assert_f32(p.attenuation(0.0), 1.0 / (0.01 * 0.01), 1.0);
        assert_vec3(p.radiance_at(Vec3::new(0.0, 2.0, 0.0)), Vec3::ONE, EPS);
        assert_eq!(p.cone_scale_offset(), (0.0, 1.0));
        let r = p.with_range(2.0);
        assert_f32(r.attenuation(2.0), 0.0, EPS);
        assert_f32(r.attenuation(3.0), 0.0, EPS);
        // Close to the light the window is ~1.
        assert_f32(
            r.attenuation(0.5),
            (1.0 - 0.0625_f32 * 0.0625).powi(2) / 0.25,
            EPS,
        );
        assert_eq!(p.with_range(-1.0).range, 0.0);
    }

    #[test]
    fn spot_cones_fade_between_their_angles() {
        let s = LocalLight::spot(
            Vec3::ZERO,
            Vec3::new(0.0, -2.0, 0.0),
            Color::WHITE,
            1.0,
            0.2,
            0.4,
        );
        let cone = s.spot.unwrap();
        assert_vec3(cone.direction, Vec3::NEG_Y, EPS);
        let at = |angle: f32| s.cone_factor(Vec3::new(angle.sin(), -angle.cos(), 0.0));
        assert_f32(at(0.0), 1.0, EPS);
        assert_f32(at(0.2), 1.0, 1e-4);
        assert_f32(at(0.4), 0.0, 1e-4);
        assert_f32(at(1.0), 0.0, EPS);
        let mid = at(0.3);
        assert!(mid > 0.0 && mid < 1.0, "{mid}");
        // Angles are clamped into order.
        let c = LocalLight::spot(Vec3::ZERO, Vec3::ZERO, Color::WHITE, 1.0, 1.0, 0.5)
            .spot
            .unwrap();
        assert_eq!((c.inner_angle, c.outer_angle), (0.5, 0.5));
        assert_vec3(c.direction, Vec3::NEG_Y, EPS);
        assert!(s.is_finite());
        assert!(!LocalLight::point(Vec3::NAN, Color::WHITE, 1.0).is_finite());
    }

    /// The falloff is URP's (Unity 6000.7, URP `RealtimeLights.hlsl`
    /// `DistanceAttenuation` with the default inverse-squared falloff, and
    /// `UniversalRenderPipelineCore.cs`, which sets
    /// `lightAttenuation.x = 1 / range²`), transcribed literally here. The GPU
    /// tests tie the shaders to [`LocalLight::attenuation`], so this ties the
    /// engine's lighting to URP's.
    #[test]
    fn attenuation_matches_urp() {
        fn urp(distance: f32, range: f32) -> f32 {
            let distance_sqr = distance * distance;
            let light_atten = 1.0 / distance_sqr; // rcp(distanceSqr)
            let one_over_range_sqr = 1.0 / (range * range).max(0.0001);
            let factor = distance_sqr * one_over_range_sqr;
            let smooth = (1.0 - factor * factor).clamp(0.0, 1.0); // saturate
            light_atten * smooth * smooth
        }
        for range in [0.5_f32, 1.0, 6.5, 14.0, 100.0] {
            let light = LocalLight::point(Vec3::ZERO, Color::WHITE, 1.0).with_range(range);
            for step in 1..=120 {
                let x = step as f32 / 100.0; // distance / range, 0.01 ..= 1.2
                let d = x * range;
                if d < LOCAL_LIGHT_MIN_DISTANCE {
                    // The one difference: URP does not clamp below 1 cm.
                    continue;
                }
                let (engine, reference) = (light.attenuation(d), urp(d, range));
                if x >= 1.0 {
                    assert_eq!(engine, 0.0, "range {range}, d/range {x}");
                    assert_eq!(reference, 0.0, "range {range}, d/range {x}");
                } else {
                    // Same polynomial; only the f32 rounding differs. Close
                    // to the range `1 - x` cancels, so there the window (the
                    // attenuation times d²) is held to an absolute 1e-7.
                    let err = (engine - reference).abs();
                    assert!(
                        err < 1e-5 * reference || err * d * d < 1e-7,
                        "range {range}, d/range {x}: engine {engine}, URP {reference}"
                    );
                }
            }
        }
    }

    /// The spot cone is URP's: `UniversalRenderPipelineCore.cs` sets
    /// `spotAttenuation = (invAngleRange, -cosOuter × invAngleRange)` with
    /// `invAngleRange = 1 / max(0.001, cosInner - cosOuter)`, and
    /// `AngleAttenuation` returns `saturate(SdotL × x + y)²` as
    /// [`LocalLight::cone_factor`] does. Unity's spot angles are full angles,
    /// the engine's half-angles.
    #[test]
    fn cone_scale_offset_matches_urp() {
        fn urp(spot_angle_deg: f32, inner_spot_angle_deg: f32) -> (f32, f32) {
            let cos_outer = (spot_angle_deg.to_radians() * 0.5).cos();
            let cos_inner = (inner_spot_angle_deg.to_radians() * 0.5).cos();
            let inv_angle_range = 1.0 / (cos_inner - cos_outer).max(0.001);
            (inv_angle_range, -cos_outer * inv_angle_range)
        }
        for (inner, outer) in [
            (0.35_f32, 0.6_f32),
            (0.2, 0.4),
            (0.0, 1.2),
            (0.5, 0.5),
            (0.7, 0.701),
        ] {
            let s = LocalLight::spot(Vec3::ZERO, Vec3::NEG_Y, Color::WHITE, 1.0, inner, outer);
            let (scale, offset) = s.cone_scale_offset();
            let (x, y) = urp(outer.to_degrees() * 2.0, inner.to_degrees() * 2.0);
            assert!(
                (scale - x).abs() <= 1e-4 * x,
                "({inner}, {outer}): scale {scale}, URP {x}"
            );
            assert!(
                (offset - y).abs() <= 1e-4 * x,
                "({inner}, {outer}): offset {offset}, URP {y}"
            );
        }
    }
}
