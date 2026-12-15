//! A platform-neutral orbit ("turntable") camera controller.
//!
//! [`OrbitController`] keeps a camera on a sphere around a target point. It is
//! driven purely by deltas — yaw/pitch angles, pixel offsets and zoom
//! factors — so any input source (mouse, touch, game pad, scripted
//! animation) can be mapped onto it by the application or platform layer.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use glam::{EulerRot, Quat, Vec2, Vec3};

use crate::bounds::{Aabb, BoundingSphere};
use crate::camera::{Camera, Projection};
use crate::coords::Viewport;

/// How far (in radians) the pitch is kept away from straight up / down, so
/// the view direction never becomes parallel to the world up axis.
pub const POLE_EPSILON: f32 = 1e-3;

/// The largest pitch magnitude the controller allows: just short of ±π/2.
pub const MAX_PITCH_LIMIT: f32 = FRAC_PI_2 - POLE_EPSILON;

/// An orbit camera controller.
///
/// The eye sits at `distance` from `target`, at the given `yaw` (rotation
/// about world +Y) and `pitch` (elevation). With `yaw = 0` and `pitch = 0`
/// the eye is on the +Z side of the target looking down −Z; positive yaw
/// moves the eye towards +X and positive pitch moves it above the target
/// (looking down).
///
/// All fields are public; the clamping methods ([`OrbitController::orbit`],
/// [`OrbitController::zoom`], …) enforce the limits, and
/// [`OrbitController::clamp`] re-applies them after direct field edits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitController {
    /// The point the camera orbits around and looks at.
    pub target: Vec3,
    /// Distance from the target to the eye.
    pub distance: f32,
    /// Rotation about world +Y in radians, kept in (−π, π].
    pub yaw: f32,
    /// Elevation in radians; positive looks down at the target.
    pub pitch: f32,
    /// Smallest allowed distance (> 0).
    pub min_distance: f32,
    /// Largest allowed distance.
    pub max_distance: f32,
    /// Smallest allowed pitch (clamped to at least −[`MAX_PITCH_LIMIT`]).
    pub min_pitch: f32,
    /// Largest allowed pitch (clamped to at most [`MAX_PITCH_LIMIT`]).
    pub max_pitch: f32,
}

impl Default for OrbitController {
    /// Target at the origin, distance 5, slightly elevated, distance limits
    /// 0.01..10 000 and the full pitch range.
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            distance: 5.0,
            yaw: 0.0,
            pitch: 0.3,
            min_distance: 0.01,
            max_distance: 10_000.0,
            min_pitch: -MAX_PITCH_LIMIT,
            max_pitch: MAX_PITCH_LIMIT,
        }
    }
}

impl OrbitController {
    /// Creates a controller orbiting `target` at `distance` with default
    /// limits, zero yaw and zero pitch.
    pub fn new(target: Vec3, distance: f32) -> Self {
        let mut controller = Self {
            target,
            distance,
            yaw: 0.0,
            pitch: 0.0,
            ..Self::default()
        };
        controller.clamp();
        controller
    }

    /// Re-applies all limits (after editing fields directly). Non-finite
    /// values are reset to safe defaults.
    pub fn clamp(&mut self) {
        let max_pitch = self.max_pitch.min(MAX_PITCH_LIMIT);
        let min_pitch = self.min_pitch.max(-MAX_PITCH_LIMIT).min(max_pitch);
        if !self.pitch.is_finite() {
            self.pitch = 0.0;
        }
        self.pitch = self.pitch.clamp(min_pitch, max_pitch);
        if !self.yaw.is_finite() {
            self.yaw = 0.0;
        }
        self.yaw = wrap_angle(self.yaw);
        let min_distance = self.min_distance.max(f32::MIN_POSITIVE);
        let max_distance = self.max_distance.max(min_distance);
        if !self.distance.is_finite() {
            self.distance = max_distance.min(5.0_f32.max(min_distance));
        }
        self.distance = self.distance.clamp(min_distance, max_distance);
    }

    /// Rotates around the target by the given yaw and pitch deltas
    /// (radians). Pitch is clamped to `[min_pitch, max_pitch]`, never
    /// reaching the poles; yaw wraps around.
    pub fn orbit(&mut self, delta_yaw: f32, delta_pitch: f32) {
        if delta_yaw.is_finite() {
            self.yaw += delta_yaw;
        }
        if delta_pitch.is_finite() {
            self.pitch += delta_pitch;
        }
        self.clamp();
    }

    /// Pans the target within the camera plane by a screen-space drag of
    /// `delta_screen` pixels (x right, y down).
    ///
    /// The motion is scaled so that a world point at the target's depth
    /// moves exactly `delta_screen` pixels on screen — content follows the
    /// pointer. `viewport` and `projection` must be the ones used for
    /// rendering.
    pub fn pan(&mut self, delta_screen: Vec2, viewport: &Viewport, projection: &Projection) {
        if !delta_screen.is_finite() || viewport.height <= 0.0 {
            return;
        }
        let units_per_pixel = projection.visible_height_at(self.distance) / viewport.height;
        if !units_per_pixel.is_finite() {
            return;
        }
        let rotation = self.rotation();
        let right = rotation * Vec3::X;
        let up = rotation * Vec3::Y;
        self.target += (up * delta_screen.y - right * delta_screen.x) * units_per_pixel;
    }

    /// Zooms by a multiplicative `factor`: the distance is divided by
    /// `factor` (so `factor > 1` moves closer, like a pinch-out gesture
    /// scale) and clamped. Non-positive or non-finite factors are ignored.
    ///
    /// This only changes the distance, which has no visual effect on an
    /// orthographic camera; use [`OrbitController::zoom_camera`] to zoom
    /// orthographic cameras.
    pub fn zoom(&mut self, factor: f32) {
        if factor > 0.0 && factor.is_finite() {
            self.distance /= factor;
            self.clamp();
        }
    }

    /// Zooms a camera of either projection type and applies the controller
    /// to it.
    ///
    /// * Perspective: same as [`OrbitController::zoom`].
    /// * Orthographic: divides the projection's `height` by `factor`,
    ///   clamped to `[min_distance, max_distance]`; the distance is unchanged.
    pub fn zoom_camera(&mut self, camera: &mut Camera, factor: f32) {
        match &mut camera.projection {
            Projection::Perspective { .. } => self.zoom(factor),
            Projection::Orthographic { height, .. } => {
                if factor > 0.0 && factor.is_finite() {
                    let min = self.min_distance.max(f32::MIN_POSITIVE);
                    *height = (*height / factor).clamp(min, self.max_distance.max(min));
                }
            }
        }
        self.apply(camera);
    }

    /// The camera orientation implied by `yaw` and `pitch`.
    #[inline]
    pub fn rotation(&self) -> Quat {
        Quat::from_euler(EulerRot::YXZ, self.yaw, -self.pitch, 0.0)
    }

    /// The eye (camera) position.
    #[inline]
    pub fn eye(&self) -> Vec3 {
        let (sin_yaw, cos_yaw) = self.yaw.sin_cos();
        let (sin_pitch, cos_pitch) = self.pitch.sin_cos();
        self.target + Vec3::new(sin_yaw * cos_pitch, sin_pitch, cos_yaw * cos_pitch) * self.distance
    }

    /// Writes the controller state into `camera.transform` (translation and
    /// rotation; scale is left untouched). The projection is not modified.
    pub fn apply(&self, camera: &mut Camera) {
        camera.transform.translation = self.eye();
        camera.transform.rotation = self.rotation();
    }

    /// Re-targets the controller so `sphere` fits entirely inside the view,
    /// keeping yaw and pitch.
    ///
    /// * Perspective: the distance is chosen so the sphere touches the
    ///   narrower of the vertical and horizontal fields of view, and is never
    ///   less than `near + radius`, so the sphere lies behind the near plane.
    /// * Orthographic: the projection `height` is set so the sphere fits
    ///   both vertically and horizontally, and the distance is set so the
    ///   sphere lies in front of the near plane.
    ///
    /// `aspect` is the viewport aspect ratio (width / height). The distance
    /// is still clamped to `[min_distance, max_distance]`, which can prevent
    /// a fit. Frame the far plane yourself if the bounds exceed it.
    pub fn frame_sphere(
        &mut self,
        sphere: &BoundingSphere,
        projection: &mut Projection,
        aspect: f32,
    ) {
        let radius = sphere.radius.max(f32::EPSILON);
        let aspect = if aspect > 0.0 && aspect.is_finite() {
            aspect
        } else {
            1.0
        };
        self.target = sphere.center;
        match projection {
            Projection::Perspective { fov_y, near, .. } => {
                let tan_half_v = (*fov_y * 0.5).tan();
                let half_h = (tan_half_v * aspect).atan();
                let half = (*fov_y * 0.5).min(half_h).clamp(1e-4, PI * 0.5 - 1e-4);
                self.distance = (radius / half.sin()).max(near.max(0.0) + radius);
            }
            Projection::Orthographic { height, near, .. } => {
                *height = 2.0 * radius * (1.0 / aspect).max(1.0);
                self.distance = 2.0 * radius + near.max(0.0);
            }
        }
        self.clamp();
    }

    /// Like [`OrbitController::frame_sphere`], using the bounding sphere of
    /// `aabb`. Does nothing for an empty box.
    pub fn frame_aabb(&mut self, aabb: &Aabb, projection: &mut Projection, aspect: f32) {
        if !aabb.is_empty() {
            self.frame_sphere(&aabb.bounding_sphere(), projection, aspect);
        }
    }
}

/// Wraps an angle into (−π, π].
fn wrap_angle(angle: f32) -> f32 {
    let wrapped = (angle + PI).rem_euclid(TAU) - PI;
    if wrapped <= -PI {
        wrapped + TAU
    } else {
        wrapped
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::*;

    fn viewport() -> Viewport {
        Viewport::from_size(1200.0, 800.0)
    }

    fn camera_for(c: &OrbitController, projection: Projection) -> Camera {
        let mut cam = Camera::new(projection);
        c.apply(&mut cam);
        cam
    }

    #[test]
    fn default_eye_and_orientation() {
        let c = OrbitController::new(Vec3::ZERO, 5.0);
        assert_vec3(c.eye(), Vec3::new(0.0, 0.0, 5.0), EPS);
        let cam = camera_for(&c, Projection::default());
        assert_vec3(cam.forward(), Vec3::NEG_Z, EPS);
        assert_vec3(cam.up(), Vec3::Y, EPS);
    }

    #[test]
    fn camera_always_looks_at_target() {
        let mut c = OrbitController::new(Vec3::new(1.0, 2.0, 3.0), 4.0);
        for (dy, dp) in [(0.5, 0.2), (2.0, -0.9), (-4.0, 1.4), (0.1, -3.0)] {
            c.orbit(dy, dp);
            let cam = camera_for(&c, Projection::default());
            assert_vec3(cam.forward(), (c.target - c.eye()).normalize(), 1e-5);
            assert_f32(c.eye().distance(c.target), 4.0, 1e-4);
            assert_f32(cam.right().y, 0.0, 1e-5);
        }
    }

    #[test]
    fn positive_yaw_and_pitch_directions() {
        let mut c = OrbitController::new(Vec3::ZERO, 1.0);
        c.orbit(0.3, 0.0);
        assert!(c.eye().x > 0.0);
        c.orbit(0.0, 0.3);
        assert!(c.eye().y > 0.0);
    }

    #[test]
    fn pitch_clamped_short_of_poles() {
        let mut c = OrbitController::new(Vec3::ZERO, 1.0);
        c.orbit(0.0, 10.0);
        assert_f32(c.pitch, MAX_PITCH_LIMIT, EPS);
        assert!(c.pitch < FRAC_PI_2);
        c.orbit(0.0, -20.0);
        assert_f32(c.pitch, -MAX_PITCH_LIMIT, EPS);
        // Custom limits are honoured, but never beyond the pole limit.
        c.min_pitch = -0.2;
        c.max_pitch = 5.0;
        c.orbit(0.0, 0.0);
        assert_f32(c.pitch, -0.2, EPS);
        c.orbit(0.0, 9.0);
        assert_f32(c.pitch, MAX_PITCH_LIMIT, EPS);
        // Still a valid orientation at the limit.
        let cam = camera_for(&c, Projection::default());
        assert!(cam.transform.rotation.is_finite());
        assert_vec3(cam.forward(), (c.target - c.eye()).normalize(), 1e-4);
    }

    #[test]
    fn yaw_wraps() {
        let mut c = OrbitController::new(Vec3::ZERO, 1.0);
        let eye = {
            c.orbit(1.0, 0.0);
            c.eye()
        };
        for _ in 0..10 {
            c.orbit(TAU, 0.0);
        }
        assert!(c.yaw > -PI && c.yaw <= PI);
        assert_vec3(c.eye(), eye, 1e-4);
        assert_f32(wrap_angle(PI), PI, EPS);
        assert_f32(wrap_angle(-PI), PI, EPS);
        assert_f32(wrap_angle(3.0 * PI + 0.5), -PI + 0.5, 1e-5);
    }

    #[test]
    fn non_finite_inputs_are_ignored() {
        let mut c = OrbitController::new(Vec3::ZERO, 2.0);
        let before = c;
        c.orbit(f32::NAN, f32::INFINITY);
        c.zoom(f32::NAN);
        c.zoom(0.0);
        c.zoom(-2.0);
        c.pan(
            Vec2::new(f32::NAN, 0.0),
            &viewport(),
            &Projection::default(),
        );
        assert_eq!(c, before);
    }

    #[test]
    fn zoom_is_multiplicative_and_clamped() {
        let mut c = OrbitController::new(Vec3::ZERO, 10.0);
        c.zoom(2.0);
        assert_f32(c.distance, 5.0, EPS);
        c.zoom(0.5);
        assert_f32(c.distance, 10.0, EPS);
        c.min_distance = 1.0;
        c.max_distance = 20.0;
        c.zoom(1000.0);
        assert_f32(c.distance, 1.0, EPS);
        c.zoom(1e-6);
        assert_f32(c.distance, 20.0, EPS);
    }

    #[test]
    fn zoom_camera_scales_ortho_height() {
        let mut c = OrbitController::new(Vec3::ZERO, 10.0);
        let mut cam = Camera::orthographic(8.0, 0.1, 100.0);
        c.zoom_camera(&mut cam, 2.0);
        match cam.projection {
            Projection::Orthographic { height, .. } => assert_f32(height, 4.0, EPS),
            Projection::Perspective { .. } => unreachable!(),
        }
        assert_f32(c.distance, 10.0, EPS);
        assert_vec3(cam.position(), c.eye(), EPS);

        let mut persp = Camera::default();
        c.zoom_camera(&mut persp, 2.0);
        assert_f32(c.distance, 5.0, EPS);
        assert_vec3(persp.position(), c.eye(), EPS);
    }

    #[test]
    fn pan_moves_target_point_exactly_by_pixels() {
        let vp = viewport();
        for projection in [
            Projection::Perspective {
                fov_y: 50f32.to_radians(),
                near: 0.1,
                far: 100.0,
            },
            Projection::Orthographic {
                height: 6.0,
                near: 0.1,
                far: 100.0,
            },
        ] {
            let mut c = OrbitController::new(Vec3::new(1.0, -2.0, 0.5), 7.0);
            c.orbit(0.7, 0.4);
            let point = c.target;
            let before = camera_for(&c, projection)
                .world_to_screen(point, &vp)
                .unwrap();
            let delta = Vec2::new(37.0, -12.5);
            c.pan(delta, &vp, &projection);
            let after = camera_for(&c, projection)
                .world_to_screen(point, &vp)
                .unwrap();
            assert_vec2(after.truncate() - before.truncate(), delta, 1e-2);
            // The new target is still centred and at the same depth.
            let centre = camera_for(&c, projection)
                .world_to_screen(c.target, &vp)
                .unwrap();
            assert_vec2(centre.truncate(), vp.size() * 0.5, 1e-2);
            assert_f32(after.z, before.z, 1e-5);
        }
    }

    fn assert_sphere_in_view(cam: &Camera, sphere: &BoundingSphere, aspect: f32) -> f32 {
        // Sample the sphere surface (Fibonacci lattice) and check every point
        // projects inside the NDC cube. Returns the largest |ndc| reached.
        let n = 2000;
        let golden = PI * (3.0 - 5f32.sqrt());
        let mut max_extent = 0.0_f32;
        for i in 0..n {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
            let r = (1.0 - y * y).sqrt();
            let theta = golden * i as f32;
            let dir = Vec3::new(r * theta.cos(), y, r * theta.sin());
            let p = sphere.center + dir * sphere.radius;
            let ndc = cam.world_to_ndc(p, aspect).expect("in front of camera");
            assert!(
                ndc.x.abs() <= 1.0 + 1e-4 && ndc.y.abs() <= 1.0 + 1e-4,
                "{ndc:?}"
            );
            assert!(ndc.z >= 0.0 && ndc.z <= 1.0, "{ndc:?}");
            max_extent = max_extent.max(ndc.x.abs()).max(ndc.y.abs());
        }
        max_extent
    }

    #[test]
    fn frame_sphere_fits_perspective() {
        let sphere = BoundingSphere::new(Vec3::new(3.0, -1.0, 2.0), 2.5);
        for aspect in [0.5, 1.0, 2.0] {
            let mut projection = Projection::Perspective {
                fov_y: 45f32.to_radians(),
                near: 0.01,
                far: 1000.0,
            };
            let mut c = OrbitController::default();
            c.orbit(0.8, 0.2);
            c.frame_sphere(&sphere, &mut projection, aspect);
            assert_eq!(c.target, sphere.center);
            let cam = camera_for(&c, projection);
            let extent = assert_sphere_in_view(&cam, &sphere, aspect);
            assert!(
                extent > 0.9,
                "framing should be reasonably tight, got {extent}"
            );
        }
    }

    #[test]
    fn frame_sphere_fits_orthographic() {
        let sphere = BoundingSphere::new(Vec3::new(-1.0, 4.0, 0.0), 3.0);
        for aspect in [0.5, 1.0, 2.0] {
            let mut projection = Projection::Orthographic {
                height: 1.0,
                near: 0.1,
                far: 1000.0,
            };
            let mut c = OrbitController::default();
            c.frame_sphere(&sphere, &mut projection, aspect);
            let cam = camera_for(&c, projection);
            let extent = assert_sphere_in_view(&cam, &sphere, aspect);
            assert!(extent > 0.99, "ortho framing should be tight, got {extent}");
        }
    }

    #[test]
    fn frame_aabb_uses_bounding_sphere() {
        let aabb = Aabb::new(Vec3::splat(-1.0), Vec3::new(1.0, 3.0, 1.0));
        let mut projection = Projection::default();
        let mut c = OrbitController::default();
        c.frame_aabb(&aabb, &mut projection, 1.5);
        assert_vec3(c.target, aabb.center(), EPS);
        let cam = camera_for(&c, projection);
        for corner in aabb.corners() {
            let ndc = cam.world_to_ndc(corner, 1.5).unwrap();
            assert!(ndc.x.abs() <= 1.0 && ndc.y.abs() <= 1.0);
        }
        // Empty boxes are ignored.
        let before = c;
        c.frame_aabb(&Aabb::EMPTY, &mut projection, 1.5);
        assert_eq!(c, before);
    }

    #[test]
    fn clamp_repairs_invalid_fields() {
        let mut c = OrbitController {
            distance: f32::NAN,
            pitch: f32::NAN,
            yaw: f32::INFINITY,
            ..OrbitController::default()
        };
        c.clamp();
        assert!(c.distance.is_finite() && c.distance > 0.0);
        assert_eq!(c.pitch, 0.0);
        assert_eq!(c.yaw, 0.0);
    }

    #[test]
    fn framing_keeps_the_sphere_behind_the_near_plane() {
        let sphere = BoundingSphere::new(Vec3::new(0.5, 0.0, -2.0), 0.1);
        let near = 1.0;
        let mut projection = Projection::Perspective {
            fov_y: 45f32.to_radians(),
            near,
            far: 100.0,
        };
        let mut c = OrbitController::default();
        c.frame_sphere(&sphere, &mut projection, 1.0);
        assert!(
            c.distance >= near + sphere.radius,
            "distance {} puts the sphere in front of the near plane",
            c.distance
        );
        let cam = camera_for(&c, projection);
        for direction in [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
        ] {
            let ndc = cam
                .world_to_ndc(sphere.center + direction * sphere.radius, 1.0)
                .expect("in front of the camera");
            assert!(ndc.z >= 0.0 && ndc.z <= 1.0, "{ndc:?}");
        }
    }
}
