//! Cameras and projections.
//!
//! A [`Camera`] is a [`Transform`] (where the camera is and where it looks;
//! it looks down its local −Z axis) plus a [`Projection`]. All matrices map
//! into wgpu clip space with depth 0..1; see [`coords`](crate::coords) for
//! the full list of conventions.

use std::f32::consts::FRAC_PI_3;

use glam::camera::rh::proj::directx as rh_zo;
use glam::{Mat4, Quat, Vec2, Vec3};

use crate::coords::Viewport;
use crate::ray::Ray;
use crate::transform::Transform;

/// A camera projection.
///
/// Both variants produce right-handed projection matrices with clip-space
/// depth 0 at the near plane and 1 at the far plane, and NDC y up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Projection {
    /// Perspective projection.
    Perspective {
        /// Vertical field of view in radians (0 < `fov_y` < π).
        fov_y: f32,
        /// Distance to the near clipping plane (> 0).
        near: f32,
        /// Distance to the far clipping plane (> `near`).
        far: f32,
    },
    /// Orthographic (parallel) projection.
    Orthographic {
        /// Vertical extent of the view volume in world units. The horizontal
        /// extent is `height * aspect`.
        height: f32,
        /// Distance to the near clipping plane (may be zero or negative).
        near: f32,
        /// Distance to the far clipping plane (> `near`).
        far: f32,
    },
}

impl Default for Projection {
    /// A 60° vertical field of view perspective with near 0.1 and far 1000.
    fn default() -> Self {
        Projection::Perspective {
            fov_y: FRAC_PI_3,
            near: 0.1,
            far: 1000.0,
        }
    }
}

impl Projection {
    /// The projection matrix for a viewport with the given aspect ratio
    /// (width / height).
    ///
    /// Uses glam's right-handed, depth-0..1, Y-up projections
    /// (`glam::camera::rh::proj::directx`, glam's WebGPU convention; the
    /// equivalent of the former `Mat4::perspective_rh` / `orthographic_rh`).
    pub fn matrix(&self, aspect: f32) -> Mat4 {
        match *self {
            Projection::Perspective { fov_y, near, far } => {
                rh_zo::perspective(fov_y, aspect, near, far)
            }
            Projection::Orthographic { height, near, far } => {
                let half_h = height * 0.5;
                let half_w = half_h * aspect;
                rh_zo::orthographic(-half_w, half_w, -half_h, half_h, near, far)
            }
        }
    }

    /// Distance to the near clipping plane.
    #[inline]
    pub fn near(&self) -> f32 {
        match *self {
            Projection::Perspective { near, .. } | Projection::Orthographic { near, .. } => near,
        }
    }

    /// Distance to the far clipping plane.
    #[inline]
    pub fn far(&self) -> f32 {
        match *self {
            Projection::Perspective { far, .. } | Projection::Orthographic { far, .. } => far,
        }
    }

    /// Returns `true` for [`Projection::Orthographic`].
    #[inline]
    pub fn is_orthographic(&self) -> bool {
        matches!(self, Projection::Orthographic { .. })
    }

    /// The vertical extent, in world units, of the visible region on a plane
    /// facing the camera at `distance` along the view direction. Constant for
    /// orthographic projections.
    #[inline]
    pub fn visible_height_at(&self, distance: f32) -> f32 {
        match *self {
            Projection::Perspective { fov_y, .. } => 2.0 * distance * (fov_y * 0.5).tan(),
            Projection::Orthographic { height, .. } => height,
        }
    }
}

/// A camera: a placement in the world plus a projection.
///
/// The camera looks down the local −Z axis of its [`Transform`] with +Y up.
/// The transform's scale is ignored by every camera computation.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Camera {
    /// Placement of the camera. Only translation and rotation are used.
    pub transform: Transform,
    /// The projection.
    pub projection: Projection,
}

impl Camera {
    /// Creates a camera at the origin with the given projection.
    #[inline]
    pub const fn new(projection: Projection) -> Self {
        Self {
            transform: Transform::IDENTITY,
            projection,
        }
    }

    /// Creates a perspective camera at the origin looking down −Z.
    #[inline]
    pub const fn perspective(fov_y: f32, near: f32, far: f32) -> Self {
        Self::new(Projection::Perspective { fov_y, near, far })
    }

    /// Creates an orthographic camera at the origin looking down −Z.
    /// `height` is the vertical extent of the view volume in world units.
    #[inline]
    pub const fn orthographic(height: f32, near: f32, far: f32) -> Self {
        Self::new(Projection::Orthographic { height, near, far })
    }

    /// Returns `self` with a different transform.
    #[inline]
    #[must_use]
    pub const fn with_transform(mut self, transform: Transform) -> Self {
        self.transform = transform;
        self
    }

    /// Places the camera at `eye` looking at `target`, with `up` as the
    /// approximate up direction. Degenerate inputs never produce NaNs (see
    /// [`Transform::looking_at`]). The transform's scale is preserved.
    pub fn look_at(&mut self, eye: Vec3, target: Vec3, up: Vec3) {
        self.transform.translation = eye;
        self.transform.look_at(target, up);
    }

    /// Returns `self` placed at `eye` looking at `target`; see
    /// [`Camera::look_at`].
    #[must_use]
    pub fn looking_at(mut self, eye: Vec3, target: Vec3, up: Vec3) -> Self {
        self.look_at(eye, target, up);
        self
    }

    /// The camera position in world space.
    #[inline]
    pub fn position(&self) -> Vec3 {
        self.transform.translation
    }

    /// The direction the camera looks in (world space, unit length).
    #[inline]
    pub fn forward(&self) -> Vec3 {
        self.transform.forward()
    }

    /// The camera's right direction (world space, unit length).
    #[inline]
    pub fn right(&self) -> Vec3 {
        self.transform.right()
    }

    /// The camera's up direction (world space, unit length).
    #[inline]
    pub fn up(&self) -> Vec3 {
        self.transform.up()
    }

    /// The view matrix (world → view space), the inverse of the camera's
    /// rotation and translation.
    #[inline]
    pub fn view_matrix(&self) -> Mat4 {
        let inv_rotation: Quat = self.transform.rotation.conjugate();
        Mat4::from_quat(inv_rotation) * Mat4::from_translation(-self.transform.translation)
    }

    /// The projection matrix (view → clip space) for the given aspect ratio.
    #[inline]
    pub fn projection_matrix(&self, aspect: f32) -> Mat4 {
        self.projection.matrix(aspect)
    }

    /// `projection_matrix(aspect) * view_matrix()` (world → clip space).
    #[inline]
    pub fn view_projection(&self, aspect: f32) -> Mat4 {
        self.projection_matrix(aspect) * self.view_matrix()
    }

    /// Projects a world-space point to normalised device coordinates
    /// (x right, y up in −1..1, z depth in 0..1 between near and far).
    ///
    /// Returns `None` if clip-space `w <= 0`: with a perspective projection,
    /// a point on or behind the camera plane. Points outside the frustum but
    /// in front of the camera still return `Some` with coordinates outside
    /// the NDC range. With an orthographic projection `w` is always 1, so
    /// every point projects, also one behind the camera: test `z` against
    /// 0..1 to know whether it lies between the near and far planes.
    pub fn world_to_ndc(&self, point: Vec3, aspect: f32) -> Option<Vec3> {
        let clip = self.view_projection(aspect) * point.extend(1.0);
        if clip.w > 0.0 {
            Some(clip.truncate() / clip.w)
        } else {
            None
        }
    }

    /// Projects a world-space point to screen space: `x`, `y` in pixels
    /// (origin top-left, y down) and `z` the depth in 0..1.
    ///
    /// Returns `None` when [`Camera::world_to_ndc`] does: with a perspective
    /// projection, for a point on or behind the camera plane. With an
    /// orthographic projection every point projects; test `z` against 0..1.
    pub fn world_to_screen(&self, point: Vec3, viewport: &Viewport) -> Option<Vec3> {
        self.world_to_ndc(point, viewport.aspect())
            .map(|ndc| viewport.ndc_to_screen3(ndc))
    }

    /// Unprojects a screen-space position (pixels, origin top-left) at the
    /// given depth (0 = near plane, 1 = far plane) back to world space.
    /// Inverse of [`Camera::world_to_screen`].
    pub fn screen_to_world(&self, screen: Vec2, depth: f32, viewport: &Viewport) -> Vec3 {
        let ndc = viewport.screen_to_ndc(screen).extend(depth);
        let inverse = self.view_projection(viewport.aspect()).inverse();
        inverse.project_point3(ndc)
    }

    /// The world-space ray through a screen-space position (pixels, origin
    /// top-left), for picking.
    ///
    /// * Perspective: the ray starts at the camera position and passes
    ///   through the pixel; its direction varies across the screen.
    /// * Orthographic: the ray starts on the near plane and its direction is
    ///   always the camera's forward direction; its origin varies across the
    ///   screen.
    ///
    /// The direction is unit length, so hit distances are world units.
    pub fn screen_to_ray(&self, screen: Vec2, viewport: &Viewport) -> Ray {
        let ndc = viewport.screen_to_ndc(screen);
        let aspect = viewport.aspect();
        let rotation = self.transform.rotation;
        match self.projection {
            Projection::Perspective { fov_y, .. } => {
                let tan_half = (fov_y * 0.5).tan();
                let dir_view = Vec3::new(ndc.x * tan_half * aspect, ndc.y * tan_half, -1.0);
                Ray::new(self.position(), rotation * dir_view)
            }
            Projection::Orthographic { height, near, .. } => {
                let half_h = height * 0.5;
                let origin_view = Vec3::new(ndc.x * half_h * aspect, ndc.y * half_h, -near);
                Ray::new(self.position() + rotation * origin_view, self.forward())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::*;

    fn persp() -> Camera {
        Camera::perspective(60f32.to_radians(), 0.5, 50.0).looking_at(
            Vec3::new(3.0, 4.0, 10.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::Y,
        )
    }

    fn ortho() -> Camera {
        Camera::orthographic(8.0, 0.5, 50.0).looking_at(
            Vec3::new(-2.0, 6.0, 9.0),
            Vec3::new(1.0, 0.0, -1.0),
            Vec3::Y,
        )
    }

    fn viewport() -> Viewport {
        Viewport::new(10.0, 20.0, 1280.0, 720.0)
    }

    #[test]
    fn default_projection() {
        let p = Projection::default();
        assert_f32(p.near(), 0.1, EPS);
        assert_f32(p.far(), 1000.0, EPS);
        assert!(!p.is_orthographic());
        assert!(
            Projection::Orthographic {
                height: 1.0,
                near: 0.0,
                far: 1.0
            }
            .is_orthographic()
        );
    }

    #[test]
    fn view_matrix_is_inverse_of_placement() {
        let cam = persp();
        assert_mat4(cam.view_matrix(), cam.transform.to_matrix().inverse(), 1e-5);
        // Scale is ignored.
        let mut scaled = cam;
        scaled.transform.scale = Vec3::splat(3.0);
        assert_mat4(scaled.view_matrix(), cam.view_matrix(), EPS);
    }

    #[test]
    fn default_camera_conventions() {
        // Camera at origin looking down -Z, +Y up, +X right.
        let cam = Camera::perspective(90f32.to_radians(), 1.0, 10.0);
        let ahead = cam.world_to_ndc(Vec3::new(0.0, 0.0, -5.0), 1.0).unwrap();
        assert_vec2(ahead.truncate(), Vec2::ZERO, EPS);
        assert!(ahead.z > 0.0 && ahead.z < 1.0);
        assert!(cam.world_to_ndc(Vec3::new(1.0, 0.0, -5.0), 1.0).unwrap().x > 0.0);
        assert!(cam.world_to_ndc(Vec3::new(0.0, 1.0, -5.0), 1.0).unwrap().y > 0.0);
        // Screen y grows downwards.
        let vp = Viewport::from_size(100.0, 100.0);
        assert!(
            cam.world_to_screen(Vec3::new(0.0, 1.0, -5.0), &vp)
                .unwrap()
                .y
                < 50.0
        );
        // Behind the camera.
        assert!(cam.world_to_ndc(Vec3::new(0.0, 0.0, 5.0), 1.0).is_none());
        assert!(cam.world_to_ndc(Vec3::ZERO, 1.0).is_none());
    }

    #[test]
    fn near_and_far_map_to_zero_and_one() {
        for cam in [
            Camera::perspective(1.0, 0.5, 20.0),
            Camera::orthographic(4.0, 0.5, 20.0),
        ] {
            let near = cam.world_to_ndc(Vec3::new(0.0, 0.0, -0.5), 1.5).unwrap();
            let far = cam.world_to_ndc(Vec3::new(0.0, 0.0, -20.0), 1.5).unwrap();
            assert_f32(near.z, 0.0, 1e-6);
            assert_f32(far.z, 1.0, 1e-5);
        }
    }

    #[test]
    fn ccw_world_triangle_facing_camera_is_ccw_in_ndc() {
        let cam = persp();
        // Triangle facing the camera: its normal points towards the eye.
        let to_eye = -cam.forward();
        let right = cam.right();
        let up = cam.up();
        let c = Vec3::new(0.0, 1.0, 0.0);
        let (a, b, d) = (c - right - up, c + right - up, c + up);
        assert!((b - a).cross(d - a).dot(to_eye) > 0.0);
        let pa = cam.world_to_ndc(a, 1.0).unwrap().truncate();
        let pb = cam.world_to_ndc(b, 1.0).unwrap().truncate();
        let pd = cam.world_to_ndc(d, 1.0).unwrap().truncate();
        assert!((pb - pa).perp_dot(pd - pa) > 0.0, "CCW in NDC (y up)");
    }

    #[test]
    fn screen_centre_ray_is_forward() {
        let vp = viewport();
        let centre = Vec2::new(vp.x + vp.width * 0.5, vp.y + vp.height * 0.5);
        for cam in [persp(), ortho()] {
            let ray = cam.screen_to_ray(centre, &vp);
            assert_vec3(ray.direction, cam.forward(), 1e-5);
        }
        assert_vec3(
            persp().screen_to_ray(centre, &vp).origin,
            persp().position(),
            EPS,
        );
    }

    #[test]
    fn project_unproject_round_trip() {
        let vp = viewport();
        for cam in [persp(), ortho()] {
            for p in [
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.5, -0.5, 2.0),
                Vec3::new(-2.0, 2.0, -3.0),
            ] {
                let s = cam.world_to_screen(p, &vp).unwrap();
                assert!(s.z > 0.0 && s.z < 1.0);
                let back = cam.screen_to_world(s.truncate(), s.z, &vp);
                assert_vec3(back, p, 2e-3);
            }
        }
    }

    #[test]
    fn rays_pass_through_projected_points() {
        let vp = viewport();
        for cam in [persp(), ortho()] {
            let p = Vec3::new(1.0, 0.5, -1.0);
            let s = cam.world_to_screen(p, &vp).unwrap();
            let ray = cam.screen_to_ray(s.truncate(), &vp);
            let t = (p - ray.origin).dot(ray.direction);
            assert!(t > 0.0);
            assert_vec3(ray.at(t), p, 1e-3);
        }
    }

    #[test]
    fn ortho_rays_are_parallel_with_distinct_origins() {
        let cam = ortho();
        let vp = viewport();
        let a = cam.screen_to_ray(Vec2::new(vp.x, vp.y), &vp);
        let b = cam.screen_to_ray(Vec2::new(vp.x + vp.width, vp.y + vp.height), &vp);
        assert_vec3(a.direction, b.direction, EPS);
        assert_vec3(a.direction, cam.forward(), EPS);
        assert!(a.origin.distance(b.origin) > 1.0);
        // Origins lie on the near plane.
        let near_point = cam.position() + cam.forward() * 0.5;
        assert_f32((a.origin - near_point).dot(cam.forward()), 0.0, 1e-4);
        // Top-left corner ray starts at the top-left of the view volume.
        let half_h = 4.0;
        let half_w = half_h * vp.aspect();
        let expected = near_point - cam.right() * half_w + cam.up() * half_h;
        assert_vec3(a.origin, expected, 1e-4);
    }

    #[test]
    fn perspective_rays_diverge_from_eye() {
        let cam = persp();
        let vp = viewport();
        let a = cam.screen_to_ray(Vec2::new(vp.x, vp.y), &vp);
        let b = cam.screen_to_ray(Vec2::new(vp.x + vp.width, vp.y + vp.height), &vp);
        assert_eq!(a.origin, b.origin);
        assert!(a.direction.dot(b.direction) < 0.99);
    }

    #[test]
    fn resizing_viewport_changes_aspect_consistently() {
        let cam = persp();
        let target = Vec3::new(0.0, 1.0, 0.0);
        let p = Vec3::new(1.0, 1.5, 0.0);
        let wide = Viewport::from_size(1600.0, 800.0);
        let narrow = Viewport::from_size(800.0, 800.0);
        let n_wide = cam.world_to_ndc(p, wide.aspect()).unwrap();
        let n_narrow = cam.world_to_ndc(p, narrow.aspect()).unwrap();
        // Vertical FOV is fixed: NDC y unchanged, NDC x scales with 1/aspect.
        assert_f32(n_wide.y, n_narrow.y, EPS);
        assert_f32(n_wide.x * wide.aspect(), n_narrow.x * narrow.aspect(), 1e-5);
        assert_f32(n_wide.z, n_narrow.z, EPS);
        // The look-at target stays centred regardless of size.
        for vp in [wide, narrow] {
            let s = cam.world_to_screen(target, &vp).unwrap();
            assert_vec2(s.truncate(), vp.size() * 0.5, 1e-3);
        }
        // Rays still round-trip after the resize.
        let s = cam.world_to_screen(p, &narrow).unwrap();
        let ray = cam.screen_to_ray(s.truncate(), &narrow);
        let t = (p - ray.origin).dot(ray.direction);
        assert_vec3(ray.at(t), p, 1e-3);
    }

    #[test]
    fn visible_height() {
        let p = Projection::Perspective {
            fov_y: 90f32.to_radians(),
            near: 0.1,
            far: 10.0,
        };
        assert_f32(p.visible_height_at(3.0), 6.0, 1e-5);
        let o = Projection::Orthographic {
            height: 7.0,
            near: 0.1,
            far: 10.0,
        };
        assert_f32(o.visible_height_at(100.0), 7.0, EPS);
    }

    #[test]
    fn camera_direction_helpers() {
        let cam = Camera::default().looking_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
        assert_vec3(cam.forward(), Vec3::NEG_Z, EPS);
        assert_vec3(cam.right(), Vec3::X, EPS);
        assert_vec3(cam.up(), Vec3::Y, EPS);
        assert_vec3(cam.position(), Vec3::new(0.0, 0.0, 5.0), EPS);
        let t = Transform::from_translation(Vec3::ONE);
        assert_eq!(Camera::default().with_transform(t).transform, t);
    }

    #[test]
    fn orthographic_points_behind_the_camera_still_project() {
        // With an orthographic projection w is always 1: a point behind the camera projects,
        // with a depth below 0. The documented contract: test `z` against 0..1.
        let cam = ortho();
        let behind = cam.position() - cam.forward() * 5.0;
        let ndc = cam
            .world_to_ndc(behind, 1.5)
            .expect("orthographic points always project");
        assert!(ndc.z < 0.0, "{ndc:?}");
        assert!(cam.world_to_screen(behind, &viewport()).is_some());
        // A perspective camera still refuses it.
        let cam = persp();
        let behind = cam.position() - cam.forward() * 5.0;
        assert_eq!(cam.world_to_ndc(behind, 1.5), None);
    }
}
