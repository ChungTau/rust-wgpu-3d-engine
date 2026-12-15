//! View frustums, for culling bounding volumes against a camera.

use glam::{Mat4, Vec3, Vec4};

use crate::bounds::{Aabb, BoundingSphere};

/// The six planes of a view volume, taken from a world-to-clip matrix with
/// wgpu's clip space (x and y in −1..1, depth in 0..1).
///
/// Each plane is `(normal, distance)` with the normal pointing into the
/// volume: a point `p` is inside a plane when `normal · p + distance >= 0`.
/// The planes are not normalised, which the tests below do not need. A plane
/// of an infinite far distance degenerates to "everything inside".
///
/// The tests are conservative: a box or sphere that touches the volume, or
/// that lies outside it only near a corner or an edge, is reported as
/// intersecting. They never report a volume that reaches inside as outside.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frustum {
    /// Left, right, bottom, top, near, far.
    planes: [Vec4; 6],
}

impl Frustum {
    /// The frustum of `view_projection` (projection × view, world → clip),
    /// as from [`Camera::view_projection`](crate::Camera::view_projection).
    pub fn from_view_projection(view_projection: &Mat4) -> Self {
        let (r0, r1, r2, r3) = (
            view_projection.row(0),
            view_projection.row(1),
            view_projection.row(2),
            view_projection.row(3),
        );
        Self {
            planes: [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2],
        }
    }

    /// The planes, as `(normal.x, normal.y, normal.z, distance)`: left,
    /// right, bottom, top, near, far.
    pub fn planes(&self) -> [Vec4; 6] {
        self.planes
    }

    /// Whether `point` is inside or on the volume.
    pub fn contains_point(&self, point: Vec3) -> bool {
        self.planes
            .iter()
            .all(|plane| plane.truncate().dot(point) + plane.w >= 0.0)
    }

    /// Whether `aabb` may intersect the volume: `false` only if the box lies
    /// entirely outside one of the planes. An empty box intersects nothing.
    pub fn intersects_aabb(&self, aabb: &Aabb) -> bool {
        if aabb.is_empty() {
            return false;
        }
        self.planes.iter().all(|plane| {
            let normal = plane.truncate();
            // The corner farthest along the normal.
            let corner = Vec3::select(normal.cmpge(Vec3::ZERO), aabb.max, aabb.min);
            normal.dot(corner) + plane.w >= 0.0
        })
    }

    /// Whether `sphere` may intersect the volume: `false` only if it lies
    /// entirely outside one of the planes.
    pub fn intersects_sphere(&self, sphere: &BoundingSphere) -> bool {
        self.planes.iter().all(|plane| {
            let normal = plane.truncate();
            normal.dot(sphere.center) + plane.w >= -sphere.radius * normal.length()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Camera, Projection};

    fn camera() -> Camera {
        // At (0, 0, 10) looking down −Z, 90° vertical field of view, square.
        Camera::perspective(90f32.to_radians(), 0.1, 100.0).looking_at(
            Vec3::new(0.0, 0.0, 10.0),
            Vec3::ZERO,
            Vec3::Y,
        )
    }

    fn frustum(camera: &Camera) -> Frustum {
        Frustum::from_view_projection(&camera.view_projection(1.0))
    }

    fn unit_box(center: Vec3) -> Aabb {
        Aabb::new(center - Vec3::splat(0.5), center + Vec3::splat(0.5))
    }

    #[test]
    fn points_inside_and_outside() {
        let f = frustum(&camera());
        assert!(f.contains_point(Vec3::ZERO));
        assert!(f.contains_point(Vec3::new(0.0, 0.0, 9.85)));
        // Behind the camera, before the near plane, beyond the far plane.
        assert!(!f.contains_point(Vec3::new(0.0, 0.0, 11.0)));
        assert!(!f.contains_point(Vec3::new(0.0, 0.0, 9.95)));
        assert!(!f.contains_point(Vec3::new(0.0, 0.0, -95.0)));
        // At distance 10 the half-width is 10 (90° field of view).
        assert!(f.contains_point(Vec3::new(9.9, 0.0, 0.0)));
        assert!(!f.contains_point(Vec3::new(10.1, 0.0, 0.0)));
        assert!(f.contains_point(Vec3::new(0.0, -9.9, 0.0)));
        assert!(!f.contains_point(Vec3::new(0.0, -10.1, 0.0)));
    }

    #[test]
    fn boxes_are_culled_only_when_entirely_outside() {
        let f = frustum(&camera());
        assert!(f.intersects_aabb(&unit_box(Vec3::ZERO)));
        // Straddling the right plane, and only just inside it.
        assert!(f.intersects_aabb(&unit_box(Vec3::new(10.0, 0.0, 0.0))));
        assert!(f.intersects_aabb(&unit_box(Vec3::new(10.4, 0.0, 0.0))));
        // Touching the tilted right plane at its far edge (x = 10.5 at z = −0.5).
        assert!(f.intersects_aabb(&unit_box(Vec3::new(11.0, 0.0, 0.0))));
        // Entirely outside one plane each.
        for center in [
            Vec3::new(12.0, 0.0, 0.0),
            Vec3::new(-12.0, 0.0, 0.0),
            Vec3::new(0.0, 12.0, 0.0),
            Vec3::new(0.0, -12.0, 0.0),
            Vec3::new(0.0, 0.0, 12.0),
            Vec3::new(0.0, 0.0, -92.0),
        ] {
            assert!(!f.intersects_aabb(&unit_box(center)), "{center}");
        }
        // A box around the camera.
        assert!(f.intersects_aabb(&unit_box(Vec3::new(0.0, 0.0, 10.0))));
        assert!(!f.intersects_aabb(&Aabb::EMPTY));
        // A box larger than the whole volume.
        assert!(f.intersects_aabb(&Aabb::new(Vec3::splat(-500.0), Vec3::splat(500.0))));
    }

    #[test]
    fn spheres_are_culled_only_when_entirely_outside() {
        let f = frustum(&camera());
        let sphere = |center: Vec3, radius: f32| BoundingSphere { center, radius };
        assert!(f.intersects_sphere(&sphere(Vec3::ZERO, 1.0)));
        // The right plane at distance 10 is at x = 10, tilted 45°: a sphere
        // centred at x = 11 with radius 1 reaches 1/√2 ≈ 0.71 past it.
        assert!(f.intersects_sphere(&sphere(Vec3::new(11.0, 0.0, 0.0), 1.0)));
        assert!(!f.intersects_sphere(&sphere(Vec3::new(12.0, 0.0, 0.0), 0.5)));
        assert!(!f.intersects_sphere(&sphere(Vec3::new(0.0, 0.0, -102.0), 1.0)));
    }

    #[test]
    fn orthographic_volumes_are_boxes() {
        let camera = Camera {
            projection: Projection::Orthographic {
                height: 4.0,
                near: 0.0,
                far: 20.0,
            },
            ..camera()
        };
        let f = Frustum::from_view_projection(&camera.view_projection(2.0));
        // Half-height 2, half-width 4, depth 0..20 in front of z = 10.
        assert!(f.contains_point(Vec3::new(3.9, 1.9, -9.9)));
        assert!(!f.contains_point(Vec3::new(4.1, 0.0, 0.0)));
        assert!(!f.contains_point(Vec3::new(0.0, 2.1, 0.0)));
        assert!(!f.contains_point(Vec3::new(0.0, 0.0, -10.5)));
        assert!(!f.intersects_aabb(&unit_box(Vec3::new(5.0, 0.0, 0.0))));
        assert!(f.intersects_aabb(&unit_box(Vec3::new(4.3, 0.0, 0.0))));
    }

    #[test]
    fn an_infinite_far_plane_culls_nothing_far_away() {
        // Right-handed, depth 0..1, far plane at infinity, near 0.1.
        let f = 1.0 / 0.5f32.tan();
        let projection = Mat4::from_cols(
            Vec4::new(f, 0.0, 0.0, 0.0),
            Vec4::new(0.0, f, 0.0, 0.0),
            Vec4::new(0.0, 0.0, -1.0, -1.0),
            Vec4::new(0.0, 0.0, -0.1, 0.0),
        );
        let f = Frustum::from_view_projection(&projection);
        assert!(f.contains_point(Vec3::new(0.0, 0.0, -1.0e6)));
        assert!(f.intersects_aabb(&unit_box(Vec3::new(0.0, 0.0, -1.0e6))));
        assert!(!f.contains_point(Vec3::new(0.0, 0.0, 1.0)));
    }
}
