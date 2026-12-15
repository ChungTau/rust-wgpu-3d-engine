//! Rays and ray intersection tests (picking).

use glam::Vec3;

use crate::bounds::{Aabb, BoundingSphere};

/// Tolerance below which a ray is considered parallel to a plane or triangle.
const PARALLEL_EPSILON: f32 = 1e-8;

/// A half-line starting at `origin` and extending along `direction`.
///
/// [`Ray::new`] normalises the direction, so intersection distances `t`
/// returned by the `intersect_*` methods are world-space distances from the
/// origin. If the public `direction` field is set to a non-unit vector, `t`
/// is measured in multiples of that vector instead.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    /// Start point of the ray.
    pub origin: Vec3,
    /// Direction of the ray (unit length when built with [`Ray::new`]).
    pub direction: Vec3,
}

impl Ray {
    /// Creates a ray, normalising `direction`. A zero (or non-finite)
    /// direction yields a zero direction, for which every intersection test
    /// returns `None`.
    #[inline]
    pub fn new(origin: Vec3, direction: Vec3) -> Self {
        Self {
            origin,
            direction: direction.normalize_or_zero(),
        }
    }

    /// The point at parameter `t` along the ray: `origin + direction * t`.
    #[inline]
    pub fn at(&self, t: f32) -> Vec3 {
        self.origin + self.direction * t
    }

    /// Intersects the ray with the infinite plane through `point` with
    /// normal `normal` (any length; the result does not depend on it). Both
    /// sides of the plane are hit.
    ///
    /// Returns the distance `t >= 0` of the hit, or `None` if the ray is
    /// parallel to the plane, the plane lies behind the origin, or the normal
    /// is zero or not finite.
    pub fn intersect_plane(&self, point: Vec3, normal: Vec3) -> Option<f32> {
        let length = normal.length();
        if !(length > 0.0 && length.is_finite()) {
            return None;
        }
        let normal = normal / length;
        let denom = normal.dot(self.direction);
        if denom.abs() <= PARALLEL_EPSILON {
            return None;
        }
        let t = (point - self.origin).dot(normal) / denom;
        (t >= 0.0 && t.is_finite()).then_some(t)
    }

    /// Intersects the ray with an axis-aligned box using the slab method.
    ///
    /// Returns the distance at which the ray enters the box, `0.0` if the
    /// origin is already inside (or on the boundary), or `None` if the ray
    /// misses the box, the box lies behind the origin, or the box is empty.
    pub fn intersect_aabb(&self, aabb: &Aabb) -> Option<f32> {
        if aabb.is_empty() || self.direction == Vec3::ZERO {
            return None;
        }
        let mut t_min = 0.0_f32;
        let mut t_max = f32::INFINITY;
        for axis in 0..3 {
            let origin = self.origin[axis];
            let dir = self.direction[axis];
            let (lo, hi) = (aabb.min[axis], aabb.max[axis]);
            if dir.abs() <= PARALLEL_EPSILON {
                // Parallel to this slab: must already be between its planes.
                if origin < lo || origin > hi {
                    return None;
                }
                continue;
            }
            let inv = 1.0 / dir;
            let (mut t0, mut t1) = ((lo - origin) * inv, (hi - origin) * inv);
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            t_min = t_min.max(t0);
            t_max = t_max.min(t1);
            if t_min > t_max {
                return None;
            }
        }
        Some(t_min)
    }

    /// Intersects the ray with a sphere.
    ///
    /// Returns the distance at which the ray enters the sphere, `0.0` if the
    /// origin is inside (or on) the sphere, or `None` if the ray misses it or
    /// the sphere lies behind the origin.
    pub fn intersect_sphere(&self, sphere: &BoundingSphere) -> Option<f32> {
        let a = self.direction.length_squared();
        if a <= PARALLEL_EPSILON {
            return None;
        }
        let oc = self.origin - sphere.center;
        let c = oc.length_squared() - sphere.radius * sphere.radius;
        if c <= 0.0 {
            return Some(0.0);
        }
        let half_b = oc.dot(self.direction);
        if half_b > 0.0 {
            // Origin outside and pointing away from the sphere.
            return None;
        }
        let discriminant = half_b * half_b - a * c;
        if discriminant < 0.0 {
            return None;
        }
        let t = (-half_b - discriminant.sqrt()) / a;
        Some(t.max(0.0))
    }

    /// Intersects the ray with the triangle `(a, b, c)` using the
    /// Möller–Trumbore algorithm.
    ///
    /// The test is **two-sided**: back faces are hit as well as front faces
    /// (front faces are counter-clockwise when seen from the ray origin). To
    /// cull back faces, discard hits where
    /// `(b - a).cross(c - a).dot(ray.direction) > 0`.
    ///
    /// Returns the distance `t >= 0` of the hit, or `None` for a miss, a
    /// degenerate triangle, or a ray parallel to the triangle's plane.
    pub fn intersect_triangle(&self, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
        let edge1 = b - a;
        let edge2 = c - a;
        let p = self.direction.cross(edge2);
        let det = edge1.dot(p);
        if det.abs() <= PARALLEL_EPSILON {
            return None;
        }
        let inv_det = 1.0 / det;
        let s = self.origin - a;
        let u = s.dot(p) * inv_det;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = s.cross(edge1);
        let v = self.direction.dot(q) * inv_det;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = edge2.dot(q) * inv_det;
        (t >= 0.0 && t.is_finite()).then_some(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::*;

    #[test]
    fn new_normalizes_and_at() {
        let r = Ray::new(Vec3::ONE, Vec3::new(0.0, 0.0, -10.0));
        assert_vec3(r.direction, Vec3::NEG_Z, EPS);
        assert_vec3(r.at(2.0), Vec3::new(1.0, 1.0, -1.0), EPS);
        assert_eq!(Ray::new(Vec3::ZERO, Vec3::ZERO).direction, Vec3::ZERO);
    }

    #[test]
    fn plane_hits_and_misses() {
        let r = Ray::new(Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y);
        assert_f32(r.intersect_plane(Vec3::ZERO, Vec3::Y).unwrap(), 5.0, EPS);
        // Back side of the plane is also hit.
        assert_f32(
            r.intersect_plane(Vec3::ZERO, Vec3::NEG_Y).unwrap(),
            5.0,
            EPS,
        );
        // Parallel.
        assert!(Ray::new(Vec3::Y, Vec3::X)
            .intersect_plane(Vec3::ZERO, Vec3::Y)
            .is_none());
        // Behind.
        assert!(r
            .intersect_plane(Vec3::new(0.0, 10.0, 0.0), Vec3::Y)
            .is_none());
    }

    #[test]
    fn aabb_slab() {
        let b = Aabb::new(Vec3::splat(-1.0), Vec3::splat(1.0));
        let r = Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z);
        assert_f32(r.intersect_aabb(&b).unwrap(), 4.0, EPS);
        // Inside.
        assert_eq!(Ray::new(Vec3::ZERO, Vec3::X).intersect_aabb(&b), Some(0.0));
        // Miss.
        assert!(Ray::new(Vec3::new(2.0, 0.0, 5.0), Vec3::NEG_Z)
            .intersect_aabb(&b)
            .is_none());
        // Behind.
        assert!(Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::Z)
            .intersect_aabb(&b)
            .is_none());
        // Diagonal.
        let d = Ray::new(Vec3::splat(-3.0), Vec3::ONE);
        assert_f32(d.intersect_aabb(&b).unwrap(), 2.0 * 3f32.sqrt(), 1e-5);
        // Axis-parallel ray grazing the boundary plane.
        let edge = Ray::new(Vec3::new(1.0, 0.0, 5.0), Vec3::NEG_Z);
        assert_f32(edge.intersect_aabb(&b).unwrap(), 4.0, EPS);
        assert!(r.intersect_aabb(&Aabb::EMPTY).is_none());
    }

    #[test]
    fn sphere() {
        let s = BoundingSphere::new(Vec3::new(0.0, 0.0, -10.0), 2.0);
        let r = Ray::new(Vec3::ZERO, Vec3::NEG_Z);
        assert_f32(r.intersect_sphere(&s).unwrap(), 8.0, EPS);
        assert!(Ray::new(Vec3::ZERO, Vec3::Z).intersect_sphere(&s).is_none());
        assert!(Ray::new(Vec3::new(3.0, 0.0, 0.0), Vec3::NEG_Z)
            .intersect_sphere(&s)
            .is_none());
        assert_eq!(
            Ray::new(Vec3::new(0.0, 0.0, -9.0), Vec3::Z).intersect_sphere(&s),
            Some(0.0)
        );
        // Tangent hit.
        let t = Ray::new(Vec3::new(2.0, 0.0, 0.0), Vec3::NEG_Z).intersect_sphere(&s);
        assert_f32(t.unwrap(), 10.0, 1e-3);
    }

    #[test]
    fn triangle_both_sides() {
        let (a, b, c) = (
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        );
        let front = Ray::new(Vec3::new(0.0, 0.0, 3.0), Vec3::NEG_Z);
        assert_f32(front.intersect_triangle(a, b, c).unwrap(), 3.0, EPS);
        let back = Ray::new(Vec3::new(0.0, 0.0, -3.0), Vec3::Z);
        assert_f32(back.intersect_triangle(a, b, c).unwrap(), 3.0, EPS);
        // Back-face culling recipe from the docs.
        assert!((b - a).cross(c - a).dot(front.direction) < 0.0);
        assert!((b - a).cross(c - a).dot(back.direction) > 0.0);
    }

    #[test]
    fn triangle_misses() {
        let (a, b, c) = (
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        );
        assert!(Ray::new(Vec3::new(2.0, 0.0, 3.0), Vec3::NEG_Z)
            .intersect_triangle(a, b, c)
            .is_none());
        assert!(Ray::new(Vec3::new(0.0, 0.0, 3.0), Vec3::Z)
            .intersect_triangle(a, b, c)
            .is_none());
        assert!(Ray::new(Vec3::new(0.0, 0.0, 3.0), Vec3::X)
            .intersect_triangle(a, b, c)
            .is_none());
        // Degenerate triangle.
        assert!(Ray::new(Vec3::new(0.0, 0.0, 3.0), Vec3::NEG_Z)
            .intersect_triangle(a, a, c)
            .is_none());
    }

    #[test]
    fn the_plane_test_does_not_depend_on_the_normals_length() {
        let point = Vec3::ZERO;
        // Slanted towards the plane y = 0 from y = 1: a hit at sqrt(2).
        let slanted = Ray::new(Vec3::Y, Vec3::new(1.0, -1.0, 0.0));
        // Almost parallel: a dot product far below the tolerance with a unit normal.
        let grazing = Ray {
            origin: Vec3::Y,
            direction: Vec3::new(1.0, -1e-10, 0.0),
        };
        // Shallow, but well above the tolerance with a unit normal.
        let shallow = Ray::new(Vec3::Y, Vec3::new(1.0, -1e-4, 0.0));
        let shallow_unit = shallow.intersect_plane(point, Vec3::Y).unwrap();
        for scale in [1e-9, 1e-6, 1e-3, 1.0, 1e3, 1e6, 1e9] {
            let normal = Vec3::Y * scale;
            let t = slanted.intersect_plane(point, normal).unwrap();
            assert_f32(t, 2f32.sqrt(), 1e-4);
            assert_eq!(
                grazing.intersect_plane(point, normal),
                None,
                "scale {scale}"
            );
            let t = shallow.intersect_plane(point, normal);
            assert_f32(t.expect("shallow hit"), shallow_unit, shallow_unit * 1e-4);
        }
        assert_eq!(slanted.intersect_plane(point, Vec3::ZERO), None);
        assert_eq!(slanted.intersect_plane(point, Vec3::splat(f32::NAN)), None);
        assert_eq!(
            slanted.intersect_plane(point, Vec3::splat(f32::INFINITY)),
            None
        );
    }
}
