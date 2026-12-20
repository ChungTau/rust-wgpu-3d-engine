//! Rays and ray intersection tests (picking).

use glam::Vec3;

use crate::bounds::{Aabb, BoundingSphere};

/// Tolerance below which a ray is considered parallel to a plane or triangle.
const PARALLEL_EPSILON: f32 = 1e-8;

/// Tolerance on the Möller–Trumbore determinant relative to
/// `|edge1| · |edge2| · |direction|`, below which a triangle is degenerate or
/// parallel to the ray.
const TRIANGLE_DET_EPSILON: f32 = 1e-7;

/// [`TRIANGLE_DET_EPSILON`] squared, for the test on squared magnitudes.
const TRIANGLE_DET_EPSILON_SQUARED: f32 = TRIANGLE_DET_EPSILON * TRIANGLE_DET_EPSILON;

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
    /// origin is inside (or on) the sphere, or `None` if the ray misses it,
    /// the sphere lies behind the origin, or an input is NaN.
    ///
    /// The entry distance is computed from the ray's closest approach to the
    /// centre: the perpendicular from the centre to the ray is formed as a
    /// vector before it is squared, so its error stays at the size of the
    /// rounding already in the inputs. The textbook form subtracts `a·c` from
    /// `half_b²`, which cancels and reports hits for spheres the ray misses
    /// once the distance is a few thousand radii.
    ///
    /// Most inputs use single precision, with double precision when
    /// intermediate values risk overflow or underflow, or the radius is
    /// comparable to the rounding error in the closest approach.
    /// Fused multiply-add is used where it is one instruction (aarch64,
    /// x86-64 with `fma`), so results can differ in the last bits between
    /// CPUs.
    pub fn intersect_sphere(&self, sphere: &BoundingSphere) -> Option<f32> {
        self.sphere::<FUSED>(sphere)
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
    /// degenerate triangle, a ray parallel to the triangle's plane, or a
    /// parameter outside the finite `f32` range.
    ///
    /// Degenerate and parallel are judged relative to the triangle's size.
    /// Double precision is used when the single-precision determinant or
    /// other intermediate values risk underflow or overflow. As for
    /// [`Ray::intersect_sphere`], results can differ in the last bits between
    /// CPUs with and without fused multiply-add.
    pub fn intersect_triangle(&self, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
        self.triangle::<FUSED>(a, b, c)
    }

    /// [`Ray::intersect_sphere`], with fused multiply-add if `F`.
    #[inline(always)]
    fn sphere<const F: bool>(&self, sphere: &BoundingSphere) -> Option<f32> {
        let d = self.direction;
        let a = dot::<F>(d, d);
        if a <= PARALLEL_EPSILON {
            return None;
        }
        let oc = self.origin - sphere.center;
        let r2 = sphere.radius * sphere.radius;
        let half_b = dot::<F>(oc, d);
        // Projection roundoff grows with |half_b| / sqrt(a). Compare its
        // square with r² after multiplying both sides by a to avoid a sqrt.
        let projection_roundoff = half_b * (8.0 * f32::EPSILON);
        // With 1e-8 < a <= 1e8, even the smallest positive gap between
        // distinct squares in this range can be scaled by 1/a in f32.
        // The roundoff comparison also rejects non-finite half_b.
        if !(a <= 1e8
            && (1e-22..=1e28).contains(&r2)
            && projection_roundoff * projection_roundoff < a * r2)
        {
            return self.sphere_rare(sphere);
        }
        if half_b > 0.0 {
            // Pointing away from the centre: a hit only from inside.
            return (dot::<F>(oc, oc) <= r2).then_some(0.0);
        }
        let inv_a = 1.0 / a;
        // Parameter of the closest approach to the centre, `>= 0` here.
        let t_ca = -half_b * inv_a;
        // Perpendicular from the centre to the ray's line.
        let perp = mul_add::<F>(d, t_ca, oc);
        // r² − (distance from the centre to the line)²; NaN fails the test.
        let gap = r2 - dot::<F>(perp, perp);
        // From inside, the entry root is negative and `max` returns 0.
        (gap >= 0.0).then(|| (t_ca - (gap * inv_a).sqrt()).max(0.0))
    }

    /// Closest-approach test for values outside the single-precision range.
    #[cold]
    #[inline(never)]
    fn sphere_rare(&self, sphere: &BoundingSphere) -> Option<f32> {
        let [dx, dy, dz] = self.direction.to_array().map(f64::from);
        let a = dx * dx + dy * dy + dz * dz;
        if !(a > f64::from(PARALLEL_EPSILON) && a.is_finite()) {
            return None;
        }
        let [ox, oy, oz] = self.origin.to_array().map(f64::from);
        let [cx, cy, cz] = sphere.center.to_array().map(f64::from);
        let (x, y, z) = (ox - cx, oy - cy, oz - cz);
        let r = f64::from(sphere.radius);
        let r2 = r * r;
        let oc2 = x * x + y * y + z * z;
        if !oc2.is_finite() || r2.is_nan() {
            return None;
        }
        if oc2 <= r2 {
            return Some(0.0);
        }
        let half_b = x * dx + y * dy + z * dz;
        if half_b >= 0.0 {
            return None;
        }
        // The length of oc × direction divided by |direction| gives the
        // perpendicular distance without subtracting two squared distances.
        let (px, py, pz) = (y * dz - z * dy, z * dx - x * dz, x * dy - y * dx);
        let gap = r2 - (px * px + py * py + pz * pz) / a;
        (gap >= 0.0).then(|| (-half_b / a - (gap / a).sqrt()).max(0.0) as f32)
    }

    /// [`Ray::intersect_triangle`], with fused multiply-add if `F`.
    #[inline(always)]
    fn triangle<const F: bool>(&self, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
        let d = self.direction;
        let (edge1, edge2) = (b - a, c - a);
        let p = cross::<F>(d, edge2);
        let det = dot::<F>(edge1, p);
        let s = self.origin - a;
        let e1_squared = dot::<F>(edge1, edge1);
        let d_squared = dot::<F>(d, d);
        let squared_lengths = e1_squared + d_squared + dot::<F>(s, s);
        if !triangle_intermediates_in_range(det, squared_lengths) {
            return self.triangle_rare(a, b, c);
        }
        let inv_det = 1.0 / det;
        let u = dot::<F>(s, p) * inv_det;
        if !(0.0..=1.0).contains(&u) {
            return if reliable_triangle_miss(u) {
                None
            } else {
                self.triangle_rare(a, b, c)
            };
        }
        let q = cross::<F>(s, edge1);
        let v = dot::<F>(d, q) * inv_det;
        if !(v >= 0.0 && u + v <= 1.0) {
            return if reliable_triangle_miss(v) {
                None
            } else {
                self.triangle_rare(a, b, c)
            };
        }
        let numerator = dot::<F>(edge2, q);
        let t = numerator * inv_det;
        if !((f32::MIN_POSITIVE..f32::MAX * 0.5).contains(&t.abs())
            & (numerator.abs() >= triangle_numerator_floor(edge2)))
        {
            // A tiny product can become significant after division. Near the
            // upper limit, rounding the subtraction can hide an overflow.
            return self.triangle_rare(a, b, c);
        }
        // `|det| > ε·|edge1|·|edge2|·|d|`, squared. Each factor and intermediate
        // product must stay normal. A large factor can otherwise conceal a
        // subnormal product from an earlier multiplication.
        let e2_squared = dot::<F>(edge2, edge2);
        let edges_squared = e1_squared * e2_squared;
        let limit = TRIANGLE_DET_EPSILON_SQUARED * (edges_squared * d_squared);
        if (f32::MIN_POSITIVE..=f32::MAX).contains(&limit)
            & (e1_squared >= f32::MIN_POSITIVE)
            & (e2_squared >= f32::MIN_POSITIVE)
            & (d_squared >= f32::MIN_POSITIVE)
            & (edges_squared >= f32::MIN_POSITIVE)
        {
            (t >= 0.0 && det * det > limit).then_some(t)
        } else {
            self.triangle_rare(a, b, c)
        }
    }

    /// Recomputes from the original coordinates, before any subtraction or
    /// product can exceed the single-precision range.
    #[cold]
    #[inline(never)]
    fn triangle_rare(&self, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
        let d = f64v(self.direction);
        let a = f64v(a);
        let (edge1, edge2) = (f64v(b) - a, f64v(c) - a);
        let scale = edge1.length() * edge2.length() * d.length();
        let p = d.cross(edge2);
        let det = edge1.dot(p);
        if !scale.is_finite()
            || !det.is_finite()
            || det.abs() <= f64::from(TRIANGLE_DET_EPSILON) * scale
        {
            return None;
        }
        let s = f64v(self.origin) - a;
        let u = s.dot(p) / det;
        let q = s.cross(edge1);
        let v = d.dot(q) / det;
        if !((0.0..=1.0).contains(&u) && v >= 0.0 && u + v <= 1.0) {
            return None;
        }
        let t = edge2.dot(q) / det;
        (0.0..=f64::from(f32::MAX)).contains(&t).then_some(t as f32)
    }
}

/// Fused multiply-add is one instruction on aarch64, and on x86-64 built with
/// `+fma`. Elsewhere `f32::mul_add` is a library call, so the plain form is
/// used. Results differ between the two forms only in the last bits.
const FUSED: bool = cfg!(any(target_arch = "aarch64", target_feature = "fma"));

#[inline(always)]
fn dot<const F: bool>(a: Vec3, b: Vec3) -> f32 {
    if F {
        // Summed in the order of `Vec3::dot`, so both overflow alike.
        a.z.mul_add(b.z, a.y.mul_add(b.y, a.x * b.x))
    } else {
        a.dot(b)
    }
}

#[inline(always)]
fn cross<const F: bool>(a: Vec3, b: Vec3) -> Vec3 {
    if F {
        Vec3::new(
            a.y.mul_add(b.z, -(a.z * b.y)),
            a.z.mul_add(b.x, -(a.x * b.z)),
            a.x.mul_add(b.y, -(a.y * b.x)),
        )
    } else {
        a.cross(b)
    }
}

/// `a * t + b`.
#[inline(always)]
fn mul_add<const F: bool>(a: Vec3, t: f32, b: Vec3) -> Vec3 {
    if F {
        Vec3::new(
            a.x.mul_add(t, b.x),
            a.y.mul_add(t, b.y),
            a.z.mul_add(t, b.z),
        )
    } else {
        a * t + b
    }
}

/// The determinant and its reciprocal have headroom if its square would
/// be normal. Comparing against the square roots keeps the squaring on the
/// candidate-hit path.
#[inline(always)]
fn triangle_det_in_range(det: f32) -> bool {
    const MIN_DET: f32 = 1.0 / ((1_u64 << 63) as f32);
    const DET_CEILING: f32 = 2.0 * ((1_u64 << 63) as f32);
    (MIN_DET..DET_CEILING).contains(&det.abs())
}

/// Limits the amplification of subnormal cross-product roundoff before
/// trusting either hits or misses. With every participating component below
/// 2^41 and |det| at least 2^-63, absolute barycentric error due to underflow
/// is below 2^-42. Ordinary cancellation keeps f32 semantics.
#[inline(always)]
fn triangle_intermediates_in_range(det: f32, squared_lengths: f32) -> bool {
    const SQUARED_LENGTH_CEILING: f32 = ((1_u64 << 40) as f32) * ((1_u64 << 40) as f32);
    triangle_det_in_range(det) & (squared_lengths <= SQUARED_LENGTH_CEILING)
}

/// A small negative coordinate can be due to underflow. A value outside
/// this margin, or an excess of one f32 step above one, is a reliable miss
/// once the intermediate range has been checked.
#[inline(always)]
fn reliable_triangle_miss(failed: f32) -> bool {
    const COORDINATE_FLOOR: f32 = 1.0 / ((1_u64 << 32) as f32);
    (COORDINATE_FLOOR..=f32::MAX).contains(&failed.abs())
}

/// Cross-product rounding can affect a normal numerator when it is small
/// relative to the vector it is dotted with.
#[inline(always)]
fn triangle_numerator_floor(edge: Vec3) -> f32 {
    let edge = edge.abs();
    let magnitude = edge.x + edge.y + edge.z;
    f32::MIN_POSITIVE.max(magnitude * (f32::MIN_POSITIVE / TRIANGLE_DET_EPSILON))
}

/// `TRIANGLE_DET_EPSILON² · |edge1|² · |edge2|² · |d|²`.
#[cfg(test)]
fn degeneracy_limit<const F: bool>(edge1: Vec3, edge2: Vec3, d: Vec3) -> f32 {
    TRIANGLE_DET_EPSILON_SQUARED
        * (dot::<F>(edge1, edge1) * dot::<F>(edge2, edge2) * dot::<F>(d, d))
}

/// A minimal `f64` vector (glam's `f64` types are not enabled in this crate).
#[derive(Clone, Copy, Debug)]
struct D3(f64, f64, f64);

impl D3 {
    fn dot(self, o: Self) -> f64 {
        self.0 * o.0 + self.1 * o.1 + self.2 * o.2
    }

    fn cross(self, o: Self) -> Self {
        Self(
            self.1 * o.2 - self.2 * o.1,
            self.2 * o.0 - self.0 * o.2,
            self.0 * o.1 - self.1 * o.0,
        )
    }

    fn length_squared(self) -> f64 {
        self.dot(self)
    }

    fn length(self) -> f64 {
        self.length_squared().sqrt()
    }
}

impl std::ops::Sub for D3 {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self(self.0 - o.0, self.1 - o.1, self.2 - o.2)
    }
}

fn f64v(v: Vec3) -> D3 {
    D3(f64::from(v.x), f64::from(v.y), f64::from(v.z))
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
        assert!(
            Ray::new(Vec3::Y, Vec3::X)
                .intersect_plane(Vec3::ZERO, Vec3::Y)
                .is_none()
        );
        // Behind.
        assert!(
            r.intersect_plane(Vec3::new(0.0, 10.0, 0.0), Vec3::Y)
                .is_none()
        );
    }

    #[test]
    fn aabb_slab() {
        let b = Aabb::new(Vec3::splat(-1.0), Vec3::splat(1.0));
        let r = Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z);
        assert_f32(r.intersect_aabb(&b).unwrap(), 4.0, EPS);
        // Inside.
        assert_eq!(Ray::new(Vec3::ZERO, Vec3::X).intersect_aabb(&b), Some(0.0));
        // Miss.
        assert!(
            Ray::new(Vec3::new(2.0, 0.0, 5.0), Vec3::NEG_Z)
                .intersect_aabb(&b)
                .is_none()
        );
        // Behind.
        assert!(
            Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::Z)
                .intersect_aabb(&b)
                .is_none()
        );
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
        assert!(
            Ray::new(Vec3::new(3.0, 0.0, 0.0), Vec3::NEG_Z)
                .intersect_sphere(&s)
                .is_none()
        );
        assert_eq!(
            Ray::new(Vec3::new(0.0, 0.0, -9.0), Vec3::Z).intersect_sphere(&s),
            Some(0.0)
        );
        // Tangent hit.
        let t = Ray::new(Vec3::new(2.0, 0.0, 0.0), Vec3::NEG_Z).intersect_sphere(&s);
        assert_f32(t.unwrap(), 10.0, 1e-3);
    }

    fn assert_sphere_paths(ray: Ray, sphere: BoundingSphere, expected: Option<f32>) {
        assert_eq!(
            ray.intersect_sphere(&sphere),
            expected,
            "{ray:?} {sphere:?}"
        );
        assert_eq!(ray.sphere::<false>(&sphere), expected, "{ray:?} {sphere:?}");
    }

    #[test]
    fn extreme_sphere_radii_preserve_hit_classification() {
        let forward = Ray::new(Vec3::ZERO, Vec3::X);
        let backward = Ray::new(Vec3::ZERO, Vec3::NEG_X);
        for radius in [1e20, 1e-20, 1e-23] {
            let ahead = BoundingSphere::new(Vec3::X * (2.0 * radius), radius);
            assert_sphere_paths(forward, ahead, Some(radius));
            assert_sphere_paths(backward, ahead, None);
            let inside = BoundingSphere::new(Vec3::X * (0.5 * radius), radius);
            assert_sphere_paths(forward, inside, Some(0.0));
            assert_sphere_paths(backward, inside, Some(0.0));
            let beside = BoundingSphere::new(Vec3::Y * (2.0 * radius), radius);
            assert_sphere_paths(forward, beside, None);
        }
        let distant_miss = BoundingSphere::new(Vec3::new(1e33, 2e20, 0.0), 1e20);
        assert_sphere_paths(forward, distant_miss, None);
    }

    #[test]
    fn extreme_spheres_keep_the_parameter_of_a_non_unit_direction() {
        for (speed, radius) in [(1e20, 1.0), (1e15, 1e-13), (1e-3, 1e18)] {
            let ray = Ray {
                origin: Vec3::ZERO,
                direction: Vec3::X * speed,
            };
            let sphere = BoundingSphere::new(Vec3::X * (2.0 * radius), radius);
            assert_sphere_paths(ray, sphere, Some(radius / speed));
        }

        // The dot product overflows in f32 although the squared lengths in
        // the fast-path guard are in range.
        let ray = Ray {
            origin: Vec3::ZERO,
            direction: Vec3::X * 1024.0,
        };
        let sphere = BoundingSphere::new(Vec3::X * 1e37, 1.0);
        assert_sphere_paths(ray, sphere, Some(1e37 / 1024.0));

        // The difference between these finite coordinates overflows in f32.
        let offset = f32::MAX * 0.75;
        let ray = Ray {
            origin: Vec3::X * offset,
            direction: -2.0 * Vec3::X,
        };
        let sphere = BoundingSphere::new(Vec3::NEG_X * offset, offset);
        assert_sphere_paths(ray, sphere, Some(offset * 0.5));
    }

    #[test]
    fn zero_radius_sphere_is_a_point() {
        let ray = Ray::new(Vec3::ZERO, Vec3::X);
        for (centre, expected) in [
            (Vec3::ZERO, Some(0.0)),
            (Vec3::X, Some(1.0)),
            (Vec3::NEG_X, None),
            (Vec3::new(1.0, 1e-23, 0.0), None),
        ] {
            let sphere = BoundingSphere::new(centre, 0.0);
            assert_sphere_paths(ray, sphere, expected);
        }
        for direction in [Vec3::ZERO, Vec3::X * 1e-5] {
            let ray = Ray { direction, ..ray };
            assert_sphere_paths(ray, BoundingSphere::default(), None);
        }
    }

    #[test]
    fn distant_small_sphere_centred_on_non_unit_ray_is_hit() {
        let ray = Ray {
            origin: Vec3::ZERO,
            direction: Vec3::new(1.0, 9.0, 0.0),
        };
        let sphere = BoundingSphere::new(Vec3::new(65_536.0, 589_824.0, 0.0), 0.03125);
        assert_sphere_paths(ray, sphere, Some(65_536.0 - 1.0 / 256.0));
        let miss = BoundingSphere {
            center: sphere.center + Vec3::Z * 0.0625,
            ..sphere
        };
        assert_sphere_paths(ray, miss, None);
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
        assert!(
            Ray::new(Vec3::new(2.0, 0.0, 3.0), Vec3::NEG_Z)
                .intersect_triangle(a, b, c)
                .is_none()
        );
        assert!(
            Ray::new(Vec3::new(0.0, 0.0, 3.0), Vec3::Z)
                .intersect_triangle(a, b, c)
                .is_none()
        );
        assert!(
            Ray::new(Vec3::new(0.0, 0.0, 3.0), Vec3::X)
                .intersect_triangle(a, b, c)
                .is_none()
        );
        // Degenerate triangle.
        assert!(
            Ray::new(Vec3::new(0.0, 0.0, 3.0), Vec3::NEG_Z)
                .intersect_triangle(a, a, c)
                .is_none()
        );
    }

    /// Reference for a ray along +X from the origin and a sphere centred at
    /// `(distance, offset, 0)`: closest approach is `|offset|`, entry at
    /// `distance − sqrt(r² − offset²)`, all in `f64` from the `f32` inputs.
    fn sphere_reference(distance: f32, offset: f32, radius: f32) -> Option<f64> {
        let (d, h, r) = (f64::from(distance), f64::from(offset), f64::from(radius));
        (h.abs() <= r).then(|| d - (r * r - h * h).sqrt())
    }

    #[test]
    fn distant_sphere_missed_by_two_radii_is_not_hit() {
        let r = Ray::new(Vec3::ZERO, Vec3::X);
        let s = BoundingSphere::new(Vec3::new(10_000.0, 2.0, 0.0), 1.0);
        assert_eq!(r.intersect_sphere(&s), None);
    }

    #[test]
    fn distant_spheres_agree_with_closest_approach() {
        let ray = Ray::new(Vec3::ZERO, Vec3::X);
        let radius = 1.0_f32;
        let mut checked = 0;
        // 1e3 to 1e5: 1e3 to 1e4 in steps of 250, then to 1e5 in steps of 2500.
        let distances = (0..36)
            .map(|k| 1_000.0 + 250.0 * k as f32)
            .chain((0..=36).map(|k| 10_000.0 + 2_500.0 * k as f32));
        for distance in distances {
            for factor in [0.5_f32, 0.999, 1.001, 2.0] {
                let offset = radius * factor;
                for sign in [1.0_f32, -1.0] {
                    let sphere =
                        BoundingSphere::new(Vec3::new(distance, sign * offset, 0.0), radius);
                    let got = ray.intersect_sphere(&sphere);
                    let want = sphere_reference(distance, offset, radius);
                    match (got, want) {
                        (None, None) => {}
                        (Some(t), Some(w)) => {
                            let error = (f64::from(t) - w).abs() / w;
                            assert!(
                                error <= 1e-3,
                                "d {distance} offset {offset}: t {t}, reference {w}"
                            );
                        }
                        _ => {
                            panic!("d {distance} offset {offset}: got {got:?}, reference {want:?}")
                        }
                    }
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 73 * 4 * 2);
    }

    #[test]
    fn near_tangent_rays_at_ten_thousand() {
        let ray = Ray::new(Vec3::ZERO, Vec3::X);
        let distance = 10_000.0_f32;
        let radius = 1.0_f32;
        for offset in [1.0 - 1e-4, 1.0 - 1e-6] {
            let sphere = BoundingSphere::new(Vec3::new(distance, offset, 0.0), radius);
            let t = ray.intersect_sphere(&sphere).expect("just inside is a hit");
            let want = sphere_reference(distance, offset, radius).unwrap();
            assert!(
                (f64::from(t) - want).abs() <= want * 1e-6,
                "t {t}, want {want}"
            );
        }
        for offset in [1.0 + 1e-4, 1.0 + 1e-6] {
            let sphere = BoundingSphere::new(Vec3::new(distance, offset, 0.0), radius);
            assert_eq!(ray.intersect_sphere(&sphere), None, "offset {offset}");
        }
    }

    #[test]
    fn triangle_epsilon_is_relative_to_its_size() {
        let (a, b, c) = (
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        );
        let centroid = (a + b + c) / 3.0;
        for scale in [5e-5_f32 / 2.0, 1.0, 1e6] {
            let (a, b, c, centroid) = (a * scale, b * scale, c * scale, centroid * scale);
            let height = 3.0 * scale;
            let ray = Ray::new(centroid + Vec3::Z * height, Vec3::NEG_Z);
            let t = ray
                .intersect_triangle(a, b, c)
                .unwrap_or_else(|| panic!("scale {scale}: centroid missed"));
            assert_f32(t, height, height * 1e-5);
            // A zero-area (collinear) triangle of the same size.
            assert_eq!(ray.intersect_triangle(a, b, (a + b) / 2.0), None);
            // A ray in the triangle's plane.
            let in_plane = Ray::new(centroid - Vec3::X * height, Vec3::X);
            assert_eq!(in_plane.intersect_triangle(a, b, c), None);
        }
    }

    #[test]
    fn tiny_triangle_with_edges_of_5e_5_is_hit() {
        let a = Vec3::new(0.0, 0.0, 0.0);
        let b = Vec3::new(5e-5, 0.0, 0.0);
        let c = Vec3::new(0.0, 5e-5, 0.0);
        let centroid = (a + b + c) / 3.0;
        let ray = Ray::new(centroid + Vec3::Z, Vec3::NEG_Z);
        assert_f32(ray.intersect_triangle(a, b, c).unwrap(), 1.0, EPS);
        assert_eq!(ray.intersect_triangle(a, a, c), None, "zero edge");
        assert_eq!(
            Ray {
                origin: centroid + Vec3::Z,
                direction: Vec3::ZERO
            }
            .intersect_triangle(a, b, c),
            None,
            "zero direction"
        );
    }

    #[test]
    fn distant_aabb_on_an_axis() {
        let b = Aabb::new(
            Vec3::new(1e5 - 0.5, -0.5, -0.5),
            Vec3::new(1e5 + 0.5, 0.5, 0.5),
        );
        let t = Ray::new(Vec3::ZERO, Vec3::X).intersect_aabb(&b).unwrap();
        assert_f32(t, 1e5 - 0.5, 1e-2);
        assert_eq!(
            Ray::new(Vec3::new(0.0, 2.0, 0.0), Vec3::X).intersect_aabb(&b),
            None
        );
        // Near-parallel: a ray that would only reach the box's lateral extent
        // far beyond it misses; one aimed at its centre hits.
        let slight = Ray::new(Vec3::new(0.0, 2.0, 0.0), Vec3::new(1.0, -1e-6, 0.0));
        assert_eq!(slight.intersect_aabb(&b), None);
        let aimed = Ray::new(Vec3::new(0.0, 2.0, 0.0), Vec3::new(1e5, -2.0, 0.0));
        assert_f32(aimed.intersect_aabb(&b).unwrap(), 1e5 - 0.5, 1e-1);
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

    // ---- Differential tests against the previous implementations ----

    /// Seeded SplitMix64, so the sweeps are reproducible without a dependency.
    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        /// Uniform in `[0, 1)`.
        fn unit(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
        }

        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.unit()
        }

        /// Log-uniform in `[lo, hi]`.
        fn log_range(&mut self, lo: f64, hi: f64) -> f64 {
            (lo.ln() + (hi.ln() - lo.ln()) * self.unit()).exp()
        }

        fn chance(&mut self, p: f64) -> bool {
            self.unit() < p
        }

        /// Uniform in the cube `[-1, 1]³`.
        fn cube(&mut self) -> D3 {
            D3::new(
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
            )
        }

        /// Uniform on the unit sphere.
        fn unit_vector(&mut self) -> D3 {
            loop {
                let v = self.cube();
                let l = v.length_squared();
                if l > 1e-6 && l <= 1.0 {
                    return v / l.sqrt();
                }
            }
        }
    }

    impl D3 {
        fn new(x: f64, y: f64, z: f64) -> Self {
            Self(x, y, z)
        }

        fn normalize(self) -> Self {
            self / self.length()
        }
    }

    impl std::ops::Add for D3 {
        type Output = Self;
        fn add(self, o: Self) -> Self {
            Self(self.0 + o.0, self.1 + o.1, self.2 + o.2)
        }
    }

    impl std::ops::Neg for D3 {
        type Output = Self;
        fn neg(self) -> Self {
            Self(-self.0, -self.1, -self.2)
        }
    }

    impl std::ops::Mul<f64> for D3 {
        type Output = Self;
        fn mul(self, k: f64) -> Self {
            Self(self.0 * k, self.1 * k, self.2 * k)
        }
    }

    impl std::ops::Div<f64> for D3 {
        type Output = Self;
        fn div(self, k: f64) -> Self {
            Self(self.0 / k, self.1 / k, self.2 / k)
        }
    }

    fn f32v(v: D3) -> Vec3 {
        Vec3::new(v.0 as f32, v.1 as f32, v.2 as f32)
    }

    /// The sphere test before this version: the quadratic solved in `f64`.
    fn sphere_f64(ray: &Ray, sphere: &BoundingSphere) -> Option<f32> {
        let direction = f64v(ray.direction);
        let a = direction.dot(direction);
        if a <= f64::from(PARALLEL_EPSILON) {
            return None;
        }
        let oc = f64v(ray.origin) - f64v(sphere.center);
        let radius = f64::from(sphere.radius);
        let c = oc.dot(oc) - radius * radius;
        if c <= 0.0 {
            return Some(0.0);
        }
        let half_b = oc.dot(direction);
        if half_b > 0.0 {
            return None;
        }
        let discriminant = half_b * half_b - a * c;
        if discriminant < 0.0 {
            return None;
        }
        let t = (-half_b - discriminant.sqrt()) / a;
        Some(t.max(0.0) as f32)
    }

    /// What the reference triangle test computed on the way.
    struct TriangleTrace {
        t: Option<f32>,
        u: f32,
        v: f32,
        /// `det / (|edge1| · |edge2| · |d|)`.
        sines: f32,
        /// The products in `t · det = edge2 · (s × edge1)` come close to the
        /// ends of the normal `f32` range (lengths above about 2e12 or below
        /// about 2e-11): overflow or lost precision decides the result.
        out_of_range: bool,
    }

    /// The triangle test before this version (unsquared degeneracy test
    /// first), also returning its intermediate values.
    fn triangle_reference(ray: &Ray, a: Vec3, b: Vec3, c: Vec3) -> TriangleTrace {
        let edge1 = b - a;
        let edge2 = c - a;
        let scale = edge1.length() * edge2.length() * ray.direction.length();
        let p = ray.direction.cross(edge2);
        let det = edge1.dot(p);
        let inv_det = 1.0 / det;
        let s = ray.origin - a;
        let u = s.dot(p) * inv_det;
        let q = s.cross(edge1);
        let v = ray.direction.dot(q) * inv_det;
        let t = edge2.dot(q) * inv_det;
        let hit = scale != 0.0
            && det.abs() > TRIANGLE_DET_EPSILON * scale
            && (0.0..=1.0).contains(&u)
            && !(v < 0.0 || u + v > 1.0)
            && t >= 0.0
            && t.is_finite();
        let cube = f64v(edge2).length() * f64v(s).length() * f64v(edge1).length();
        let numerator_in_range = edge2.dot(q).abs()
            >= edge2.abs().max_element() * (f32::MIN_POSITIVE / TRIANGLE_DET_EPSILON);
        TriangleTrace {
            t: hit.then_some(t),
            u,
            v,
            sines: det / scale,
            out_of_range: !(f64::from(f32::MIN_POSITIVE) * 1e6..=f64::from(f32::MAX) / 16.0)
                .contains(&cube)
                || !(det * det).is_normal()
                || !degeneracy_limit::<false>(edge1, edge2, ray.direction).is_normal()
                || t == 0.0
                || t.is_subnormal()
                || !numerator_in_range,
        }
    }

    /// A random triangle at a random scale from 1e-15 to 1e15, 20% of them
    /// collinear, and a ray aimed at a point in or near it.
    fn random_triangle_case(rng: &mut Rng) -> (Ray, Vec3, Vec3, Vec3) {
        let scale = rng.log_range(1e-15, 1e15);
        let a = rng.cube() * (4.0 * scale);
        let b = a + rng.cube() * scale;
        let c = if rng.chance(0.2) {
            a + (b - a) * rng.range(-1.0, 2.0)
        } else {
            a + rng.cube() * scale
        };
        let (a, b, c) = (f32v(a), f32v(b), f32v(c));
        let (u, v) = (rng.range(-0.25, 1.25), rng.range(-0.25, 1.25));
        let target = f64v(a) + f64v(b - a) * u + f64v(c - a) * v;
        let origin = target + rng.unit_vector() * (scale * rng.log_range(0.1, 10.0));
        let mut direction = target - origin;
        if rng.chance(0.1) {
            direction = -direction;
        }
        (Ray::new(f32v(origin), f32v(direction)), a, b, c)
    }

    /// A ray from a point in `[-100, 100]³` and a sphere at a distance of 1
    /// to 1e6 with a radius of 1e-2 to 1e2, the ray passing the centre at 0
    /// to 2 radii, half of them within 1e-2 of tangent.
    fn random_sphere_case(rng: &mut Rng) -> (Ray, BoundingSphere) {
        let origin = rng.cube() * 100.0;
        let distance = rng.log_range(1.0, 1e6);
        let radius = rng.log_range(1e-2, 1e2);
        let center = origin + rng.unit_vector() * distance;
        let factor = if rng.chance(0.5) {
            1.0 + rng.range(-1.0, 1.0) * rng.log_range(1e-8, 1e-2)
        } else {
            rng.range(0.0, 2.0)
        };
        let side = rng.unit_vector().cross(center - origin).normalize();
        let mut direction = center + side * (radius * factor) - origin;
        if rng.chance(0.1) {
            direction = -direction;
        }
        let ray = Ray::new(f32v(origin), f32v(direction));
        (ray, BoundingSphere::new(f32v(center), radius as f32))
    }

    /// Distance from the sphere's centre to the ray's line, in `f64` from the
    /// `f32` inputs.
    fn line_distance(ray: &Ray, sphere: &BoundingSphere) -> f64 {
        let d = f64v(ray.direction);
        let oc = f64v(ray.origin) - f64v(sphere.center);
        (oc - d * (oc.dot(d) / d.dot(d))).length()
    }

    /// Checks [`Ray::sphere`] against [`sphere_f64`]. `slack` is added to
    /// the distance from the origin to the centre to size the rounding band:
    /// `band = 8·ε·(distance + slack)`.
    ///
    /// - Hit or miss may differ only within `band` of tangent or of the surface.
    /// - Hit distances agree within 1e-4 relative, plus `band` (the entry
    ///   distance is a difference of terms of the size of the distance), plus
    ///   the rounding of `r² − h²` carried through its square root, which
    ///   grows towards tangent (`h` is the distance from the centre to the line).
    fn check_sphere<const F: bool>(ray: &Ray, sphere: &BoundingSphere, slack: f64) {
        let got = ray.sphere::<F>(sphere);
        let want = sphere_f64(ray, sphere);
        let epsilon = f64::from(f32::EPSILON);
        let distance = (f64v(ray.origin) - f64v(sphere.center)).length();
        let band = 8.0 * epsilon * (distance + slack);
        let radius = f64::from(sphere.radius);
        let h = line_distance(ray, sphere);
        let near_tangent = (h - radius).abs() <= band;
        let near_surface = (distance - radius).abs() <= band;
        match (got, want) {
            (Some(t), Some(w)) => {
                let (t, w) = (f64::from(t), f64::from(w));
                let gap = (radius * radius - h * h).max(0.0);
                let gap_error = 8.0 * epsilon * (radius * radius + h * (distance + slack));
                let root_error = (gap_error / gap.sqrt()).min(gap_error.sqrt());
                let tolerance = 1e-4 * w + band + root_error;
                assert!(
                    (t - w).abs() <= tolerance,
                    "{ray:?} {sphere:?}: t {t}, reference {w}, tolerance {tolerance}"
                );
            }
            (None, None) => {}
            _ => assert!(
                near_tangent || near_surface,
                "{ray:?} {sphere:?}: got {got:?}, reference {want:?}"
            ),
        }
    }

    const CASES: usize = 2_000_000;

    #[test]
    fn plain_sphere_and_triangle_match_the_reference() {
        let mut rng = Rng(0x5EED_0001);
        for _ in 0..CASES {
            let (ray, a, b, c) = random_triangle_case(&mut rng);
            let got = ray.triangle::<false>(a, b, c);
            let trace = triangle_reference(&ray, a, b, c);
            if trace.out_of_range {
                continue;
            }
            let want = trace.t;
            assert_eq!(
                got.map(f32::to_bits),
                want.map(f32::to_bits),
                "{ray:?} {a} {b} {c}: got {got:?}, reference {want:?}"
            );
        }
        let mut rng = Rng(0x5EED_0002);
        for _ in 0..CASES {
            let (ray, sphere) = random_sphere_case(&mut rng);
            check_sphere::<false>(&ray, &sphere, 100.0);
        }
    }

    #[test]
    fn fused_path_stays_within_rounding() {
        let mut rng = Rng(0x5EED_0001);
        let mut differences = 0;
        // Differences where `|sines| > 1e-4`, away from the near-collinear
        // triangles whose u and v are mostly rounding.
        let mut well_conditioned = 0;
        for _ in 0..CASES {
            let (ray, a, b, c) = random_triangle_case(&mut rng);
            let got = ray.triangle::<FUSED>(a, b, c);
            let trace = triangle_reference(&ray, a, b, c);
            // Rounding in u, v and t grows as the triangle nears degeneracy:
            // about ε / sines.
            let rounding = 1e-5 + 8.0 * f32::EPSILON / trace.sines.abs();
            let near = |x: f32, boundary: f32| (x - boundary).abs() <= rounding;
            let borderline = near(trace.u, 0.0)
                || near(trace.u, 1.0)
                || near(trace.v, 0.0)
                || near(trace.u + trace.v, 1.0)
                || near(trace.sines.abs(), TRIANGLE_DET_EPSILON)
                || trace.out_of_range;
            match (got, trace.t) {
                (Some(t), Some(w)) => assert!(
                    (t - w).abs() <= 10.0 * rounding * w || borderline,
                    "{ray:?} {a} {b} {c}: t {t}, reference {w}"
                ),
                (None, None) => {}
                _ => {
                    assert!(
                        borderline,
                        "{ray:?} {a} {b} {c}: got {got:?}, reference {:?} u {} v {} sines {}",
                        trace.t, trace.u, trace.v, trace.sines
                    );
                    differences += 1;
                    if trace.sines.abs() > 1e-4 && !trace.out_of_range {
                        well_conditioned += 1;
                    }
                }
            }
        }
        println!(
            "fused triangle: {differences} hit-or-miss differences in {CASES}, \
             {well_conditioned} of them with |sines| > 1e-4"
        );
        assert!(
            well_conditioned < CASES / 10_000,
            "{well_conditioned} differences"
        );
        let mut rng = Rng(0x5EED_0002);
        for _ in 0..CASES {
            let (ray, sphere) = random_sphere_case(&mut rng);
            check_sphere::<FUSED>(&ray, &sphere, 100.0);
        }
    }

    #[test]
    fn inside_origins() {
        let mut rng = Rng(0x5EED_0003);
        for _ in 0..1_000_000 {
            let radius = rng.log_range(1e-2, 1e6);
            let center = rng.cube() * (4.0 * radius);
            let origin = center + rng.unit_vector() * (radius * rng.range(0.0, 2.0));
            let ray = Ray::new(f32v(origin), f32v(rng.unit_vector()));
            let sphere = BoundingSphere::new(f32v(center), radius as f32);
            let distance = (f64v(ray.origin) - f64v(sphere.center)).length();
            let radius = f64::from(sphere.radius);
            if (distance / radius - 1.0).abs() <= 1e-4 {
                continue;
            }
            if distance < radius {
                assert_eq!(
                    ray.intersect_sphere(&sphere),
                    Some(0.0),
                    "{ray:?} {sphere:?}"
                );
                assert_eq!(sphere_f64(&ray, &sphere), Some(0.0), "{ray:?} {sphere:?}");
            } else {
                check_sphere::<FUSED>(&ray, &sphere, radius);
            }
        }
    }

    #[test]
    fn nan_inputs_miss() {
        let ray = Ray::new(Vec3::ZERO, Vec3::NEG_Z);
        let sphere = BoundingSphere::new(Vec3::new(0.0, 0.0, -10.0), 2.0);
        assert!(ray.intersect_sphere(&sphere).is_some());
        let nan = Vec3::splat(f32::NAN);
        for direction in [nan, Vec3::new(0.0, f32::NAN, -1.0)] {
            assert_sphere_paths(Ray { direction, ..ray }, sphere, None);
        }
        for origin in [nan, Vec3::new(0.0, f32::NAN, 0.0)] {
            let ray = Ray { origin, ..ray };
            assert_eq!(ray.intersect_sphere(&sphere), None, "origin {origin}");
            assert_eq!(ray.sphere::<false>(&sphere), None, "origin {origin}");
        }
        for center in [nan, Vec3::new(0.0, 0.0, f32::NAN)] {
            let sphere = BoundingSphere { center, ..sphere };
            assert_eq!(ray.intersect_sphere(&sphere), None, "centre {center}");
            assert_eq!(ray.sphere::<false>(&sphere), None, "centre {center}");
        }
        let sphere = BoundingSphere {
            radius: f32::NAN,
            ..sphere
        };
        assert_eq!(ray.intersect_sphere(&sphere), None);
        assert_eq!(ray.sphere::<false>(&sphere), None);
        // Pointing away from the centre goes through the inside test.
        let away = Ray::new(Vec3::ZERO, Vec3::Z);
        assert_eq!(away.intersect_sphere(&sphere), None);
        let ray = Ray {
            origin: nan,
            ..away
        };
        let sphere = BoundingSphere::new(Vec3::ZERO, 2.0);
        assert_eq!(ray.intersect_sphere(&sphere), None);
    }

    #[test]
    fn huge_and_tiny_triangles_take_the_exact_path() {
        let (a, b, c) = (
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        );
        for scale in [1e12_f32, 1e-13] {
            let (a, b, c) = (a * scale, b * scale, c * scale);
            let centroid = (a + b + c) / 3.0;
            let height = 3.0 * scale;
            let ray = Ray::new(centroid + Vec3::Z * height, Vec3::NEG_Z);
            // The squares leave the normal range in both cases.
            let limit = degeneracy_limit::<false>(b - a, c - a, ray.direction);
            assert!(!limit.is_normal(), "scale {scale}: limit {limit}");
            for t in [
                ray.intersect_triangle(a, b, c),
                ray.triangle::<false>(a, b, c),
            ] {
                let t = t.unwrap_or_else(|| panic!("scale {scale}: centroid missed"));
                assert_f32(t, height, height * 1e-5);
            }
            let collinear = (a + b) / 2.0;
            assert_eq!(ray.intersect_triangle(a, b, collinear), None);
            assert_eq!(ray.triangle::<false>(a, b, collinear), None);
        }
    }

    fn assert_triangle_paths(ray: Ray, [a, b, c]: [Vec3; 3], expected: Option<f32>) {
        for actual in [
            ray.intersect_triangle(a, b, c),
            ray.triangle::<true>(a, b, c),
            ray.triangle::<false>(a, b, c),
        ] {
            match (actual, expected) {
                (Some(actual), Some(expected)) => {
                    let epsilon = (expected * 1e-6).max(f32::from_bits(1));
                    assert_f32(actual, expected, epsilon);
                }
                _ => assert_eq!(actual, expected, "{ray:?}, {a}, {b}, {c}"),
            }
        }
    }

    #[test]
    fn triangles_survive_extreme_edge_lengths_from_both_sides() {
        for scale in [
            f32::from_bits(4),
            f32::MIN_POSITIVE * 0.5,
            1e-20,
            1e20,
            f32::MAX * 0.5,
        ] {
            let [a, b, c] = [Vec3::ZERO, Vec3::X * scale, Vec3::Y * scale];
            let inner = scale * 0.25;
            let outer = scale * 0.75;
            for sign in [-1.0, 1.0] {
                let ray = Ray {
                    origin: Vec3::new(inner, inner, sign),
                    direction: Vec3::NEG_Z * (sign * 2.0),
                };
                assert_triangle_paths(ray, [a, b, c], Some(0.5));
                assert_triangle_paths(ray, [a, c, b], Some(0.5));
                assert_triangle_paths(ray, [a, b, b * 0.5], None);
                assert_triangle_paths(
                    Ray {
                        direction: Vec3::X,
                        ..ray
                    },
                    [a, b, c],
                    None,
                );
                let outside = Ray {
                    origin: Vec3::new(outer, outer, sign),
                    ..ray
                };
                assert_triangle_paths(outside, [a, b, c], None);
            }
        }
    }

    #[test]
    fn original_coordinates_and_parameter_survive_extreme_differences() {
        let huge = f32::MAX;
        let vertices = [
            Vec3::new(-huge, -huge, -huge),
            Vec3::new(huge, -huge, -huge),
            Vec3::new(-huge, huge, -huge),
        ];
        let origin = Vec3::new(-huge * 0.5, -huge * 0.5, huge);
        let ray = Ray {
            origin,
            direction: Vec3::NEG_Z * huge,
        };
        assert_triangle_paths(ray, vertices, Some(2.0));
        assert_triangle_paths(
            Ray {
                direction: Vec3::NEG_Z,
                ..ray
            },
            vertices,
            None,
        );
        assert_triangle_paths(
            Ray {
                direction: Vec3::Z * huge,
                ..ray
            },
            vertices,
            None,
        );
        for invalid in [f32::NAN, f32::INFINITY] {
            let bad_vertex = [Vec3::new(invalid, 0.0, 0.0), vertices[1], vertices[2]];
            assert_triangle_paths(ray, bad_vertex, None);
            assert_triangle_paths(
                Ray {
                    direction: Vec3::new(0.0, invalid, 1.0),
                    ..ray
                },
                vertices,
                None,
            );
            assert_triangle_paths(
                Ray {
                    origin: Vec3::new(origin.x, origin.y, invalid),
                    ..ray
                },
                vertices,
                None,
            );
        }

        let small = f32::from_bits(8);
        let vertices = [Vec3::ZERO, Vec3::X * 0.5, Vec3::Y * 0.5];
        let ray = Ray {
            origin: Vec3::new(0.125, 0.125, small * 2.0),
            direction: Vec3::NEG_Z * small,
        };
        assert_triangle_paths(ray, vertices, Some(2.0));
        let smallest = f32::from_bits(1);
        let ray = Ray {
            origin: Vec3::new(0.125, 0.125, smallest),
            direction: Vec3::NEG_Z,
        };
        assert_eq!(
            ray.triangle::<true>(vertices[0], vertices[1], vertices[2]),
            Some(smallest)
        );
        assert_eq!(
            ray.triangle::<false>(vertices[0], vertices[1], vertices[2]),
            Some(smallest)
        );
        assert_triangle_paths(
            Ray {
                direction: Vec3::Z,
                ..ray
            },
            vertices,
            None,
        );
    }

    #[test]
    fn subnormal_cross_component_does_not_round_away_hit_parameter() {
        let vertices = [Vec3::ZERO, Vec3::X * 0.5, Vec3::Y * 1e18];
        let origin = Vec3::new(0.125, 2.5e17, f32::from_bits(3));
        let ray = Ray {
            origin,
            direction: Vec3::NEG_Z * 1e-10,
        };
        let expected = f64::from(origin.z) / -f64::from(ray.direction.z);
        assert_triangle_paths(ray, vertices, Some(expected as f32));
    }

    #[test]
    fn relative_parallel_tolerance_and_subnormal_cross_products() {
        for scale in [1e-20, 1e20] {
            let vertices = [Vec3::ZERO, Vec3::X * scale, Vec3::Y * scale];
            let ray = Ray {
                origin: Vec3::new(scale * 0.25, scale * 0.25, scale * 1e-6),
                direction: Vec3::new(scale * 0.125, 0.0, scale * -1e-6),
            };
            assert_triangle_paths(ray, vertices, Some(1.0));
            let nearly_parallel = Ray {
                origin: Vec3::new(ray.origin.x, ray.origin.y, scale * 1e-9),
                direction: Vec3::new(ray.direction.x, 0.0, scale * -1e-9),
            };
            assert_triangle_paths(nearly_parallel, vertices, None);
        }
        // Quantizing p.x before the determinant is formed overestimates v,
        // which would put u + v above one even though the ray hits.
        let [a, b, c] = [Vec3::ZERO, Vec3::X * 1e30, Vec3::Y * 1e-20];
        let ray = Ray {
            origin: Vec3::new(3e29, 6e-21, 2e-25),
            direction: Vec3::NEG_Z * 2e-25,
        };
        for p in [
            cross::<true>(ray.direction, c),
            cross::<false>(ray.direction, c),
        ] {
            assert!(p.x.is_subnormal());
            let det = b.dot(p);
            assert!((det * det).is_normal());
            assert!(ray.origin.dot(p) / det + ray.direction.dot(ray.origin.cross(b)) / det > 1.0);
        }
        assert_triangle_paths(ray, [a, b, c], Some(1.0));
    }

    #[test]
    fn triangle_subnormal_numerator_preserves_normal_hit_parameter() {
        let power = |exponent| 2.0_f32.powi(exponent);
        let vertices = [Vec3::ZERO, Vec3::X, Vec3::Y * power(-50)];
        let ray = Ray {
            origin: Vec3::new(0.25, power(-52), 3.0 * power(-100)),
            direction: Vec3::NEG_Z * power(20),
        };
        assert_triangle_paths(ray, vertices, Some(3.0 * power(-120)));
    }

    #[test]
    fn triangle_subnormal_cross_component_does_not_create_a_barycentric_miss() {
        let power = |exponent| 2.0_f32.powi(exponent);
        let vertices = [
            Vec3::ZERO,
            Vec3::X * power(-74),
            Vec3::Y * (3.0 * power(-76)),
        ];
        let ray = Ray {
            origin: Vec3::new(power(-75), 9.0 * power(-79), 1.0),
            direction: Vec3::NEG_Z * power(90),
        };
        assert_triangle_paths(ray, vertices, Some(power(-90)));
    }

    #[test]
    fn triangle_underflow_does_not_turn_a_distant_outside_ray_into_a_hit() {
        let power = |exponent| 2.0_f32.powi(exponent);
        let a = Vec3::ZERO;
        let c = Vec3::new(0.0, power(-75), 1.0);
        // The intersection with x = 0 lies at (0, 2^-25, 0), outside both
        // windings. The tiny cross component is important because the
        // corresponding origin component is so large.
        let mut failures = Vec::new();
        for edge_scale in [power(-50), power(-35)] {
            let b = Vec3::NEG_Y * edge_scale;
            for sign in [-1.0, 1.0] {
                let ray = Ray {
                    origin: Vec3::new(-sign * power(125), power(-25), sign * power(50)),
                    direction: Vec3::new(sign, 0.0, -sign * power(-75)),
                };
                for [a, b, c] in [[a, b, c], [a, c, b]] {
                    assert_eq!(plane_reference(ray, [a, b, c]), None);
                    let hits = [
                        ray.intersect_triangle(a, b, c),
                        ray.triangle::<true>(a, b, c),
                        ray.triangle::<false>(a, b, c),
                    ];
                    if hits.iter().any(Option::is_some) {
                        failures.push((sign, b, c, hits));
                    }
                }
            }
        }
        assert!(failures.is_empty(), "{failures:?}");
    }

    #[test]
    fn triangle_hit_rounded_down_to_max_must_fit_the_parameter_range() {
        let a = Vec3::NEG_Z * 2.0_f32.powi(102);
        let ray = Ray {
            origin: Vec3::new(0.25, 0.25, f32::MAX),
            direction: Vec3::NEG_Z,
        };
        assert_triangle_paths(ray, [a, a + Vec3::X, a + Vec3::Y], None);
        let [a, b, c] = [Vec3::ZERO, Vec3::X, Vec3::Y];
        for z in [f32::from_bits(f32::MAX.to_bits() - 1), f32::MAX] {
            let ray = Ray {
                origin: Vec3::new(0.25, 0.25, z),
                ..ray
            };
            assert_eq!(ray.intersect_triangle(a, b, c), Some(z));
            assert_eq!(ray.triangle::<true>(a, b, c), Some(z));
            assert_eq!(ray.triangle::<false>(a, b, c), Some(z));
        }
    }

    // Intersect the plane first, then test the three inside half-spaces.
    // This is independent of the production Möller–Trumbore computation.
    fn plane_reference(ray: Ray, vertices: [Vec3; 3]) -> Option<f32> {
        let [a, b, c] = vertices.map(f64v);
        let direction = f64v(ray.direction);
        let origin = f64v(ray.origin);
        let normal = (b - a).cross(c - a);
        let approach = normal.dot(direction);
        let scale = (b - a).length() * (c - a).length() * direction.length();
        if approach.abs() <= f64::from(TRIANGLE_DET_EPSILON) * scale {
            return None;
        }
        let t = (a - origin).dot(normal) / approach;
        if !(0.0..=f64::from(f32::MAX)).contains(&t) {
            return None;
        }
        let point = origin + direction * t;
        [(a, b), (b, c), (c, a)]
            .into_iter()
            .all(|(from, to)| (to - from).cross(point - from).dot(normal) >= 0.0)
            .then_some(t as f32)
    }
    #[test]
    fn extreme_triangle_cases_match_a_double_precision_plane_test() {
        for scale in [
            1e-42, 1e-30, 1e-20, 1e-12, 1e-5, 1e5, 1e12, 1e20, 1e30, 1e37,
        ] {
            let vertices = [Vec3::ZERO, Vec3::X * scale, Vec3::Y * scale];
            for speed in [1e-42, 1e-20, 1.0, 1e20, 1e37] {
                for x in [-0.125, 0.25, 0.875] {
                    for sign in [-1.0, 1.0] {
                        let ray = Ray {
                            origin: Vec3::new(x * scale, scale * 0.25, scale * sign),
                            direction: Vec3::NEG_Z * (speed * sign),
                        };
                        assert_triangle_paths(ray, vertices, plane_reference(ray, vertices));
                    }
                }
            }
        }
    }

    #[test]
    fn triangle_intersections_at_range_guard_boundaries() {
        let adjacent = |value: f32| {
            let bits = value.to_bits();
            [f32::from_bits(bits - 1), value, f32::from_bits(bits + 1)]
        };
        let [below, at, above] = adjacent(2.0_f32.powi(80));
        for (squared_lengths, expected) in [
            (below, true),
            (at, true),
            (above, false),
            (f32::INFINITY, false),
            (f32::NAN, false),
        ] {
            assert_eq!(
                triangle_intermediates_in_range(1.0, squared_lengths),
                expected
            );
        }
        let [a, b, c] = [Vec3::ZERO, Vec3::X, Vec3::Y];
        for center in [2.0_f32.powi(-63), 2.0_f32.powi(64)] {
            for det in adjacent(center) {
                assert_eq!(triangle_det_in_range(det), (det * det).is_normal());
                for coordinate in adjacent(2.0_f32.powi(-32)) {
                    for (x, y) in [(0.25, 0.25), (-coordinate, 0.25), (0.25, -coordinate)] {
                        for sign in [-1.0, 1.0] {
                            let ray = Ray {
                                origin: Vec3::new(x, y, sign * det),
                                direction: Vec3::NEG_Z * (sign * det),
                            };
                            for vertices in [[a, b, c], [a, c, b]] {
                                assert_triangle_paths(
                                    ray,
                                    vertices,
                                    plane_reference(ray, vertices),
                                );
                            }
                        }
                    }
                }
            }
        }
        for component in adjacent(2.0_f32.powi(40)) {
            let direction = Vec3::NEG_Z * 2.0;
            let rays = [
                Ray {
                    origin: Vec3::new(0.25, 0.25, component),
                    direction,
                },
                Ray {
                    origin: Vec3::new(0.75, 0.75, component),
                    direction,
                },
            ];
            for ray in rays {
                let vertices = [a, b, c];
                assert_triangle_paths(ray, vertices, plane_reference(ray, vertices));
            }
        }
    }

    /// ns per call of the four cases; not asserted. Run with
    /// `cargo test --release -p engine-core ray::tests::perf_report -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing report, run on demand in release"]
    fn perf_report() {
        use std::hint::black_box;
        use std::time::Instant;

        const INPUTS: usize = 1024;
        const ROUNDS: usize = 1024;
        const RUNS: usize = 9;

        /// Median, min and max ns per call over `RUNS` runs of
        /// `ROUNDS · INPUTS` calls (about one million).
        fn time<T>(inputs: &[T], mut call: impl FnMut(&T) -> Option<f32>) -> [f64; 3] {
            let mut run = || {
                let start = Instant::now();
                let mut hits = 0_u32;
                for _ in 0..ROUNDS {
                    for input in black_box(inputs) {
                        hits += u32::from(black_box(call(input)).is_some());
                    }
                }
                black_box(hits);
                start.elapsed().as_secs_f64() * 1e9 / (ROUNDS * inputs.len()) as f64
            };
            run();
            let mut ns: Vec<f64> = (0..RUNS).map(|_| run()).collect();
            ns.sort_by(f64::total_cmp);
            [ns[RUNS / 2], ns[0], ns[RUNS - 1]]
        }

        let mut rng = Rng(0x5EED_0004);
        let mut spheres = |offset: f64| -> Vec<(Ray, BoundingSphere)> {
            (0..INPUTS)
                .map(|_| {
                    let origin = rng.cube() * 10.0;
                    let center = origin + rng.unit_vector() * rng.range(5.0, 50.0);
                    let side = rng.unit_vector().cross(center - origin).normalize();
                    let target = center + side * offset;
                    let ray = Ray::new(f32v(origin), f32v(target - origin));
                    (ray, BoundingSphere::new(f32v(center), 1.0))
                })
                .collect()
        };
        let sphere_hits = spheres(0.5);
        let sphere_misses = spheres(1.5);
        let mut triangles = |hit: bool| -> Vec<(Ray, [Vec3; 3])> {
            (0..INPUTS)
                .map(|_| {
                    let a = rng.cube() * 10.0;
                    let (b, c) = (a + rng.cube(), a + rng.cube());
                    let (u, v) = if hit { (0.3, 0.3) } else { (0.8, 0.8) };
                    let target = a + (b - a) * u + (c - a) * v;
                    let origin = target + rng.unit_vector() * rng.range(5.0, 50.0);
                    let ray = Ray::new(f32v(origin), f32v(target - origin));
                    (ray, [f32v(a), f32v(b), f32v(c)])
                })
                .collect()
        };
        let triangle_hits = triangles(true);
        let triangle_misses = triangles(false);

        let report = |name: &str, [median, min, max]: [f64; 3]| {
            println!("{name:<14} {median:6.2} ns/call (min {min:.2}, max {max:.2})");
        };
        let sphere = |(ray, sphere): &(Ray, BoundingSphere)| ray.intersect_sphere(sphere);
        let triangle = |(ray, [a, b, c]): &(Ray, [Vec3; 3])| ray.intersect_triangle(*a, *b, *c);
        report("sphere hit", time(&sphere_hits, sphere));
        report("sphere miss", time(&sphere_misses, sphere));
        report("triangle hit", time(&triangle_hits, triangle));
        report("triangle miss", time(&triangle_misses, triangle));
    }
}
