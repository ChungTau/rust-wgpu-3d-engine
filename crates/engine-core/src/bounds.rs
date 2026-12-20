//! Bounding volumes: axis-aligned boxes and spheres.

use glam::{Mat3, Mat4, Vec3};

/// An axis-aligned bounding box defined by its minimum and maximum corners.
///
/// A box is *empty* when any component of `min` exceeds the corresponding
/// component of `max`; [`Aabb::EMPTY`] is the canonical empty box and the
/// identity element of [`Aabb::union`]. Boxes are closed: points on the
/// boundary are contained.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    /// Minimum corner.
    pub min: Vec3,
    /// Maximum corner.
    pub max: Vec3,
}

impl Default for Aabb {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Aabb {
    /// The empty box (`min = +∞`, `max = −∞`). Contains nothing; the union
    /// of `EMPTY` with any box is that box.
    pub const EMPTY: Self = Self {
        min: Vec3::INFINITY,
        max: Vec3::NEG_INFINITY,
    };

    /// Creates a box from its corners. No validation is performed.
    #[inline]
    pub const fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    /// Creates the smallest box containing all `points`; [`Aabb::EMPTY`] if
    /// there are none.
    pub fn from_points<I>(points: I) -> Self
    where
        I: IntoIterator<Item = Vec3>,
    {
        points.into_iter().fold(Self::EMPTY, |mut aabb, p| {
            aabb.expand_to_include(p);
            aabb
        })
    }

    /// Creates a box from its centre and half extents (half the size along
    /// each axis). Negative half extents are treated as their absolute value.
    #[inline]
    pub fn from_center_half_extents(center: Vec3, half_extents: Vec3) -> Self {
        let h = half_extents.abs();
        Self {
            min: center - h,
            max: center + h,
        }
    }

    /// Returns `true` if the box contains no points.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.min.cmpgt(self.max).any()
    }

    /// The centre of the box (`Vec3::ZERO` for an empty box).
    #[inline]
    pub fn center(&self) -> Vec3 {
        if self.is_empty() {
            Vec3::ZERO
        } else {
            (self.min + self.max) * 0.5
        }
    }

    /// Half the size of the box along each axis (`Vec3::ZERO` for an empty
    /// box).
    #[inline]
    pub fn half_extents(&self) -> Vec3 {
        self.size() * 0.5
    }

    /// The size of the box along each axis (`Vec3::ZERO` for an empty box).
    #[inline]
    pub fn size(&self) -> Vec3 {
        if self.is_empty() {
            Vec3::ZERO
        } else {
            self.max - self.min
        }
    }

    /// The smallest box containing both `self` and `other`.
    #[inline]
    #[must_use]
    pub fn union(&self, other: &Aabb) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    /// Grows the box to contain `point`.
    #[inline]
    pub fn expand_to_include(&mut self, point: Vec3) {
        self.min = self.min.min(point);
        self.max = self.max.max(point);
    }

    /// Returns `true` if `point` lies inside or on the boundary of the box.
    #[inline]
    pub fn contains_point(&self, point: Vec3) -> bool {
        point.cmpge(self.min).all() && point.cmple(self.max).all()
    }

    /// Returns `true` if the two boxes overlap or touch.
    #[inline]
    pub fn intersects_aabb(&self, other: &Aabb) -> bool {
        !self.is_empty()
            && !other.is_empty()
            && self.min.cmple(other.max).all()
            && other.min.cmple(self.max).all()
    }

    /// The axis-aligned box enclosing this box after an affine transform.
    ///
    /// Uses the centre/extent method (exact bounds of the 8 transformed
    /// corners). `matrix` must be affine; projective matrices are not
    /// supported. An empty box stays empty.
    ///
    /// This is conservative for the geometry inside the box: under rotation
    /// the result can be larger than the tightest box around the transformed
    /// geometry. For exact mesh bounds use
    /// [`MeshData::bounds_transformed`](crate::MeshData::bounds_transformed).
    #[must_use]
    pub fn transformed(&self, matrix: &Mat4) -> Self {
        if self.is_empty() {
            return Self::EMPTY;
        }
        let center = matrix.transform_point3(self.center());
        let abs = Mat3::from_mat4(*matrix).abs();
        let extents = abs * self.half_extents();
        Self {
            min: center - extents,
            max: center + extents,
        }
    }

    /// The sphere centred on the box that passes through its corners.
    #[inline]
    pub fn bounding_sphere(&self) -> BoundingSphere {
        BoundingSphere::from_aabb(self)
    }

    /// The 8 corners of the box.
    pub fn corners(&self) -> [Vec3; 8] {
        let (a, b) = (self.min, self.max);
        [
            Vec3::new(a.x, a.y, a.z),
            Vec3::new(b.x, a.y, a.z),
            Vec3::new(a.x, b.y, a.z),
            Vec3::new(b.x, b.y, a.z),
            Vec3::new(a.x, a.y, b.z),
            Vec3::new(b.x, a.y, b.z),
            Vec3::new(a.x, b.y, b.z),
            Vec3::new(b.x, b.y, b.z),
        ]
    }
}

/// A bounding sphere.
///
/// A sphere with radius 0 contains only its centre.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundingSphere {
    /// Centre of the sphere.
    pub center: Vec3,
    /// Radius of the sphere (non-negative).
    pub radius: f32,
}

impl Default for BoundingSphere {
    fn default() -> Self {
        Self {
            center: Vec3::ZERO,
            radius: 0.0,
        }
    }
}

impl BoundingSphere {
    /// Creates a sphere from centre and radius. A negative radius is
    /// replaced by its absolute value.
    #[inline]
    pub fn new(center: Vec3, radius: f32) -> Self {
        Self {
            center,
            radius: radius.abs(),
        }
    }

    /// Creates a sphere containing all `points`: centred on their bounding
    /// box, with the radius set to the largest distance from that centre.
    ///
    /// This is not the minimal enclosing sphere, but it is tight for typical
    /// meshes and cheap (two passes). With no points the result is the
    /// default sphere (origin, radius 0).
    pub fn from_points<I>(points: I) -> Self
    where
        I: IntoIterator<Item = Vec3>,
        I::IntoIter: Clone,
    {
        let iter = points.into_iter();
        let aabb = Aabb::from_points(iter.clone());
        if aabb.is_empty() {
            return Self::default();
        }
        let center = aabb.center();
        let radius_sq = iter.fold(0.0_f32, |r, p| r.max(p.distance_squared(center)));
        Self {
            center,
            radius: radius_sq.sqrt(),
        }
    }

    /// The sphere centred on `aabb` passing through its corners (the default
    /// sphere for an empty box).
    #[inline]
    pub fn from_aabb(aabb: &Aabb) -> Self {
        if aabb.is_empty() {
            return Self::default();
        }
        Self {
            center: aabb.center(),
            radius: aabb.half_extents().length(),
        }
    }

    /// Returns `true` if `point` lies inside or on the sphere.
    #[inline]
    pub fn contains_point(&self, point: Vec3) -> bool {
        point.distance_squared(self.center) <= self.radius * self.radius
    }

    /// The smallest sphere containing both spheres.
    #[must_use]
    pub fn union(&self, other: &BoundingSphere) -> Self {
        let offset = other.center - self.center;
        let distance = offset.length();
        if distance + other.radius <= self.radius {
            return *self;
        }
        if distance + self.radius <= other.radius {
            return *other;
        }
        let radius = (distance + self.radius + other.radius) * 0.5;
        // distance > 0 here: otherwise one sphere would contain the other.
        let center = self.center + offset * ((radius - self.radius) / distance);
        Self { center, radius }
    }

    /// The sphere enclosing this sphere after an affine transform.
    ///
    /// The radius is scaled by an upper bound of the largest stretch of
    /// `matrix` (exact for rotations with axis scales), so the result also
    /// contains the transformed sphere under non-uniform scale and shear.
    #[must_use]
    pub fn transformed(&self, matrix: &Mat4) -> Self {
        // The largest stretch of the upper 3x3 `A` is the square root of the
        // largest eigenvalue of `AᵀA`, which is at most its largest absolute
        // row sum. For rotations with any axis scales `AᵀA` is diagonal and
        // this is the longest column; under shear it stays an upper bound.
        let a = Mat3::from_mat4(*matrix);
        let gram = (a.transpose() * a).abs();
        let max_row_sum = (gram.x_axis + gram.y_axis + gram.z_axis).max_element();
        Self {
            center: matrix.transform_point3(self.center),
            radius: self.radius * max_row_sum.sqrt(),
        }
    }

    /// The axis-aligned box enclosing the sphere.
    #[inline]
    pub fn to_aabb(&self) -> Aabb {
        Aabb::from_center_half_extents(self.center, Vec3::splat(self.radius))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::*;
    use glam::Quat;

    fn unit_box() -> Aabb {
        Aabb::new(Vec3::splat(-1.0), Vec3::splat(1.0))
    }

    #[test]
    fn empty_box_behaviour() {
        let e = Aabb::EMPTY;
        assert!(e.is_empty());
        assert_eq!(Aabb::default(), e);
        assert!(!e.contains_point(Vec3::ZERO));
        assert_eq!(e.size(), Vec3::ZERO);
        assert_eq!(e.center(), Vec3::ZERO);
        assert_eq!(e.union(&unit_box()), unit_box());
        assert!(!e.intersects_aabb(&unit_box()));
        assert!(
            e.transformed(&Mat4::from_scale(Vec3::splat(2.0)))
                .is_empty()
        );
        assert!(Aabb::from_points(std::iter::empty()).is_empty());
    }

    #[test]
    fn from_points_and_queries() {
        let b = Aabb::from_points([
            Vec3::new(1.0, -2.0, 3.0),
            Vec3::new(-1.0, 4.0, 0.0),
            Vec3::new(0.0, 0.0, 5.0),
        ]);
        assert_eq!(b.min, Vec3::new(-1.0, -2.0, 0.0));
        assert_eq!(b.max, Vec3::new(1.0, 4.0, 5.0));
        assert_vec3(b.center(), Vec3::new(0.0, 1.0, 2.5), EPS);
        assert_vec3(b.size(), Vec3::new(2.0, 6.0, 5.0), EPS);
        assert_vec3(b.half_extents(), Vec3::new(1.0, 3.0, 2.5), EPS);
        assert!(b.contains_point(Vec3::new(1.0, 4.0, 5.0)));
        assert!(!b.contains_point(Vec3::new(1.1, 0.0, 1.0)));
        assert!(!b.is_empty());
        // A single point is a degenerate but non-empty box.
        assert!(!Aabb::from_points([Vec3::ONE]).is_empty());
    }

    #[test]
    fn center_half_extents_round_trip() {
        let b = Aabb::from_center_half_extents(Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.5, -1.0, 2.0));
        assert_vec3(b.center(), Vec3::new(1.0, 2.0, 3.0), EPS);
        assert_vec3(b.half_extents(), Vec3::new(0.5, 1.0, 2.0), EPS);
    }

    #[test]
    fn union_and_expand() {
        let a = Aabb::new(Vec3::ZERO, Vec3::ONE);
        let b = Aabb::new(Vec3::splat(2.0), Vec3::splat(3.0));
        let u = a.union(&b);
        assert_eq!(u, Aabb::new(Vec3::ZERO, Vec3::splat(3.0)));
        let mut c = a;
        c.expand_to_include(Vec3::new(-1.0, 0.5, 4.0));
        assert_eq!(
            c,
            Aabb::new(Vec3::new(-1.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 4.0))
        );
    }

    #[test]
    fn intersection() {
        let a = Aabb::new(Vec3::ZERO, Vec3::ONE);
        assert!(a.intersects_aabb(&Aabb::new(Vec3::splat(0.5), Vec3::splat(2.0))));
        assert!(
            a.intersects_aabb(&Aabb::new(Vec3::ONE, Vec3::splat(2.0))),
            "touching"
        );
        assert!(!a.intersects_aabb(&Aabb::new(Vec3::new(1.5, 0.0, 0.0), Vec3::splat(2.0))));
    }

    #[test]
    fn transformed_matches_corner_bounds() {
        let b = Aabb::new(Vec3::new(-1.0, 0.0, 2.0), Vec3::new(3.0, 1.0, 4.0));
        let m = Mat4::from_scale_rotation_translation(
            Vec3::new(2.0, 0.5, 1.0),
            Quat::from_euler(glam::EulerRot::XYZ, 0.3, 0.9, -0.4),
            Vec3::new(5.0, -1.0, 0.0),
        );
        let expected = Aabb::from_points(b.corners().map(|c| m.transform_point3(c)));
        let got = b.transformed(&m);
        assert_vec3(got.min, expected.min, 1e-4);
        assert_vec3(got.max, expected.max, 1e-4);
    }

    #[test]
    fn sphere_from_points_contains_all() {
        let pts = [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(0.0, 3.0, 0.0),
            Vec3::new(0.2, 0.1, -0.5),
        ];
        let s = BoundingSphere::from_points(pts);
        for p in pts {
            assert!(s.contains_point(p + (s.center - p) * 1e-5), "{p:?}");
        }
        assert_vec3(s.center, Vec3::new(0.0, 1.5, -0.25), EPS);
        assert_eq!(
            BoundingSphere::from_points(std::iter::empty()),
            BoundingSphere::default()
        );
    }

    #[test]
    fn sphere_from_aabb() {
        let s = unit_box().bounding_sphere();
        assert_vec3(s.center, Vec3::ZERO, EPS);
        assert_f32(s.radius, 3f32.sqrt(), EPS);
        assert_eq!(
            BoundingSphere::from_aabb(&Aabb::EMPTY),
            BoundingSphere::default()
        );
        let back = s.to_aabb();
        assert!(back.contains_point(Vec3::ONE));
    }

    #[test]
    fn sphere_union() {
        let a = BoundingSphere::new(Vec3::ZERO, 1.0);
        let b = BoundingSphere::new(Vec3::new(4.0, 0.0, 0.0), 1.0);
        let u = a.union(&b);
        assert_vec3(u.center, Vec3::new(2.0, 0.0, 0.0), EPS);
        assert_f32(u.radius, 3.0, EPS);
        // Containment short-circuits.
        let big = BoundingSphere::new(Vec3::ZERO, 10.0);
        assert_eq!(big.union(&a), big);
        assert_eq!(a.union(&big), big);
        assert_eq!(a.union(&a), a);
        assert_f32(BoundingSphere::new(Vec3::ZERO, -2.0).radius, 2.0, EPS);
    }

    #[test]
    fn sphere_transformed_uses_max_scale() {
        let s = BoundingSphere::new(Vec3::new(1.0, 0.0, 0.0), 2.0);
        let m = Mat4::from_scale_rotation_translation(
            Vec3::new(1.0, 3.0, 2.0),
            Quat::from_rotation_z(0.5),
            Vec3::new(0.0, 10.0, 0.0),
        );
        let t = s.transformed(&m);
        assert_f32(t.radius, 6.0, 1e-5);
        assert_vec3(t.center, m.transform_point3(s.center), EPS);
    }

    /// A fixed-seed generator of floats in -1..1.
    fn lcg(seed: u64) -> impl FnMut() -> f32 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    #[test]
    fn a_sheared_sphere_still_contains_its_points() {
        let mut next = lcg(0x0B0E_5EED);
        let sphere = BoundingSphere::new(Vec3::new(0.5, -1.0, 2.0), 1.5);
        for case in 0..50 {
            // An arbitrary affine matrix: shear, non-uniform scale and translation.
            let m = Mat4::from_cols(
                Vec3::new(next(), next(), next()).extend(0.0) * 3.0,
                Vec3::new(next(), next(), next()).extend(0.0) * 3.0,
                Vec3::new(next(), next(), next()).extend(0.0) * 3.0,
                Vec3::new(next(), next(), next()).extend(1.0) * 10.0,
            );
            let t = sphere.transformed(&m);
            for _ in 0..1000 {
                let direction = Vec3::new(next(), next(), next()).normalize_or(Vec3::X);
                let p = m.transform_point3(sphere.center + direction * sphere.radius);
                let distance = p.distance(t.center);
                assert!(
                    distance <= t.radius * (1.0 + 1e-5) + 1e-5,
                    "case {case}: {distance} > {}",
                    t.radius
                );
            }
        }
    }

    #[test]
    fn rotation_and_scale_keep_the_tight_radius() {
        let s = BoundingSphere::new(Vec3::new(1.0, 2.0, 3.0), 2.0);
        for (scale, angles) in [
            (Vec3::splat(1.0), (0.0, 0.0, 0.0)),
            (Vec3::new(2.0, 0.5, 1.0), (0.3, 0.9, -0.4)),
            (Vec3::new(0.25, 4.0, 3.0), (-1.2, 0.1, 2.5)),
        ] {
            let m = Mat4::from_scale_rotation_translation(
                scale,
                Quat::from_euler(glam::EulerRot::XYZ, angles.0, angles.1, angles.2),
                Vec3::new(5.0, -1.0, 0.0),
            );
            let t = s.transformed(&m);
            assert_f32(t.radius, 2.0 * scale.max_element(), 1e-4);
        }
    }
}
