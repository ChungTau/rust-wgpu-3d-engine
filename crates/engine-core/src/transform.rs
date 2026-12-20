//! Translation / rotation / scale transforms.
//!
//! A [`Transform`] represents the affine map `M = T · R · S`: a point is first
//! scaled, then rotated, then translated. Matrices follow glam's column-vector
//! convention (`world = M * local`).

use std::ops::Mul;

use glam::{Mat3, Mat4, Quat, Vec3};

/// A decomposed affine transform: translation, rotation and (possibly
/// non-uniform) scale.
///
/// Applying the transform to a point `p` computes
/// `translation + rotation * (scale * p)`, which is equivalent to
/// `to_matrix() * p`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    /// Position offset, applied last.
    pub translation: Vec3,
    /// Orientation, applied after scaling. Expected to be normalised.
    pub rotation: Quat,
    /// Per-axis scale factors, applied first.
    pub scale: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform {
    /// The identity transform (no translation, no rotation, unit scale).
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    /// Creates a transform that only translates.
    #[inline]
    pub const fn from_translation(translation: Vec3) -> Self {
        Self {
            translation,
            ..Self::IDENTITY
        }
    }

    /// Creates a transform that only rotates.
    #[inline]
    pub const fn from_rotation(rotation: Quat) -> Self {
        Self {
            rotation,
            ..Self::IDENTITY
        }
    }

    /// Creates a transform that only scales.
    #[inline]
    pub const fn from_scale(scale: Vec3) -> Self {
        Self {
            scale,
            ..Self::IDENTITY
        }
    }

    /// Creates a transform from translation, rotation and scale.
    #[inline]
    pub const fn from_trs(translation: Vec3, rotation: Quat, scale: Vec3) -> Self {
        Self {
            translation,
            rotation,
            scale,
        }
    }

    /// Creates a transform positioned at `eye` whose forward axis (−Z) points
    /// at `target`, with its up axis (+Y) as close to `up` as possible.
    ///
    /// Degenerate inputs are handled without producing NaNs: if `eye ==
    /// target` the rotation is the identity, and if the view direction is
    /// parallel to `up` an arbitrary perpendicular up vector is chosen.
    pub fn looking_at(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        Self {
            translation: eye,
            rotation: look_rotation(target - eye, up),
            scale: Vec3::ONE,
        }
    }

    /// Returns `self` with a different translation.
    #[inline]
    #[must_use]
    pub const fn with_translation(mut self, translation: Vec3) -> Self {
        self.translation = translation;
        self
    }

    /// Returns `self` with a different rotation.
    #[inline]
    #[must_use]
    pub const fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = rotation;
        self
    }

    /// Returns `self` with a different scale.
    #[inline]
    #[must_use]
    pub const fn with_scale(mut self, scale: Vec3) -> Self {
        self.scale = scale;
        self
    }

    /// Rotates `self` in place so that its forward axis (−Z) points at
    /// `target`, keeping translation and scale. See [`Transform::looking_at`].
    pub fn look_at(&mut self, target: Vec3, up: Vec3) {
        self.rotation = look_rotation(target - self.translation, up);
    }

    /// Returns the equivalent 4×4 matrix `T · R · S`.
    #[inline]
    pub fn to_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }

    /// Decomposes an affine matrix into translation, rotation and scale.
    ///
    /// The matrix must be affine (last row `0 0 0 1`) and must not contain
    /// shear; shear cannot be represented by a [`Transform`] and is lost. A
    /// negative determinant is represented as a negative X scale.
    pub fn from_matrix(matrix: Mat4) -> Self {
        let (scale, rotation, translation) = matrix.to_scale_rotation_translation();
        Self {
            translation,
            rotation,
            scale,
        }
    }

    /// Returns the inverse transform.
    ///
    /// Exact when the scale is uniform. With non-uniform scale and a
    /// non-identity rotation the true inverse contains shear, which a
    /// [`Transform`] cannot represent; use `to_matrix().inverse()` in that
    /// case. A zero scale component produces non-finite values.
    #[must_use]
    pub fn inverse(&self) -> Self {
        let rotation = self.rotation.inverse();
        let scale = self.scale.recip();
        let translation = rotation * (scale * -self.translation);
        Self {
            translation,
            rotation,
            scale,
        }
    }

    /// Composes two transforms: the result applies `other` first, then
    /// `self` (like the matrix product `self * other`).
    ///
    /// Exact when `self` has uniform scale (or `other` has no rotation). In
    /// other cases the product contains shear, which a [`Transform`] cannot
    /// represent; multiply the matrices instead.
    #[must_use]
    pub fn mul_transform(&self, other: &Transform) -> Self {
        Self {
            translation: self.transform_point(other.translation),
            rotation: self.rotation * other.rotation,
            scale: self.scale * other.scale,
        }
    }

    /// Transforms a point (applies scale, rotation and translation).
    #[inline]
    pub fn transform_point(&self, point: Vec3) -> Vec3 {
        self.rotation * (self.scale * point) + self.translation
    }

    /// Transforms a direction vector (applies scale and rotation, but not
    /// translation). The result is not normalised.
    #[inline]
    pub fn transform_vector(&self, vector: Vec3) -> Vec3 {
        self.rotation * (self.scale * vector)
    }

    /// Returns the matrix that transforms surface normals: the
    /// inverse-transpose of the upper 3×3 part of [`Transform::to_matrix`].
    ///
    /// Transformed normals must be re-normalised. A zero scale component
    /// produces non-finite values.
    pub fn normal_matrix(&self) -> Mat3 {
        // (R·S)^-T = R^-T · S^-T = R · S^-1 for a rotation R and diagonal S.
        Mat3::from_quat(self.rotation) * Mat3::from_diagonal(self.scale.recip())
    }

    /// The local forward direction (−Z) in world space (unit length).
    #[inline]
    pub fn forward(&self) -> Vec3 {
        self.rotation * Vec3::NEG_Z
    }

    /// The local right direction (+X) in world space (unit length).
    #[inline]
    pub fn right(&self) -> Vec3 {
        self.rotation * Vec3::X
    }

    /// The local up direction (+Y) in world space (unit length).
    #[inline]
    pub fn up(&self) -> Vec3 {
        self.rotation * Vec3::Y
    }

    /// Applies an additional world-space rotation around the transform's own
    /// origin (`rotation = rotation_delta * rotation`).
    #[inline]
    pub fn rotate(&mut self, rotation_delta: Quat) {
        self.rotation = (rotation_delta * self.rotation).normalize();
    }

    /// Moves the transform by a world-space offset.
    #[inline]
    pub fn translate(&mut self, delta: Vec3) {
        self.translation += delta;
    }

    /// Interpolates between two transforms: translation and scale linearly,
    /// rotation spherically (shortest path). `t = 0` returns `self`, `t = 1`
    /// returns `other`.
    #[must_use]
    pub fn lerp(&self, other: &Transform, t: f32) -> Self {
        Self {
            translation: self.translation.lerp(other.translation, t),
            rotation: self.rotation.slerp(other.rotation, t),
            scale: self.scale.lerp(other.scale, t),
        }
    }
}

impl Mul for Transform {
    type Output = Transform;

    /// Equivalent to [`Transform::mul_transform`].
    #[inline]
    fn mul(self, rhs: Transform) -> Transform {
        self.mul_transform(&rhs)
    }
}

impl From<Transform> for Mat4 {
    #[inline]
    fn from(transform: Transform) -> Mat4 {
        transform.to_matrix()
    }
}

/// Returns the normal matrix (inverse-transpose of the upper 3×3) of an
/// arbitrary affine model matrix.
///
/// Use this for matrices that may contain shear (for example flattened
/// hierarchies); for a [`Transform`] prefer [`Transform::normal_matrix`].
/// A singular matrix produces non-finite values.
pub fn normal_matrix(model: &Mat4) -> Mat3 {
    Mat3::from_mat4(*model).inverse().transpose()
}

/// Rotation whose −Z axis points along `direction` and whose +Y axis is as
/// close to `up` as possible. Never returns NaN.
pub(crate) fn look_rotation(direction: Vec3, up: Vec3) -> Quat {
    let Some(forward) = direction.try_normalize() else {
        return Quat::IDENTITY;
    };
    let right = match forward.cross(up).try_normalize() {
        Some(right) => right,
        // `up` is zero or parallel to the view direction: pick any
        // perpendicular axis so the result stays well-defined.
        None => forward.any_orthonormal_vector(),
    };
    let true_up = right.cross(forward);
    Quat::from_mat3(&Mat3::from_cols(right, true_up, -forward)).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::*;
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

    fn sample() -> Transform {
        Transform::from_trs(
            Vec3::new(1.0, -2.0, 3.0),
            Quat::from_euler(glam::EulerRot::YXZ, 0.3, -0.7, 1.1),
            Vec3::splat(2.5),
        )
    }

    #[test]
    fn identity_is_default_and_noop() {
        let t = Transform::default();
        assert_eq!(t, Transform::IDENTITY);
        assert_mat4(t.to_matrix(), Mat4::IDENTITY, EPS);
        assert_vec3(
            t.transform_point(Vec3::new(1.0, 2.0, 3.0)),
            Vec3::new(1.0, 2.0, 3.0),
            EPS,
        );
    }

    #[test]
    fn constructors_and_builders() {
        let q = Quat::from_rotation_y(0.5);
        let t = Transform::from_translation(Vec3::X)
            .with_rotation(q)
            .with_scale(Vec3::splat(2.0));
        assert_eq!(t, Transform::from_trs(Vec3::X, q, Vec3::splat(2.0)));
        assert_eq!(Transform::from_rotation(q).rotation, q);
        assert_eq!(Transform::from_scale(Vec3::Y).scale, Vec3::Y);
        assert_eq!(
            Transform::IDENTITY.with_translation(Vec3::Z).translation,
            Vec3::Z
        );
    }

    #[test]
    fn matrix_matches_point_transform() {
        let t = Transform::from_trs(
            Vec3::new(1.0, 2.0, 3.0),
            Quat::from_rotation_z(0.4),
            Vec3::new(1.0, 2.0, 3.0),
        );
        let p = Vec3::new(-0.5, 0.25, 2.0);
        assert_vec3(t.to_matrix().transform_point3(p), t.transform_point(p), EPS);
        assert_vec3(
            t.to_matrix().transform_vector3(p),
            t.transform_vector(p),
            EPS,
        );
    }

    #[test]
    fn matrix_round_trip() {
        let t = Transform::from_trs(
            Vec3::new(4.0, 5.0, -6.0),
            Quat::from_euler(glam::EulerRot::XYZ, 0.1, 0.2, 0.3),
            Vec3::new(1.0, 2.0, 0.5),
        );
        let back = Transform::from_matrix(t.to_matrix());
        assert_vec3(back.translation, t.translation, EPS);
        assert_vec3(back.scale, t.scale, EPS);
        assert!(
            back.rotation.abs_diff_eq(t.rotation, EPS)
                || back.rotation.abs_diff_eq(-t.rotation, EPS)
        );
    }

    #[test]
    fn inverse_undoes_transform_for_uniform_scale() {
        let t = sample();
        let inv = t.inverse();
        let p = Vec3::new(0.3, -7.0, 2.0);
        assert_vec3(inv.transform_point(t.transform_point(p)), p, 1e-4);
        assert_mat4(inv.to_matrix(), t.to_matrix().inverse(), 1e-5);
        let composed = t * inv;
        assert_vec3(composed.translation, Vec3::ZERO, 1e-5);
        assert_vec3(composed.scale, Vec3::ONE, 1e-5);
    }

    #[test]
    fn mul_transform_matches_matrix_product() {
        let a = sample();
        let b = Transform::from_trs(
            Vec3::new(-1.0, 0.5, 2.0),
            Quat::from_rotation_x(0.9),
            Vec3::new(1.0, 3.0, 0.5),
        );
        let ab = a.mul_transform(&b);
        assert_mat4(ab.to_matrix(), a.to_matrix() * b.to_matrix(), 1e-4);
        let p = Vec3::new(1.0, 1.0, 1.0);
        assert_vec3(
            ab.transform_point(p),
            a.transform_point(b.transform_point(p)),
            1e-4,
        );
    }

    #[test]
    fn normal_matrix_is_inverse_transpose() {
        let t = Transform::from_trs(
            Vec3::new(1.0, 2.0, 3.0),
            Quat::from_rotation_y(0.7),
            Vec3::new(1.0, 4.0, 0.5),
        );
        let expected = Mat3::from_mat4(t.to_matrix()).inverse().transpose();
        assert!(t.normal_matrix().abs_diff_eq(expected, 1e-5));
        assert!(normal_matrix(&t.to_matrix()).abs_diff_eq(expected, 1e-5));

        // A normal stays perpendicular to a transformed surface tangent.
        let tangent = Vec3::new(1.0, 1.0, 0.0);
        let normal = Vec3::new(1.0, -1.0, 0.0);
        let tt = t.transform_vector(tangent);
        let nn = t.normal_matrix() * normal;
        assert_f32(tt.dot(nn), 0.0, 1e-5);
    }

    #[test]
    fn looking_at_points_forward_at_target() {
        let eye = Vec3::new(3.0, 4.0, 5.0);
        let target = Vec3::new(-1.0, 0.0, 2.0);
        let t = Transform::looking_at(eye, target, Vec3::Y);
        assert_vec3(t.forward(), (target - eye).normalize(), EPS);
        assert_f32(t.right().y, 0.0, EPS);
        assert!(t.up().y > 0.0);
        assert_f32(t.forward().dot(t.up()), 0.0, EPS);
        assert_f32(t.rotation.length(), 1.0, EPS);
    }

    #[test]
    fn looking_at_default_orientation() {
        let t = Transform::looking_at(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        assert!(t.rotation.abs_diff_eq(Quat::IDENTITY, EPS));
    }

    #[test]
    fn looking_at_degenerate_inputs_are_finite() {
        let same = Transform::looking_at(Vec3::ONE, Vec3::ONE, Vec3::Y);
        assert_eq!(same.rotation, Quat::IDENTITY);
        let parallel = Transform::looking_at(Vec3::ZERO, Vec3::new(0.0, -5.0, 0.0), Vec3::Y);
        assert!(parallel.rotation.is_finite());
        assert_vec3(parallel.forward(), Vec3::NEG_Y, EPS);
        let zero_up = Transform::looking_at(Vec3::ZERO, Vec3::X, Vec3::ZERO);
        assert_vec3(zero_up.forward(), Vec3::X, EPS);
    }

    #[test]
    fn look_at_keeps_translation_and_scale() {
        let mut t =
            Transform::from_translation(Vec3::new(0.0, 0.0, 5.0)).with_scale(Vec3::splat(2.0));
        t.look_at(Vec3::ZERO, Vec3::Y);
        assert_vec3(t.forward(), Vec3::NEG_Z, EPS);
        assert_eq!(t.scale, Vec3::splat(2.0));
        assert_eq!(t.translation, Vec3::new(0.0, 0.0, 5.0));
    }

    #[test]
    fn direction_helpers() {
        let t = Transform::from_rotation(Quat::from_rotation_y(FRAC_PI_2));
        // Rotating +90° about +Y maps -Z to -X and +X to -Z.
        assert_vec3(t.forward(), Vec3::NEG_X, EPS);
        assert_vec3(t.right(), Vec3::NEG_Z, EPS);
        assert_vec3(t.up(), Vec3::Y, EPS);
    }

    #[test]
    fn rotate_and_translate() {
        let mut t = Transform::from_translation(Vec3::new(1.0, 0.0, 0.0));
        t.rotate(Quat::from_rotation_y(FRAC_PI_4));
        t.rotate(Quat::from_rotation_y(FRAC_PI_4));
        assert_vec3(t.forward(), Vec3::NEG_X, EPS);
        assert_eq!(t.translation, Vec3::X);
        t.translate(Vec3::new(0.0, 2.0, 0.0));
        assert_vec3(t.translation, Vec3::new(1.0, 2.0, 0.0), EPS);
    }

    #[test]
    fn lerp_endpoints_and_midpoint() {
        let a = Transform::IDENTITY;
        let b = Transform::from_trs(
            Vec3::new(2.0, 4.0, 6.0),
            Quat::from_rotation_y(FRAC_PI_2),
            Vec3::splat(3.0),
        );
        assert_eq!(a.lerp(&b, 0.0).translation, a.translation);
        let end = a.lerp(&b, 1.0);
        assert_vec3(end.translation, b.translation, EPS);
        assert!(end.rotation.abs_diff_eq(b.rotation, EPS));
        let mid = a.lerp(&b, 0.5);
        assert_vec3(mid.translation, Vec3::new(1.0, 2.0, 3.0), EPS);
        assert_vec3(mid.scale, Vec3::splat(2.0), EPS);
        assert!(
            mid.rotation
                .abs_diff_eq(Quat::from_rotation_y(FRAC_PI_4), EPS)
        );
    }

    #[test]
    fn into_mat4() {
        let t = sample();
        let m: Mat4 = t.into();
        assert_mat4(m, t.to_matrix(), EPS);
    }
}
