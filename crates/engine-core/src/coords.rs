//! Coordinate conventions, viewports and coordinate-system conversion.
//!
//! # Engine conventions
//!
//! Every crate in the engine follows these conventions:
//!
//! | Topic | Convention |
//! |---|---|
//! | World space | **Right-handed**, **+Y up**. +X is right and +Z points towards the viewer in the default view. |
//! | View space | The camera sits at the origin looking down **−Z**, +Y up, +X right. |
//! | Matrices | **Column vectors** (glam): `world = model * local`, `clip = projection * view * world`. |
//! | Clip space | Depth range **0..1** (wgpu / WebGPU / Metal convention). Projections use glam's right-handed depth-0..1 constructors (`glam::camera::rh::proj::directx`, the successor of `Mat4::perspective_rh` / `orthographic_rh`), never the OpenGL −1..1 variants. |
//! | NDC | x ∈ [−1, 1] to the **right**, y ∈ [−1, 1] **up**, z ∈ [0, 1] from near to far. |
//! | Screen / pixel space | Origin at the **top-left** of the [`Viewport`], x right, **y down**, in physical pixels. Pixel centres are at half-integer coordinates. |
//! | Winding | **Counter-clockwise** triangles are front faces. |
//! | Texture coordinates | Origin at the **top-left** of the image, u right, v down (wgpu / Metal texture convention, matches glTF). |
//! | Angles | **Radians** everywhere. |
//! | Colours | Stored as **linear** RGBA `f32` ([`Color`](crate::Color)); sRGB conversion happens only at the boundaries. |
//!
//! These conventions are enforced by the unit tests of this module and of
//! [`camera`](crate::camera).
//!
//! # Converting assets from other conventions
//!
//! [`CoordinateSystem`] describes the up axis and handedness of a source
//! (for example a modelling tool or file format), and [`conversion_matrix`]
//! builds the matrix that re-expresses positions from one system in another.
//! A conversion between systems of different handedness has a negative
//! determinant, which mirrors geometry: triangle winding must be reversed
//! afterwards ([`MeshData::transform`](crate::MeshData::transform) does this
//! automatically).

use glam::{Mat3, Mat4, Vec2, Vec3};

/// A rectangular region of a render target in physical pixels.
///
/// `x` and `y` are the top-left corner of the region; screen-space
/// coordinates used by the camera are relative to the render target (not to
/// the viewport), so a viewport with a non-zero origin maps NDC into that
/// sub-rectangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    /// Left edge in pixels.
    pub x: f32,
    /// Top edge in pixels.
    pub y: f32,
    /// Width in pixels.
    pub width: f32,
    /// Height in pixels.
    pub height: f32,
}

impl Viewport {
    /// Creates a viewport.
    #[inline]
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Creates a viewport covering a whole render target of the given size.
    #[inline]
    pub const fn from_size(width: f32, height: f32) -> Self {
        Self::new(0.0, 0.0, width, height)
    }

    /// Width divided by height. Returns `1.0` for a degenerate viewport
    /// (non-positive or non-finite size) so projection matrices stay finite.
    #[inline]
    pub fn aspect(&self) -> f32 {
        let aspect = self.width / self.height;
        if self.width > 0.0 && self.height > 0.0 && aspect.is_finite() {
            aspect
        } else {
            1.0
        }
    }

    /// The viewport size as a vector.
    #[inline]
    pub fn size(&self) -> Vec2 {
        Vec2::new(self.width, self.height)
    }

    /// Returns `true` if the screen-space point lies inside the viewport.
    #[inline]
    pub fn contains(&self, screen: Vec2) -> bool {
        screen.x >= self.x
            && screen.y >= self.y
            && screen.x <= self.x + self.width
            && screen.y <= self.y + self.height
    }

    /// Converts NDC (x right, y up, −1..1) to screen pixels (origin top-left,
    /// y down).
    #[inline]
    pub fn ndc_to_screen(&self, ndc: Vec2) -> Vec2 {
        Vec2::new(
            self.x + (ndc.x + 1.0) * 0.5 * self.width,
            self.y + (1.0 - ndc.y) * 0.5 * self.height,
        )
    }

    /// Like [`Viewport::ndc_to_screen`] but passes the depth (`z`) through
    /// unchanged.
    #[inline]
    pub fn ndc_to_screen3(&self, ndc: Vec3) -> Vec3 {
        self.ndc_to_screen(ndc.truncate()).extend(ndc.z)
    }

    /// Converts screen pixels (origin top-left, y down) to NDC (x right, y
    /// up, −1..1). Inverse of [`Viewport::ndc_to_screen`]. A degenerate
    /// viewport yields non-finite values.
    #[inline]
    pub fn screen_to_ndc(&self, screen: Vec2) -> Vec2 {
        Vec2::new(
            (screen.x - self.x) / self.width * 2.0 - 1.0,
            1.0 - (screen.y - self.y) / self.height * 2.0,
        )
    }

    /// Like [`Viewport::screen_to_ndc`] but passes the depth (`z`) through
    /// unchanged.
    #[inline]
    pub fn screen_to_ndc3(&self, screen: Vec3) -> Vec3 {
        self.screen_to_ndc(screen.truncate()).extend(screen.z)
    }
}

/// The world axis that points up in a coordinate system.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UpAxis {
    /// +X is up.
    X,
    /// +Y is up (the engine convention).
    Y,
    /// +Z is up.
    Z,
}

/// Handedness of a coordinate system.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Handedness {
    /// Right-handed: `X × Y = Z` (the engine convention).
    Right,
    /// Left-handed: `X × Y = −Z`.
    Left,
}

/// A 3D coordinate convention, described by its up axis and handedness.
///
/// To make the description unambiguous, the *right* direction of a system
/// is its lowest-numbered axis that is not up (+X for Y-up and Z-up systems,
/// +Y for X-up systems), and its *back* direction (towards the viewer) is
/// `right × up` for right-handed and `−(right × up)` for left-handed systems.
/// Conversions map right to right, up to up and back to back:
///
/// | System | right | up | back (towards viewer) | Typical users |
/// |---|---|---|---|---|
/// | [`Y_UP_RIGHT_HANDED`](Self::Y_UP_RIGHT_HANDED) (= [`ENGINE`](Self::ENGINE)) | +X | +Y | +Z | this engine, glTF |
/// | [`Y_UP_LEFT_HANDED`](Self::Y_UP_LEFT_HANDED) | +X | +Y | −Z | many left-handed engines |
/// | [`Z_UP_RIGHT_HANDED`](Self::Z_UP_RIGHT_HANDED) | +X | +Z | −Y | many modelling / CAD tools |
/// | [`Z_UP_LEFT_HANDED`](Self::Z_UP_LEFT_HANDED) | +X | +Z | +Y | |
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CoordinateSystem {
    /// The axis pointing up.
    pub up: UpAxis,
    /// Right- or left-handedness.
    pub handedness: Handedness,
}

impl CoordinateSystem {
    /// Y up, right-handed.
    pub const Y_UP_RIGHT_HANDED: Self = Self::new(UpAxis::Y, Handedness::Right);
    /// Y up, left-handed.
    pub const Y_UP_LEFT_HANDED: Self = Self::new(UpAxis::Y, Handedness::Left);
    /// Z up, right-handed.
    pub const Z_UP_RIGHT_HANDED: Self = Self::new(UpAxis::Z, Handedness::Right);
    /// Z up, left-handed.
    pub const Z_UP_LEFT_HANDED: Self = Self::new(UpAxis::Z, Handedness::Left);
    /// The engine's own convention: Y up, right-handed.
    pub const ENGINE: Self = Self::Y_UP_RIGHT_HANDED;

    /// Creates a coordinate system description.
    #[inline]
    pub const fn new(up: UpAxis, handedness: Handedness) -> Self {
        Self { up, handedness }
    }

    /// The orthonormal basis whose columns are this system's right, up and
    /// back directions (see the type-level docs), expressed in this
    /// system's own coordinates. Its determinant is `+1` for right-handed
    /// and `−1` for left-handed systems.
    pub fn basis(&self) -> Mat3 {
        let (right, up) = match self.up {
            UpAxis::X => (Vec3::Y, Vec3::X),
            UpAxis::Y => (Vec3::X, Vec3::Y),
            UpAxis::Z => (Vec3::X, Vec3::Z),
        };
        let back = match self.handedness {
            Handedness::Right => right.cross(up),
            Handedness::Left => -right.cross(up),
        };
        Mat3::from_cols(right, up, back)
    }

    /// The matrix converting coordinates from `self` to the engine
    /// convention. Shorthand for `conversion_matrix(self, ENGINE)`.
    #[inline]
    pub fn to_engine(&self) -> Mat4 {
        conversion_matrix(*self, Self::ENGINE)
    }
}

impl Default for CoordinateSystem {
    fn default() -> Self {
        Self::ENGINE
    }
}

/// Returns the matrix that re-expresses points and directions given in the
/// `from` coordinate system in the `to` coordinate system.
///
/// The result is a signed permutation matrix (a rotation, possibly combined
/// with a mirror). Its determinant is `−1` exactly when the handedness
/// differs, in which case triangle winding must be reversed after
/// conversion. Converting `a → b → a` yields the identity.
pub fn conversion_matrix(from: CoordinateSystem, to: CoordinateSystem) -> Mat4 {
    // basis() maps canonical (right, up, back) coordinates into a system's
    // own coordinates; it is orthonormal, so its inverse is its transpose.
    Mat4::from_mat3(to.basis() * from.basis().transpose())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::*;

    const ALL: [CoordinateSystem; 6] = [
        CoordinateSystem::Y_UP_RIGHT_HANDED,
        CoordinateSystem::Y_UP_LEFT_HANDED,
        CoordinateSystem::Z_UP_RIGHT_HANDED,
        CoordinateSystem::Z_UP_LEFT_HANDED,
        CoordinateSystem::new(UpAxis::X, Handedness::Right),
        CoordinateSystem::new(UpAxis::X, Handedness::Left),
    ];

    #[test]
    fn viewport_aspect() {
        assert_f32(
            Viewport::from_size(1920.0, 1080.0).aspect(),
            16.0 / 9.0,
            EPS,
        );
        assert_f32(Viewport::from_size(100.0, 0.0).aspect(), 1.0, EPS);
        assert_f32(Viewport::from_size(-5.0, 10.0).aspect(), 1.0, EPS);
        assert_eq!(Viewport::from_size(4.0, 2.0).size(), Vec2::new(4.0, 2.0));
    }

    #[test]
    fn ndc_screen_mapping_is_top_left_y_down() {
        let vp = Viewport::from_size(800.0, 600.0);
        assert_vec2(vp.ndc_to_screen(Vec2::new(-1.0, 1.0)), Vec2::ZERO, EPS);
        assert_vec2(
            vp.ndc_to_screen(Vec2::new(1.0, -1.0)),
            Vec2::new(800.0, 600.0),
            EPS,
        );
        assert_vec2(vp.ndc_to_screen(Vec2::ZERO), Vec2::new(400.0, 300.0), EPS);
        // NDC +y is up, screen +y is down.
        assert!(vp.ndc_to_screen(Vec2::new(0.0, 0.5)).y < 300.0);
    }

    #[test]
    fn ndc_screen_round_trip_with_offset() {
        let vp = Viewport::new(100.0, 50.0, 640.0, 480.0);
        for ndc in [Vec2::new(-0.3, 0.7), Vec2::new(1.0, -1.0), Vec2::ZERO] {
            let s = vp.ndc_to_screen(ndc);
            assert!(vp.contains(s));
            assert_vec2(vp.screen_to_ndc(s), ndc, EPS);
        }
        let p3 = Vec3::new(0.25, -0.5, 0.75);
        let s3 = vp.ndc_to_screen3(p3);
        assert_f32(s3.z, 0.75, EPS);
        assert_vec3(vp.screen_to_ndc3(s3), p3, EPS);
        assert!(!vp.contains(Vec2::new(0.0, 0.0)));
    }

    #[test]
    fn basis_determinant_matches_handedness() {
        for cs in ALL {
            let det = cs.basis().determinant();
            match cs.handedness {
                Handedness::Right => assert_f32(det, 1.0, EPS),
                Handedness::Left => assert_f32(det, -1.0, EPS),
            }
        }
    }

    #[test]
    fn engine_is_y_up_right_handed_identity() {
        assert_eq!(CoordinateSystem::default(), CoordinateSystem::ENGINE);
        assert_mat4(CoordinateSystem::ENGINE.to_engine(), Mat4::IDENTITY, EPS);
        assert!(
            CoordinateSystem::ENGINE
                .basis()
                .abs_diff_eq(Mat3::IDENTITY, EPS)
        );
    }

    #[test]
    fn z_up_right_handed_basis_vectors() {
        let m = CoordinateSystem::Z_UP_RIGHT_HANDED.to_engine();
        // Source up (+Z) becomes engine up (+Y).
        assert_vec3(m.transform_vector3(Vec3::Z), Vec3::Y, EPS);
        // Source right (+X) stays right.
        assert_vec3(m.transform_vector3(Vec3::X), Vec3::X, EPS);
        // Source forward (+Y, away from the viewer) becomes engine forward (-Z).
        assert_vec3(m.transform_vector3(Vec3::Y), Vec3::NEG_Z, EPS);
    }

    #[test]
    fn y_up_left_handed_flips_z() {
        let m = CoordinateSystem::Y_UP_LEFT_HANDED.to_engine();
        assert_vec3(m.transform_vector3(Vec3::X), Vec3::X, EPS);
        assert_vec3(m.transform_vector3(Vec3::Y), Vec3::Y, EPS);
        assert_vec3(m.transform_vector3(Vec3::Z), Vec3::NEG_Z, EPS);
    }

    #[test]
    fn z_up_left_handed_basis_vectors() {
        let m = CoordinateSystem::Z_UP_LEFT_HANDED.to_engine();
        assert_vec3(m.transform_vector3(Vec3::Z), Vec3::Y, EPS);
        assert_vec3(m.transform_vector3(Vec3::X), Vec3::X, EPS);
        assert_vec3(m.transform_vector3(Vec3::Y), Vec3::Z, EPS);
    }

    #[test]
    fn round_trip_is_identity_for_all_pairs() {
        for a in ALL {
            for b in ALL {
                let round = conversion_matrix(b, a) * conversion_matrix(a, b);
                assert_mat4(round, Mat4::IDENTITY, EPS);
                let back = conversion_matrix(CoordinateSystem::ENGINE, a);
                assert_mat4(back * a.to_engine(), Mat4::IDENTITY, EPS);
            }
        }
    }

    #[test]
    fn determinant_sign_matches_handedness_change() {
        for a in ALL {
            for b in ALL {
                let det = conversion_matrix(a, b).determinant();
                let expected = if a.handedness == b.handedness {
                    1.0
                } else {
                    -1.0
                };
                assert_f32(det, expected, EPS);
            }
        }
    }

    #[test]
    fn up_always_maps_to_up() {
        for a in ALL {
            let up = a.basis().y_axis;
            assert_vec3(a.to_engine().transform_vector3(up), Vec3::Y, EPS);
        }
    }
}
