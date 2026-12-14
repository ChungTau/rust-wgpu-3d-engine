//! Linear RGBA colours and sRGB conversion.

use bytemuck::{Pod, Zeroable};
use glam::{Vec3, Vec4};

/// A colour in **linear** RGB space with straight (non-premultiplied)
/// alpha, stored as four `f32`s.
///
/// The layout is `#[repr(C)]` and [`Pod`], so a `Color` can be copied
/// directly into GPU buffers as a `vec4<f32>`. Use [`Color::from_srgb_u8`] /
/// [`Color::from_srgb`] for colours picked in sRGB (for example from a colour
/// picker or CSS) and [`Color::to_srgb_u8`] when writing 8-bit sRGB images.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Color {
    /// Red (linear).
    pub r: f32,
    /// Green (linear).
    pub g: f32,
    /// Blue (linear).
    pub b: f32,
    /// Alpha (always linear, 0 = transparent, 1 = opaque).
    pub a: f32,
}

impl Default for Color {
    /// Opaque white.
    fn default() -> Self {
        Self::WHITE
    }
}

impl Color {
    /// Opaque white.
    pub const WHITE: Self = Self::rgb(1.0, 1.0, 1.0);
    /// Opaque black.
    pub const BLACK: Self = Self::rgb(0.0, 0.0, 0.0);
    /// Fully transparent black.
    pub const TRANSPARENT: Self = Self::new(0.0, 0.0, 0.0, 0.0);
    /// Opaque red.
    pub const RED: Self = Self::rgb(1.0, 0.0, 0.0);
    /// Opaque green.
    pub const GREEN: Self = Self::rgb(0.0, 1.0, 0.0);
    /// Opaque blue.
    pub const BLUE: Self = Self::rgb(0.0, 0.0, 1.0);
    /// Opaque yellow.
    pub const YELLOW: Self = Self::rgb(1.0, 1.0, 0.0);
    /// Opaque cyan.
    pub const CYAN: Self = Self::rgb(0.0, 1.0, 1.0);
    /// Opaque magenta.
    pub const MAGENTA: Self = Self::rgb(1.0, 0.0, 1.0);
    /// Opaque mid grey in *linear* space (0.5), which appears lighter than
    /// sRGB 50 % grey.
    pub const GRAY: Self = Self::rgb(0.5, 0.5, 0.5);

    /// Creates a colour from linear components.
    #[inline]
    pub const fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }

    /// Creates an opaque colour from linear components.
    #[inline]
    pub const fn rgb(r: f32, g: f32, b: f32) -> Self {
        Self::new(r, g, b, 1.0)
    }

    /// Creates a colour from sRGB-encoded components in 0..1. Alpha is
    /// linear and copied unchanged.
    #[inline]
    pub fn from_srgb(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self::new(srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b), a)
    }

    /// Creates a colour from 8-bit sRGB-encoded components (alpha is linear,
    /// 255 = opaque).
    #[inline]
    pub fn from_srgb_u8(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self::from_srgb(
            f32::from(r) / 255.0,
            f32::from(g) / 255.0,
            f32::from(b) / 255.0,
            f32::from(a) / 255.0,
        )
    }

    /// Creates a colour from a linear `[r, g, b, a]` array.
    #[inline]
    pub const fn from_array(rgba: [f32; 4]) -> Self {
        Self::new(rgba[0], rgba[1], rgba[2], rgba[3])
    }

    /// The linear components as `[r, g, b, a]`.
    #[inline]
    pub const fn to_array(self) -> [f32; 4] {
        [self.r, self.g, self.b, self.a]
    }

    /// The sRGB-encoded components as `[r, g, b, a]` (alpha unchanged).
    /// Components are clamped to 0..1 first.
    #[inline]
    pub fn to_srgb(self) -> [f32; 4] {
        [
            linear_to_srgb(self.r),
            linear_to_srgb(self.g),
            linear_to_srgb(self.b),
            self.a.clamp(0.0, 1.0),
        ]
    }

    /// The 8-bit sRGB encoding (alpha stored linearly), rounded to nearest.
    #[inline]
    pub fn to_srgb_u8(self) -> [u8; 4] {
        self.to_srgb().map(unorm_to_u8)
    }

    /// The 8-bit *linear* encoding (no transfer function), rounded to
    /// nearest. Suitable for `Rgba8Unorm` (non-sRGB) data.
    #[inline]
    pub fn to_linear_u8(self) -> [u8; 4] {
        self.to_array().map(unorm_to_u8)
    }

    /// Returns `self` with a different alpha.
    #[inline]
    #[must_use]
    pub const fn with_alpha(mut self, a: f32) -> Self {
        self.a = a;
        self
    }

    /// Linear interpolation of all four components (in linear space).
    #[inline]
    #[must_use]
    pub fn lerp(self, other: Color, t: f32) -> Self {
        Self::from(Vec4::from(self).lerp(Vec4::from(other), t))
    }

    /// The RGB components as a vector (alpha dropped).
    #[inline]
    pub fn rgb_vec3(self) -> Vec3 {
        Vec3::new(self.r, self.g, self.b)
    }
}

impl From<[f32; 4]> for Color {
    #[inline]
    fn from(rgba: [f32; 4]) -> Self {
        Self::from_array(rgba)
    }
}

impl From<Color> for [f32; 4] {
    #[inline]
    fn from(color: Color) -> Self {
        color.to_array()
    }
}

impl From<Vec4> for Color {
    #[inline]
    fn from(v: Vec4) -> Self {
        Self::new(v.x, v.y, v.z, v.w)
    }
}

impl From<Color> for Vec4 {
    #[inline]
    fn from(c: Color) -> Self {
        Vec4::new(c.r, c.g, c.b, c.a)
    }
}

/// Converts one sRGB-encoded component (0..1) to linear using the exact
/// piecewise sRGB transfer function (IEC 61966-2-1).
#[inline]
pub fn srgb_to_linear(encoded: f32) -> f32 {
    if encoded <= 0.040_45 {
        encoded / 12.92
    } else {
        ((encoded + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts one linear component to sRGB encoding using the exact piecewise
/// sRGB transfer function. The input is clamped to 0..1 (NaN maps to 0).
#[inline]
pub fn linear_to_srgb(linear: f32) -> f32 {
    let l = if linear.is_nan() {
        0.0
    } else {
        linear.clamp(0.0, 1.0)
    };
    if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    }
}

/// Converts a 0..1 value to `u8` with rounding (clamped; NaN maps to 0).
#[inline]
pub(crate) fn unorm_to_u8(value: f32) -> u8 {
    if value.is_nan() {
        return 0;
    }
    // The clamp guarantees the cast is in range.
    (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::*;

    #[test]
    fn layout_is_four_floats() {
        assert_eq!(std::mem::size_of::<Color>(), 16);
        let c = Color::new(0.1, 0.2, 0.3, 0.4);
        let floats: &[f32] = bytemuck::cast_slice(std::slice::from_ref(&c));
        assert_eq!(floats, &[0.1, 0.2, 0.3, 0.4]);
        assert_eq!(Color::zeroed(), Color::TRANSPARENT);
    }

    #[test]
    fn constants() {
        assert_eq!(Color::default(), Color::WHITE);
        assert_eq!(Color::WHITE.to_array(), [1.0; 4]);
        assert_eq!(Color::BLACK.to_array(), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(Color::RED.to_srgb_u8(), [255, 0, 0, 255]);
        assert_eq!(Color::TRANSPARENT.a, 0.0);
    }

    #[test]
    fn known_srgb_values() {
        assert_f32(srgb_to_linear(0.5), 0.214_041_14, 1e-6);
        assert_f32(srgb_to_linear(0.0), 0.0, 0.0);
        assert_f32(srgb_to_linear(1.0), 1.0, 1e-6);
        assert_f32(linear_to_srgb(0.214_041_14), 0.5, 1e-6);
        // Linear segment.
        assert_f32(srgb_to_linear(0.02), 0.02 / 12.92, 1e-9);
        assert_f32(linear_to_srgb(0.001), 0.012_92, 1e-7);
        // Clamping.
        assert_eq!(linear_to_srgb(-1.0), 0.0);
        assert_f32(linear_to_srgb(2.0), 1.0, 1e-6);
        assert_eq!(linear_to_srgb(f32::NAN), 0.0);
    }

    #[test]
    fn transfer_functions_are_continuous_at_the_knee() {
        let below = srgb_to_linear(0.040_45);
        let above = srgb_to_linear(0.040_450_1);
        assert_f32(below, above, 1e-6);
        let below = linear_to_srgb(0.003_130_8);
        let above = linear_to_srgb(0.003_130_9);
        assert_f32(below, above, 1e-5);
    }

    #[test]
    fn u8_round_trip_is_exact() {
        for v in 0..=255u8 {
            let c = Color::from_srgb_u8(v, v, v, v);
            let back = c.to_srgb_u8();
            for (got, want) in back.iter().zip([v; 4]) {
                assert!(got.abs_diff(want) <= 1, "{v}: {back:?}");
            }
            assert_eq!(back, [v; 4], "round trip should be exact for {v}");
        }
    }

    #[test]
    fn float_round_trip() {
        for i in 0..=100 {
            let s = i as f32 / 100.0;
            let c = Color::from_srgb(s, s, s, s);
            let back = c.to_srgb();
            for x in back {
                assert_f32(x, s, 1e-5);
            }
        }
    }

    #[test]
    fn mid_grey_from_u8() {
        let c = Color::from_srgb_u8(128, 128, 128, 255);
        assert_f32(c.r, 0.215_860_5, 1e-5);
        assert_eq!(c.a, 1.0);
    }

    #[test]
    fn linear_u8_and_helpers() {
        assert_eq!(Color::GRAY.to_linear_u8(), [128, 128, 128, 255]);
        assert_eq!(
            Color::new(2.0, -1.0, f32::NAN, 0.5).to_linear_u8(),
            [255, 0, 0, 128]
        );
        let c = Color::BLACK.lerp(Color::WHITE, 0.25);
        assert_f32(c.r, 0.25, EPS);
        assert_eq!(Color::RED.with_alpha(0.5).a, 0.5);
        assert_eq!(
            Color::from([0.1, 0.2, 0.3, 0.4]),
            Color::new(0.1, 0.2, 0.3, 0.4)
        );
        let arr: [f32; 4] = Color::BLUE.into();
        assert_eq!(arr, [0.0, 0.0, 1.0, 1.0]);
        let v: Vec4 = Color::GREEN.into();
        assert_eq!(Color::from(v), Color::GREEN);
        assert_eq!(Color::YELLOW.rgb_vec3(), Vec3::new(1.0, 1.0, 0.0));
    }
}
