//! CPU-side images and procedural textures.
//!
//! [`ImageData`] holds tightly packed pixel rows (top row first) ready for
//! upload as a 2D texture. The procedural constructors produce
//! `Rgba8UnormSrgb` images so examples and tests need no asset files.

use std::fmt;

use crate::color::Color;

/// Pixel storage format (names match `wgpu::TextureFormat`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    /// 8-bit RGBA, linear (no transfer function). For data textures.
    Rgba8Unorm,
    /// 8-bit RGBA with sRGB-encoded colour and linear alpha. For colour
    /// textures; the GPU decodes to linear when sampling.
    Rgba8UnormSrgb,
    /// 8-bit single channel, linear.
    R8Unorm,
    /// 16-bit floating-point RGBA, linear: for high dynamic range images such
    /// as environment maps. Each channel is an IEEE 754 binary16 value, little
    /// endian (see [`ImageData::from_rgba_f32`]).
    Rgba16Float,
}

impl PixelFormat {
    /// Bytes per pixel.
    #[inline]
    pub const fn bytes_per_pixel(self) -> u32 {
        match self {
            PixelFormat::Rgba8Unorm | PixelFormat::Rgba8UnormSrgb => 4,
            PixelFormat::R8Unorm => 1,
            PixelFormat::Rgba16Float => 8,
        }
    }

    /// Returns `true` for sRGB-encoded formats.
    #[inline]
    pub const fn is_srgb(self) -> bool {
        matches!(self, PixelFormat::Rgba8UnormSrgb)
    }

    /// Returns `true` for four-channel 8-bit formats.
    #[inline]
    pub const fn is_rgba8(self) -> bool {
        matches!(self, PixelFormat::Rgba8Unorm | PixelFormat::Rgba8UnormSrgb)
    }
}

/// Errors produced when creating or editing images.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageError {
    /// Width or height is zero.
    ZeroSize {
        /// Requested width.
        width: u32,
        /// Requested height.
        height: u32,
    },
    /// `width × height × bytes_per_pixel` overflows `usize`.
    TooLarge {
        /// Requested width.
        width: u32,
        /// Requested height.
        height: u32,
    },
    /// The pixel buffer length does not match the dimensions and format.
    DataLength {
        /// Required length in bytes.
        expected: usize,
        /// Actual length in bytes.
        actual: usize,
    },
    /// A pixel coordinate is outside the image.
    OutOfBounds {
        /// X coordinate.
        x: u32,
        /// Y coordinate.
        y: u32,
    },
    /// The operation does not support the image's pixel format.
    UnsupportedFormat {
        /// The image format.
        format: PixelFormat,
    },
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ImageError::ZeroSize { width, height } => {
                write!(f, "image size {width}x{height} has a zero dimension")
            }
            ImageError::TooLarge { width, height } => {
                write!(f, "image size {width}x{height} is too large")
            }
            ImageError::DataLength { expected, actual } => write!(
                f,
                "pixel data is {actual} bytes but the image needs {expected} bytes"
            ),
            ImageError::OutOfBounds { x, y } => {
                write!(f, "pixel ({x}, {y}) is outside the image")
            }
            ImageError::UnsupportedFormat { format } => {
                write!(f, "operation not supported for pixel format {format:?}")
            }
        }
    }
}

impl std::error::Error for ImageError {}

/// Direction of a [`ImageData::gradient`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum GradientDirection {
    /// From the left edge (`start`) to the right edge (`end`).
    Horizontal,
    /// From the top edge (`start`) to the bottom edge (`end`).
    #[default]
    Vertical,
}

/// A 2D image with tightly packed rows, top row first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageData {
    /// Width in pixels (> 0).
    pub width: u32,
    /// Height in pixels (> 0).
    pub height: u32,
    /// Pixel format.
    pub format: PixelFormat,
    /// `width × height × bytes_per_pixel` bytes.
    pub pixels: Vec<u8>,
}

impl ImageData {
    /// Creates an image, checking that `pixels` has exactly
    /// `width × height × bytes_per_pixel` bytes.
    pub fn new(
        width: u32,
        height: u32,
        format: PixelFormat,
        pixels: Vec<u8>,
    ) -> Result<Self, ImageError> {
        let expected = byte_len(width, height, format)?;
        if pixels.len() != expected {
            return Err(ImageError::DataLength {
                expected,
                actual: pixels.len(),
            });
        }
        Ok(Self {
            width,
            height,
            format,
            pixels,
        })
    }

    /// Re-checks the invariants of [`ImageData::new`] (useful after editing
    /// the public fields).
    pub fn validate(&self) -> Result<(), ImageError> {
        let expected = byte_len(self.width, self.height, self.format)?;
        if self.pixels.len() != expected {
            return Err(ImageError::DataLength {
                expected,
                actual: self.pixels.len(),
            });
        }
        Ok(())
    }

    /// Creates an `Rgba8UnormSrgb` image by evaluating `f(x, y)` for every
    /// pixel.
    pub fn from_fn(
        width: u32,
        height: u32,
        mut f: impl FnMut(u32, u32) -> Color,
    ) -> Result<Self, ImageError> {
        let len = byte_len(width, height, PixelFormat::Rgba8UnormSrgb)?;
        let mut pixels = Vec::with_capacity(len);
        for y in 0..height {
            for x in 0..width {
                pixels.extend_from_slice(&f(x, y).to_srgb_u8());
            }
        }
        Ok(Self {
            width,
            height,
            format: PixelFormat::Rgba8UnormSrgb,
            pixels,
        })
    }

    /// A single-colour `Rgba8UnormSrgb` image.
    pub fn solid(color: Color, width: u32, height: u32) -> Result<Self, ImageError> {
        let len = byte_len(width, height, PixelFormat::Rgba8UnormSrgb)?;
        let pixel = color.to_srgb_u8();
        let pixels = pixel.iter().copied().cycle().take(len).collect();
        Ok(Self {
            width,
            height,
            format: PixelFormat::Rgba8UnormSrgb,
            pixels,
        })
    }

    /// A checkerboard of `cell × cell` pixel squares alternating between `a`
    /// (top-left cell) and `b`. A `cell` of 0 is treated as 1.
    pub fn checkerboard(
        width: u32,
        height: u32,
        cell: u32,
        a: Color,
        b: Color,
    ) -> Result<Self, ImageError> {
        let cell = cell.max(1);
        let (pa, pb) = (a.to_srgb_u8(), b.to_srgb_u8());
        let len = byte_len(width, height, PixelFormat::Rgba8UnormSrgb)?;
        let mut pixels = Vec::with_capacity(len);
        for y in 0..height {
            for x in 0..width {
                let even = (x / cell + y / cell).is_multiple_of(2);
                pixels.extend_from_slice(if even { &pa } else { &pb });
            }
        }
        Ok(Self {
            width,
            height,
            format: PixelFormat::Rgba8UnormSrgb,
            pixels,
        })
    }

    /// A linear gradient from `start` to `end`, interpolated in linear
    /// colour space. The first pixel row/column is exactly `start` and the
    /// last exactly `end`.
    pub fn gradient(
        width: u32,
        height: u32,
        start: Color,
        end: Color,
        direction: GradientDirection,
    ) -> Result<Self, ImageError> {
        let steps = match direction {
            GradientDirection::Horizontal => width,
            GradientDirection::Vertical => height,
        };
        let denom = steps.saturating_sub(1).max(1) as f32;
        Self::from_fn(width, height, |x, y| {
            let i = match direction {
                GradientDirection::Horizontal => x,
                GradientDirection::Vertical => y,
            };
            start.lerp(end, i as f32 / denom)
        })
    }

    /// Bytes per row (`width × bytes_per_pixel`, no padding).
    #[inline]
    pub fn bytes_per_row(&self) -> u32 {
        self.width.saturating_mul(self.format.bytes_per_pixel())
    }

    /// A `width × height` [`PixelFormat::Rgba16Float`] image of linear RGBA
    /// values, top row first (values are rounded to half precision).
    pub fn from_rgba_f32(width: u32, height: u32, texels: &[[f32; 4]]) -> Result<Self, ImageError> {
        let expected = byte_len(width, height, PixelFormat::Rgba16Float)?;
        if texels.len() * 8 != expected {
            return Err(ImageError::DataLength {
                expected,
                actual: texels.len() * 8,
            });
        }
        let mut pixels = Vec::with_capacity(expected);
        for texel in texels {
            for channel in texel {
                pixels.extend_from_slice(&crate::half::f32_to_f16_bits(*channel).to_le_bytes());
            }
        }
        Ok(Self {
            width,
            height,
            format: PixelFormat::Rgba16Float,
            pixels,
        })
    }

    /// The linear RGBA value of pixel `(x, y)` in any format: sRGB colour is
    /// decoded, 8-bit values scaled to 0..1, and single-channel images
    /// return grey with alpha 1. `None` if out of bounds or the pixel data
    /// is too short.
    pub fn linear_rgba(&self, x: u32, y: u32) -> Option<[f32; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let bpp = self.format.bytes_per_pixel() as usize;
        let offset = (y as usize * self.width as usize + x as usize) * bpp;
        let bytes = self.pixels.get(offset..offset + bpp)?;
        let unorm = |b: u8| f32::from(b) / 255.0;
        Some(match self.format {
            PixelFormat::Rgba8Unorm => bytes_to_array(bytes, unorm),
            PixelFormat::Rgba8UnormSrgb => {
                let [r, g, b, a] = bytes_to_array(bytes, unorm);
                [
                    crate::color::srgb_to_linear(r),
                    crate::color::srgb_to_linear(g),
                    crate::color::srgb_to_linear(b),
                    a,
                ]
            }
            PixelFormat::R8Unorm => {
                let v = unorm(bytes[0]);
                [v, v, v, 1.0]
            }
            PixelFormat::Rgba16Float => {
                let mut out = [0.0; 4];
                for (c, pair) in out.iter_mut().zip(bytes.as_chunks::<2>().0.iter()) {
                    *c = crate::half::f16_bits_to_f32(u16::from_le_bytes([pair[0], pair[1]]));
                }
                out
            }
        })
    }

    /// Byte offset of an RGBA8 pixel, or an error.
    fn rgba8_offset(&self, x: u32, y: u32) -> Result<usize, ImageError> {
        if !self.format.is_rgba8() {
            return Err(ImageError::UnsupportedFormat {
                format: self.format,
            });
        }
        if x >= self.width || y >= self.height {
            return Err(ImageError::OutOfBounds { x, y });
        }
        let offset = (y as usize * self.width as usize + x as usize) * 4;
        if offset + 4 > self.pixels.len() {
            return Err(ImageError::DataLength {
                expected: self.width as usize * self.height as usize * 4,
                actual: self.pixels.len(),
            });
        }
        Ok(offset)
    }

    /// The raw bytes of pixel `(x, y)` of an RGBA8 image (either RGBA8
    /// format; values are returned as stored). `None` if out of bounds or the
    /// format is not RGBA8.
    pub fn get_pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        let offset = self.rgba8_offset(x, y).ok()?;
        let mut out = [0u8; 4];
        out.copy_from_slice(&self.pixels[offset..offset + 4]);
        Some(out)
    }

    /// Overwrites pixel `(x, y)` of an RGBA8 image with raw bytes (stored
    /// as given; encode colours with [`Color::to_srgb_u8`] or
    /// [`Color::to_linear_u8`] to match the format).
    pub fn set_pixel(&mut self, x: u32, y: u32, rgba: [u8; 4]) -> Result<(), ImageError> {
        let offset = self.rgba8_offset(x, y)?;
        self.pixels[offset..offset + 4].copy_from_slice(&rgba);
        Ok(())
    }
}

fn bytes_to_array(bytes: &[u8], f: impl Fn(u8) -> f32) -> [f32; 4] {
    [f(bytes[0]), f(bytes[1]), f(bytes[2]), f(bytes[3])]
}

/// `width × height × bytes_per_pixel`, rejecting zero sizes and overflow.
fn byte_len(width: u32, height: u32, format: PixelFormat) -> Result<usize, ImageError> {
    if width == 0 || height == 0 {
        return Err(ImageError::ZeroSize { width, height });
    }
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(format.bytes_per_pixel() as usize))
        .ok_or(ImageError::TooLarge { width, height })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_sizes() {
        assert_eq!(PixelFormat::Rgba8Unorm.bytes_per_pixel(), 4);
        assert_eq!(PixelFormat::Rgba8UnormSrgb.bytes_per_pixel(), 4);
        assert_eq!(PixelFormat::R8Unorm.bytes_per_pixel(), 1);
        assert_eq!(PixelFormat::Rgba16Float.bytes_per_pixel(), 8);
    }

    #[test]
    fn float_images_and_linear_reads() {
        let image =
            ImageData::from_rgba_f32(2, 1, &[[0.5, 2.0, 100.0, 1.0], [0.0, -1.0, 0.25, 0.0]])
                .unwrap();
        assert_eq!(image.pixels.len(), 16);
        assert_eq!(image.linear_rgba(0, 0), Some([0.5, 2.0, 100.0, 1.0]));
        assert_eq!(image.linear_rgba(1, 0), Some([0.0, -1.0, 0.25, 0.0]));
        assert_eq!(image.linear_rgba(2, 0), None);
        assert!(
            image.get_pixel(0, 0).is_none(),
            "RGBA8 accessors refuse floats"
        );
        assert!(ImageData::from_rgba_f32(2, 2, &[[0.0; 4]; 3]).is_err());
        let srgb =
            ImageData::new(1, 1, PixelFormat::Rgba8UnormSrgb, vec![255, 0, 188, 51]).unwrap();
        let [r, g, b, a] = srgb.linear_rgba(0, 0).unwrap();
        assert_eq!((r, g), (1.0, 0.0));
        assert!((b - 0.5).abs() < 0.01 && (a - 0.2).abs() < 1e-6);
        let grey = ImageData::new(1, 1, PixelFormat::R8Unorm, vec![51]).unwrap();
        assert_eq!(grey.linear_rgba(0, 0), Some([0.2, 0.2, 0.2, 1.0]));
        assert!(PixelFormat::Rgba8UnormSrgb.is_srgb());
        assert!(!PixelFormat::Rgba8Unorm.is_srgb());
    }

    #[test]
    fn new_validates_length() {
        assert!(ImageData::new(2, 2, PixelFormat::R8Unorm, vec![0; 4]).is_ok());
        assert_eq!(
            ImageData::new(2, 2, PixelFormat::Rgba8Unorm, vec![0; 15]),
            Err(ImageError::DataLength {
                expected: 16,
                actual: 15
            })
        );
        assert_eq!(
            ImageData::new(0, 2, PixelFormat::Rgba8Unorm, vec![]),
            Err(ImageError::ZeroSize {
                width: 0,
                height: 2
            })
        );
        assert_eq!(
            ImageData::solid(Color::WHITE, 3, 0),
            Err(ImageError::ZeroSize {
                width: 3,
                height: 0
            })
        );
        let mut img = ImageData::new(1, 1, PixelFormat::Rgba8Unorm, vec![0; 4]).unwrap();
        assert!(img.validate().is_ok());
        img.pixels.pop();
        assert_eq!(
            img.validate(),
            Err(ImageError::DataLength {
                expected: 4,
                actual: 3
            })
        );
    }

    #[test]
    fn overflowing_sizes_are_rejected() {
        // u32::MAX² × 4 bytes exceeds usize on every supported platform.
        assert_eq!(
            byte_len(u32::MAX, u32::MAX, PixelFormat::Rgba8Unorm),
            Err(ImageError::TooLarge {
                width: u32::MAX,
                height: u32::MAX
            })
        );
        assert!(matches!(
            ImageData::new(u32::MAX, u32::MAX, PixelFormat::Rgba8Unorm, vec![]),
            Err(ImageError::TooLarge { .. })
        ));
    }

    #[test]
    fn solid_fills_every_pixel() {
        let img = ImageData::solid(Color::from_srgb_u8(10, 20, 30, 255), 3, 2).unwrap();
        assert_eq!(img.format, PixelFormat::Rgba8UnormSrgb);
        assert_eq!(img.pixels.len(), 24);
        assert_eq!(img.bytes_per_row(), 12);
        for y in 0..2 {
            for x in 0..3 {
                assert_eq!(img.get_pixel(x, y), Some([10, 20, 30, 255]));
            }
        }
    }

    #[test]
    fn checkerboard_alternates_cells() {
        let img = ImageData::checkerboard(4, 4, 2, Color::WHITE, Color::BLACK).unwrap();
        let white = [255, 255, 255, 255];
        let black = [0, 0, 0, 255];
        assert_eq!(img.get_pixel(0, 0), Some(white));
        assert_eq!(img.get_pixel(1, 1), Some(white));
        assert_eq!(img.get_pixel(2, 0), Some(black));
        assert_eq!(img.get_pixel(0, 2), Some(black));
        assert_eq!(img.get_pixel(3, 3), Some(white));
        let one = ImageData::checkerboard(2, 1, 0, Color::WHITE, Color::BLACK).unwrap();
        assert_eq!(one.get_pixel(1, 0), Some(black));
    }

    #[test]
    fn gradient_endpoints() {
        let img = ImageData::gradient(
            2,
            5,
            Color::BLACK,
            Color::WHITE,
            GradientDirection::Vertical,
        )
        .unwrap();
        assert_eq!(img.get_pixel(0, 0), Some([0, 0, 0, 255]));
        assert_eq!(img.get_pixel(1, 4), Some([255, 255, 255, 255]));
        // Middle row is linear 0.5, i.e. sRGB ~188.
        assert_eq!(img.get_pixel(0, 2), Some([188, 188, 188, 255]));
        let h = ImageData::gradient(3, 1, Color::RED, Color::BLUE, GradientDirection::Horizontal)
            .unwrap();
        assert_eq!(h.get_pixel(0, 0), Some([255, 0, 0, 255]));
        assert_eq!(h.get_pixel(2, 0), Some([0, 0, 255, 255]));
        let single =
            ImageData::gradient(1, 1, Color::RED, Color::BLUE, GradientDirection::default())
                .unwrap();
        assert_eq!(single.get_pixel(0, 0), Some([255, 0, 0, 255]));
    }

    #[test]
    fn get_set_pixel() {
        let mut img = ImageData::solid(Color::BLACK, 2, 2).unwrap();
        img.set_pixel(1, 0, [1, 2, 3, 4]).unwrap();
        assert_eq!(img.get_pixel(1, 0), Some([1, 2, 3, 4]));
        assert_eq!(&img.pixels[4..8], &[1, 2, 3, 4]);
        assert_eq!(
            img.set_pixel(2, 0, [0; 4]),
            Err(ImageError::OutOfBounds { x: 2, y: 0 })
        );
        assert_eq!(img.get_pixel(0, 2), None);
        let mut gray = ImageData::new(1, 1, PixelFormat::R8Unorm, vec![7]).unwrap();
        assert_eq!(gray.get_pixel(0, 0), None);
        assert_eq!(
            gray.set_pixel(0, 0, [0; 4]),
            Err(ImageError::UnsupportedFormat {
                format: PixelFormat::R8Unorm
            })
        );
        assert!(
            !ImageError::OutOfBounds { x: 1, y: 2 }
                .to_string()
                .is_empty()
        );
    }

    #[test]
    fn from_fn_evaluates_per_pixel() {
        let img = ImageData::from_fn(2, 2, |x, y| {
            if x == y {
                Color::WHITE
            } else {
                Color::TRANSPARENT
            }
        })
        .unwrap();
        assert_eq!(img.get_pixel(1, 1), Some([255; 4]));
        assert_eq!(img.get_pixel(1, 0), Some([0; 4]));
    }
}
