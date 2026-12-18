//! Texture options, sampler descriptions and CPU mipmap generation.

use std::sync::LazyLock;

use engine_core::color::{linear_to_srgb, srgb_to_linear};
use engine_core::half::{f16_bits_to_f32, f32_to_f16_bits};
use engine_core::{ImageData, PixelFormat};

/// Texel filtering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum FilterMode {
    /// Nearest texel (pixel-art look).
    Nearest,
    /// Bilinear interpolation (the default).
    #[default]
    Linear,
}

/// Behaviour outside the 0..1 texture coordinate range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum AddressMode {
    /// Clamp to the edge texel.
    ClampToEdge,
    /// Tile (the default).
    #[default]
    Repeat,
    /// Tile, mirroring every other repetition.
    MirrorRepeat,
}

/// A sampler description. Samplers are cached per description, so equal
/// descriptions share one GPU sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerDesc {
    /// Magnification filter.
    pub mag_filter: FilterMode,
    /// Minification filter.
    pub min_filter: FilterMode,
    /// Filter between mip levels.
    pub mipmap_filter: FilterMode,
    /// U (horizontal) address mode.
    pub address_u: AddressMode,
    /// V (vertical) address mode.
    pub address_v: AddressMode,
    /// Maximum anisotropy, 1–16. Values above 1 require all filters to be
    /// `Linear` and are clamped to 1 otherwise.
    pub anisotropy: u16,
}

impl Default for SamplerDesc {
    /// Trilinear, repeating, no anisotropy.
    fn default() -> Self {
        Self::LINEAR
    }
}

impl SamplerDesc {
    /// Trilinear filtering, repeat addressing.
    pub const LINEAR: Self = Self {
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        mipmap_filter: FilterMode::Linear,
        address_u: AddressMode::Repeat,
        address_v: AddressMode::Repeat,
        anisotropy: 1,
    };
    /// Nearest filtering, repeat addressing.
    pub const NEAREST: Self = Self {
        mag_filter: FilterMode::Nearest,
        min_filter: FilterMode::Nearest,
        mipmap_filter: FilterMode::Nearest,
        address_u: AddressMode::Repeat,
        address_v: AddressMode::Repeat,
        anisotropy: 1,
    };
    /// Trilinear filtering, clamped to the edges.
    pub const LINEAR_CLAMP: Self = Self {
        address_u: AddressMode::ClampToEdge,
        address_v: AddressMode::ClampToEdge,
        ..Self::LINEAR
    };

    /// The description with an anisotropy the GPU accepts (1..=16, and 1
    /// unless every filter is linear).
    pub fn normalized(mut self) -> Self {
        let all_linear = self.mag_filter == FilterMode::Linear
            && self.min_filter == FilterMode::Linear
            && self.mipmap_filter == FilterMode::Linear;
        self.anisotropy = if all_linear {
            self.anisotropy.clamp(1, 16)
        } else {
            1
        };
        self
    }

    pub(crate) fn to_wgpu(self) -> wgpu::SamplerDescriptor<'static> {
        let s = self.normalized();
        let filter = |f: FilterMode| match f {
            FilterMode::Nearest => wgpu::FilterMode::Nearest,
            FilterMode::Linear => wgpu::FilterMode::Linear,
        };
        let address = |a: AddressMode| match a {
            AddressMode::ClampToEdge => wgpu::AddressMode::ClampToEdge,
            AddressMode::Repeat => wgpu::AddressMode::Repeat,
            AddressMode::MirrorRepeat => wgpu::AddressMode::MirrorRepeat,
        };
        wgpu::SamplerDescriptor {
            label: Some("engine sampler"),
            address_mode_u: address(s.address_u),
            address_mode_v: address(s.address_v),
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: filter(s.mag_filter),
            min_filter: filter(s.min_filter),
            mipmap_filter: match s.mipmap_filter {
                FilterMode::Nearest => wgpu::MipmapFilterMode::Nearest,
                FilterMode::Linear => wgpu::MipmapFilterMode::Linear,
            },
            anisotropy_clamp: s.anisotropy,
            ..Default::default()
        }
    }
}

/// Options for [`Scene::add_texture`](crate::Scene::add_texture).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureOptions {
    /// Generate a full mip chain on the CPU (box filter; sRGB images are
    /// filtered in linear space).
    pub mipmaps: bool,
    /// How the texture is sampled.
    pub sampler: SamplerDesc,
}

impl Default for TextureOptions {
    /// Mipmapped, trilinear, repeating.
    fn default() -> Self {
        Self {
            mipmaps: true,
            sampler: SamplerDesc::LINEAR,
        }
    }
}

impl TextureOptions {
    /// No mipmaps, nearest filtering (exact texels; good for tests and
    /// pixel art).
    pub const NEAREST: Self = Self {
        mipmaps: false,
        sampler: SamplerDesc::NEAREST,
    };
}

/// The wgpu format for an image pixel format.
pub fn texture_format(format: PixelFormat) -> wgpu::TextureFormat {
    match format {
        PixelFormat::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
        PixelFormat::Rgba8UnormSrgb => wgpu::TextureFormat::Rgba8UnormSrgb,
        PixelFormat::R8Unorm => wgpu::TextureFormat::R8Unorm,
        PixelFormat::Rgba16Float => wgpu::TextureFormat::Rgba16Float,
    }
}

/// Number of mip levels of a full chain for a `width × height` image.
pub fn mip_level_count(width: u32, height: u32) -> u32 {
    32 - width.max(height).max(1).leading_zeros()
}

/// All mip levels of a texture, level 0 first.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TextureLevels {
    pub levels: Vec<ImageData>,
}

impl TextureLevels {
    pub(crate) fn new(image: ImageData, mipmaps: bool) -> Self {
        let count = if mipmaps {
            mip_level_count(image.width, image.height) as usize
        } else {
            1
        };
        let mut levels = Vec::with_capacity(count);
        levels.push(image);
        if mipmaps {
            while let Some(next) = levels.last().and_then(downsample) {
                levels.push(next);
            }
        }
        Self { levels }
    }
}

/// Halves an image with a box filter. Each destination texel averages the
/// source area it covers, with fractional weights at the edges of odd
/// sizes, so no source row or column is dropped (for even sizes this is the
/// plain 2×2 average). Returns `None` for a 1×1 image.
pub(crate) fn downsample(image: &ImageData) -> Option<ImageData> {
    if image.width <= 1 && image.height <= 1 {
        return None;
    }
    let (w, h) = (image.width, image.height);
    let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
    let pixels = match image.format {
        PixelFormat::Rgba8Unorm => filter_mip(
            image,
            nw,
            nh,
            |bytes| std::array::from_fn(|c| u8_to_unorm(bytes[c])),
            |texel: [f32; 4]| texel.map(unorm_to_u8),
        ),
        PixelFormat::Rgba8UnormSrgb => {
            // Build from the scalar transfer function on this target.
            static SRGB_TO_LINEAR: LazyLock<[f32; 256]> = LazyLock::new(|| {
                std::array::from_fn(|byte| srgb_to_linear(u8_to_unorm(byte as u8)))
            });
            let linear = &*SRGB_TO_LINEAR;
            filter_mip(
                image,
                nw,
                nh,
                |bytes| {
                    [
                        linear[usize::from(bytes[0])],
                        linear[usize::from(bytes[1])],
                        linear[usize::from(bytes[2])],
                        u8_to_unorm(bytes[3]),
                    ]
                },
                |[r, g, b, a]| {
                    [linear_to_srgb(r), linear_to_srgb(g), linear_to_srgb(b), a].map(unorm_to_u8)
                },
            )
        }
        PixelFormat::R8Unorm => filter_mip(
            image,
            nw,
            nh,
            |bytes| [u8_to_unorm(bytes[0])],
            |[value]| [unorm_to_u8(value)],
        ),
        PixelFormat::Rgba16Float => filter_mip(
            image,
            nw,
            nh,
            |bytes| {
                std::array::from_fn(|c| {
                    f16_bits_to_f32(u16::from_le_bytes([bytes[2 * c], bytes[2 * c + 1]]))
                })
            },
            |texel: [f32; 4]| {
                // Round once to half precision and write the final bytes.
                let [r, g, b, a] = texel.map(|value| f32_to_f16_bits(value).to_le_bytes());
                [r[0], r[1], g[0], g[1], b[0], b[1], a[0], a[1]]
            },
        ),
    };
    ImageData::new(nw, nh, image.format, pixels).ok()
}

fn u8_to_unorm(value: u8) -> f32 {
    f32::from(value) / 255.0
}

fn unorm_to_u8(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn filter_mip<const CHANNELS: usize, const BYTES: usize>(
    image: &ImageData,
    width: u32,
    height: u32,
    decode: impl Fn(&[u8]) -> [f32; CHANNELS],
    encode: impl Fn([f32; CHANNELS]) -> [u8; BYTES],
) -> Vec<u8> {
    let row_bytes = image.width as usize * BYTES;
    let mut pixels = Vec::with_capacity(width as usize * height as usize * BYTES);
    if image.width.is_multiple_of(2) && image.height.is_multiple_of(2) {
        for row_pair in image.pixels.chunks_exact(2 * row_bytes) {
            let (top, bottom) = row_pair.split_at(row_bytes);
            for (top, bottom) in top
                .chunks_exact(2 * BYTES)
                .zip(bottom.chunks_exact(2 * BYTES))
            {
                let (tl, tr) = top.split_at(BYTES);
                let (bl, br) = bottom.split_at(BYTES);
                let mut sum = [0.0; CHANNELS];
                for texel in [tl, tr, bl, br] {
                    add_weighted(&mut sum, 0.25, decode(texel));
                }
                pixels.extend_from_slice(&encode(sum));
            }
        }
        return pixels;
    }

    let columns: Vec<_> = (0..width)
        .map(|x| box_taps(image.width, width, x))
        .collect();
    for y in 0..height {
        let rows = box_taps(image.height, height, y);
        for column in &columns {
            let mut sum = [0.0; CHANNELS];
            for &(y, wy) in rows.as_slice() {
                for &(x, wx) in column.as_slice() {
                    let offset = y * row_bytes + x * BYTES;
                    let texel = decode(&image.pixels[offset..offset + BYTES]);
                    add_weighted(&mut sum, wy * wx, texel);
                }
            }
            pixels.extend_from_slice(&encode(sum));
        }
    }
    pixels
}

#[inline]
fn add_weighted<const CHANNELS: usize>(
    sum: &mut [f32; CHANNELS],
    weight: f32,
    texel: [f32; CHANNELS],
) {
    // Keep accumulation in source row-major order, including the 2×2 path.
    for (sum, value) in sum.iter_mut().zip(texel) {
        *sum += weight * value;
    }
}

struct BoxTaps {
    taps: [(usize, f32); 3],
    len: usize,
}

impl BoxTaps {
    fn as_slice(&self) -> &[(usize, f32)] {
        &self.taps[..self.len]
    }
}

/// Destination texel `i` covers `[i·src/dst, (i+1)·src/dst)`. In units
/// of `1/dst` the overlap with each source texel is an exact integer.
/// Because the destination axis is `max(1, src / 2)`, at most three
/// source texels overlap a destination texel.
fn box_taps(src: u32, dst: u32, i: u32) -> BoxTaps {
    let (src, dst, i) = (u64::from(src), u64::from(dst), u64::from(i));
    let (start, end) = (i * src, (i + 1) * src);
    let first = start / dst;
    let len = (end.div_ceil(dst) - first) as usize;
    let mut taps = [(0, 0.0); 3];
    for (offset, tap) in taps[..len].iter_mut().enumerate() {
        let j = first + offset as u64;
        let overlap = end.min((j + 1) * dst) - start.max(j * dst);
        *tap = (j as usize, overlap as f32 / src as f32);
    }
    BoxTaps { taps, len }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::Color;

    #[test]
    fn mip_counts() {
        assert_eq!(mip_level_count(1, 1), 1);
        assert_eq!(mip_level_count(2, 1), 2);
        assert_eq!(mip_level_count(256, 256), 9);
        assert_eq!(mip_level_count(300, 20), 9);
    }

    #[test]
    fn float_mips_average_in_linear_space() {
        let image = ImageData::from_rgba_f32(
            2,
            2,
            &[
                [4.0, 0.0, 1.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
                [0.0, 8.0, 1.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
        )
        .unwrap();
        let levels = TextureLevels::new(image, true);
        assert_eq!(levels.levels.len(), 2);
        assert_eq!(
            levels.levels[1].linear_rgba(0, 0),
            Some([1.0, 2.0, 1.0, 0.75])
        );
        assert_eq!(
            texture_format(PixelFormat::Rgba16Float),
            wgpu::TextureFormat::Rgba16Float
        );
    }

    #[test]
    fn mip_chain_reaches_1x1_and_averages() {
        let img = ImageData::checkerboard(8, 4, 1, Color::WHITE, Color::BLACK).unwrap();
        let levels = TextureLevels::new(img, true).levels;
        assert_eq!(levels.len(), mip_level_count(8, 4) as usize);
        let sizes: Vec<_> = levels.iter().map(|l| (l.width, l.height)).collect();
        assert_eq!(sizes, vec![(8, 4), (4, 2), (2, 1), (1, 1)]);
        // A black/white checkerboard averages to linear 0.5 = sRGB ~188.
        let p = levels[1].get_pixel(0, 0).unwrap();
        assert!((186..=189).contains(&p[0]), "{p:?}");
        assert_eq!(p[3], 255);
        assert_eq!(TextureLevels::new(levels[3].clone(), true).levels.len(), 1);
    }

    #[test]
    fn linear_formats_average_raw_values() {
        let img = ImageData::new(2, 1, PixelFormat::R8Unorm, vec![0, 200]).unwrap();
        let next = downsample(&img).unwrap();
        assert_eq!(next.pixels, vec![100]);
    }

    #[test]
    fn sampler_normalization() {
        let s = SamplerDesc {
            anisotropy: 64,
            ..SamplerDesc::LINEAR
        };
        assert_eq!(s.normalized().anisotropy, 16);
        let n = SamplerDesc {
            anisotropy: 8,
            ..SamplerDesc::NEAREST
        };
        assert_eq!(n.normalized().anisotropy, 1);
        assert_eq!(
            SamplerDesc::LINEAR_CLAMP.to_wgpu().address_mode_u,
            wgpu::AddressMode::ClampToEdge
        );
    }

    #[test]
    fn three_by_one_averages_all_three() {
        let img = ImageData::new(3, 1, PixelFormat::R8Unorm, vec![0, 90, 210]).unwrap();
        let next = downsample(&img).unwrap();
        assert_eq!((next.width, next.height), (1, 1));
        assert_eq!(next.pixels, vec![100]);
        // Both axes: a 3×3 level becomes the mean of all nine texels.
        let img = ImageData::new(
            3,
            3,
            PixelFormat::R8Unorm,
            (1..=9).map(|v| v * 10).collect(),
        )
        .unwrap();
        assert_eq!(downsample(&img).unwrap().pixels, vec![50]);
    }

    #[test]
    fn half_float_levels_of_odd_sizes_cover_every_texel() {
        // 3×1: the single texel of the next level is the mean of all three.
        let img = ImageData::from_rgba_f32(3, 1, &[[0.0; 4], [3.0; 4], [6.0; 4]]).unwrap();
        let next = downsample(&img).unwrap();
        assert_eq!((next.width, next.height), (1, 1));
        assert_eq!(next.linear_rgba(0, 0), Some([3.0; 4]));
        // 1×5: weights 1, 1, ½ and ½, 1, 1, as for 8-bit formats.
        let column: Vec<[f32; 4]> = [10.0, 20.0, 30.0, 40.0, 50.0].map(|v| [v; 4]).to_vec();
        let img = ImageData::from_rgba_f32(1, 5, &column).unwrap();
        let next = downsample(&img).unwrap();
        assert_eq!(next.linear_rgba(0, 0), Some([18.0; 4]));
        assert_eq!(next.linear_rgba(0, 1), Some([42.0; 4]));
    }

    #[test]
    fn five_wide_weights_are_one_one_half() {
        // Each of the two destination texels covers 2.5 source texels.
        let img = ImageData::new(5, 1, PixelFormat::R8Unorm, vec![10, 20, 30, 40, 50]).unwrap();
        let next = downsample(&img).unwrap();
        assert_eq!((next.width, next.height), (2, 1));
        assert_eq!(next.pixels, vec![18, 42]);
        // The same weights vertically.
        let img = ImageData::new(1, 5, PixelFormat::R8Unorm, vec![10, 20, 30, 40, 50]).unwrap();
        assert_eq!(downsample(&img).unwrap().pixels, vec![18, 42]);
    }

    #[test]
    fn even_sizes_are_unchanged() {
        // Computed with the former fixed 2×2 filter.
        let pixels: Vec<u8> = (0..64u32).map(|i| ((i * 37 + 11) % 256) as u8).collect();
        let golden: [(PixelFormat, [u8; 16]); 2] = [
            (
                PixelFormat::Rgba8UnormSrgb,
                [
                    155, 124, 156, 108, 126, 158, 133, 148, 174, 151, 184, 140, 153, 187, 108, 116,
                ],
            ),
            (
                PixelFormat::Rgba8Unorm,
                [
                    125, 98, 135, 108, 101, 138, 111, 148, 157, 130, 167, 140, 133, 170, 79, 116,
                ],
            ),
        ];
        for (format, expected) in golden {
            let img = ImageData::new(4, 4, format, pixels.clone()).unwrap();
            assert_eq!(downsample(&img).unwrap().pixels, expected, "{format:?}");
        }
    }
}

#[cfg(test)]
mod mip_parity {
    //! Raw-byte regression tests against the previous fractional box filter.

    use super::{mip_level_count, ImageData, PixelFormat, TextureLevels, TextureOptions};
    use crate::Scene;
    use engine_core::color::{linear_to_srgb, srgb_to_linear};

    const FORMATS: [PixelFormat; 4] = [
        PixelFormat::R8Unorm,
        PixelFormat::Rgba8Unorm,
        PixelFormat::Rgba8UnormSrgb,
        PixelFormat::Rgba16Float,
    ];

    #[test]
    fn mip_chains_match_legacy_bytes() {
        for format in FORMATS {
            for (width, height) in [
                (1, 1),
                (1, 1025),
                (1025, 1),
                (2, 3),
                (3, 2),
                (3, 3),
                (5, 17),
                (17, 5),
                (128, 129),
                (129, 128),
                (1024, 1024),
                (1023, 769),
            ] {
                let base = fixture(width, height, format, 0x83fc_7859);
                assert_mip_parity(&TextureLevels::new(base.clone(), true), &base);
            }
        }
    }

    #[test]
    fn half_float_special_values_match_legacy_bytes() {
        let texels = [
            [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
            [-0.0, 0.0, 65504.0, -65504.0],
            [f32::NAN, 1.0, 2f32.powi(-24), -2f32.powi(-24)],
            [2.0, -f32::NAN, 5.0, 7.0],
        ];
        for (width, height) in [(4, 2), (5, 3)] {
            let texels: Vec<_> = texels
                .into_iter()
                .cycle()
                .take((width * height) as usize)
                .collect();
            let base = ImageData::from_rgba_f32(width, height, &texels).unwrap();
            assert_mip_parity(&TextureLevels::new(base.clone(), true), &base);
        }
    }

    #[test]
    fn scene_texture_replacements_match_legacy_bytes() {
        let mut scene = Scene::new();
        let base = fixture(8, 7, FORMATS[0], 42);
        let texture = scene
            .add_texture(base.clone(), TextureOptions::default())
            .unwrap();
        let read_levels = |scene: &Scene| {
            scene
                .textures
                .get(texture.index(), texture.generation())
                .unwrap()
                .levels
                .as_ref()
                .unwrap()
                .clone()
        };
        assert_mip_parity(&read_levels(&scene), &base);
        for (index, format) in FORMATS.into_iter().enumerate() {
            for seed in [43, 44] {
                let base = fixture(31 - index as u32, 18, format, seed);
                scene.update_texture(texture, base.clone()).unwrap();
                assert_mip_parity(&read_levels(&scene), &base);
            }
        }
    }

    fn fixture(width: u32, height: u32, format: PixelFormat, mut rng: u32) -> ImageData {
        let mut draw = || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            rng
        };
        let len = width as usize * height as usize * format.bytes_per_pixel() as usize;
        let pixels = if format == PixelFormat::Rgba16Float {
            (0..len / 2)
                .flat_map(|_| {
                    let mut bits = draw() as u16;
                    if bits & 0x7c00 == 0x7c00 {
                        bits ^= 0x0400;
                    }
                    bits.to_le_bytes()
                })
                .collect()
        } else {
            (0..len).map(|_| draw() as u8).collect()
        };
        ImageData::new(width, height, format, pixels).unwrap()
    }

    fn assert_mip_parity(actual: &TextureLevels, base: &ImageData) {
        let context = (base.width, base.height, base.format);
        assert_eq!(
            actual.levels.len(),
            mip_level_count(base.width, base.height) as usize,
            "{context:?}"
        );
        let mut expected = base.clone();
        for (index, image) in actual.levels.iter().enumerate() {
            assert_eq!(
                (image.width, image.height, image.format),
                (expected.width, expected.height, expected.format)
            );
            assert_eq!(image.pixels.len(), expected.pixels.len());
            if let Some(byte) = image
                .pixels
                .iter()
                .zip(&expected.pixels)
                .position(|(a, b)| a != b)
            {
                panic!(
                    "{context:?} mip {index}, byte {byte}: {} != {}",
                    image.pixels[byte], expected.pixels[byte],
                );
            }
            if index + 1 < actual.levels.len() {
                expected = legacy_downsample(&expected).unwrap();
            }
        }
    }

    // Keep the preceding implementation as the independent rounding and
    // overlap reference. New generator helpers must not enter this code path.
    fn legacy_downsample(image: &ImageData) -> Option<ImageData> {
        if image.width <= 1 && image.height <= 1 {
            return None;
        }
        let (w, h) = (image.width, image.height);
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let (columns, rows) = (legacy_weights(w, nw), legacy_weights(h, nh));
        if image.format == PixelFormat::Rgba16Float {
            // Average in f32 and round once to half precision.
            let mut texels = Vec::with_capacity(nw as usize * nh as usize);
            for row in &rows {
                for column in &columns {
                    let mut v = [0.0f32; 4];
                    for &(y, wy) in row {
                        for &(x, wx) in column {
                            let t = image.linear_rgba(x, y).unwrap_or([0.0; 4]);
                            for (v, t) in v.iter_mut().zip(t) {
                                *v += wy * wx * t;
                            }
                        }
                    }
                    texels.push(v);
                }
            }
            return ImageData::from_rgba_f32(nw, nh, &texels).ok();
        }
        let bpp = image.format.bytes_per_pixel() as usize;
        let srgb = image.format.is_srgb();
        let mut pixels = Vec::with_capacity(nw as usize * nh as usize * bpp);
        let texel = |x: u32, y: u32, c: usize| -> f32 {
            let v =
                f32::from(image.pixels[(y as usize * w as usize + x as usize) * bpp + c]) / 255.0;
            // Colour channels of sRGB images are averaged in linear space.
            if srgb && c < 3 {
                srgb_to_linear(v)
            } else {
                v
            }
        };
        for row in &rows {
            for column in &columns {
                for c in 0..bpp {
                    let mut v = 0.0;
                    for &(y, wy) in row {
                        for &(x, wx) in column {
                            v += wy * wx * texel(x, y, c);
                        }
                    }
                    if srgb && c < 3 {
                        v = linear_to_srgb(v);
                    }
                    pixels.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
                }
            }
        }
        ImageData::new(nw, nh, image.format, pixels).ok()
    }

    /// For each of the `dst` texels along an axis of `src` texels: the source
    /// texels it covers and their weights (summing to 1). Destination texel `i`
    /// covers the source span `[i·src/dst, (i+1)·src/dst)`; in units of
    /// `1/dst` that is `[i·src, (i+1)·src)` and source texel `j` is
    /// `[j·dst, (j+1)·dst)`, so the overlaps are exact integers.
    fn legacy_weights(src: u32, dst: u32) -> Vec<Vec<(u32, f32)>> {
        let (src, dst) = (u64::from(src), u64::from(dst));
        (0..dst)
            .map(|i| {
                let (start, end) = (i * src, (i + 1) * src);
                (start / dst..end.div_ceil(dst))
                    .filter_map(|j| {
                        let overlap = end.min((j + 1) * dst) - start.max(j * dst);
                        (overlap > 0).then(|| (j as u32, overlap as f32 / src as f32))
                    })
                    .collect()
            })
            .collect()
    }
}
