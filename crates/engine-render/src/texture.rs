//! Texture options, sampler descriptions and CPU mipmap generation.

use engine_core::color::{linear_to_srgb, srgb_to_linear};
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
        let mut levels = vec![image];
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
    let (columns, rows) = (box_weights(w, nw), box_weights(h, nh));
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
        let v = f32::from(image.pixels[(y as usize * w as usize + x as usize) * bpp + c]) / 255.0;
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
fn box_weights(src: u32, dst: u32) -> Vec<Vec<(u32, f32)>> {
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
