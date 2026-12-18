use engine_core::{
    gltf_loader::{GltfDecodedImage, GltfDecodedImageFormat as ImageFormat},
    half::{f16_bits_to_f32, f32_to_f16_bits},
    math::Vec3,
    AlphaMode, ShIrradiance,
};
use engine_render::streaming::manifest::{SourcePrecision, TextureRole as R};

use super::{
    count, fail, profile, reserve, Audit, ColorSpace, Fault, Input, Options, Outcome, Request,
};

pub(super) type Pixel = [f32; 4];
pub(super) type Extent = [u32; 2];

pub(super) struct Source {
    pub(super) size: Extent,
    pub(super) pixels: Vec<Pixel>,
    pub(super) precision: SourcePrecision,
    pub(super) has_alpha: bool,
    pub(super) negative_z: bool,
    pub(super) signed_hdr: bool,
    pub(super) sh: Option<[[f32; 3]; 9]>,
}

pub(super) fn color_role(role: R) -> bool {
    matches!(role, R::BaseColor | R::Emissive)
}

pub(super) fn height_role(role: R) -> bool {
    matches!(role, R::Height | R::Displacement)
}

pub(super) fn premultiply(req: Request<'_>, source: &Source) -> bool {
    req.role == R::BaseColor && source.has_alpha
}

pub(super) fn source(req: Request<'_>, opt: &Options, audit: &mut dyn Audit) -> Outcome<Source> {
    let (size, precision, has_alpha, pixels) = match req.input {
        Input::Ldr {
            bytes,
            info,
            decoded,
        } => {
            if [info.width, info.height] != [decoded.width, decoded.height]
                || req.role == R::EnvironmentHdr
            {
                return Err(fail(
                    Fault::Source,
                    "LDR dimensions do not match or HDR role requires float input",
                ));
            }
            let profile = profile::inspect(bytes, info, color_role(req.role), req.color, audit)?;
            let size = [info.width, info.height];
            let has_alpha = profile.alpha
                && req.role == R::BaseColor
                && !matches!(req.alpha, AlphaMode::Opaque);
            let pixels = ldr_pixels(req.role, size, decoded, profile, has_alpha, opt, audit)?;
            (
                size,
                SourcePrecision::Unorm(profile.source_bits),
                has_alpha,
                pixels,
            )
        }
        Input::Float(image) => {
            if !(height_role(req.role) || req.role == R::EnvironmentHdr)
                || !matches!(image.precision, SourcePrecision::Float(16 | 32))
                || (height_role(req.role) && image.channels != 1)
                || (req.role == R::EnvironmentHdr && !matches!(image.channels, 3 | 4))
            {
                return Err(fail(
                    Fault::Source,
                    "unsupported float precision, channel count or texture role",
                ));
            }
            let length = admit(image.size, opt)?;
            if image.pixels.len() != length
                || image.pixels.iter().flatten().any(|&value| {
                    !value.is_finite()
                        || (image.precision == SourcePrecision::Float(16)
                            && f16_bits_to_f32(f32_to_f16_bits(value)).to_bits() != value.to_bits())
                })
            {
                return Err(fail(
                    Fault::Source,
                    "float sample count, finite range or declared half precision",
                ));
            }
            audit.record(
                "profile",
                &[
                    ("interpretation", "linear_BT709"),
                    ("method", "native_float"),
                    ("precision", &format!("{:?}", image.precision)),
                    ("channels", &image.channels.to_string()),
                ],
            )?;
            let mut pixels = reserve(length, "float working samples")?;
            pixels.extend(image.pixels.iter().map(|&sample| {
                if height_role(req.role) {
                    [sample[0], 0.0, 0.0, 1.0]
                } else {
                    [sample[0], sample[1], sample[2], 1.0]
                }
            }));
            (image.size, image.precision, false, pixels)
        }
    };
    let hdr = req.role == R::EnvironmentHdr;
    let negative_z = req.role == R::Normal && pixels.iter().any(|pixel| pixel[2] < 0.0);
    let signed_hdr = hdr
        && pixels
            .iter()
            .any(|pixel| pixel[..3].iter().any(|x| *x < 0.0));
    let sh = hdr.then(|| sh(size, pixels.iter().copied()));
    if sh.is_some_and(|value| !value.into_iter().flatten().all(f32::is_finite)) {
        return Err(fail(
            Fault::Source,
            "source radiance exceeds finite SH accumulation",
        ));
    }
    Ok(Source {
        size,
        pixels,
        precision,
        has_alpha,
        negative_z,
        signed_hdr,
        sh,
    })
}

fn admit(size: Extent, opt: &Options) -> Outcome<usize> {
    let length = count(size)?;
    let bytes = u64::try_from(length)
        .ok()
        .and_then(|length| length.checked_mul(std::mem::size_of::<Pixel>() as u64));
    if bytes.is_none_or(|bytes| bytes > opt.work_bytes) {
        return Err(fail(
            Fault::Limit,
            "source working pixels exceed transient budget",
        ));
    }
    Ok(length)
}

fn ldr_pixels(
    role: R,
    size: Extent,
    decoded: &GltfDecodedImage,
    profile: profile::Profile,
    has_alpha: bool,
    opt: &Options,
    audit: &mut dyn Audit,
) -> Outcome<Vec<Pixel>> {
    let (channels, word_bytes) = match decoded.format {
        ImageFormat::R8 => (1, 1),
        ImageFormat::R8G8 => (2, 1),
        ImageFormat::R8G8B8 => (3, 1),
        ImageFormat::R8G8B8A8 => (4, 1),
        ImageFormat::R16 => (1, 2),
        ImageFormat::R16G16 => (2, 2),
        ImageFormat::R16G16B16 => (3, 2),
        ImageFormat::R16G16B16A16 => (4, 2),
        ImageFormat::R32G32B32FLOAT | ImageFormat::R32G32B32A32FLOAT => {
            return Err(fail(
                Fault::Source,
                "unexpected floating-point PNG/JPEG decoder output",
            ));
        }
    };
    let count = admit(size, opt)?;
    let stride = channels * word_bytes;
    let decoder_alpha = channels == 2 || channels == 4;
    if (profile.source_bits == 16) != (word_bytes == 2)
        || profile.alpha != decoder_alpha
        || profile
            .png_grayscale
            .is_some_and(|grayscale| grayscale != (channels < 3))
        || count.checked_mul(stride) != Some(decoded.pixels.len())
        || (matches!(role, R::Normal | R::MetallicRoughness | R::Orm) && channels < 3)
    {
        return Err(fail(
            Fault::Source,
            "decoded image channels, precision or length do not satisfy the source role",
        ));
    }
    let mut pixels = reserve(count, "LDR working samples")?;
    let mut clipped = 0u64;
    let mut peak_loss = 0.0f32;
    let mut loss_squared = 0.0f64;
    for bytes in decoded.pixels.chunks_exact(stride) {
        let sample = |channel| {
            if word_bytes == 1 {
                f32::from(bytes[channel]) / 255.0
            } else {
                let start = channel * 2;
                f32::from(u16::from_ne_bytes([bytes[start], bytes[start + 1]])) / 65535.0
            }
        };
        let r = sample(0usize);
        let rgb = if channels < 3 {
            [r; 3]
        } else {
            [r, sample(1), sample(2)]
        };
        let rgb = if color_role(role) {
            let linear = if profile.space == ColorSpace::Linear {
                rgb
            } else {
                rgb.map(eotf)
            };
            if profile.space == ColorSpace::DisplayP3 {
                // D65 Display P3 to linear sRGB / BT.709.
                let [r, g, b] = linear;
                let transformed = [
                    1.224_94 * r - 0.224_94 * g,
                    -0.042_057 * r + 1.042_057 * g,
                    -0.019_638 * r - 0.078_636 * g + 1.098_274 * b,
                ];
                let clamped = transformed.map(|x| x.clamp(0.0, 1.0));
                let delta = std::array::from_fn::<_, 3, _>(|i| (clamped[i] - transformed[i]).abs());
                clipped += u64::from(delta.iter().any(|&x| x > 0.0));
                for value in delta {
                    peak_loss = peak_loss.max(value);
                    loss_squared += f64::from(value).powi(2);
                }
                clamped
            } else {
                linear
            }
        } else if role == R::Normal {
            normalize(rgb.map(|x| 2.0 * x - 1.0))
        } else if matches!(role, R::MetallicRoughness | R::Orm) {
            rgb
        } else {
            [r, 0.0, 0.0]
        };
        let alpha = if has_alpha { sample(channels - 1) } else { 1.0 };
        pixels.push([rgb[0], rgb[1], rgb[2], alpha]);
    }
    if profile.space == ColorSpace::DisplayP3 {
        audit.record(
            "profile",
            &[
                ("transform", "DisplayP3_to_BT709"),
                ("out_of_gamut_pixels", &clipped.to_string()),
                ("max_clip_linear", &peak_loss.to_string()),
                (
                    "rms_clip_linear",
                    &(loss_squared / (3.0 * count as f64)).sqrt().to_string(),
                ),
            ],
        )?;
    }
    Ok(pixels)
}

pub(super) fn sh(size: Extent, pixels: impl Iterator<Item = Pixel>) -> [[f32; 3]; 9] {
    let mut pixels = pixels;
    ShIrradiance::from_fn(size[0], size[1], |_| {
        let [r, g, b, _] = pixels.next().expect("validated SH texel count");
        Vec3::new(r, g, b)
    })
    .coefficients
    .map(|value| value.to_array())
}

pub(super) fn eotf(x: f32) -> f32 {
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

pub(super) fn oetf(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

pub(super) fn quantize(x: f32) -> u8 {
    (x.clamp(0.0, 1.0) * 255.0).round() as u8
}

pub(super) fn normalize(rgb: [f32; 3]) -> [f32; 3] {
    Vec3::from_array(rgb).normalize_or(Vec3::Z).to_array()
}

pub(super) fn area(
    pixels: &[Pixel],
    src: Extent,
    dst: Extent,
    role: R,
    premultiplied: bool,
) -> Outcome<Vec<Pixel>> {
    let mut result = reserve(count(dst)?, "filtered pixels")?;
    let weight = f64::from(src[0]) * f64::from(src[1]);
    for y in 0..dst[1] {
        for x in 0..dst[0] {
            let mut sum = [0.0f64; 4];
            area_weights(src, dst, [x, y], |index, weight| {
                let pixel = pixels[index];
                let alpha = f64::from(pixel[3]);
                let color_weight = if premultiplied {
                    weight * alpha
                } else {
                    weight
                };
                for c in 0..3 {
                    sum[c] += f64::from(pixel[c]) * color_weight;
                }
                sum[3] += alpha * weight;
            });
            let rgb_weight = if premultiplied { sum[3] } else { weight };
            let rgb = if rgb_weight == 0.0 {
                [0.0; 3]
            } else {
                std::array::from_fn(|c| (sum[c] / rgb_weight) as f32)
            };
            let rgb = if role == R::Normal {
                normalize(rgb)
            } else {
                rgb
            };
            result.push([rgb[0], rgb[1], rgb[2], (sum[3] / weight) as f32]);
        }
    }
    Ok(result)
}

// Rational coordinates include all fractional contributors at NPOT edges.
// The weights sum to the source texel count for each destination texel.
pub(super) fn area_weights(
    src: Extent,
    dst: Extent,
    coordinate: Extent,
    mut add: impl FnMut(usize, f64),
) {
    let [sw, sh] = src.map(u64::from);
    let [dw, dh] = dst.map(u64::from);
    let [x, y] = coordinate.map(u64::from);
    let (x0, y0) = (x * sw, y * sh);
    let (x1, y1) = (x0 + sw, y0 + sh);
    for sy in y0 / dh..y1.div_ceil(dh) {
        let wy = y1.min((sy + 1) * dh) - y0.max(sy * dh);
        for sx in x0 / dw..x1.div_ceil(dw) {
            let wx = x1.min((sx + 1) * dw) - x0.max(sx * dw);
            add((sy * sw + sx) as usize, (wx * wy) as f64);
        }
    }
}

pub(super) fn reconstruct(
    pixels: &[Pixel],
    src: Extent,
    dst: Extent,
    index: usize,
    wrap: [engine_render::streaming::manifest::WrapMode; 2],
) -> Pixel {
    fn coordinate(index: usize, source: u32, destination: u32) -> (i64, f64) {
        let value = (index as f64 + 0.5) * f64::from(source) / f64::from(destination) - 0.5;
        (value.floor() as i64, value.fract().rem_euclid(1.0))
    }

    fn address(index: i64, len: u32, wrap: engine_render::streaming::manifest::WrapMode) -> usize {
        use engine_render::streaming::manifest::WrapMode;
        let len = i64::from(len);
        match wrap {
            WrapMode::Repeat => index.rem_euclid(len) as usize,
            WrapMode::MirroredRepeat => {
                let wrapped = index.rem_euclid(2 * len);
                wrapped.min(2 * len - wrapped - 1) as usize
            }
            _ => index.clamp(0, len - 1) as usize,
        }
    }

    if src == dst {
        return pixels[index];
    }
    let (x, wx) = coordinate(index % dst[0] as usize, src[0], dst[0]);
    let (y, wy) = coordinate(index / dst[0] as usize, src[1], dst[1]);
    let mut sum = [0.0f64; 4];
    for (dy, row_weight) in [(0, 1.0 - wy), (1, wy)] {
        let at = address(y + dy, src[1], wrap[1]) * src[0] as usize;
        for (dx, column_weight) in [(0, 1.0 - wx), (1, wx)] {
            let pixel = pixels[at + address(x + dx, src[0], wrap[0])];
            let weight = row_weight * column_weight;
            for (accumulator, sample) in sum.iter_mut().zip(pixel) {
                *accumulator += f64::from(sample) * weight;
            }
        }
    }
    sum.map(|x| x as f32)
}
