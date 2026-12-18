use engine_render::streaming::{
    codec::{Decode, Sampling, TextureFormat as F},
    ktx2,
    manifest::{SourcePrecision, TextureRole as R},
};

use super::{
    fail, samples::Extent, AlphaMode, Fault, Options, Outcome, Quality, Request, Source, Target,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Encoding {
    pub(super) format: F,
    pub(super) decode: Decode,
    pub(super) sampling: Sampling,
}

impl Encoding {
    fn filtering(format: F, decode: Decode) -> Self {
        Self {
            format,
            decode,
            sampling: Sampling::Filtering,
        }
    }

    fn load(format: F, decode: Decode) -> Self {
        Self {
            format,
            decode,
            sampling: Sampling::TexelLoad,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    pub(super) base: Extent,
    pub(super) tail: u32,
}

#[derive(Clone, Copy)]
pub(super) struct Footprint {
    pub(super) blocks: u64,
    pub(super) tail: u64,
    pub(super) blob: u64,
}

pub(super) fn mip_count([w, h]: Extent) -> u32 {
    u32::BITS - w.max(h).leading_zeros()
}

pub(super) fn mip(base: Extent, index: u32) -> Extent {
    base.map(|n| (n >> index).max(1))
}

pub(super) fn edge(size: Extent) -> u32 {
    size[0].max(size[1])
}

pub(super) fn desired_tail(size: Extent) -> u32 {
    u32::BITS - (edge(size).div_ceil(128) - 1).leading_zeros()
}

pub(super) fn scale(source: Extent, edge_cap: u32) -> Extent {
    source.map(|n| ((u64::from(n) * u64::from(edge_cap) / u64::from(edge(source))) as u32).max(1))
}

pub(super) fn soft_cap(quality: Quality) -> u32 {
    match quality {
        Quality::Preview => 1024,
        Quality::Balanced => 2048,
        Quality::High => 4096,
    }
}

pub(super) fn higher(quality: Quality) -> Option<Quality> {
    match quality {
        Quality::Preview => Some(Quality::Balanced),
        Quality::Balanced => Some(Quality::High),
        Quality::High => None,
    }
}

pub(super) fn aligned(target: Extent, format: F, quality: Quality) -> Option<Shape> {
    let ppm = match quality {
        Quality::Preview => 62_500,
        Quality::Balanced => 31_250,
        Quality::High => 10_000,
    };
    let (bw, bh) = format.block_dimensions();
    for tail in (0..=desired_tail(target)).rev() {
        let multiple = 1u32.checked_shl(tail)?;
        let wx = bw.checked_mul(multiple)?;
        let hy = bh.checked_mul(multiple)?;
        let base = [target[0] / wx * wx, target[1] / hy * hy];
        if base.contains(&0)
            || base.into_iter().zip(target).any(|(base, wanted)| {
                u64::from(wanted - base) * 1_000_000 > u64::from(wanted) * ppm
            })
        {
            continue;
        }
        let aspect_a = u128::from(base[0]) * u128::from(target[1]);
        let aspect_b = u128::from(base[1]) * u128::from(target[0]);
        if aspect_a.abs_diff(aspect_b) * 1_000_000 > aspect_b * u128::from(ppm) {
            continue;
        }
        if (0..=tail).all(|i| {
            let [w, h] = mip(base, i);
            format.can_be_gpu_base(w, h)
        }) {
            return Some(Shape { base, tail });
        }
    }
    None
}

pub(super) fn footprint(
    format: F,
    mut shape: Shape,
    opt: &Options,
    output_bytes: u64,
) -> Outcome<(Shape, Footprint)> {
    let limit = |detail| fail(Fault::Limit, detail);
    let overflow = || limit("mip footprint arithmetic");
    let count = mip_count(shape.base);
    if edge(shape.base) > opt.ktx.max_dimension {
        return Err(limit("KTX2 dimension limit"));
    }
    if count > opt.ktx.max_levels {
        return Err(limit("KTX2 level count limit"));
    }
    let legal_base = |level| {
        if level >= count {
            return false;
        }
        let [w, h] = mip(shape.base, level);
        format.can_be_gpu_base(w, h)
    };
    if !(0..=shape.tail).all(legal_base) {
        return Err(fail(Fault::Unsupported, "unaligned GPU base in mip chain"));
    }
    // T2's canonical native writer emits a 28-byte basic descriptor and
    // 16 bytes per sample. Verify this estimate against every written blob.
    let samples = match format {
        F::Rgba8Unorm | F::Rgba8UnormSrgb | F::Rgba16Float | F::Rgba32Float => 4,
        F::Rg8Unorm
        | F::Bc5RgUnorm
        | F::Etc2Rgba8Unorm
        | F::Etc2Rgba8UnormSrgb
        | F::EacRg11Unorm => 2,
        F::R8Unorm
        | F::R16Float
        | F::R32Float
        | F::Bc4RUnorm
        | F::Bc6hRgbUfloat
        | F::Bc6hRgbFloat
        | F::Bc7RgbaUnorm
        | F::Bc7RgbaUnormSrgb
        | F::Etc2Rgb8Unorm
        | F::Etc2Rgb8UnormSrgb
        | F::EacR11Unorm
        | F::Astc4x4Unorm
        | F::Astc5x5Unorm
        | F::Astc6x6Unorm
        | F::Astc8x8Unorm
        | F::Astc4x4UnormSrgb
        | F::Astc5x5UnormSrgb
        | F::Astc6x6UnormSrgb
        | F::Astc8x8UnormSrgb
        | F::Astc4x4Hdr
        | F::Astc5x5Hdr
        | F::Astc6x6Hdr
        | F::Astc8x8Hdr => 1,
        _ => return Err(fail(Fault::Unsupported, "unknown native texture footprint")),
    };
    let block = u64::from(format.block_bytes());
    let alignment = block * (4 >> block.trailing_zeros().min(2));
    let metadata = ktx2::HEADER_BYTES as u64
        + u64::from(count) * ktx2::LEVEL_INDEX_BYTES as u64
        + 28
        + 16 * samples;
    let mut blob = metadata
        .checked_next_multiple_of(alignment)
        .ok_or_else(overflow)?;
    if blob > opt.ktx.max_prefix_bytes {
        return Err(limit("KTX2 prefix byte limit"));
    }
    let mut blocks = 0u64;
    let mut tail = 0u64;
    let mut level_bytes = [0; u32::BITS as usize];
    for level in (0..count).rev() {
        let [w, h] = mip(shape.base, level);
        let layout = format.block_layout(w, h).ok_or_else(overflow)?;
        if layout.bytes > opt.ktx.max_level_bytes {
            return Err(limit("KTX2 per-level byte limit"));
        }
        level_bytes[level as usize] = layout.bytes;
        blocks = blocks.checked_add(layout.bytes).ok_or_else(overflow)?;
        if level >= shape.tail {
            tail = tail.checked_add(layout.bytes).ok_or_else(overflow)?;
        }
        blob = blob
            .checked_next_multiple_of(alignment)
            .and_then(|offset| offset.checked_add(layout.bytes))
            .ok_or_else(overflow)?;
    }
    if blocks > opt.resident_bytes {
        return Err(limit("full resident byte limit"));
    }
    if blob > opt.ktx.max_blob_bytes || usize::try_from(blob).is_err() {
        return Err(limit("KTX2 blob byte limit"));
    }
    if blob > output_bytes {
        return Err(limit("retained output byte limit"));
    }
    while tail > opt.tail_bytes {
        if !legal_base(shape.tail + 1) {
            return Err(limit("mip tail byte limit at last legal GPU base"));
        }
        tail = tail
            .checked_sub(level_bytes[shape.tail as usize])
            .ok_or_else(overflow)?;
        shape.tail += 1;
    }
    Ok((shape, Footprint { blocks, tail, blob }))
}

pub(super) fn raw(req: Request<'_>, source: &Source) -> [Option<Encoding>; 2] {
    use Decode as D;
    let filter = Encoding::filtering;
    let load = Encoding::load;
    match req.role {
        R::BaseColor | R::Emissive => [Some(filter(F::Rgba8UnormSrgb, D::Direct)), None],
        R::Normal => [Some(filter(F::Rgba8Unorm, D::NormalXyzUnorm)), None],
        R::MetallicRoughness | R::Orm => [Some(filter(F::Rgba8Unorm, D::Direct)), None],
        R::AlphaMask | R::Roughness | R::Metallic | R::Occlusion => {
            [Some(filter(F::R8Unorm, D::ScalarRed)), None]
        }
        R::Height | R::Displacement => [
            match source.precision {
                SourcePrecision::Unorm(1..=8) => Some(filter(F::R8Unorm, D::ScalarRed)),
                SourcePrecision::Unorm(9..=16) => Some(load(F::Rg8Unorm, D::HeightU16Rg8)),
                SourcePrecision::Float(16) => Some(load(F::R16Float, D::ScalarRed)),
                SourcePrecision::Float(32) => Some(load(F::R32Float, D::ScalarRed)),
                _ => None,
            },
            None,
        ],
        R::EnvironmentHdr => {
            let half = source
                .pixels
                .iter()
                .all(|p| p[..3].iter().all(|v| v.abs() <= 65504.0));
            [
                half.then_some(filter(F::Rgba16Float, D::Direct)),
                Some(load(F::Rgba32Float, D::Direct)),
            ]
        }
        _ => [None, None],
    }
}

pub(super) fn formats(
    target: Target,
    req: Request<'_>,
    source: &Source,
    opt: &Options,
) -> &'static [F] {
    use F::*;
    match (target, req.role) {
        (Target::Apple, R::BaseColor) if matches!(req.alpha, AlphaMode::Mask(_)) => &[
            Astc4x4UnormSrgb,
            Astc5x5UnormSrgb,
            Astc6x6UnormSrgb,
            Astc8x8UnormSrgb,
        ],
        (Target::Apple, R::BaseColor | R::Emissive) if opt.far => &[
            Astc8x8UnormSrgb,
            Astc6x6UnormSrgb,
            Astc5x5UnormSrgb,
            Astc4x4UnormSrgb,
        ],
        (Target::Apple, R::BaseColor | R::Emissive) => &[
            Astc6x6UnormSrgb,
            Astc5x5UnormSrgb,
            Astc4x4UnormSrgb,
            Astc8x8UnormSrgb,
        ],
        (Target::Apple, R::Normal | R::AlphaMask) => {
            &[Astc4x4Unorm, Astc5x5Unorm, Astc6x6Unorm, Astc8x8Unorm]
        }
        (Target::Apple, R::MetallicRoughness | R::Orm | R::Roughness) => {
            &[Astc5x5Unorm, Astc4x4Unorm, Astc6x6Unorm, Astc8x8Unorm]
        }
        (Target::Apple, R::Metallic | R::Occlusion | R::Height | R::Displacement) => {
            &[Astc6x6Unorm, Astc5x5Unorm, Astc4x4Unorm, Astc8x8Unorm]
        }
        (Target::Apple, R::EnvironmentHdr) if !source.signed_hdr => {
            &[Astc6x6Hdr, Astc4x4Hdr, Astc5x5Hdr, Astc8x8Hdr]
        }
        (Target::Bc, R::BaseColor | R::Emissive) => &[Bc7RgbaUnormSrgb],
        (Target::Bc, R::Normal) if !source.negative_z => &[Bc5RgUnorm, Bc7RgbaUnorm],
        (Target::Bc, R::Normal | R::MetallicRoughness | R::Orm) => &[Bc7RgbaUnorm],
        (
            Target::Bc,
            R::AlphaMask | R::Roughness | R::Metallic | R::Occlusion | R::Height | R::Displacement,
        ) => &[Bc4RUnorm],
        (Target::Bc, R::EnvironmentHdr) if source.signed_hdr => &[Bc6hRgbFloat],
        (Target::Bc, R::EnvironmentHdr) => &[Bc6hRgbUfloat, Bc6hRgbFloat],
        (Target::Etc2, R::BaseColor) if source.has_alpha => &[Etc2Rgba8UnormSrgb],
        (Target::Etc2, R::BaseColor | R::Emissive) => &[Etc2Rgb8UnormSrgb, Etc2Rgba8UnormSrgb],
        (Target::Etc2, R::Normal) if !source.negative_z => &[EacRg11Unorm, Etc2Rgba8Unorm],
        (Target::Etc2, R::Normal) => &[Etc2Rgba8Unorm],
        (Target::Etc2, R::MetallicRoughness | R::Orm) => &[Etc2Rgb8Unorm, Etc2Rgba8Unorm],
        (
            Target::Etc2,
            R::AlphaMask | R::Roughness | R::Metallic | R::Occlusion | R::Height | R::Displacement,
        ) => &[EacR11Unorm],
        _ => &[],
    }
}

pub(super) fn compressed(format: F, role: R) -> Encoding {
    let decode = match role {
        R::Normal if matches!(format, F::Bc5RgUnorm | F::EacRg11Unorm) => Decode::NormalXyUnorm,
        R::Normal => Decode::NormalXyzUnorm,
        R::AlphaMask | R::Roughness | R::Metallic | R::Occlusion | R::Height | R::Displacement => {
            Decode::ScalarRed
        }
        _ => Decode::Direct,
    };
    Encoding::filtering(format, decode)
}
