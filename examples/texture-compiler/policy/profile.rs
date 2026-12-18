use engine_core::gltf_loader::{GltfImageInfo, GltfImageMime};

use super::{fail, Audit, ColorSpace, Fault, Outcome};

const MAX_CHUNKS: usize = 8192;
const MAX_PROFILE_BYTES: usize = 4 * 1024 * 1024;
const BT709: [u32; 8] = [31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000];
const P3: [u32; 8] = [31270, 32900, 68000, 32000, 26500, 69000, 15000, 6000];

#[derive(Default)]
struct Tags {
    srgb: bool,
    gamma: Option<u32>,
    primaries: Option<[u32; 8]>,
    cicp: Option<[u8; 4]>,
    icc_bytes: usize,
    unknown: bool,
}

struct ImageTags {
    tags: Tags,
    indexed_bits: Option<u8>,
    source_bits: u8,
    alpha: bool,
    png_grayscale: Option<bool>,
}

#[derive(Clone, Copy)]
pub(super) struct Profile {
    pub(super) space: ColorSpace,
    pub(super) source_bits: u8,
    pub(super) alpha: bool,
    pub(super) png_grayscale: Option<bool>,
}

pub(super) fn inspect(
    bytes: &[u8],
    info: GltfImageInfo,
    color: bool,
    requested: ColorSpace,
    audit: &mut dyn Audit,
) -> Outcome<Profile> {
    let ImageTags {
        tags,
        indexed_bits,
        source_bits,
        alpha,
        png_grayscale,
    } = match info.mime_type {
        GltfImageMime::Png => png_tags(bytes, info)?,
        GltfImageMime::Jpeg => ImageTags {
            tags: jpeg_tags(bytes, info)?,
            indexed_bits: None,
            source_bits: 8,
            alpha: false,
            png_grayscale: None,
        },
    };
    let decision = if color && requested == ColorSpace::Auto {
        tags.resolve()
    } else {
        Ok(if color { requested } else { ColorSpace::Linear })
    };
    let choice = match &decision {
        Ok(space) => format!("{space:?}"),
        Err(_) => "rejected".into(),
    };
    let description = format!(
        "sRGB={}, gAMA={:?}, cHRM={:?}, cICP={:?}, ICC_bytes={}, unknown={}",
        tags.srgb, tags.gamma, tags.primaries, tags.cicp, tags.icc_bytes, tags.unknown
    );
    let method = match (color, requested) {
        (false, _) => "ignored_data_tags",
        (true, ColorSpace::Auto) => "auto",
        (true, _) => "explicit_override",
    };
    audit.record(
        "profile",
        &[
            ("mime", info.mime_type.as_str()),
            ("tags", &description),
            ("interpretation", &choice),
            ("method", method),
            (
                "palette_index_bits",
                &indexed_bits.map_or("not_applicable".into(), |n| n.to_string()),
            ),
            ("channel_bits", &source_bits.to_string()),
        ],
    )?;
    Ok(Profile {
        space: decision?,
        source_bits,
        alpha,
        png_grayscale,
    })
}

impl Tags {
    fn resolve(&self) -> Outcome<ColorSpace> {
        let invalid = || {
            fail(
                Fault::Profile,
                "unknown or conflicting color profile; supply an explicit color-space override",
            )
        };
        if self.unknown || self.icc_bytes > 0 {
            return Err(invalid());
        }
        let primaries = match self.primaries {
            None => None,
            Some(value) if near(value, BT709) => Some(false),
            Some(value) if near(value, P3) => Some(true),
            Some(_) => return Err(invalid()),
        };
        let linear = match self.gamma {
            None => None,
            Some(100_000) => Some(true),
            Some(45_450..=45_460) => Some(false),
            Some(_) => return Err(invalid()),
        };
        let cicp = match self.cicp {
            None => None,
            Some([1, 13, 0, 1]) => Some((false, false)),
            Some([1, 8, 0, 1]) => Some((false, true)),
            Some([12, 13, 0, 1]) => Some((true, false)),
            Some(_) => return Err(invalid()),
        };
        let (p3, is_linear) = cicp.unwrap_or((primaries.unwrap_or(false), linear.unwrap_or(false)));
        if primaries.is_some_and(|value| value != p3)
            || linear.is_some_and(|value| value != is_linear)
            || (self.srgb && (p3 || is_linear))
            || (p3 && (is_linear || cicp.is_none() && linear.is_none()))
        {
            return Err(invalid());
        }
        Ok(if p3 {
            ColorSpace::DisplayP3
        } else if is_linear {
            ColorSpace::Linear
        } else {
            ColorSpace::Srgb
        })
    }
}

fn near(values: [u32; 8], known: [u32; 8]) -> bool {
    values
        .into_iter()
        .zip(known)
        .all(|(a, b)| a.abs_diff(b) <= 5)
}

fn png_tags(bytes: &[u8], info: GltfImageInfo) -> Outcome<ImageTags> {
    let malformed = || {
        fail(
            Fault::Source,
            "malformed or inconsistent PNG image metadata",
        )
    };
    if !bytes.starts_with(b"\x89PNG\r\n\x1a\n") || bytes.get(8..16) != Some(b"\0\0\0\rIHDR") {
        return Err(malformed());
    }
    let size = bytes.get(16..29).ok_or_else(malformed)?;
    let width = u32::from_be_bytes(size[..4].try_into().map_err(|_| malformed())?);
    let height = u32::from_be_bytes(size[4..8].try_into().map_err(|_| malformed())?);
    let depth = size[8];
    let color = size[9];
    let valid_depth = match color {
        0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
        2 | 4 | 6 => matches!(depth, 8 | 16),
        3 => matches!(depth, 1 | 2 | 4 | 8),
        _ => false,
    };
    if [width, height] != [info.width, info.height]
        || depth != info.bits_per_sample
        || !valid_depth
        || size[10..12] != [0, 0]
        || size[12] > 1
        || bytes.get(29..33) != Some(png_crc(b"IHDR", size).to_be_bytes().as_slice())
    {
        return Err(malformed());
    }
    let mut alpha = matches!(color, 4 | 6);
    let mut tags = Tags::default();
    let mut has_data = false;
    let mut remainder = bytes.get(33..).ok_or_else(malformed)?;
    for _ in 0..MAX_CHUNKS {
        let header = remainder.get(..8).ok_or_else(malformed)?;
        let length = u32::from_be_bytes(header[..4].try_into().map_err(|_| malformed())?) as usize;
        let end = length.checked_add(8).ok_or_else(malformed)?;
        let next = end.checked_add(4).ok_or_else(malformed)?;
        let chunk = remainder.get(8..end).ok_or_else(malformed)?;
        let crc = remainder.get(end..next).ok_or_else(malformed)?;
        let kind = &header[4..];
        if matches!(
            kind,
            b"sRGB" | b"gAMA" | b"cHRM" | b"cICP" | b"iCCP" | b"tRNS"
        ) && (has_data
            || length > MAX_PROFILE_BYTES
            || png_crc(kind, chunk).to_be_bytes() != crc)
        {
            return Err(malformed());
        }
        remainder = remainder.get(next..).ok_or_else(malformed)?;
        match kind {
            b"IHDR" => return Err(malformed()),
            b"IDAT" => has_data = true,
            b"IEND"
                if length == 0 && has_data && remainder.is_empty() && alpha == info.has_alpha =>
            {
                return Ok(ImageTags {
                    tags,
                    indexed_bits: (color == 3).then_some(depth),
                    source_bits: if color == 3 { 8 } else { depth },
                    alpha,
                    png_grayscale: Some(matches!(color, 0 | 4)),
                });
            }
            b"IEND" => return Err(malformed()),
            b"tRNS" if !alpha => alpha = true,
            b"tRNS" => return Err(malformed()),
            b"sRGB" if !tags.srgb && matches!(chunk, [0..=3]) => tags.srgb = true,
            b"gAMA" if tags.gamma.is_none() && length == 4 => {
                tags.gamma = Some(u32::from_be_bytes(
                    chunk.try_into().map_err(|_| malformed())?,
                ));
            }
            b"cHRM" if tags.primaries.is_none() && length == 32 => {
                let mut values = [0; 8];
                for (slot, value) in values.iter_mut().zip(chunk.chunks_exact(4)) {
                    *slot = u32::from_be_bytes(value.try_into().map_err(|_| malformed())?);
                }
                tags.primaries = Some(values);
            }
            b"cICP" if tags.cicp.is_none() && length == 4 => {
                tags.cicp = Some(chunk.try_into().map_err(|_| malformed())?);
            }
            b"iCCP" if tags.icc_bytes == 0 && length > 3 => tags.icc_bytes = length,
            b"sRGB" | b"gAMA" | b"cHRM" | b"cICP" | b"iCCP" => tags.unknown = true,
            _ => {}
        }
    }
    Err(fail(Fault::Limit, "PNG chunk count exceeds compiler limit"))
}

fn png_crc(kind: &[u8], chunk: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in kind.iter().chain(chunk) {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & 0u32.wrapping_sub(crc & 1));
        }
    }
    !crc
}

fn jpeg_tags(bytes: &[u8], info: GltfImageInfo) -> Outcome<Tags> {
    let malformed = || fail(Fault::Source, "malformed or inconsistent JPEG markers");
    let mut remaining = bytes.strip_prefix(&[0xff, 0xd8]).ok_or_else(malformed)?;
    let mut tags = Tags::default();
    let mut entropy = false;
    let mut saw_scan = false;
    let mut saw_frame = false;
    let mut icc_count = None;
    let mut icc_segments = [false; 256];
    for _ in 0..MAX_CHUNKS {
        if entropy {
            let offset = remaining
                .iter()
                .position(|b| *b == 0xff)
                .ok_or_else(malformed)?;
            remaining = &remaining[offset..];
        }
        let padding = remaining.iter().take_while(|&&b| b == 0xff).count();
        if padding == 0 {
            return Err(malformed());
        }
        let (&marker, suffix) = remaining
            .get(padding..)
            .and_then(<[u8]>::split_first)
            .ok_or_else(malformed)?;
        remaining = suffix;
        if entropy && matches!(marker, 0x00 | 0xd0..=0xd7) {
            // Byte stuffing and restart markers are entropy, not metadata. Skip
            // the many stuffed bytes without consuming the metadata marker cap.
            remaining = jpeg_entropy_boundary(remaining).ok_or_else(malformed)?;
            continue;
        }
        entropy = marker == 0xda;
        if marker == 0xd9 {
            if !saw_scan
                || !saw_frame
                || icc_count.is_some_and(|n| icc_segments[1..=n].contains(&false))
            {
                return Err(malformed());
            }
            return Ok(tags);
        }
        if matches!(marker, 0x00 | 0x01 | 0xd0..=0xd8) {
            return Err(malformed());
        }
        let length =
            u16::from_be_bytes(remaining.first_chunk().copied().ok_or_else(malformed)?) as usize;
        let segment = remaining.get(2..length).ok_or_else(malformed)?;
        remaining = remaining.get(length..).ok_or_else(malformed)?;
        match marker {
            0xc0..=0xc2 => {
                if saw_frame || segment.len() < 6 {
                    return Err(malformed());
                }
                let height = u32::from(u16::from_be_bytes([segment[1], segment[2]]));
                let width = u32::from(u16::from_be_bytes([segment[3], segment[4]]));
                if [width, height] != [info.width, info.height]
                    || segment[0] != 8
                    || info.bits_per_sample != 8
                    || info.has_alpha
                    || !matches!(segment[5], 1 | 3)
                    || segment.len() != 6 + usize::from(segment[5]) * 3
                {
                    return Err(malformed());
                }
                saw_frame = true;
            }
            0xda => saw_scan = true,
            0xe1 if segment.starts_with(b"Exif\0\0") => match exif_color(&segment[6..]) {
                Ok(None) => {}
                Ok(Some(1)) => tags.srgb = true,
                _ => tags.unknown = true,
            },
            0xe2 if segment.starts_with(b"ICC_PROFILE\0") => {
                let &[index, count] = segment
                    .get(12..14)
                    .and_then(<[u8]>::first_chunk)
                    .ok_or_else(malformed)?;
                let (index, count) = (usize::from(index), usize::from(count));
                if index == 0
                    || index > count
                    || icc_count.is_some_and(|n| n != count)
                    || icc_segments[index]
                    || segment.len() <= 14
                {
                    return Err(malformed());
                }
                icc_count = Some(count);
                icc_segments[index] = true;
                tags.icc_bytes = tags
                    .icc_bytes
                    .checked_add(segment.len() - 14)
                    .filter(|&n| n <= MAX_PROFILE_BYTES)
                    .ok_or_else(|| fail(Fault::Limit, "JPEG ICC bytes exceed compiler limit"))?;
            }
            _ => {}
        }
    }
    Err(fail(
        Fault::Limit,
        "JPEG marker count exceeds compiler limit",
    ))
}

fn jpeg_entropy_boundary(mut remaining: &[u8]) -> Option<&[u8]> {
    loop {
        let offset = remaining.iter().position(|b| *b == 0xff)?;
        remaining = &remaining[offset..];
        let padding = remaining.iter().take_while(|&&b| b == 0xff).count();
        if !matches!(remaining.get(padding)?, 0x00 | 0xd0..=0xd7) {
            return Some(remaining);
        }
        remaining = remaining.get(padding.checked_add(1)?..)?;
    }
}

fn exif_color(bytes: &[u8]) -> Result<Option<u16>, ()> {
    let little = match bytes.get(..4) {
        Some(b"II*\0") => true,
        Some(b"MM\0*") => false,
        _ => return Err(()),
    };
    let u16_at = |field: &[u8]| {
        let value: [u8; 2] = field.first_chunk().copied().ok_or(())?;
        Ok::<_, ()>(if little {
            u16::from_le_bytes(value)
        } else {
            u16::from_be_bytes(value)
        })
    };
    let u32_at = |field: &[u8]| {
        let value: [u8; 4] = field.first_chunk().copied().ok_or(())?;
        Ok::<_, ()>(if little {
            u32::from_le_bytes(value)
        } else {
            u32::from_be_bytes(value)
        })
    };
    let entries = |offset: u32| {
        let data = bytes.get(offset as usize..).ok_or(())?;
        let count = usize::from(u16_at(data)?);
        data.get(2..2 + count * 12).ok_or(())
    };
    let root = entries(u32_at(bytes.get(4..).ok_or(())?)?)?;
    let mut exif = None;
    for entry in root.chunks_exact(12) {
        if u16_at(entry)? == 0x8769 {
            if exif.is_some() || u16_at(&entry[2..])? != 4 || u32_at(&entry[4..])? != 1 {
                return Err(());
            }
            exif = Some(u32_at(&entry[8..])?);
        }
    }
    let mut color = None;
    if let Some(offset) = exif {
        for entry in entries(offset)?.chunks_exact(12) {
            if u16_at(entry)? == 0xa001 {
                if color.is_some() || u16_at(&entry[2..])? != 3 || u32_at(&entry[4..])? != 1 {
                    return Err(());
                }
                color = Some(u16_at(&entry[8..])?);
            }
        }
    }
    Ok(color)
}
