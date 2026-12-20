use engine_core::half::f16_bits_to_f32;
use engine_render::streaming::{ktx2, manifest::SourcePrecision};

use super::{check_size, fail, reserve};
use crate::contract::{Fault, FloatImage, Outcome};

pub(super) const MAGIC: &[u8] = &20_000_630_u32.to_le_bytes();
const MAX_HEADER_BYTES: u64 = 4096;
const BT709: [f32; 8] = [0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290];

pub(super) fn read(bytes: &[u8], limits: ktx2::Limits, work_bytes: u64) -> Outcome<FloatImage> {
    if bytes.len() as u64 > limits.max_blob_bytes {
        return Err(fail(Fault::Limit, "OpenEXR file bytes"));
    }
    let mut remaining = bytes;
    take(&mut remaining, MAGIC.len())?;
    if !matches!(read_u32(take(&mut remaining, 4)?), 2 | 0x402) {
        return Err(fail(Fault::Unsupported, "OpenEXR version or storage flags"));
    }
    let mut header = Header::default();
    let header_limit = limits.max_prefix_bytes.min(MAX_HEADER_BYTES);
    loop {
        let name = read_name(&mut remaining)?;
        if name.is_empty() {
            break;
        }
        let ty = read_name(&mut remaining)?;
        let len = read_u32(take(&mut remaining, 4)?) as usize;
        let payload = take(&mut remaining, len)?;
        if (bytes.len() - remaining.len()) as u64 >= header_limit {
            return Err(fail(Fault::Limit, "OpenEXR header bytes"));
        }
        header.attribute(name, ty, payload)?;
    }
    let table_begin = bytes.len() - remaining.len();
    if table_begin as u64 > header_limit {
        return Err(fail(Fault::Limit, "OpenEXR header bytes"));
    }
    let (size, channels) = header.finish()?;
    let count = check_size(size, limits)?;
    let width = size[0] as usize;
    let height = size[1] as usize;
    let row_bytes = width
        .checked_mul(channels.lane_bytes * channels.count)
        .ok_or_else(|| fail(Fault::Limit, "OpenEXR scanline width"))?;
    let encoded_pixels = (row_bytes as u64).checked_mul(height as u64);
    if encoded_pixels.is_none_or(|n| n > limits.max_level_bytes)
        || (count as u64)
            .checked_mul(16)
            .is_none_or(|n| n > work_bytes)
    {
        return Err(fail(Fault::Limit, "OpenEXR sample or working bytes"));
    }
    let table_bytes = height
        .checked_mul(8)
        .ok_or_else(|| fail(Fault::Limit, "OpenEXR offset table bytes"))?;
    let table = take(&mut remaining, table_bytes)?;
    let row_stride = row_bytes
        .checked_add(8)
        .ok_or_else(|| fail(Fault::Limit, "OpenEXR scanline stride"))?;
    if row_stride.checked_mul(height) != Some(remaining.len()) {
        return Err(fail(Fault::Source, "OpenEXR scanline file length"));
    }
    let mut offset = bytes.len() - remaining.len();
    for (y, (entry, row)) in table
        .as_chunks::<8>()
        .0
        .iter()
        .zip(remaining.chunks_exact(row_stride))
        .enumerate()
    {
        // The admitted profile stores exactly one contiguous record per row, in row order.
        // Checking all table and record offsets first prevents gaps, overlaps and duplicate rows.
        if u64::from_le_bytes(*entry) != offset as u64
            || read_u32(&row[..4]) as usize != y
            || read_u32(&row[4..8]) as usize != row_bytes
        {
            return Err(fail(Fault::Source, "OpenEXR scanline index or size"));
        }
        offset += row_stride;
    }

    let mut pixels = reserve(count)?;
    for row in remaining.chunks_exact(row_stride) {
        let start = pixels.len();
        pixels.resize(start + width, [0.0, 0.0, 0.0, 1.0]);
        for (&lane, plane) in channels.lanes[..channels.count]
            .iter()
            .zip(row[8..].chunks_exact(width * channels.lane_bytes))
        {
            for (pixel, src) in pixels[start..]
                .iter_mut()
                .zip(plane.chunks_exact(channels.lane_bytes))
            {
                let value = if channels.lane_bytes == 2 {
                    f16_bits_to_f32(u16::from_le_bytes(src.try_into().expect("half width")))
                } else {
                    f32::from_bits(read_u32(src))
                };
                if !value.is_finite() {
                    return Err(fail(Fault::Source, "nonfinite OpenEXR sample"));
                }
                pixel[lane] = value;
            }
        }
    }
    Ok(FloatImage {
        size,
        precision: SourcePrecision::Float((channels.lane_bytes * 8) as u8),
        channels: channels.count as u8,
        pixels,
    })
}

#[derive(Default)]
struct Header {
    seen: u16,
    data_window: [i32; 4],
    display_window: [i32; 4],
    channels: Channels,
}

#[derive(Default)]
struct Channels {
    lanes: [usize; 4],
    count: usize,
    lane_bytes: usize,
}

impl Header {
    fn attribute(&mut self, name: &[u8], ty: &[u8], payload: &[u8]) -> Outcome<()> {
        let field = match (name, ty) {
            (b"channels", b"chlist") => {
                self.channels = parse_channels(payload)?;
                0
            }
            (b"compression", b"compression") if payload == [0] => 1,
            (b"dataWindow", b"box2i") if payload.len() == 16 => {
                self.data_window = window(payload);
                2
            }
            (b"displayWindow", b"box2i") if payload.len() == 16 => {
                self.display_window = window(payload);
                3
            }
            (b"lineOrder", b"lineOrder") if payload == [0] => 4,
            (b"pixelAspectRatio", b"float") if payload == 1.0_f32.to_le_bytes() => 5,
            (b"screenWindowCenter", b"v2f") if payload.len() == 8 && finite_floats(payload) => 6,
            (b"screenWindowWidth", b"float")
                if payload.len() == 4
                    && f32::from_bits(read_u32(payload)) > 0.0
                    && finite_floats(payload) =>
            {
                7
            }
            (b"chromaticities", b"chromaticities")
                if payload.len() == 32
                    && payload
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(BT709)
                        .all(|(raw, value)| *raw == value.to_le_bytes()) =>
            {
                8
            }
            _ => {
                return Err(fail(
                    Fault::Unsupported,
                    format!(
                        "unsupported OpenEXR attribute or profile: {}",
                        String::from_utf8_lossy(name)
                    ),
                ));
            }
        };
        let bit = 1 << field;
        if self.seen & bit != 0 {
            return Err(fail(Fault::Source, "duplicate OpenEXR attribute"));
        }
        self.seen |= bit;
        Ok(())
    }

    fn finish(self) -> Outcome<([u32; 2], Channels)> {
        if self.seen & 0xff != 0xff {
            return Err(fail(Fault::Source, "missing required OpenEXR attribute"));
        }
        let [x, y, max_x, max_y] = self.data_window;
        if x != 0 || y != 0 || max_x < 0 || max_y < 0 || self.data_window != self.display_window {
            return Err(fail(
                Fault::Unsupported,
                "OpenEXR requires matching zero-origin windows",
            ));
        }
        Ok(([max_x as u32 + 1, max_y as u32 + 1], self.channels))
    }
}

fn parse_channels(mut bytes: &[u8]) -> Outcome<Channels> {
    let mut channels = Channels::default();
    let mut names = [0; 4];
    loop {
        let name = read_name(&mut bytes)?;
        let lane = match name {
            b"" => break,
            b"R" => 0,
            b"G" => 1,
            b"B" => 2,
            b"A" => 3,
            _ => return Err(fail(Fault::Unsupported, "OpenEXR channel name")),
        };
        if channels.count == channels.lanes.len() {
            return Err(fail(Fault::Unsupported, "too many OpenEXR channels"));
        }
        let descriptor = take(&mut bytes, 16)?;
        let lane_bytes = match read_u32(&descriptor[..4]) {
            1 => 2,
            2 => 4,
            _ => {
                return Err(fail(
                    Fault::Unsupported,
                    "OpenEXR requires half or float channels",
                ));
            }
        };
        if descriptor[4] > 1
            || descriptor[5..8] != [0; 3]
            || read_u32(&descriptor[8..12]) != 1
            || read_u32(&descriptor[12..16]) != 1
            || (channels.lane_bytes != 0 && channels.lane_bytes != lane_bytes)
        {
            return Err(fail(
                Fault::Unsupported,
                "OpenEXR channel sampling or mixed precision",
            ));
        }
        names[channels.count] = name[0];
        channels.lanes[channels.count] = lane;
        channels.lane_bytes = lane_bytes;
        channels.count += 1;
    }
    if !bytes.is_empty() || !matches!(&names[..channels.count], b"R" | b"BGR" | b"ABGR") {
        return Err(fail(
            Fault::Unsupported,
            "OpenEXR requires ordered R, RGB or RGBA channels",
        ));
    }
    Ok(channels)
}

fn window(bytes: &[u8]) -> [i32; 4] {
    std::array::from_fn(|i| read_u32(&bytes[4 * i..4 * (i + 1)]) as i32)
}

fn finite_floats(bytes: &[u8]) -> bool {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .all(|lane| f32::from_bits(read_u32(lane)).is_finite())
}

fn read_name<'a>(remaining: &mut &'a [u8]) -> Outcome<&'a [u8]> {
    let end = remaining
        .iter()
        .take(64)
        .position(|&byte| byte == 0)
        .ok_or_else(|| fail(Fault::Source, "unterminated or oversized OpenEXR name"))?;
    Ok(&take(remaining, end + 1)?[..end])
}

fn take<'a>(remaining: &mut &'a [u8], len: usize) -> Outcome<&'a [u8]> {
    let (field, rest) = remaining
        .split_at_checked(len)
        .ok_or_else(|| fail(Fault::Source, "truncated OpenEXR input"))?;
    *remaining = rest;
    Ok(field)
}

fn read_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes.try_into().expect("fixed field width"))
}

#[cfg(any(target_os = "macos", test))]
pub(super) fn write(
    mut out: impl std::io::Write,
    [width, height]: [u32; 2],
    pixels: &[[f32; 4]],
    alpha: bool,
) -> std::io::Result<()> {
    let lanes: &[usize] = if alpha { &[3, 2, 1, 0] } else { &[2, 1, 0] };
    let mut header = Vec::with_capacity(512);
    let attr = |header: &mut Vec<u8>, name: &[u8], ty: &[u8], value: &[u8]| {
        header.extend_from_slice(name);
        header.push(0);
        header.extend_from_slice(ty);
        header.push(0);
        header.extend_from_slice(&(value.len() as u32).to_le_bytes());
        header.extend_from_slice(value);
    };
    header.extend_from_slice(MAGIC);
    header.extend_from_slice(&2_u32.to_le_bytes());
    let mut channels = Vec::with_capacity(4 * 18 + 1);
    for &lane in lanes {
        channels.extend_from_slice(&[b"RGBA"[lane], 0]);
        for field in [2_u32, 0, 1, 1] {
            channels.extend_from_slice(&field.to_le_bytes());
        }
    }
    channels.push(0);
    attr(&mut header, b"channels", b"chlist", &channels);
    attr(&mut header, b"compression", b"compression", &[0]);
    let dimensions: [u32; 4] = [0, 0, width - 1, height - 1];
    let window = dimensions.map(u32::to_le_bytes);
    let window = window.as_flattened();
    attr(&mut header, b"dataWindow", b"box2i", window);
    attr(&mut header, b"displayWindow", b"box2i", window);
    attr(&mut header, b"lineOrder", b"lineOrder", &[0]);
    attr(
        &mut header,
        b"pixelAspectRatio",
        b"float",
        &1.0_f32.to_le_bytes(),
    );
    attr(&mut header, b"screenWindowCenter", b"v2f", &[0; 8]);
    attr(
        &mut header,
        b"screenWindowWidth",
        b"float",
        &1.0_f32.to_le_bytes(),
    );
    header.push(0);
    out.write_all(&header)?;
    let row_bytes = width * lanes.len() as u32 * 4;
    let first = header.len() as u64 + u64::from(height) * 8;
    for y in 0..height {
        let offset = first + u64::from(y) * (u64::from(row_bytes) + 8);
        out.write_all(&offset.to_le_bytes())?;
    }
    for (y, row) in pixels.chunks_exact(width as usize).enumerate() {
        out.write_all(&(y as u32).to_le_bytes())?;
        out.write_all(&row_bytes.to_le_bytes())?;
        for &lane in lanes {
            for pixel in row {
                out.write_all(&pixel[lane].to_le_bytes())?;
            }
        }
    }
    out.flush()
}
