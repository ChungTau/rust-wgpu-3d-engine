use engine_core::half::f16_bits_to_f32;
use engine_render::streaming::{codec::TextureFormat, ktx2, manifest::SourcePrecision};

use crate::contract::{Audit, Encoded, Encoder, Failure, Fault, FloatImage, Level, Outcome};

mod exr;
#[cfg(target_os = "macos")]
mod offline;
#[cfg(all(unix, any(target_os = "macos", test)))]
mod process;
#[cfg(any(target_os = "macos", test))]
mod recipe;
#[cfg(test)]
mod tests;

pub(crate) struct Converter {
    #[cfg(target_os = "macos")]
    offline: offline::Offline,
}

impl Converter {
    pub(crate) fn new() -> Self {
        Self {
            #[cfg(target_os = "macos")]
            offline: offline::Offline::new(),
        }
    }
}

impl Encoder for Converter {
    #[cfg(target_os = "macos")]
    fn required_work(
        &self,
        format: TextureFormat,
        size: [u32; 2],
        input: crate::contract::PixelKind,
        limits: ktx2::Limits,
    ) -> Outcome<u64> {
        offline::Offline::required_work(format, size, input, limits)
    }

    fn encode(&mut self, level: Level<'_>, audit: &mut dyn Audit) -> Outcome<Encoded> {
        #[cfg(target_os = "macos")]
        {
            self.offline.encode(level, audit)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = audit;
            if !level.format.is_compressed() {
                return Err(fail(Fault::Unsupported, "format needs no offline encoder"));
            }
            Err(fail(
                Fault::MissingTool,
                "TextureConverter requires installed Xcode on macOS",
            ))
        }
    }
}

pub(crate) fn read_float(
    bytes: &[u8],
    limits: ktx2::Limits,
    work_bytes: u64,
) -> Outcome<FloatImage> {
    if bytes.starts_with(exr::MAGIC) {
        return exr::read(bytes, limits, work_bytes);
    }
    if !bytes.starts_with(b"\xABKTX 20\xBB\r\n\x1A\n") {
        return Err(fail(
            Fault::Unsupported,
            "expected float KTX2 or scanline OpenEXR",
        ));
    }
    let file = ktx2::File::parse_single_level(bytes, limits).map_err(|error| {
        let fault = match error {
            ktx2::Error::Limit(_) | ktx2::Error::Allocation => Fault::Limit,
            ktx2::Error::Unsupported(_) | ktx2::Error::UnsupportedFormat(_) => Fault::Unsupported,
            _ => Fault::Source,
        };
        fail(fault, error.to_string())
    })?;
    let (width, height) = file.metadata().dimensions();
    let size = [width, height];
    let format = file.metadata().format();
    let (precision, channels) = match format {
        TextureFormat::R16Float => (16, 1),
        TextureFormat::Rgba16Float => (16, 4),
        TextureFormat::R32Float => (32, 1),
        TextureFormat::Rgb32Float => (32, 3),
        TextureFormat::Rgba32Float => (32, 4),
        _ => {
            return Err(fail(
                Fault::Unsupported,
                "float source requires R, RGB or RGBA float channels",
            ));
        }
    };
    let count = check_size(size, limits)?;
    if u64::try_from(count)
        .ok()
        .and_then(|n| n.checked_mul(16))
        .is_none_or(|n| n > work_bytes)
    {
        return Err(fail(Fault::Limit, "float source working bytes"));
    }
    let pixels = samples(
        file.level_bytes(0).expect("validated single level"),
        count,
        format.type_size() as usize,
        channels,
        Fault::Source,
    )?;
    Ok(FloatImage {
        size,
        precision: SourcePrecision::Float(precision),
        channels: channels as u8,
        pixels,
    })
}

fn check_size([width, height]: [u32; 2], limits: ktx2::Limits) -> Outcome<usize> {
    if width == 0
        || height == 0
        || width.max(height) > limits.max_dimension
        || limits.max_levels == 0
    {
        return Err(fail(
            Fault::Limit,
            "invalid or over-limit texture dimensions",
        ));
    }
    usize::try_from(u64::from(width) * u64::from(height))
        .map_err(|_| fail(Fault::Limit, "texture pixel count"))
}

fn reserve<T>(count: usize) -> Outcome<Vec<T>> {
    let mut storage = Vec::new();
    storage
        .try_reserve_exact(count)
        .map_err(|_| fail(Fault::Limit, "could not reserve texture storage"))?;
    Ok(storage)
}

fn samples(
    bytes: &[u8],
    count: usize,
    lane_bytes: usize,
    channels: usize,
    fault: Fault,
) -> Outcome<Vec<[f32; 4]>> {
    let stride = lane_bytes * channels;
    if count.checked_mul(stride) != Some(bytes.len()) {
        return Err(fail(fault, "unexpected texture sample length"));
    }
    let mut pixels = reserve(count)?;
    for texel in bytes.chunks_exact(stride) {
        let mut pixel = [0.0, 0.0, 0.0, 1.0];
        for (sample, raw) in pixel.iter_mut().zip(texel.chunks_exact(lane_bytes)) {
            *sample = match *raw {
                [byte] => f32::from(byte) / 255.0,
                [lo, hi] => f16_bits_to_f32(u16::from_le_bytes([lo, hi])),
                [a, b, c, d] => f32::from_le_bytes([a, b, c, d]),
                _ => unreachable!("admitted texture sample width"),
            };
            if !sample.is_finite() {
                return Err(fail(fault, "nonfinite texture sample"));
            }
        }
        pixels.push(pixel);
    }
    Ok(pixels)
}

fn fail(kind: Fault, detail: impl Into<String>) -> Failure {
    Failure {
        kind,
        detail: detail.into(),
    }
}
