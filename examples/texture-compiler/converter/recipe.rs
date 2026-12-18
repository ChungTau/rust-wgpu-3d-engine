use engine_render::streaming::{codec::TextureFormat, ktx2, manifest::WrapMode};

use super::{check_size, fail};
use crate::contract::{Fault, Level, Outcome, Pixels, Quality};

pub(super) struct Recipe {
    codec: &'static str,
    backend: &'static str,
    pub(super) decoded: TextureFormat,
    mode: SampleMode,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SampleMode {
    Ldr,
    Eac,
    Bc6 { signed: bool },
    AstcHdr,
}

impl Recipe {
    pub(super) fn for_format(format: TextureFormat) -> Outcome<Self> {
        use SampleMode::*;
        use TextureFormat::*;
        let (codec, backend, decoded, mode) = match format {
            Astc4x4Unorm | Astc4x4UnormSrgb => ("ASTC4x4", "ARM", Rgba8Unorm, Ldr),
            Astc5x5Unorm | Astc5x5UnormSrgb => ("ASTC5x5", "ARM", Rgba8Unorm, Ldr),
            Astc6x6Unorm | Astc6x6UnormSrgb => ("ASTC6x6", "ARM", Rgba8Unorm, Ldr),
            Astc8x8Unorm | Astc8x8UnormSrgb => ("ASTC8x8", "ARM", Rgba8Unorm, Ldr),
            Astc4x4Hdr => ("ASTC4x4_HDR", "ARM", Rgba32Float, AstcHdr),
            Astc5x5Hdr => ("ASTC5x5_HDR", "ARM", Rgba32Float, AstcHdr),
            Astc6x6Hdr => ("ASTC6x6_HDR", "ARM", Rgba32Float, AstcHdr),
            Astc8x8Hdr => ("ASTC8x8_HDR", "ARM", Rgba32Float, AstcHdr),
            Bc4RUnorm => ("BC4", "ISPC", R8Unorm, Ldr),
            Bc5RgUnorm => ("BC5", "ISPC", Rg8Unorm, Ldr),
            Bc6hRgbUfloat => ("BC6U", "ISPC", Rgb32Float, Bc6 { signed: false }),
            Bc6hRgbFloat => ("BC6S", "NVTT", Rgb32Float, Bc6 { signed: true }),
            Bc7RgbaUnorm | Bc7RgbaUnormSrgb => ("BC7", "ISPC", Rgba8Unorm, Ldr),
            Etc2Rgb8Unorm | Etc2Rgb8UnormSrgb => ("ETC2_RGB8", "ETC2COMP", Rgb8Unorm, Ldr),
            Etc2Rgba8Unorm | Etc2Rgba8UnormSrgb => ("EAC_RGBA8", "ETC2COMP", Rgba8Unorm, Ldr),
            EacR11Unorm => ("EAC_R11", "ETC2COMP", R16Float, Eac),
            EacRg11Unorm => ("EAC_RG11", "ETC2COMP", Rg16Float, Eac),
            _ => {
                return Err(fail(
                    Fault::Unsupported,
                    "unsupported offline encoder format",
                ));
            }
        };
        Ok(Self {
            codec,
            backend,
            decoded,
            mode,
        })
    }

    pub(super) fn stage_name(&self) -> &'static str {
        if self.uses_float() {
            "input.exr"
        } else {
            "input.png"
        }
    }

    pub(super) fn stage_alpha(&self) -> bool {
        self.mode == SampleMode::AstcHdr
    }

    fn uses_float(&self) -> bool {
        matches!(self.mode, SampleMode::Bc6 { .. } | SampleMode::AstcHdr)
    }

    pub(super) fn validate_pixels(&self, level: Level<'_>) -> Outcome<usize> {
        let count = check_size(level.size, level.ktx)?;
        match level.pixels {
            Pixels::Rgba8(bytes)
                if !self.uses_float() && count.checked_mul(4) == Some(bytes.len()) => {}
            Pixels::Float(pixels) if self.uses_float() && count == pixels.len() => {
                let min = if self.mode == (SampleMode::Bc6 { signed: true }) {
                    -65_504.0
                } else {
                    0.0
                };
                for &[r, g, b, a] in pixels {
                    if ![r, g, b, a].iter().all(|value| value.is_finite()) {
                        return Err(fail(Fault::Source, "nonfinite compression input"));
                    }
                    if [r, g, b]
                        .iter()
                        .any(|value| !(min..=65_504.0).contains(value))
                        || !(0.0..=1.0).contains(&a)
                    {
                        return Err(fail(Fault::Unsupported, "float sample outside codec range"));
                    }
                }
            }
            _ => {
                return Err(fail(
                    Fault::Source,
                    "encoder input type or byte length does not match the format",
                ));
            }
        }
        Ok(count)
    }

    pub(super) fn encode_args(&self, level: Level<'_>) -> Vec<String> {
        let quality = match level.quality {
            Quality::Preview => "Fastest",
            Quality::Balanced => "Production",
            Quality::High => "Highest",
        };
        let wrap = match level.wrap {
            [WrapMode::Repeat, WrapMode::Repeat] => "Repeat",
            [WrapMode::MirroredRepeat, WrapMode::MirroredRepeat] => "Mirror",
            _ => "Clamp",
        };
        let mut args = vec![
            "--max_mipmaps=1".into(),
            format!("--compression_format={}", self.codec),
            format!("--compressor={}", self.backend),
            format!("--compression_quality={quality}"),
            "--alpha_mode=Preserve".into(),
            "--channel_weighting=Linear".into(),
            format!("--wrap_mode={wrap}"),
        ];
        if level.format.is_srgb() {
            args.extend([
                "--gamma_in=sRGB".into(),
                "--gamma_out=sRGB".into(),
                "--srgb_format".into(),
            ]);
        } else {
            args.extend(["--gamma_in=1".into(), "--gamma_out=1".into()]);
        }
        args.extend(["--output=level.ktx2".into(), self.stage_name().into()]);
        args
    }

    pub(super) fn decode_args(&self) -> Vec<String> {
        let decoded = match self.mode {
            SampleMode::Ldr => "RGBA8",
            SampleMode::Eac => "RGBA16",
            SampleMode::Bc6 { .. } | SampleMode::AstcHdr => "RGBA32",
        };
        let mut args = vec![
            "--mode=decompress".into(),
            format!("--decompression_format={decoded}"),
            "--max_mipmaps=1".into(),
            "--alpha_mode=Preserve".into(),
            "--gamma_in=1".into(),
            "--gamma_out=1".into(),
        ];
        if self.mode == SampleMode::AstcHdr {
            args.push("--ASTC_HDR".into());
        }
        args.extend(["--output=decoded.ktx2".into(), "level.ktx2".into()]);
        args
    }

    pub(super) fn reference_channels(&self) -> usize {
        self.decoded.block_bytes() as usize / self.decoded.type_size() as usize
    }
}

// Keep installed-tool reads within the two format-specific payload lengths,
// plus T2's upper bound for the metadata and initial alignment.
pub(super) struct Spec {
    pub(super) payload: u64,
    pub(super) max_file: u64,
    format: TextureFormat,
    size: [u32; 2],
    limits: ktx2::Limits,
}

impl Spec {
    pub(super) const INDEX_END: usize = ktx2::HEADER_BYTES + ktx2::LEVEL_INDEX_BYTES;

    pub(super) fn new(
        format: TextureFormat,
        size: [u32; 2],
        limits: ktx2::Limits,
    ) -> Outcome<Self> {
        let layout = format.block_layout(size[0], size[1]).ok_or_else(|| {
            fail(
                Fault::Limit,
                "converter block layout exceeds representable bounds",
            )
        })?;
        let max_file = layout
            .bytes
            .saturating_add(limits.max_prefix_bytes)
            .min(limits.max_blob_bytes);
        let minimum_prefix = (Self::INDEX_END + 28) as u64;
        if layout.bytes > limits.max_level_bytes
            || max_file.saturating_sub(layout.bytes) < minimum_prefix
            || usize::try_from(max_file).is_err()
        {
            return Err(fail(
                Fault::Limit,
                "converter KTX2 payload, prefix or file bytes",
            ));
        }
        Ok(Self {
            payload: layout.bytes,
            max_file,
            format,
            size,
            limits,
        })
    }

    pub(super) fn check_header(
        &self,
        header: &[u8; Self::INDEX_END],
        file_len: u64,
    ) -> Outcome<()> {
        let u32_at =
            |pos| u32::from_le_bytes(header[pos..pos + 4].try_into().expect("fixed header"));
        let u64_at =
            |pos| u64::from_le_bytes(header[pos..pos + 8].try_into().expect("fixed header"));
        let offset = u64_at(80);
        if &header[..12] != b"\xABKTX 20\xBB\r\n\x1A\n"
            || u32_at(12) != self.format.vk_format()
            || u32_at(16) != self.format.type_size()
            || [u32_at(20), u32_at(24)] != self.size
            || (u32_at(28), u32_at(32), u32_at(36), u32_at(40), u32_at(44)) != (0, 0, 1, 1, 0)
            || u64_at(88) != self.payload
            || u64_at(96) != self.payload
            || offset < Self::INDEX_END as u64
            || offset > self.limits.max_prefix_bytes
            || offset.checked_add(self.payload) != Some(file_len)
            || file_len > self.max_file
        {
            return Err(fail(
                Fault::InvalidOutput,
                "converter returned unexpected KTX2 format, dimensions or level range",
            ));
        }
        Ok(())
    }

    pub(super) fn blocks<'a>(&self, bytes: &'a [u8]) -> Outcome<&'a [u8]> {
        let file = ktx2::File::parse_single_level(bytes, self.limits)
            .map_err(|error| fail(Fault::InvalidOutput, error.to_string()))?;
        if file.metadata().format() != self.format
            || file.metadata().dimensions() != (self.size[0], self.size[1])
        {
            return Err(fail(
                Fault::InvalidOutput,
                "converter KTX2 format or dimensions changed",
            ));
        }
        match file.level_bytes(0) {
            Some(blocks) if blocks.len() as u64 == self.payload => Ok(blocks),
            _ => Err(fail(
                Fault::InvalidOutput,
                "converter returned unexpected block bytes",
            )),
        }
    }
}
