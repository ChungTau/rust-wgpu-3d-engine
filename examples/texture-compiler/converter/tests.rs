use engine_render::streaming::{
    codec::TextureFormat,
    ktx2,
    manifest::{SourcePrecision, WrapMode},
};

use super::{
    Converter, exr, read_float,
    recipe::{Recipe, Spec},
    samples,
};
use crate::contract::{Audit, Encoder, Fault, Level, Outcome, Pixels, Quality};

#[derive(Default)]
struct Evidence(Vec<(String, Vec<(String, String)>)>);

impl Audit for Evidence {
    fn record(&mut self, event: &'static str, fields: &[(&str, &str)]) -> Outcome<()> {
        self.0.push((
            event.to_owned(),
            fields
                .iter()
                .map(|&(key, value)| (key.to_owned(), value.to_owned()))
                .collect(),
        ));
        Ok(())
    }
}

const LIMITS: ktx2::Limits = ktx2::Limits {
    max_dimension: 128,
    max_levels: 8,
    max_prefix_bytes: 4096,
    max_level_bytes: 256 * 1024,
    max_blob_bytes: 256 * 1024 + 4096,
};

fn stage(size: [u32; 2], pixels: Pixels<'_>, format: TextureFormat) -> Level<'_> {
    Level {
        size,
        pixels,
        format,
        quality: Quality::Balanced,
        wrap: [WrapMode::ClampToEdge; 2],
        ktx: LIMITS,
        work_bytes: 256 * 1024 * 1024,
    }
}

#[test]
fn raw_and_invalid_levels_do_not_probe() {
    let mut converter = Converter::new();
    let mut audit = Evidence::default();
    let raw = stage([1, 1], Pixels::Rgba8(&[0; 4]), TextureFormat::Rgba8Unorm);
    assert_eq!(
        converter.encode(raw, &mut audit).unwrap_err().kind,
        Fault::Unsupported
    );
    #[cfg(target_os = "macos")]
    {
        let invalid = Level {
            format: TextureFormat::Bc7RgbaUnorm,
            pixels: Pixels::Rgba8(&[]),
            ..raw
        };
        assert_eq!(
            converter.encode(invalid, &mut audit).unwrap_err().kind,
            Fault::Source
        );
        let estimate = converter
            .required_work(invalid.format, raw.size, raw.pixels.kind(), raw.ktx)
            .unwrap();
        assert_eq!(estimate, 2 * 1024 * 1024 + 12 + 16);
        let small_budget = Level {
            format: invalid.format,
            work_bytes: estimate - 1,
            ..raw
        };
        assert_eq!(
            converter.encode(small_budget, &mut audit).unwrap_err().kind,
            Fault::Limit
        );
    }
    assert!(audit.0.is_empty());
}

#[test]
fn recipe_matrix_has_exact_formats_and_transfer() {
    let mut count = 0;
    for &format in TextureFormat::ALL.iter().filter(|f| f.is_compressed()) {
        let recipe = Recipe::for_format(format).unwrap();
        let mut level = stage([1, 1], Pixels::Rgba8(&[0; 4]), format);
        level.wrap = [WrapMode::MirroredRepeat; 2];
        level.quality = Quality::Preview;
        let args = recipe.encode_args(level);
        assert!(args.iter().any(|arg| arg == "--max_mipmaps=1"));
        assert!(
            args.iter()
                .any(|arg| arg == "--compression_quality=Fastest")
        );
        assert!(args.iter().any(|arg| arg == "--wrap_mode=Mirror"));
        assert_eq!(
            args.iter().any(|arg| arg == "--srgb_format"),
            format.is_srgb()
        );
        let decode = recipe.decode_args();
        assert!(decode.iter().any(|arg| arg == "--gamma_in=1"));
        assert!(!decode.iter().any(|arg| arg == "--srgb_format"));
        assert_eq!(
            decode.iter().any(|arg| arg == "--ASTC_HDR"),
            matches!(
                format,
                TextureFormat::Astc4x4Hdr
                    | TextureFormat::Astc5x5Hdr
                    | TextureFormat::Astc6x6Hdr
                    | TextureFormat::Astc8x8Hdr
            ),
        );
        assert_eq!(
            recipe.stage_alpha(),
            decode.iter().any(|arg| arg == "--ASTC_HDR")
        );
        count += 1;
    }
    assert_eq!(count, 24);
}

#[test]
fn invalid_hdr_input_is_rejected_before_staging() {
    for (format, sample, fault) in [
        (
            TextureFormat::Bc6hRgbFloat,
            [f32::NAN, 0.0, 0.0, 1.0],
            Fault::Source,
        ),
        (
            TextureFormat::Bc6hRgbUfloat,
            [-0.5, 0.0, 0.0, 1.0],
            Fault::Unsupported,
        ),
        (
            TextureFormat::Astc6x6Hdr,
            [65_505.0, 0.0, 0.0, 1.0],
            Fault::Unsupported,
        ),
        (
            TextureFormat::Bc6hRgbFloat,
            [0.0, 0.0, 0.0, 1.5],
            Fault::Unsupported,
        ),
    ] {
        let pixels = [sample];
        let recipe = Recipe::for_format(format).unwrap();
        assert_eq!(
            recipe
                .validate_pixels(stage([1, 1], Pixels::Float(&pixels), format))
                .unwrap_err()
                .kind,
            fault
        );
    }
}

#[test]
fn ktx_float_precision_and_default_channels() {
    let half = 1_u16.to_le_bytes();
    let half_ktx = ktx2::write(TextureFormat::R16Float, 1, 1, &[&half], LIMITS).unwrap();
    let decoded = read_float(&half_ktx, LIMITS, 16).unwrap();
    assert_eq!(decoded.precision, SourcePrecision::Float(16));
    assert_eq!(decoded.channels, 1);
    assert_eq!(decoded.pixels, [[2.0_f32.powi(-24), 0.0, 0.0, 1.0]]);
    let arbitrary = [-0.123_456_79_f32, 65_505.25, 1.001_231, -0.0];
    let bits = arbitrary.map(f32::to_le_bytes);
    let float_ktx = ktx2::write(
        TextureFormat::Rgba32Float,
        1,
        1,
        &[bits.as_flattened()],
        LIMITS,
    )
    .unwrap();
    let decoded = read_float(&float_ktx, LIMITS, 16).unwrap();
    assert_eq!(decoded.precision, SourcePrecision::Float(32));
    assert_eq!(decoded.channels, 4);
    assert_eq!(
        decoded.pixels[0].map(f32::to_bits),
        arbitrary.map(f32::to_bits)
    );
    let r32 = ktx2::write(TextureFormat::R32Float, 1, 1, &[&bits[0]], LIMITS).unwrap();
    assert_eq!(
        read_float(&r32, LIMITS, 16).unwrap().pixels,
        [[arbitrary[0], 0.0, 0.0, 1.0]]
    );
}

#[test]
fn ktx_float_reads_rgba_half_and_rgb_float() {
    let half_bits = [0x0001_u16, 0xc000, 0x4200, 0x3800].map(u16::to_le_bytes);
    let rgba16 = ktx2::write(
        TextureFormat::Rgba16Float,
        1,
        1,
        &[half_bits.as_flattened()],
        LIMITS,
    )
    .unwrap();
    let image = read_float(&rgba16, LIMITS, 16).unwrap();
    assert_eq!(image.precision, SourcePrecision::Float(16));
    assert_eq!(image.channels, 4);
    assert_eq!(image.pixels, [[2.0_f32.powi(-24), -2.0, 3.0, 0.5]]);

    // T2 only writes runtime-capable variants. Adapt a 1x1 RGBA32F
    // container into a diagnostic RGB32F file with its exact DFD and alignment.
    let payload = [-0.25_f32, 123_456.25, 0.000_000_06, 1.0].map(f32::to_le_bytes);
    let mut rgb32 = ktx2::write(
        TextureFormat::Rgba32Float,
        1,
        1,
        &[payload.as_flattened()],
        LIMITS,
    )
    .unwrap();
    for (pos, value) in [(12, 106_u32), (52, 76), (104, 76)] {
        rgb32[pos..pos + 4].copy_from_slice(&value.to_le_bytes());
    }
    rgb32[114..116].copy_from_slice(&72_u16.to_le_bytes());
    rgb32[124] = 12;
    for (pos, value) in [(80, 180_u64), (88, 12), (96, 12)] {
        rgb32[pos..pos + 8].copy_from_slice(&value.to_le_bytes());
    }
    rgb32.truncate(180);
    rgb32.extend_from_slice(payload[..3].as_flattened());
    let image = read_float(&rgb32, LIMITS, 16).unwrap();
    assert_eq!(image.precision, SourcePrecision::Float(32));
    assert_eq!(image.channels, 3);
    assert_eq!(image.pixels, [[-0.25, 123_456.25, 0.000_000_06, 1.0]]);
}

#[test]
fn float_ktx_rejects_nonfinite_and_excess_work() {
    let bytes = f32::INFINITY.to_le_bytes();
    let source = ktx2::write(TextureFormat::R32Float, 1, 1, &[&bytes], LIMITS).unwrap();
    assert_eq!(
        read_float(&source, LIMITS, 15).unwrap_err().kind,
        Fault::Limit
    );
    assert_eq!(
        read_float(&source, LIMITS, 16).unwrap_err().kind,
        Fault::Source
    );
    let ldr = ktx2::write(TextureFormat::Rgba8Unorm, 1, 1, &[&[0; 4]], LIMITS).unwrap();
    assert_eq!(
        read_float(&ldr, LIMITS, 16).unwrap_err().kind,
        Fault::Unsupported
    );
    assert_eq!(
        read_float(b"other", LIMITS, 16).unwrap_err().kind,
        Fault::Unsupported
    );
}

#[test]
fn exr_read_preserves_top_left_float_data_and_defaults() {
    let pixels = [
        [-0.123_456_79_f32, 100_001.75, 0.000_000_02, 0.25],
        [5.7, 2.0, -4.0, 0.125],
        [0.0, 1.0, 9.5, 0.375],
        [-4.25, 0.125, 1.001, 0.625],
        [1.5, 2.5, 3.5, 0.75],
        [1.2, -9.5, 1.0, 1.0],
    ];
    for alpha in [false, true] {
        let mut bytes = Vec::new();
        exr::write(&mut bytes, [3, 2], &pixels, alpha).unwrap();
        let float = read_float(&bytes, LIMITS, 96).unwrap();
        assert_eq!(float.size, [3, 2]);
        assert_eq!(float.precision, SourcePrecision::Float(32));
        assert_eq!(float.channels, if alpha { 4 } else { 3 });
        for (actual, expected) in float.pixels.into_iter().zip(pixels) {
            assert_eq!(&actual[..3], &expected[..3]);
            assert_eq!(actual[3], if alpha { expected[3] } else { 1.0 });
        }
    }
}

#[test]
fn exr_half_preserves_signed_values_and_subnormals() {
    let mut bytes = Vec::new();
    exr::write(&mut bytes, [1, 1], &[[0.0; 4]], false).unwrap();
    for &lane in b"BGR" {
        let channel = bytes
            .windows(4)
            .position(|field| field == [lane, 0, 2, 0])
            .unwrap();
        bytes[channel + 2] = 1;
    }
    bytes.truncate(bytes.len() - 16); // Remove row size and its three float lanes.
    bytes.extend_from_slice(&6_u32.to_le_bytes());
    bytes.extend_from_slice(
        [0x4200_u16, 0xc000, 0x0001]
            .map(u16::to_le_bytes)
            .as_flattened(),
    );
    let image = read_float(&bytes, LIMITS, 16).unwrap();
    assert_eq!(image.precision, SourcePrecision::Float(16));
    assert_eq!(image.channels, 3);
    assert_eq!(image.pixels, [[2.0_f32.powi(-24), -2.0, 3.0, 1.0]]);
}

#[test]
fn exr_rejects_truncation_row_alias_and_nonfinite() {
    let mut bytes = Vec::new();
    exr::write(&mut bytes, [2, 2], &[[1.5, 0.5, -0.5, 1.0]; 4], false).unwrap();
    assert_eq!(
        read_float(&bytes, LIMITS, 63).unwrap_err().kind,
        Fault::Limit
    );
    for end in [4, 17, bytes.len() - 1] {
        assert_eq!(
            read_float(&bytes[..end], LIMITS, 64).unwrap_err().kind,
            Fault::Source
        );
    }
    let table_offset = bytes.len() - 2 * (8 + 24) - 16;
    let mut overlapped = bytes.clone();
    overlapped.copy_within(table_offset..table_offset + 8, table_offset + 8);
    assert_eq!(
        read_float(&overlapped, LIMITS, 64).unwrap_err().kind,
        Fault::Source
    );
    let mut bad_size = bytes.clone();
    bad_size[table_offset + 20] = 23;
    assert_eq!(
        read_float(&bad_size, LIMITS, 64).unwrap_err().kind,
        Fault::Source
    );
    let end = bytes.len();
    bytes[end - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
    assert_eq!(
        read_float(&bytes, LIMITS, 64).unwrap_err().kind,
        Fault::Source
    );
}

#[test]
fn exr_bounds_profiles_before_allocating() {
    let mut bytes = Vec::new();
    exr::write(&mut bytes, [1, 1], &[[1.0; 4]], false).unwrap();
    assert_eq!(
        read_float(
            &bytes,
            ktx2::Limits {
                max_prefix_bytes: 32,
                ..LIMITS
            },
            16
        )
        .unwrap_err()
        .kind,
        Fault::Limit
    );
    let channel = bytes
        .windows(4)
        .position(|key| key == b"B\0\x02\0")
        .unwrap();
    let mut sub = bytes.clone();
    sub[channel + 10] = 2;
    assert_eq!(
        read_float(&sub, LIMITS, 16).unwrap_err().kind,
        Fault::Unsupported
    );
    bytes[5] = 2; // Tiled storage.
    assert_eq!(
        read_float(&bytes, LIMITS, 16).unwrap_err().kind,
        Fault::Unsupported
    );
}

#[test]
fn diagnostic_samples_keep_codes_and_meaningful_lanes() {
    assert_eq!(
        samples(&[128, 64], 1, 1, 2, Fault::InvalidOutput).unwrap(),
        [[128.0 / 255.0, 64.0 / 255.0, 0.0, 1.0]]
    );
    assert_eq!(
        samples(&0x3c00_u16.to_le_bytes(), 1, 2, 1, Fault::InvalidOutput).unwrap(),
        [[1.0, 0.0, 0.0, 1.0]]
    );
    assert_eq!(
        samples(&0x7e00_u16.to_le_bytes(), 1, 2, 1, Fault::InvalidOutput)
            .unwrap_err()
            .kind,
        Fault::InvalidOutput
    );
    assert_eq!(
        samples(&[], 1, 4, 4, Fault::InvalidOutput)
            .unwrap_err()
            .kind,
        Fault::InvalidOutput
    );
}

#[test]
fn ktx_stage_checks_dfd_format_range_and_layout() {
    let format = TextureFormat::Astc5x5UnormSrgb;
    let spec = Spec::new(format, [1, 1], LIMITS).unwrap();
    let mut stage = ktx2::write(format, 1, 1, &[&[5; 16]], LIMITS).unwrap();
    let checked = |bytes: &[u8]| {
        spec.check_header(
            bytes[..Spec::INDEX_END].try_into().unwrap(),
            bytes.len() as u64,
        )
    };
    assert!(checked(&stage).is_ok());
    assert_eq!(spec.blocks(&stage).unwrap(), [5; 16]);
    let mut wrong_tag = stage.clone();
    wrong_tag[12..16].copy_from_slice(&TextureFormat::Astc5x5Unorm.vk_format().to_le_bytes());
    assert_eq!(checked(&wrong_tag).unwrap_err().kind, Fault::InvalidOutput);
    let mut wrong_dimensions = stage.clone();
    wrong_dimensions[20..24].copy_from_slice(&2_u32.to_le_bytes());
    assert_eq!(
        checked(&wrong_dimensions).unwrap_err().kind,
        Fault::InvalidOutput
    );
    let mut wrong_len = stage.clone();
    wrong_len[88..96].copy_from_slice(&u64::MAX.to_le_bytes());
    assert_eq!(checked(&wrong_len).unwrap_err().kind, Fault::InvalidOutput);
    stage[116] ^= 1; // DFD model.
    assert_eq!(spec.blocks(&stage).unwrap_err().kind, Fault::InvalidOutput);
    assert_eq!(
        Spec::new(
            format,
            [5, 3],
            ktx2::Limits {
                max_level_bytes: 15,
                ..LIMITS
            }
        )
        .err()
        .unwrap()
        .kind,
        Fault::Limit
    );
}

#[cfg(unix)]
mod unix {
    use super::{Fault, LIMITS, Spec, TextureFormat};
    use crate::converter::process::{self, PrivateDir};
    use std::{
        fs,
        os::unix::fs::{PermissionsExt, symlink},
        path::Path,
        time::{Duration, Instant},
    };

    const FOOTPRINT: u64 = 512 * 1024 * 1024;

    #[test]
    fn private_ktx_reader_refuses_links_and_oversized_outputs() {
        let dir = PrivateDir::new().unwrap();
        let path = dir.path().to_owned();
        assert_eq!(
            fs::metadata(dir.path()).unwrap().permissions().mode() & 0o777,
            0o700
        );
        let private_file = dir.create("private.ktx2").unwrap();
        assert_eq!(
            private_file.metadata().unwrap().permissions().mode() & 0o777,
            0o600
        );
        let spec = Spec::new(TextureFormat::Rgba8Unorm, [1, 1], LIMITS).unwrap();
        private_file.set_len(spec.max_file + 1).unwrap();
        assert_eq!(
            dir.read_ktx("private.ktx2", &spec).unwrap_err().kind,
            Fault::InvalidOutput
        );
        symlink(
            dir.path().join("private.ktx2"),
            dir.path().join("link.ktx2"),
        )
        .unwrap();
        assert_eq!(
            dir.read_ktx("link.ktx2", &spec).unwrap_err().kind,
            Fault::InvalidOutput
        );
        drop(dir);
        assert!(!path.exists());
    }

    #[test]
    fn process_deadline_kills_and_reaps_child() {
        let dir = PrivateDir::new().unwrap();
        let run = process::run(
            Path::new("/bin/sleep"),
            &["10".into()],
            &dir,
            4096,
            FOOTPRINT,
            Instant::now() + Duration::from_millis(80),
        );
        assert!(run.footprint_excess.is_none());
        assert_eq!(run.result.unwrap_err().kind, Fault::Timeout);
    }

    #[test]
    fn process_enforces_log_and_file_limits() {
        let dir = PrivateDir::new().unwrap();
        let log = process::run(
            Path::new("/usr/bin/yes"),
            &[],
            &dir,
            4096,
            FOOTPRINT,
            Instant::now() + Duration::from_secs(2),
        );
        assert!(log.footprint_excess.is_none());
        assert_eq!(log.result.unwrap_err().kind, Fault::Limit);
        assert_eq!(log.stdout.len(), 64 * 1024);
        let file = process::run(
            Path::new("/bin/dd"),
            &[
                "if=/dev/zero".into(),
                "of=out".into(),
                "bs=4096".into(),
                "count=10".into(),
            ],
            &dir,
            4096,
            FOOTPRINT,
            Instant::now() + Duration::from_secs(2),
        );
        assert!(file.footprint_excess.is_none());
        assert_eq!(file.result.unwrap_err().kind, Fault::Limit);
        assert_eq!(fs::metadata(dir.path().join("out")).unwrap().len(), 4096);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn process_enforces_sampled_footprint() {
        let dir = PrivateDir::new().unwrap();
        let run = process::run(
            Path::new("/bin/sleep"),
            &["10".into()],
            &dir,
            4096,
            1,
            Instant::now() + Duration::from_secs(2),
        );
        assert_eq!(run.result.unwrap_err().kind, Fault::Limit);
        let sample = run.footprint_excess.unwrap();
        assert_eq!(sample.allowance, 1);
        assert!(sample.sampled > sample.allowance);
        assert!(run.status.is_none());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn pressure_classification_requires_a_strict_sample_and_a_codec_stage() {
        use crate::contract::ChildStage;
        use crate::converter::offline::classify_pressure;

        assert!(process::footprint_excess(100, 100).is_none());
        assert!(process::footprint_excess(99, 100).is_none());
        let sample = process::footprint_excess(101, 100).unwrap();
        let size = Some([8, 16]);
        for stage in ["discovery", "version"] {
            assert!(classify_pressure(stage, size, &sample).is_none());
        }
        assert!(classify_pressure("encode", None, &sample).is_none());
        for stage in [ChildStage::Encode, ChildStage::Decode] {
            let fault = classify_pressure(stage.name(), size, &sample).unwrap();
            assert_eq!(fault.stage, stage);
            assert_eq!(fault.size, [8, 16]);
            assert_eq!((fault.sampled, fault.allowance), (101, 100));
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires trusted installed Xcode TextureConverter"]
fn installed_texture_converter_matrix() {
    let mut converter = Converter::new();
    let mut audit = Evidence::default();
    let mut exercised = 0;
    for &format in TextureFormat::ALL.iter().filter(|f| f.is_compressed()) {
        let recipe = Recipe::for_format(format).unwrap();
        for [w, h] in [[1, 1], [5, 3], [25, 15], [30, 18]] {
            let count = (w * h) as usize;
            let variation = |i| (i % w as usize) as f32 / w as f32;
            let ldr: Vec<_> = (0..count)
                .map(|i| [(83.0 + 12.0 * variation(i)) as u8, 142, 193, 147])
                .collect();
            let signed = format == TextureFormat::Bc6hRgbFloat;
            let hdr: Vec<_> = (0..count)
                .map(|i| {
                    [
                        3.5 + 0.25 * variation(i),
                        if signed { -1.5 } else { 0.75 },
                        6.25,
                        0.75,
                    ]
                })
                .collect();
            let samples = if recipe.stage_name() == "input.exr" {
                Pixels::Float(&hdr)
            } else {
                Pixels::Rgba8(ldr.as_flattened())
            };
            let level = stage([w, h], samples, format);
            let encoded = converter.encode(level, &mut audit).unwrap_or_else(|error| {
                panic!("Vulkan {} at {w}x{h}: {error}", format.vk_format())
            });
            let layout = format.block_layout(w, h).unwrap();
            assert_eq!(encoded.blocks.len() as u64, layout.bytes);
            assert_eq!(encoded.reference.len(), count);
            let channels = recipe.reference_channels();
            for (i, pixel) in encoded.reference.into_iter().enumerate() {
                let expected = if recipe.stage_name() == "input.exr" {
                    hdr[i]
                } else {
                    ldr[i].map(|b| f32::from(b) / 255.0)
                };
                let tolerance = if recipe.stage_name() == "input.exr" {
                    0.5
                } else {
                    0.09
                };
                for c in 0..channels {
                    let error = (pixel[c] - expected[c]).abs();
                    assert!(
                        error <= tolerance,
                        "Vulkan {} {w}x{h}, pixel {i} channel {c}: {} vs {}",
                        format.vk_format(),
                        pixel[c],
                        expected[c]
                    );
                }
                for (c, &lane) in pixel.iter().enumerate().skip(channels) {
                    assert_eq!(lane, if c == 3 { 1.0 } else { 0.0 });
                }
                if signed {
                    assert!(pixel[1] < -1.0 && pixel[2] > 5.0);
                }
            }
            exercised += 1;
        }
    }
    assert_eq!(exercised, 96);
    assert_eq!(audit.0.iter().filter(|row| row.0 == "tool").count(), 1);
    assert_eq!(
        audit.0.iter().filter(|row| row.0 == "invocation").count(),
        194
    );
    for (event, fields) in &audit.0 {
        if event == "tool" || std::env::var_os("W3D_TEXTURE_TEST_EVIDENCE").is_some() {
            println!("{event} {fields:?}");
        }
    }
    println!("Verified {exercised} compressed format/extent pairs and decoded pixel values.");
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires trusted installed Xcode TextureConverter"]
fn installed_texture_converter_mixed_wrap_and_preview_high() {
    let mut converter = Converter::new();
    let mut audit = Evidence::default();
    let width = 5;
    let height = 3;
    let mut image = [[128_u8, 180, 200, 255]; 15];
    for (i, pixel) in image.iter_mut().enumerate() {
        pixel[0] += ((i % 5) * 7) as u8;
    }
    let base = stage(
        [width, height],
        Pixels::Rgba8(image.as_flattened()),
        TextureFormat::Astc5x5UnormSrgb,
    );
    let preview = Level {
        quality: Quality::Preview,
        wrap: [WrapMode::Repeat, WrapMode::MirroredRepeat],
        ..base
    };
    let high = Level {
        quality: Quality::High,
        ..base
    };
    let preview = converter.encode(preview, &mut audit).unwrap();
    let high = converter.encode(high, &mut audit).unwrap();
    assert_eq!(preview.blocks.len(), 16);
    for row in preview.reference.as_chunks::<5>().0.iter() {
        let seam = row[4][0] - row[0][0];
        assert!((seam - 28.0 / 255.0).abs() < 0.08);
    }
    assert_eq!(high.blocks.len(), 16);
    assert!(
        high.reference
            .iter()
            .zip(image)
            .all(|(decoded, original)| (decoded[0] - f32::from(original[0]) / 255.0).abs() < 0.06)
    );
    assert_eq!(
        audit
            .0
            .iter()
            .filter(|row| row.0 == "converter_wrap_approximation")
            .count(),
        1
    );
}
