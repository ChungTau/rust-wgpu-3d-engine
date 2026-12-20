use std::cell::Cell;

use engine_core::gltf_loader::{
    GltfDecodedImage, GltfDecodedImageFormat, GltfImageInfo, GltfResourceLimits, decode_gltf_image,
    probe_gltf_image,
};
use engine_render::streaming::{
    codec::{Decode, Sampling, TextureFormat as F},
    manifest::{AssetKey, AssetManifest, Limits as ManifestLimits, WrapMode},
};

use super::*;
use crate::contract::{Encoded, FloatImage};

fn cook(
    req: Request<'_>,
    opt: &Options,
    enc: &mut dyn Encoder,
    audit: &mut dyn Audit,
) -> Outcome<Product> {
    super::cook(req, opt, enc, audit, &mut Pressure::default())
}

#[derive(Default)]
struct Rows(Vec<(&'static str, Vec<(String, String)>)>);

impl Audit for Rows {
    fn record(&mut self, event: &'static str, fields: &[(&str, &str)]) -> Outcome<()> {
        self.0.push((
            event,
            fields.iter().map(|&(k, v)| (k.into(), v.into())).collect(),
        ));
        Ok(())
    }
}

impl Rows {
    fn has(&self, event: &str, fields: &[(&str, &str)]) -> bool {
        self.0.iter().any(|(name, row)| {
            *name == event
                && fields
                    .iter()
                    .all(|&(k, v)| row.iter().any(|(key, value)| key == k && value == v))
        })
    }
}

struct Never;

impl Encoder for Never {
    fn encode(&mut self, _: Level<'_>, _: &mut dyn Audit) -> Outcome<Encoded> {
        panic!("raw processing or incompatible format reached the encoder")
    }
}

#[derive(Clone, Copy)]
enum FakeMode {
    Good,
    BadLength,
    BadCount,
    Nan,
    OutOfRange,
    WrongColor,
    PoorAlpha,
    Missing,
    Timeout,
    HardLimit,
    FailAstc6,
    PreviewDistortion,
}

struct Fake {
    mode: FakeMode,
    calls: Vec<(F, Extent, Quality)>,
}

impl Fake {
    fn new(mode: FakeMode) -> Self {
        Self {
            mode,
            calls: Vec::new(),
        }
    }
}

impl Encoder for Fake {
    fn encode(&mut self, level: Level<'_>, _: &mut dyn Audit) -> Outcome<Encoded> {
        self.calls.push((level.format, level.size, level.quality));
        let (fault, detail) = match self.mode {
            FakeMode::Missing => (Fault::MissingTool, "tool not installed"),
            FakeMode::Timeout => (Fault::Timeout, "encoder timed out"),
            FakeMode::HardLimit => (Fault::Limit, "hard converter memory limit"),
            _ => (Fault::Verify, ""),
        };
        if !detail.is_empty() {
            return Err(fail(fault, detail));
        }
        let layout = level
            .format
            .block_layout(level.size[0], level.size[1])
            .unwrap();
        let mut blocks = vec![level.format.vk_format() as u8; layout.bytes as usize];
        let mut reference = match level.pixels {
            Pixels::Rgba8(bytes) => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|sample| std::array::from_fn(|i| f32::from(sample[i]) / 255.0))
                .collect(),
            Pixels::Float(pixels) => pixels.to_vec(),
        };
        match self.mode {
            FakeMode::BadLength => {
                blocks.pop();
            }
            FakeMode::BadCount => {
                reference.pop();
            }
            FakeMode::Nan => reference[0][0] = f32::NAN,
            FakeMode::OutOfRange => reference[0][0] = 1.1,
            FakeMode::WrongColor => reference.fill([0.0, 0.0, 0.0, 1.0]),
            FakeMode::PoorAlpha => reference.iter_mut().for_each(|x| x[3] = 0.0),
            FakeMode::FailAstc6 if level.format == F::Astc6x6UnormSrgb => {
                reference.fill([0.0, 0.0, 0.0, 1.0]);
            }
            FakeMode::PreviewDistortion if level.quality == Quality::Preview => {
                reference.fill([0.0, 0.0, 0.0, 1.0]);
            }
            _ => {}
        }
        assert!(level.work_bytes >= blocks.len() as u64 + reference.len() as u64 * 16);
        assert!(level.ktx.max_dimension >= level.size[0]);
        assert_eq!(level.wrap, [WrapMode::ClampToEdge; 2]);
        Ok(Encoded { blocks, reference })
    }
}

struct Ldr {
    bytes: Vec<u8>,
    info: GltfImageInfo,
    decoded: GltfDecodedImage,
}

impl Ldr {
    fn new(bytes: Vec<u8>) -> Self {
        let limits = GltfResourceLimits::default();
        let info = probe_gltf_image(&bytes, &limits).unwrap();
        let decoded = decode_gltf_image(&bytes, &limits).unwrap();
        Self {
            bytes,
            info,
            decoded,
        }
    }

    fn req(&self, role: TextureRole) -> Request<'_> {
        request(
            Input::Ldr {
                bytes: &self.bytes,
                info: self.info,
                decoded: &self.decoded,
            },
            role,
        )
    }
}

fn request(input: Input<'_>, role: TextureRole) -> Request<'_> {
    Request {
        key: AssetKey {
            asset: 9,
            revision: 14,
        },
        first_variant: 7,
        name: Some("fixture"),
        input,
        role,
        color: ColorSpace::Auto,
        alpha: if role == TextureRole::AlphaMask {
            AlphaMode::Mask(0.5)
        } else {
            AlphaMode::Opaque
        },
        alpha_factor: 1.0,
        normal_scale: 1.0,
        wrap: [WrapMode::ClampToEdge; 2],
    }
}

fn options() -> Options {
    Options {
        targets: vec![],
        quality: Quality::Balanced,
        allowed: None,
        force: None,
        max_edge: 16384,
        projected_edge: None,
        far: false,
        resident_bytes: u64::MAX,
        tail_bytes: u64::MAX,
        height_scale: 1.0,
        height_error: 0.0,
        ktx: ktx2::Limits::default(),
        work_bytes: 1 << 28,
        output_bytes: 1 << 28,
    }
}

fn png(
    size: Extent,
    color: png::ColorType,
    depth: png::BitDepth,
    before_data: impl FnOnce(&mut png::Writer<&mut Vec<u8>>),
    bytes: &[u8],
) -> Vec<u8> {
    let mut output = Vec::new();
    let mut enc = png::Encoder::new(&mut output, size[0], size[1]);
    enc.set_color(color);
    enc.set_depth(depth);
    if color == png::ColorType::Indexed {
        enc.set_palette(vec![255, 0, 0, 0, 0, 255]);
        enc.set_trns(vec![255, 0]);
    }
    let mut writer = enc.write_header().unwrap();
    before_data(&mut writer);
    writer.write_image_data(bytes).unwrap();
    writer.finish().unwrap();
    output
}

fn rgba(size: Extent, pixel: [u8; 4]) -> Ldr {
    Ldr::new(png(
        size,
        png::ColorType::Rgba,
        png::BitDepth::Eight,
        |_| {},
        &pixel.repeat(count(size).unwrap()),
    ))
}

fn file(product: &Product, index: usize) -> ktx2::File<'_> {
    ktx2::File::parse(&product.blobs[index], ktx2::Limits::default()).unwrap()
}

fn verify(product: &Product) {
    let asset = product.texture.fallback.key;
    let manifest = AssetManifest {
        key: AssetKey {
            asset: asset.asset,
            revision: asset.revision,
        },
        materials: vec![],
        geometry: None,
        textures: vec![product.texture.clone()],
    };
    manifest.validate(ManifestLimits::default()).unwrap();
    let variants = product.texture.candidates().collect::<Vec<_>>();
    assert_eq!(variants.len(), product.blobs.len());
    for (i, variant) in variants.iter().enumerate() {
        let metadata = file(product, i);
        let encoding = variant.encoding.validate_native().unwrap();
        assert_eq!(encoding.format, metadata.metadata().format());
        assert_eq!(variant.blob_len, product.blobs[i].len() as u64);
        let (width, height) = metadata.metadata().dimensions();
        assert_eq!(variant.base_dimensions, [width, height]);
        assert_eq!(variant.key.variant, 7 + i as u32);
        assert!(
            (0..=variant.tail_base as usize).all(|mip| metadata.metadata().can_be_gpu_base(mip))
        );
    }
    assert!(
        !variants
            .last()
            .unwrap()
            .encoding
            .validate_native()
            .unwrap()
            .format
            .is_compressed()
    );
}

#[test]
fn raw_area_mips_are_linear_and_complete() {
    let image = Ldr::new(png(
        [2, 1],
        png::ColorType::Rgb,
        png::BitDepth::Eight,
        |_| {},
        &[0, 0, 0, 255, 255, 255],
    ));
    let mut audit = Rows::default();
    let product = cook(
        image.req(TextureRole::BaseColor),
        &options(),
        &mut Never,
        &mut audit,
    )
    .unwrap();
    verify(&product);
    let raw = file(&product, 0);
    assert_eq!(
        raw.level_bytes(0),
        Some([0, 0, 0, 255, 255, 255, 255, 255].as_slice())
    );
    assert_eq!(raw.level_bytes(1), Some([188, 188, 188, 255].as_slice()));
    assert!(audit.has(
        "metric",
        &[
            ("stage", "resize"),
            ("name", "linear_rgb_mse"),
            ("measured", "0")
        ]
    ));
    assert!(audit.has("accept", &[("fallback_reason", "raw_only_requested")]));
}

#[test]
fn odd_area_filter_weights_last_column_and_tiny_mips() {
    let mut pixels = vec![0; 5 * 3];
    for row in pixels.as_chunks_mut::<5>().0.iter_mut() {
        row[4] = 255;
    }
    let image = Ldr::new(png(
        [5, 3],
        png::ColorType::Grayscale,
        png::BitDepth::Eight,
        |_| {},
        &pixels,
    ));
    let product = cook(
        image.req(TextureRole::Roughness),
        &options(),
        &mut Never,
        &mut Rows::default(),
    )
    .unwrap();
    verify(&product);
    let raw = file(&product, 0);
    assert_eq!(raw.level_bytes(1), Some([0, 102].as_slice()));
    assert_eq!(raw.level_bytes(2), Some([51].as_slice()));
    for size in [[1, 1], [1, 257]] {
        let image = rgba(size, [151, 110, 50, 255]);
        let opt = Options {
            targets: vec![Target::Apple, Target::Bc, Target::Etc2],
            ..options()
        };
        let product = cook(
            image.req(TextureRole::BaseColor),
            &opt,
            &mut Never,
            &mut Rows::default(),
        )
        .unwrap();
        verify(&product);
        assert_eq!(product.texture.target_dimensions, size);
        assert_eq!(
            file(&product, 0).level_bytes(layout::mip_count(size) as usize - 1),
            Some([151, 110, 50, 255].as_slice())
        );
    }
}

#[test]
fn premultiplied_filter_preserves_transparent_edge_and_zero_coverage() {
    let image = Ldr::new(png(
        [4, 1],
        png::ColorType::Rgba,
        png::BitDepth::Eight,
        |_| {},
        &[255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 0, 0, 255, 0],
    ));
    let product = cook(
        Request {
            alpha: AlphaMode::Blend,
            ..image.req(TextureRole::BaseColor)
        },
        &options(),
        &mut Never,
        &mut Rows::default(),
    )
    .unwrap();
    verify(&product);
    let raw = file(&product, 0);
    assert_eq!(
        raw.level_bytes(1),
        Some([255, 0, 0, 128, 0, 0, 0, 0].as_slice())
    );
    assert_eq!(raw.level_bytes(2), Some([255, 0, 0, 64].as_slice()));
    assert!(product.texture.has_alpha);
}

#[test]
fn raw_mask_logs_unreachable_discrete_mip_and_keeps_original_base() {
    let size = [16, 8];
    let mut values = vec![0u8; count(size).unwrap()];
    for (i, value) in values.iter_mut().enumerate() {
        *value = if i % 2 == 0 { 255 } else { 0 };
    }
    let image = Ldr::new(png(
        size,
        png::ColorType::Grayscale,
        png::BitDepth::Eight,
        |_| {},
        &values,
    ));
    let mut audit = Rows::default();
    let product = cook(
        image.req(TextureRole::AlphaMask),
        &options(),
        &mut Never,
        &mut audit,
    )
    .unwrap();
    verify(&product);
    assert_eq!(file(&product, 0).level_bytes(0), Some(values.as_slice()));
    assert_eq!(product.texture.alpha_cutoff, Some(0.5));
    assert!(!product.texture.has_alpha);
    assert!(audit.has(
        "coverage_unreachable",
        &[("level", "1"), ("pass", "false"), ("target", "0.5")]
    ));
    assert!(!audit.has(
        "metric",
        &[
            ("level", "1"),
            ("name", "alpha_coverage_error"),
            ("pass", "true")
        ]
    ));
}

#[test]
fn alpha_scale_is_quantization_aware_for_ties_and_degenerate_inputs() {
    let dummy = rgba([1, 1], [0; 4]);
    let reference = [[0.0, 0.0, 0.0, 1.0], [0.0; 4]];
    let filtered = [[0.0, 0.0, 0.0, 0.4], [0.0, 0.0, 0.0, 0.3]];
    let req = Request {
        alpha: AlphaMode::Mask(0.4),
        alpha_factor: 0.8,
        ..dummy.req(TextureRole::BaseColor)
    };
    let mask = Coverage::new(req, &reference).unwrap();
    let scale = mask
        .adjust(&filtered, false, 1, &mut Rows::default())
        .unwrap();
    assert!(scale > 1.0 && scale < 1.3);
    assert!(mask.covered(f32::from(samples::quantize(0.4 * scale)) / 255.0));
    assert!(!mask.covered(f32::from(samples::quantize(0.3 * scale)) / 255.0));
    let prev = f32::from_bits(scale.to_bits() - 1);
    assert!(!mask.covered(f32::from(samples::quantize(0.4 * prev)) / 255.0));
    for (cutoff, factor) in [(0.4, 0.0), (0.0, 0.0), (1.1, 1.0)] {
        let mask = Coverage::new(
            Request {
                alpha: AlphaMode::Mask(cutoff),
                alpha_factor: factor,
                ..req
            },
            &reference,
        )
        .unwrap();
        assert_eq!(
            mask.adjust(&filtered, false, 1, &mut Rows::default())
                .unwrap(),
            1.0
        );
    }
    let tied = [filtered[0]; 4];
    assert_eq!(
        mask.adjust(&tied, false, 1, &mut Rows::default()).unwrap(),
        1.0
    );
}

#[test]
fn compression_preferences_use_complete_chains_in_requested_order() {
    let image = rgba([240, 120], [160, 103, 65, 255]);
    let opt = Options {
        targets: vec![Target::Bc, Target::Apple, Target::Etc2],
        ..options()
    };
    let mut encoder = Fake::new(FakeMode::Good);
    let product = cook(
        image.req(TextureRole::BaseColor),
        &opt,
        &mut encoder,
        &mut Rows::default(),
    )
    .unwrap();
    verify(&product);
    assert_eq!(
        product
            .texture
            .candidates()
            .map(|v| v.encoding.payload)
            .collect::<Vec<_>>(),
        [146, 166, 148, 43]
    );
    assert_eq!(
        encoder.calls.len(),
        3 * layout::mip_count([240, 120]) as usize
    );
    assert_eq!(product.texture.preferred[1].tail_base, 1);
    let apple = file(&product, 1);
    let tail = apple.metadata().levels()[1..]
        .iter()
        .map(|mip| mip.layout.bytes)
        .sum::<u64>();
    assert_eq!(tail, 4400);
}

#[test]
fn layout_distinguishes_logical_extents_alignment_and_block_bytes() {
    for (size, format) in [
        ([25, 15], F::Astc5x5UnormSrgb),
        ([30, 18], F::Astc6x6UnormSrgb),
    ] {
        let shape = layout::aligned(size, format, Quality::Balanced).unwrap();
        assert_eq!(
            shape,
            Shape {
                base: size,
                tail: 0
            }
        );
        assert_eq!(
            (0..5)
                .map(|i| {
                    let [w, h] = layout::mip(size, i);
                    format.block_layout(w, h).unwrap().bytes
                })
                .collect::<Vec<_>>(),
            [240, 96, 32, 16, 16]
        );
    }
    for (format, expected_tail) in [
        (F::Astc4x4UnormSrgb, 9_824),
        (F::Astc5x5UnormSrgb, 6_208),
        (F::Astc6x6UnormSrgb, 4_400),
    ] {
        let opt = options();
        for (size, index) in [([240, 120], 1), ([480, 240], 2)] {
            let shape = layout::aligned(size, format, opt.quality).unwrap();
            let (resolved, footprint) =
                layout::footprint(format, shape, &opt, opt.output_bytes).unwrap();
            assert_eq!(
                (resolved.base, resolved.tail, footprint.tail),
                (size, index, expected_tail)
            );
        }
    }
    for (size, expected) in [
        (
            [1001, 513],
            Shape {
                base: [984, 504],
                tail: 2,
            },
        ),
        (
            [1024, 1024],
            Shape {
                base: [1008, 1008],
                tail: 3,
            },
        ),
    ] {
        assert_eq!(
            layout::aligned(size, F::Astc6x6UnormSrgb, Quality::Balanced),
            Some(expected)
        );
    }
    assert!(layout::aligned([5, 3], F::Astc5x5UnormSrgb, Quality::Preview).is_none());
    assert!(layout::aligned([1, 257], F::Astc6x6UnormSrgb, Quality::Balanced).is_none());
}

#[test]
fn alignment_chooses_smaller_apple_format_after_quality_rejection() {
    let image = rgba([240, 120], [200, 95, 50, 255]);
    let mut encoder = Fake::new(FakeMode::FailAstc6);
    let opt = Options {
        targets: vec![Target::Apple],
        ..options()
    };
    let product = cook(
        image.req(TextureRole::BaseColor),
        &opt,
        &mut encoder,
        &mut Rows::default(),
    )
    .unwrap();
    verify(&product);
    assert_eq!(product.texture.preferred[0].encoding.payload, 162);
    assert_eq!(
        encoder.calls[..3],
        [
            (F::Astc6x6UnormSrgb, [240, 120], Quality::Balanced),
            (F::Astc6x6UnormSrgb, [240, 120], Quality::High),
            (F::Astc5x5UnormSrgb, [240, 120], Quality::Balanced),
        ]
    );
}

#[test]
fn budget_prefers_larger_apple_block_and_respects_device_whitelist() {
    let image = rgba([240, 120], [200, 95, 50, 255]);
    let req = image.req(TextureRole::BaseColor);
    let baseline = cook(req, &options(), &mut Never, &mut Rows::default()).unwrap();
    let raw_bytes = baseline.blobs[0].len() as u64;
    let mut encoder = Fake::new(FakeMode::Good);
    let opt = Options {
        targets: vec![Target::Apple],
        output_bytes: raw_bytes + 10_500,
        ..options()
    };
    let product = cook(req, &opt, &mut encoder, &mut Rows::default()).unwrap();
    verify(&product);
    assert_eq!(product.texture.preferred[0].encoding.payload, 172);
    assert!(product.blobs.iter().map(|b| b.len() as u64).sum::<u64>() <= opt.output_bytes);

    let opt = Options {
        targets: vec![Target::Apple],
        allowed: Some(vec![F::Bc7RgbaUnormSrgb]),
        ..options()
    };
    let product = cook(req, &opt, &mut Never, &mut Rows::default()).unwrap();
    assert!(product.texture.preferred.is_empty());
    let error = cook(
        req,
        &Options {
            force: Some(F::Astc6x6UnormSrgb),
            ..opt
        },
        &mut Never,
        &mut Rows::default(),
    )
    .unwrap_err();
    assert_eq!(error.kind, Fault::RequiredFormat);
    assert!(error.detail.contains("device format whitelist"));
}

#[test]
fn resize_uses_declared_projection_and_real_quality_gate() {
    let smooth = rgba([30, 18], [165, 110, 51, 255]);
    let opt = Options {
        projected_edge: Some(15),
        ..options()
    };
    let product = cook(
        smooth.req(TextureRole::BaseColor),
        &opt,
        &mut Never,
        &mut Rows::default(),
    )
    .unwrap();
    assert_eq!(product.texture.source_dimensions, [30, 18]);
    assert_eq!(product.texture.target_dimensions, [15, 9]);
    let pixels = [0, 255].repeat(270);
    let textured = Ldr::new(png(
        [30, 18],
        png::ColorType::Grayscale,
        png::BitDepth::Eight,
        |_| {},
        &pixels,
    ));
    let mut audit = Rows::default();
    let error = cook(
        textured.req(TextureRole::BaseColor),
        &opt,
        &mut Never,
        &mut audit,
    )
    .unwrap_err();
    assert_eq!(error.kind, Fault::Quality);
    assert!(audit.has(
        "metric",
        &[
            ("stage", "resize"),
            ("name", "linear_rgb_mse"),
            ("pass", "false")
        ]
    ));
    let opt = Options {
        resident_bytes: 700,
        tail_bytes: 700,
        ..options()
    };
    let product = cook(
        smooth.req(TextureRole::BaseColor),
        &opt,
        &mut Never,
        &mut Rows::default(),
    )
    .unwrap();
    assert_eq!(product.texture.target_dimensions, [15, 9]);
}

#[test]
fn negative_z_normals_retain_xyz_in_every_family() {
    let image = rgba([16, 8], [155, 160, 20, 255]);
    let opt = Options {
        targets: vec![Target::Bc, Target::Etc2],
        ..options()
    };
    let product = cook(
        image.req(TextureRole::Normal),
        &opt,
        &mut Fake::new(FakeMode::Good),
        &mut Rows::default(),
    )
    .unwrap();
    verify(&product);
    assert_eq!(
        product
            .texture
            .candidates()
            .map(|v| v.encoding.validate_native().unwrap().decode)
            .collect::<Vec<_>>(),
        [Decode::NormalXyzUnorm; 3]
    );
    assert_eq!(
        product
            .texture
            .preferred
            .iter()
            .map(|v| v.encoding.payload)
            .collect::<Vec<_>>(),
        [145, 151]
    );
    let positive = rgba([16, 8], [145, 155, 250, 255]);
    let product = cook(
        positive.req(TextureRole::Normal),
        &opt,
        &mut Fake::new(FakeMode::Good),
        &mut Rows::default(),
    )
    .unwrap();
    verify(&product);
    assert_eq!(
        product
            .texture
            .preferred
            .iter()
            .map(|v| v.encoding.payload)
            .collect::<Vec<_>>(),
        [141, 155]
    );
}

#[test]
fn role_mapping_keeps_packed_data_and_ignores_unused_color_alpha() {
    let image = rgba([4, 4], [43, 100, 191, 15]);
    for role in [
        TextureRole::MetallicRoughness,
        TextureRole::Orm,
        TextureRole::Emissive,
    ] {
        let product = cook(
            image.req(role),
            &options(),
            &mut Never,
            &mut Rows::default(),
        )
        .unwrap();
        verify(&product);
        assert_eq!(
            &file(&product, 0).level_bytes(0).unwrap()[..4],
            &[43, 100, 191, 255]
        );
        assert!(!product.texture.has_alpha);
    }
    for role in [
        TextureRole::Roughness,
        TextureRole::Metallic,
        TextureRole::Occlusion,
    ] {
        let product = cook(
            image.req(role),
            &options(),
            &mut Never,
            &mut Rows::default(),
        )
        .unwrap();
        assert_eq!(file(&product, 0).level_bytes(0).unwrap(), &[43; 16]);
    }
}

#[test]
fn color_tags_require_supported_profiles_or_explicit_override() {
    let p3 = Ldr::new(png(
        [1, 1],
        png::ColorType::Rgb,
        png::BitDepth::Eight,
        |writer| {
            writer
                .write_chunk(png::chunk::ChunkType(*b"cICP"), &[12, 13, 0, 1])
                .unwrap();
        },
        &[0, 255, 0],
    ));
    let mut audit = Rows::default();
    let product = cook(
        p3.req(TextureRole::BaseColor),
        &options(),
        &mut Never,
        &mut audit,
    )
    .unwrap();
    assert_eq!(
        file(&product, 0).level_bytes(0),
        Some([0, 255, 0, 255].as_slice())
    );
    assert!(audit.has(
        "profile",
        &[("interpretation", "DisplayP3"), ("method", "auto")]
    ));
    assert!(audit.has(
        "profile",
        &[
            ("transform", "DisplayP3_to_BT709"),
            ("out_of_gamut_pixels", "1")
        ]
    ));
    let p3_ramp = Ldr::new(png(
        [1, 1],
        png::ColorType::Rgba,
        png::BitDepth::Eight,
        |writer| {
            let chr = [31270u32, 32900, 68000, 32000, 26500, 69000, 15000, 6000]
                .into_iter()
                .flat_map(u32::to_be_bytes)
                .collect::<Vec<_>>();
            writer
                .write_chunk(png::chunk::ChunkType(*b"cHRM"), &chr)
                .unwrap();
            writer
                .write_chunk(png::chunk::ChunkType(*b"gAMA"), &45455u32.to_be_bytes())
                .unwrap();
        },
        &[240, 90, 50, 173],
    ));
    let p3_req = Request {
        alpha: AlphaMode::Blend,
        ..p3_ramp.req(TextureRole::BaseColor)
    };
    let converted = cook(p3_req, &options(), &mut Never, &mut Rows::default()).unwrap();
    let overridden = cook(
        Request {
            color: ColorSpace::Srgb,
            ..p3_req
        },
        &options(),
        &mut Never,
        &mut Rows::default(),
    )
    .unwrap();
    assert_ne!(
        file(&converted, 0).level_bytes(0),
        file(&overridden, 0).level_bytes(0)
    );
    assert_eq!(file(&converted, 0).level_bytes(0).unwrap()[3], 173);

    for tags in [
        [
            (*b"gAMA", 60_000u32.to_be_bytes()),
            (*b"cICP", [1, 8, 0, 1]),
        ],
        [
            (*b"gAMA", 100_000u32.to_be_bytes()),
            (*b"cICP", [12, 13, 0, 1]),
        ],
        [
            (*b"gAMA", 45_455u32.to_be_bytes()),
            (*b"cICP", [9, 16, 0, 1]),
        ],
    ] {
        let tagged = Ldr::new(png(
            [1, 1],
            png::ColorType::Rgb,
            png::BitDepth::Eight,
            |writer| {
                for (tag, bytes) in tags {
                    writer
                        .write_chunk(png::chunk::ChunkType(tag), &bytes)
                        .unwrap();
                }
            },
            &[80, 120, 140],
        ));
        let req = tagged.req(TextureRole::BaseColor);
        assert_eq!(
            cook(req, &options(), &mut Never, &mut Rows::default())
                .unwrap_err()
                .kind,
            Fault::Profile
        );
        let mut audit = Rows::default();
        let explicit = cook(
            Request {
                color: ColorSpace::Linear,
                ..req
            },
            &options(),
            &mut Never,
            &mut audit,
        )
        .unwrap();
        assert!(file(&explicit, 0).level_bytes(0).unwrap()[0] > 80);
        assert!(audit.has(
            "profile",
            &[
                ("interpretation", "Linear"),
                ("method", "explicit_override")
            ]
        ));
        let data = cook(
            tagged.req(TextureRole::Orm),
            &options(),
            &mut Never,
            &mut audit,
        )
        .unwrap();
        assert_eq!(file(&data, 0).level_bytes(0).unwrap(), &[80, 120, 140, 255]);
        assert!(audit.has("profile", &[("method", "ignored_data_tags")]));
    }
}

#[test]
fn linear_gamma_and_palette_expansion_keep_distinct_precision() {
    let linear = Ldr::new(png(
        [1, 1],
        png::ColorType::Rgb,
        png::BitDepth::Eight,
        |writer| {
            writer
                .write_chunk(png::chunk::ChunkType(*b"gAMA"), &100_000u32.to_be_bytes())
                .unwrap();
        },
        &[128, 128, 128],
    ));
    let mut audit = Rows::default();
    let product = cook(
        linear.req(TextureRole::BaseColor),
        &options(),
        &mut Never,
        &mut audit,
    )
    .unwrap();
    assert_eq!(
        file(&product, 0).level_bytes(0).unwrap(),
        &[188, 188, 188, 255]
    );
    assert!(audit.has(
        "profile",
        &[("interpretation", "Linear"), ("method", "auto")]
    ));

    let palette = Ldr::new(png(
        [2, 1],
        png::ColorType::Indexed,
        png::BitDepth::One,
        |_| {},
        &[0b0100_0000],
    ));
    let req = Request {
        alpha: AlphaMode::Blend,
        ..palette.req(TextureRole::BaseColor)
    };
    let product = cook(req, &options(), &mut Never, &mut audit).unwrap();
    assert_eq!(product.texture.source_precision, SourcePrecision::Unorm(8));
    assert_eq!(
        file(&product, 0).level_bytes(0).unwrap(),
        &[255, 0, 0, 255, 0, 0, 255, 0]
    );
    assert!(audit.has(
        "profile",
        &[("palette_index_bits", "1"), ("channel_bits", "8")]
    ));
}

#[test]
fn png16_height_codes_ignore_soft_reduction_and_round_only_at_storage() {
    let integers: Vec<u16> = (0..375).map(|n| (n * 173) as u16).collect();
    let input = integers
        .iter()
        .flat_map(|n| n.to_be_bytes())
        .collect::<Vec<_>>();
    let image = Ldr::new(png(
        [25, 15],
        png::ColorType::Grayscale,
        png::BitDepth::Sixteen,
        |_| {},
        &input,
    ));
    let req = image.req(TextureRole::Height);
    let opt = Options {
        targets: vec![Target::Apple, Target::Bc, Target::Etc2],
        projected_edge: Some(2),
        ..options()
    };
    let product = cook(req, &opt, &mut Never, &mut Rows::default()).unwrap();
    verify(&product);
    assert!(product.texture.exact_height);
    assert_eq!(product.texture.target_dimensions, [25, 15]);
    let encoding = product.texture.fallback.encoding.validate_native().unwrap();
    assert_eq!(
        (encoding.format, encoding.decode, encoding.sampling),
        (F::Rg8Unorm, Decode::HeightU16Rg8, Sampling::TexelLoad)
    );
    let raw = file(&product, 0);
    let expected = integers
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    assert_eq!(raw.level_bytes(0).unwrap(), expected);
    assert_eq!(raw.level_bytes(4).unwrap(), (187u16 * 173).to_le_bytes());
    let error = cook(
        req,
        &Options {
            max_edge: 24,
            ..opt
        },
        &mut Never,
        &mut Rows::default(),
    )
    .unwrap_err();
    assert_eq!(error.kind, Fault::Limit);
}

#[test]
fn height_tolerance_is_measured_in_world_units_per_level() {
    let image = Ldr::new(png(
        [16, 4],
        png::ColorType::Grayscale,
        png::BitDepth::Sixteen,
        |_| {},
        &512u16.to_be_bytes().repeat(64),
    ));
    let req = image.req(TextureRole::Displacement);
    let opt = Options {
        height_error: 0.002,
        targets: vec![Target::Bc],
        ..options()
    };
    let accepted = cook(
        req,
        &opt,
        &mut Fake::new(FakeMode::Good),
        &mut Rows::default(),
    )
    .unwrap();
    verify(&accepted);
    assert_eq!(accepted.texture.preferred.len(), 1);
    assert!(!accepted.texture.exact_height);
    let rejected = cook(
        req,
        &Options {
            height_scale: 100.0,
            ..opt
        },
        &mut Fake::new(FakeMode::Good),
        &mut Rows::default(),
    )
    .unwrap();
    assert!(rejected.texture.preferred.is_empty());
}

#[test]
fn floats_keep_original_scalar_bits_and_hdr_above_half_range() {
    let f32_source = [f32::from_bits(1), -0.0, 65000.01, -6.5e7];
    let float = FloatImage {
        size: [2, 2],
        precision: SourcePrecision::Float(32),
        channels: 1,
        pixels: f32_source.map(|x| [x, 0.0, 0.0, 1.0]).to_vec(),
    };
    let product = cook(
        request(Input::Float(&float), TextureRole::Displacement),
        &options(),
        &mut Never,
        &mut Rows::default(),
    )
    .unwrap();
    verify(&product);
    assert_eq!(
        product.texture.fallback.encoding.payload,
        F::R32Float.vk_format()
    );
    assert_eq!(
        file(&product, 0).level_bytes(0).unwrap(),
        f32_source
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    let values = [0x0001u16, 0x8000, 0x7bff, 0xbc00];
    let float = FloatImage {
        size: [2, 2],
        precision: SourcePrecision::Float(16),
        channels: 1,
        pixels: values
            .map(|bits| [engine_core::half::f16_bits_to_f32(bits), 0.0, 0.0, 1.0])
            .to_vec(),
    };
    let product = cook(
        request(Input::Float(&float), TextureRole::Height),
        &options(),
        &mut Never,
        &mut Rows::default(),
    )
    .unwrap();
    verify(&product);
    assert_eq!(
        file(&product, 0).level_bytes(0).unwrap(),
        values
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>()
    );

    let values = [100_000.0f32, -2.4, 1.0, 1.0];
    let hdr = FloatImage {
        size: [4, 4],
        precision: SourcePrecision::Float(32),
        channels: 3,
        pixels: vec![values; 16],
    };
    let req = request(Input::Float(&hdr), TextureRole::EnvironmentHdr);
    let product = cook(req, &options(), &mut Never, &mut Rows::default()).unwrap();
    verify(&product);
    assert_eq!(
        product.texture.fallback.encoding.payload,
        F::Rgba32Float.vk_format()
    );
    assert!(product.texture.signed_hdr);
    assert_eq!(
        &file(&product, 0).level_bytes(0).unwrap()[..16],
        values
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    assert!(product.texture.environment_sh.unwrap()[0][1] < 0.0);
    let hdr = FloatImage {
        pixels: vec![[8.0, -0.12, 4.0, 1.0]; 16],
        ..hdr
    };
    let req = request(Input::Float(&hdr), TextureRole::EnvironmentHdr);
    let opt = Options {
        targets: vec![Target::Apple, Target::Bc, Target::Etc2],
        ..options()
    };
    let product = cook(
        req,
        &opt,
        &mut Fake::new(FakeMode::Good),
        &mut Rows::default(),
    )
    .unwrap();
    verify(&product);
    assert_eq!(product.texture.preferred.len(), 1);
    assert_eq!(
        product.texture.preferred[0].encoding.payload,
        F::Bc6hRgbFloat.vk_format()
    );
    assert_eq!(
        product.texture.fallback.encoding.payload,
        F::Rgba16Float.vk_format()
    );
}

#[test]
fn nonfinite_float_and_incorrect_half_precision_fail_before_filtering() {
    for value in [f32::INFINITY, f32::NAN, 65505.0, 0.3, f32::from_bits(1)] {
        let float = FloatImage {
            size: [1, 1],
            precision: SourcePrecision::Float(16),
            channels: 1,
            pixels: vec![[value, 0.0, 0.0, 1.0]],
        };
        assert_eq!(
            cook(
                request(Input::Float(&float), TextureRole::Height),
                &options(),
                &mut Never,
                &mut Rows::default()
            )
            .unwrap_err()
            .kind,
            Fault::Source
        );
    }
    let gray_alpha = Ldr::new(png(
        [1, 1],
        png::ColorType::GrayscaleAlpha,
        png::BitDepth::Eight,
        |_| {},
        &[110, 45],
    ));
    assert_eq!(gray_alpha.decoded.format, GltfDecodedImageFormat::R8G8);
    let req = Request {
        alpha: AlphaMode::Blend,
        ..gray_alpha.req(TextureRole::BaseColor)
    };
    let product = cook(req, &options(), &mut Never, &mut Rows::default()).unwrap();
    assert_eq!(
        file(&product, 0).level_bytes(0).unwrap(),
        &[110, 110, 110, 45]
    );
    for role in [
        TextureRole::Normal,
        TextureRole::MetallicRoughness,
        TextureRole::Orm,
        TextureRole::EnvironmentHdr,
    ] {
        assert_eq!(
            cook(
                gray_alpha.req(role),
                &options(),
                &mut Never,
                &mut Rows::default()
            )
            .unwrap_err()
            .kind,
            Fault::Source
        );
    }
}

#[test]
fn bad_reference_or_payload_never_publishes_preferred_bytes() {
    let image = rgba([8, 4], [240, 90, 120, 255]);
    let req = image.req(TextureRole::BaseColor);
    let opt = Options {
        targets: vec![Target::Bc],
        ..options()
    };
    for (mode, fault) in [
        (FakeMode::BadLength, "InvalidOutput"),
        (FakeMode::BadCount, "InvalidOutput"),
        (FakeMode::Nan, "InvalidOutput"),
        (FakeMode::OutOfRange, "InvalidOutput"),
        (FakeMode::WrongColor, "Quality"),
    ] {
        let mut audit = Rows::default();
        let product = cook(req, &opt, &mut Fake::new(mode), &mut audit).unwrap();
        assert!(product.texture.preferred.is_empty());
        verify(&product);
        assert!(audit.has("reject", &[("fault", fault)]));
        let opt = Options {
            force: Some(F::Bc7RgbaUnormSrgb),
            ..opt.clone()
        };
        let error = cook(req, &opt, &mut Fake::new(mode), &mut Rows::default()).unwrap_err();
        assert_eq!(error.kind, Fault::RequiredFormat);
        assert!(error.detail.contains(fault), "{error:?}");
    }
}

#[test]
fn decoded_alpha_can_reject_an_otherwise_compatible_mask_encoding() {
    let mut values = [190, 210, 230, 255].repeat(16 * 8);
    values
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .take(64)
        .for_each(|p| p[3] = 0);
    let image = Ldr::new(png(
        [16, 8],
        png::ColorType::Rgba,
        png::BitDepth::Eight,
        |_| {},
        &values,
    ));
    let req = Request {
        alpha: AlphaMode::Mask(0.4),
        alpha_factor: 0.8,
        ..image.req(TextureRole::BaseColor)
    };
    let opt = Options {
        targets: vec![Target::Etc2],
        ..options()
    };
    let mut encoder = Fake::new(FakeMode::PoorAlpha);
    let mut audit = Rows::default();
    let product = cook(req, &opt, &mut encoder, &mut audit).unwrap();
    assert!(product.texture.preferred.is_empty());
    assert!(
        encoder
            .calls
            .iter()
            .all(|&(f, _, _)| f == F::Etc2Rgba8UnormSrgb)
    );
    assert!(audit.has(
        "metric",
        &[("name", "alpha_coverage_error"), ("pass", "false")]
    ));
}

#[test]
fn quality_escalates_before_abandoning_a_format() {
    let image = rgba([8, 4], [250, 200, 150, 255]);
    let opt = Options {
        targets: vec![Target::Bc],
        quality: Quality::Preview,
        ..options()
    };
    let mut encoder = Fake::new(FakeMode::PreviewDistortion);
    let product = cook(
        image.req(TextureRole::BaseColor),
        &opt,
        &mut encoder,
        &mut Rows::default(),
    )
    .unwrap();
    assert_eq!(product.texture.preferred.len(), 1);
    assert_eq!(encoder.calls[0].2, Quality::Preview);
    assert_eq!(encoder.calls[1].2, Quality::Balanced);
}

#[test]
fn missing_and_timeout_disable_further_calls_and_hard_failures_propagate() {
    let image = rgba([8, 4], [150, 50, 200, 255]);
    let req = image.req(TextureRole::BaseColor);
    let opt = Options {
        targets: vec![Target::Apple, Target::Bc, Target::Etc2],
        ..options()
    };
    for mode in [FakeMode::Missing, FakeMode::Timeout] {
        let mut encoder = Fake::new(mode);
        let mut audit = Rows::default();
        let product = cook(req, &opt, &mut encoder, &mut audit).unwrap();
        assert!(product.texture.preferred.is_empty());
        assert_eq!(encoder.calls.len(), 1);
        assert!(audit.has(
            "accept",
            &[("fallback_reason", "tool_unavailable_or_timed_out")]
        ));
    }
    let mut encoder = Fake::new(FakeMode::HardLimit);
    assert_eq!(
        cook(req, &opt, &mut encoder, &mut Rows::default())
            .unwrap_err()
            .kind,
        Fault::Limit
    );
    assert_eq!(encoder.calls.len(), 1);

    struct FailedAudit(Cell<usize>);
    impl Audit for FailedAudit {
        fn record(&mut self, event: &'static str, _: &[(&str, &str)]) -> Outcome<()> {
            if event == "level" {
                self.0.set(self.0.get() + 1);
                return Err(fail(Fault::Quality, "audit failed"));
            }
            Ok(())
        }
    }
    let mut audit = FailedAudit(Cell::new(0));
    let error = cook(req, &opt, &mut Never, &mut audit).unwrap_err();
    assert_eq!(error.detail, "audit failed");
    assert_eq!(audit.0.get(), 1);
}

#[test]
fn tiny_budgets_and_variant_identifier_overflow_fail_closed() {
    let image = rgba([8, 4], [120, 100, 80, 255]);
    let req = image.req(TextureRole::BaseColor);
    for opt in [
        Options {
            work_bytes: 1,
            ..options()
        },
        Options {
            resident_bytes: 3,
            ..options()
        },
        Options {
            tail_bytes: 3,
            ..options()
        },
        Options {
            output_bytes: 64,
            ..options()
        },
    ] {
        assert_eq!(
            cook(req, &opt, &mut Never, &mut Rows::default())
                .unwrap_err()
                .kind,
            Fault::Limit
        );
    }
    let opt = Options {
        targets: vec![Target::Bc],
        ..options()
    };
    let req = Request {
        first_variant: u32::MAX,
        ..req
    };
    let error = cook(
        req,
        &opt,
        &mut Fake::new(FakeMode::Good),
        &mut Rows::default(),
    )
    .unwrap_err();
    assert_eq!(error.kind, Fault::Limit);
}

// Same minimal grayscale fixture used by the glTF discovery tests.
const GRAY_JPEG: &[u8] = &[
    0xff, 0xd8, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0xff, 0xc0, 0x00, 0x0b, 0x08, 0x00, 0x01, 0x00, 0x02,
    0x01, 0x01, 0x11, 0x00, 0xff, 0xc4, 0x00, 0x26, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x01, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xda, 0x00, 0x08,
    0x01, 0x01, 0x00, 0x00, 0x3f, 0x00, 0x3f, 0xff, 0xd9,
];

#[test]
fn jpeg_icc_segment_lengths_and_unknown_png_icc_are_admitted_explicitly() {
    let jpeg = Ldr::new(GRAY_JPEG.to_vec());
    let plain = cook(
        jpeg.req(TextureRole::BaseColor),
        &options(),
        &mut Never,
        &mut Rows::default(),
    )
    .unwrap();
    verify(&plain);
    let with_icc = |count| {
        let mut out = GRAY_JPEG[..2].to_vec();
        out.extend([0xff, 0xe2, 0x00, 0x12]);
        out.extend(b"ICC_PROFILE\0");
        out.extend([1, count, 5, 6]);
        out.extend(&GRAY_JPEG[2..]);
        out
    };
    let tagged = with_icc(1);
    let req = request(
        Input::Ldr {
            bytes: &tagged,
            info: jpeg.info,
            decoded: &jpeg.decoded,
        },
        TextureRole::BaseColor,
    );
    assert_eq!(
        cook(req, &options(), &mut Never, &mut Rows::default())
            .unwrap_err()
            .kind,
        Fault::Profile
    );
    let opt = options();
    assert!(
        cook(
            Request {
                color: ColorSpace::Srgb,
                ..req
            },
            &opt,
            &mut Never,
            &mut Rows::default()
        )
        .is_ok()
    );
    let broken = with_icc(2);
    let req = request(
        Input::Ldr {
            bytes: &broken,
            info: jpeg.info,
            decoded: &jpeg.decoded,
        },
        TextureRole::BaseColor,
    );
    assert_eq!(
        cook(req, &options(), &mut Never, &mut Rows::default())
            .unwrap_err()
            .kind,
        Fault::Source
    );

    let image = rgba([1, 1], [10, 100, 200, 255]);
    let tagged = png(
        [1, 1],
        png::ColorType::Rgba,
        png::BitDepth::Eight,
        |writer| {
            writer
                .write_chunk(png::chunk::ChunkType(*b"iCCP"), b"Display P3\0\x00unknown")
                .unwrap();
        },
        &[10, 100, 200, 255],
    );
    let req = request(
        Input::Ldr {
            bytes: &tagged,
            info: image.info,
            decoded: &image.decoded,
        },
        TextureRole::BaseColor,
    );
    assert_eq!(
        cook(req, &options(), &mut Never, &mut Rows::default())
            .unwrap_err()
            .kind,
        Fault::Profile
    );
    assert!(
        cook(
            Request {
                color: ColorSpace::DisplayP3,
                ..req
            },
            &opt,
            &mut Never,
            &mut Rows::default()
        )
        .is_ok()
    );
    let truncated = &tagged[..tagged.len() - 8];
    let req = request(
        Input::Ldr {
            bytes: truncated,
            info: image.info,
            decoded: &image.decoded,
        },
        TextureRole::BaseColor,
    );
    assert_eq!(
        cook(req, &options(), &mut Never, &mut Rows::default())
            .unwrap_err()
            .kind,
        Fault::Source
    );
}

#[test]
fn tight_raw_tail_preserves_exact_png16_chain() {
    let codes: Vec<u16> = (0..375).map(|n| (n * 173) as u16).collect();
    let input = codes
        .iter()
        .flat_map(|n| n.to_be_bytes())
        .collect::<Vec<_>>();
    let image = Ldr::new(png(
        [25, 15],
        png::ColorType::Grayscale,
        png::BitDepth::Sixteen,
        |_| {},
        &input,
    ));
    let req = image.req(TextureRole::Height);
    let baseline = cook(req, &options(), &mut Never, &mut Rows::default()).unwrap();
    assert_eq!(baseline.texture.fallback.tail_base, 0);
    let raw = file(&baseline, 0);
    assert_eq!(
        raw.metadata()
            .levels()
            .iter()
            .map(|mip| mip.layout.bytes)
            .collect::<Vec<_>>(),
        [750, 168, 36, 6, 2]
    );
    assert_eq!(baseline.blobs[0].len(), 1226);
    assert_eq!(
        raw.level_bytes(0).unwrap(),
        codes
            .iter()
            .flat_map(|n| n.to_le_bytes())
            .collect::<Vec<_>>()
    );
    for (tail_bytes, index) in [(44, 2), (16, 3), (8, 3), (7, 4), (2, 4)] {
        let mut rows = Rows::default();
        let result = cook(
            req,
            &Options {
                tail_bytes,
                ..options()
            },
            &mut Never,
            &mut rows,
        )
        .unwrap();
        assert_eq!(result.texture.fallback.base_dimensions, [25, 15]);
        assert_eq!(result.texture.fallback.tail_base, index);
        assert_eq!(result.blobs, baseline.blobs);
        assert_eq!(
            rows.0
                .iter()
                .filter(|(event, _)| *event == "attempt")
                .count(),
            1
        );
    }
    for (tail_bytes, resident_bytes) in [(1, u64::MAX), (16, 961)] {
        let error = cook(
            req,
            &Options {
                tail_bytes,
                resident_bytes,
                ..options()
            },
            &mut Never,
            &mut Rows::default(),
        )
        .unwrap_err();
        assert_eq!(error.kind, Fault::Limit);
    }
}

#[test]
fn tight_compressed_tail_reuses_selected_aligned_base() {
    let image = rgba([256, 256], [191; 4]);
    let req = image.req(TextureRole::AlphaMask);
    let opt = Options {
        targets: vec![Target::Apple],
        force: Some(F::Astc4x4Unorm),
        ..options()
    };
    let baseline = cook(
        req,
        &opt,
        &mut Fake::new(FakeMode::Good),
        &mut Rows::default(),
    )
    .unwrap();
    for (tail_bytes, index, expected_tail) in [
        (21_872, 1, 21_872),
        (21_871, 2, 5_488),
        (21_845, 2, 5_488),
        (5_488, 2, 5_488),
        (5_487, 3, 1_392),
        (48, 6, 48),
    ] {
        let mut encode = Fake::new(FakeMode::Good);
        let mut rows = Rows::default();
        let result = cook(
            req,
            &Options {
                tail_bytes,
                ..opt.clone()
            },
            &mut encode,
            &mut rows,
        )
        .unwrap();
        assert_eq!(result.texture.fallback.base_dimensions, [256, 256]);
        let preferred = &result.texture.preferred[0];
        assert_eq!(preferred.base_dimensions, [256, 256]);
        assert_eq!(preferred.tail_base, index);
        assert_eq!(result.blobs, baseline.blobs);
        let raw = file(&result, 1);
        if tail_bytes == 21_845 {
            assert_eq!(result.texture.fallback.tail_base, 1);
            assert_eq!(
                raw.metadata().levels()[1..]
                    .iter()
                    .map(|mip| mip.layout.bytes)
                    .sum::<u64>(),
                21_845
            );
        }
        let file = file(&result, 0);
        assert_eq!(
            file.metadata().levels()[index as usize..]
                .iter()
                .map(|mip| mip.layout.bytes)
                .sum::<u64>(),
            expected_tail
        );
        assert_eq!(
            file.metadata()
                .levels()
                .iter()
                .map(|mip| mip.layout.bytes)
                .sum::<u64>(),
            87_408
        );
        assert_eq!(encode.calls.len(), 9);
        assert_eq!(
            rows.0
                .iter()
                .filter(|(event, _)| *event == "attempt")
                .count(),
            2
        );
    }
}

#[derive(Default)]
struct WorkRecorder {
    calls: Vec<(F, Extent, u64)>,
}

impl Encoder for WorkRecorder {
    fn encode(&mut self, level: Level<'_>, audit: &mut dyn Audit) -> Outcome<Encoded> {
        self.calls
            .push((level.format, level.size, level.work_bytes));
        Fake::new(FakeMode::Good).encode(level, audit)
    }
}

#[test]
fn retained_raw_and_preferred_capacities_reduce_every_encoder_allowance() {
    let image = rgba([256, 256], [191; 4]);
    let req = image.req(TextureRole::AlphaMask);
    let options = Options {
        targets: vec![Target::Apple, Target::Bc],
        work_bytes: 4_194_304,
        ..options()
    };
    let mut encoder = WorkRecorder::default();
    let product = cook(req, &options, &mut encoder, &mut Rows::default()).unwrap();
    assert_eq!(product.blobs.len(), 3);
    assert_eq!(product.blobs[2].capacity(), 87_724);
    assert_eq!(product.blobs[0].capacity(), 87_760);
    assert_eq!(encoder.calls[0].2, 2_795_860);
    assert_eq!(encoder.calls[9].2, 2_708_100);
    for (index, chain) in encoder.calls.as_chunks::<9>().0.iter().enumerate() {
        let raw = product.blobs[2].capacity() as u64;
        let previous = if index == 0 {
            0
        } else {
            product.blobs[0].capacity() as u64
        };
        let mut blocks = 0;
        for (level, &(format, size, available)) in chain.iter().enumerate() {
            let pixels = u64::from(size[0]) * u64::from(size[1]);
            let current = if level == 0 { 0 } else { pixels * 16 };
            assert_eq!(
                available,
                options.work_bytes
                    - raw
                    - previous
                    - 256 * 256 * 16
                    - current
                    - pixels * 4
                    - blocks
            );
            blocks += format.block_layout(size[0], size[1]).unwrap().bytes;
        }
    }
}

#[test]
fn tail_budget_stops_at_the_last_legal_base_and_preserves_independent_limits() {
    let mut opt = options();
    let astc4 = layout::aligned([256, 256], F::Astc4x4Unorm, opt.quality).unwrap();
    opt.tail_bytes = 47;
    let error = layout::footprint(F::Astc4x4Unorm, astc4, &opt, u64::MAX)
        .err()
        .unwrap();
    assert_eq!(error.kind, Fault::Limit);
    assert!(error.detail.contains("tail byte"));
    opt.tail_bytes = 200;
    let astc5 = layout::aligned([25, 15], F::Astc5x5Unorm, opt.quality).unwrap();
    let error = layout::footprint(F::Astc5x5Unorm, astc5, &opt, u64::MAX)
        .err()
        .unwrap();
    assert_eq!(error.kind, Fault::Limit);
    let invalid = Shape { tail: 1, ..astc5 };
    let error = layout::footprint(F::Astc5x5Unorm, invalid, &opt, u64::MAX)
        .err()
        .unwrap();
    assert_eq!(error.kind, Fault::Unsupported);

    opt.tail_bytes = 1;
    let shape = Shape {
        base: [1, 257],
        tail: layout::desired_tail([1, 257]),
    };
    let (resolved, footprint) = layout::footprint(F::R8Unorm, shape, &opt, u64::MAX).unwrap();
    assert_eq!(
        (resolved.base, resolved.tail, footprint.tail),
        ([1, 257], 8, 1)
    );
    let one = Shape {
        base: [1, 1],
        tail: 0,
    };
    assert_eq!(
        layout::footprint(F::R8Unorm, one, &opt, u64::MAX)
            .unwrap()
            .0,
        one
    );
    let error = layout::footprint(F::R8Unorm, shape, &opt, footprint.blob - 1)
        .err()
        .unwrap();
    assert!(error.detail.contains("output byte"));
}

struct EndWork {
    required: u64,
    recorder: WorkRecorder,
    estimates: Cell<usize>,
}

impl Encoder for EndWork {
    fn required_work(
        &self,
        format: F,
        [w, h]: Extent,
        _kind: PixelKind,
        _ktx: ktx2::Limits,
    ) -> Outcome<u64> {
        self.estimates.set(self.estimates.get() + 1);
        Ok(if [w, h] == [1, 1] {
            self.required
        } else {
            format.block_layout(w, h).unwrap().bytes + 16 * u64::from(w) * u64::from(h)
        })
    }

    fn encode(&mut self, level: Level<'_>, audit: &mut dyn Audit) -> Outcome<Encoded> {
        self.recorder.encode(level, audit)
    }
}

#[test]
fn impossible_last_converter_level_skips_entire_candidate_before_encoder_or_level_audit() {
    let image = rgba([16, 16], [191; 4]);
    let req = image.req(TextureRole::AlphaMask);
    let opt = Options {
        targets: vec![Target::Apple, Target::Bc],
        ..options()
    };
    let mut encoder = EndWork {
        required: u64::MAX,
        recorder: WorkRecorder::default(),
        estimates: Cell::new(0),
    };
    let mut rows = Rows::default();
    let product = cook(req, &opt, &mut encoder, &mut rows).unwrap();
    assert!(product.texture.preferred.is_empty());
    assert!(rows.has(
        "accept",
        &[("fallback_reason", "no_preferred_chain_passed")]
    ));
    assert!(encoder.estimates.get() > 5);
    assert!(encoder.recorder.calls.is_empty());
    assert!(!rows.has("level", &[]));

    let forced = Options {
        force: Some(F::Astc4x4Unorm),
        ..opt
    };
    let mut rows = Rows::default();
    let error = cook(req, &forced, &mut encoder, &mut rows).unwrap_err();
    assert_eq!(error.kind, Fault::RequiredFormat);
    assert!(error.detail.contains("encoder requires"));
    assert!(encoder.recorder.calls.is_empty());
    assert!(!rows.has("level", &[]));

    let impossible_raw = Options {
        work_bytes: 4_096,
        ..forced
    };
    let error = cook(req, &impossible_raw, &mut encoder, &mut Rows::default()).unwrap_err();
    assert_eq!(error.kind, Fault::Limit);
}

#[test]
fn converter_admission_accepts_exact_fit_and_checks_retained_underflow() {
    let image = rgba([16, 16], [191; 4]);
    let req = image.req(TextureRole::AlphaMask);
    let opt = Options {
        work_bytes: 32_768,
        output_bytes: 6_000,
        ..options()
    };
    let mut rows = Rows::default();
    let source = samples::source(req, &opt, &mut rows).unwrap();
    let mask = Coverage::new(req, &source.pixels);
    let session = Session {
        req,
        opt: &opt,
        source: &source,
        mask: mask.as_ref(),
    };
    let format = F::Astc4x4Unorm;
    let shape = layout::aligned([16, 16], format, opt.quality).unwrap();
    let encoding = layout::compressed(format, req.role);
    // Emulate prior textures already deducted by the caller and a live raw blob.
    let trial = session.trial(shape, encoding, 700).unwrap();
    let exact = trial.work_bytes - 4_096 - 16 - 4 - (256 + 64 + 16 + 16);
    let encoder = EndWork {
        required: exact,
        recorder: WorkRecorder::default(),
        estimates: Cell::new(0),
    };
    trial.preflight_encoder(&encoder).unwrap();
    assert_eq!(encoder.estimates.get(), 5);
    let over = EndWork {
        required: exact + 1,
        ..encoder
    };
    let error = trial.preflight_encoder(&over).unwrap_err();
    assert_eq!(error.kind, Fault::Limit);
    assert!(error.detail.starts_with("level 4"));
    assert!(
        session
            .trial(shape, encoding, 6_001)
            .err()
            .unwrap()
            .detail
            .contains("output allowance")
    );
    assert!(
        session
            .trial(shape, encoding, 32_769)
            .err()
            .unwrap()
            .detail
            .contains("work allowance")
    );
}

struct FailedApple {
    recorder: WorkRecorder,
    extra: usize,
}

impl Encoder for FailedApple {
    fn encode(&mut self, level: Level<'_>, audit: &mut dyn Audit) -> Outcome<Encoded> {
        let mut result = self.recorder.encode(level, audit)?;
        if matches!(
            level.format,
            F::Astc4x4Unorm | F::Astc5x5Unorm | F::Astc6x6Unorm | F::Astc8x8Unorm
        ) {
            result.blocks.reserve_exact(self.extra);
        }
        Ok(result)
    }
}

#[test]
fn rejected_overallocated_blocks_leave_no_retained_storage_for_next_family() {
    let image = rgba([256, 256], [191; 4]);
    let req = image.req(TextureRole::AlphaMask);
    let options = Options {
        targets: vec![Target::Apple, Target::Bc],
        work_bytes: 4_194_304 - 8_192,
        ..options()
    };
    let mut rows = Rows::default();
    let mut encoder = FailedApple {
        recorder: WorkRecorder::default(),
        extra: 1,
    };
    let product = cook(req, &options, &mut encoder, &mut rows).unwrap();
    assert_eq!(product.texture.preferred.len(), 1);
    assert!(rows.has("reject", &[("target", "apple"), ("fault", "InvalidOutput")]));
    let bc = encoder
        .recorder
        .calls
        .iter()
        .find(|(format, _, _)| *format == F::Bc4RUnorm)
        .unwrap();
    assert_eq!((bc.1, bc.2), ([256, 256], 2_795_860 - 8_192));

    let mut encoder = FailedApple {
        recorder: WorkRecorder::default(),
        extra: 3_000_000,
    };
    let error = cook(req, &options, &mut encoder, &mut Rows::default()).unwrap_err();
    assert_eq!(error.kind, Fault::Limit);
    assert_eq!(encoder.recorder.calls.len(), 1);
}

#[test]
fn hdr_encoder_allowance_charges_retained_raw_without_rgba_staging() {
    let image = FloatImage {
        size: [8, 8],
        precision: SourcePrecision::Float(32),
        channels: 3,
        pixels: vec![[2.0, 0.5, 0.25, 1.0]; 64],
    };
    let req = request(Input::Float(&image), TextureRole::EnvironmentHdr);
    let opt = Options {
        targets: vec![Target::Apple],
        ..options()
    };
    let mut encoder = WorkRecorder::default();
    let product = cook(req, &opt, &mut encoder, &mut Rows::default()).unwrap();
    let raw = product.blobs.last().unwrap().capacity() as u64;
    assert_eq!(product.texture.preferred.len(), 1);
    let mut blocks = 0;
    for (level, &(format, size, available)) in encoder.calls.iter().enumerate() {
        let pixels = u64::from(size[0]) * u64::from(size[1]);
        let current = if level == 0 { 0 } else { pixels * 16 };
        assert_eq!(available, opt.work_bytes - raw - 64 * 16 - current - blocks);
        blocks += format.block_layout(size[0], size[1]).unwrap().bytes;
    }
}

#[derive(Clone, Copy)]
enum Injection {
    Pressure(crate::contract::ChildStage),
    Failure(Fault),
    BadStorage,
}

#[derive(Default)]
struct PressureEncoder {
    calls: Vec<(F, Extent, Quality, bool)>,
    injected: std::collections::VecDeque<(usize, Injection)>,
}

impl PressureEncoder {
    fn new(injected: impl IntoIterator<Item = (usize, Injection)>) -> Self {
        Self {
            calls: vec![],
            injected: injected.into_iter().collect(),
        }
    }
}

impl Encoder for PressureEncoder {
    fn encode(&mut self, level: Level<'_>, audit: &mut dyn Audit) -> Outcome<Encoded> {
        self.calls.push((
            level.format,
            level.size,
            level.quality,
            matches!(level.pixels, Pixels::Float(_)),
        ));
        let injection = self
            .injected
            .front()
            .copied()
            .filter(|(call, _)| *call == self.calls.len());
        if let Some((_, injection)) = injection {
            self.injected.pop_front();
            return match injection {
                Injection::Pressure(stage) => Err(fail(
                    Fault::ChildFootprint(ChildFootprint {
                        stage,
                        size: level.size,
                        allowance: 700,
                        sampled: 701,
                    }),
                    format!(
                        "{}: sampled child footprint 701 B exceeds 700 B allowance",
                        stage.name()
                    ),
                )),
                Injection::Failure(fault) => Err(fail(
                    fault,
                    "sampled child footprint 701 B exceeds 700 B allowance",
                )),
                Injection::BadStorage => Fake::new(FakeMode::WrongColor).encode(level, audit),
            };
        }
        Fake::new(FakeMode::Good).encode(level, audit)
    }
}

use crate::contract::ChildStage::{Decode as ChildDecode, Encode as ChildEncode};

#[test]
fn first_decode_pressure_preserves_accepted_family_and_bounds_later_families_and_textures() {
    let image = rgba([64, 64], [191; 4]);
    let req = image.req(TextureRole::AlphaMask);
    let opt = Options {
        targets: vec![Target::Bc, Target::Apple, Target::Etc2],
        ..options()
    };
    let baseline = cook(
        req,
        &opt,
        &mut Fake::new(FakeMode::Good),
        &mut Rows::default(),
    )
    .unwrap();
    let mut pressure = Pressure::default();
    let mut encoder = PressureEncoder::new([(8, Injection::Pressure(ChildDecode))]);
    let mut rows = Rows::default();
    let product = super::cook(req, &opt, &mut encoder, &mut rows, &mut pressure).unwrap();
    verify(&product);
    assert_eq!(product.texture.target_dimensions, [64, 64]);
    assert_eq!(
        product
            .texture
            .preferred
            .iter()
            .map(|variant| variant.base_dimensions)
            .collect::<Vec<_>>(),
        [[64, 64], [32, 32], [32, 32]]
    );
    assert_eq!(product.blobs[0], baseline.blobs[0]);
    assert_eq!(product.blobs.last(), baseline.blobs.last());
    assert_eq!(
        &encoder.calls[7..9],
        &[
            (F::Astc4x4Unorm, [64, 64], Quality::Balanced, false),
            (F::Astc4x4Unorm, [32, 32], Quality::Balanced, false),
        ]
    );
    assert_eq!(encoder.calls.len(), 7 + 1 + 6 + 6);
    assert!(rows.has(
        "pressure",
        &[
            ("decision", "retry_accepted"),
            ("cause", "decode"),
            ("sampled_bytes", "701"),
            ("allowance_bytes", "700")
        ]
    ));
    assert!(rows.has(
        "pressure",
        &[("family", "etc2"), ("decision", "search_below_ceiling")]
    ));
    assert!(rows.has(
        "pressure",
        &[("family", "raw"), ("decision", "mandatory_device_fallback")]
    ));
    let calls = encoder.calls.len();
    let again = super::cook(req, &opt, &mut encoder, &mut Rows::default(), &mut pressure).unwrap();
    assert!(
        encoder.calls[calls..]
            .iter()
            .all(|(_, size, _, _)| layout::edge(*size) <= 32)
    );
    assert_eq!(again.texture.fallback.base_dimensions, [64, 64]);
    assert_eq!(again.blobs.last(), baseline.blobs.last());
}

#[test]
fn late_pressure_skips_retry_and_subsequent_pressure_closes_only_native_search() {
    let image = rgba([32, 32], [191; 4]);
    let req = image.req(TextureRole::AlphaMask);
    let opt = Options {
        targets: vec![Target::Apple, Target::Bc],
        ..options()
    };
    let mut pressure = Pressure::default();
    let mut encoder = PressureEncoder::new([
        (2, Injection::Pressure(ChildEncode)),
        (7, Injection::Pressure(ChildEncode)),
    ]);
    let mut rows = Rows::default();
    let first = super::cook(req, &opt, &mut encoder, &mut rows, &mut pressure).unwrap();
    assert_eq!(first.texture.preferred.len(), 1);
    assert_eq!(first.texture.preferred[0].base_dimensions, [8, 8]);
    assert_eq!(encoder.calls.len(), 2 + 4);
    assert!(rows.has(
        "pressure",
        &[
            ("decision", "skip_later_mip"),
            ("failed_level", "1"),
            ("max_native_edge", "8")
        ]
    ));
    assert!(!rows.has("pressure", &[("decision", "retry")]));
    let second = super::cook(req, &opt, &mut encoder, &mut rows, &mut pressure).unwrap();
    assert!(second.texture.preferred.is_empty());
    assert_eq!(encoder.calls.len(), 7);
    assert!(rows.has("pressure", &[("decision", "close_after_repeated_pressure")]));
    assert!(rows.has("pressure", &[("decision", "skip_closed"), ("family", "bc")]));
    let third = super::cook(req, &opt, &mut encoder, &mut rows, &mut pressure).unwrap();
    assert_eq!(third.blobs, second.blobs);
    assert_eq!(first.blobs.last(), second.blobs.last());
    assert_eq!(encoder.calls.len(), 7);
    assert!(rows.has(
        "accept",
        &[("fallback_reason", "converter_child_footprint")]
    ));
}

#[test]
fn pressured_retry_closes_search_and_tool_failures_keep_their_existing_behavior() {
    let image = rgba([32, 32], [191; 4]);
    let req = image.req(TextureRole::AlphaMask);
    let opt = Options {
        targets: vec![Target::Apple, Target::Bc],
        ..options()
    };
    for (injection, reason) in [
        (
            Injection::Pressure(ChildDecode),
            "converter_child_footprint",
        ),
        (
            Injection::Failure(Fault::Timeout),
            "tool_unavailable_or_timed_out",
        ),
        (
            Injection::Failure(Fault::MissingTool),
            "tool_unavailable_or_timed_out",
        ),
    ] {
        let mut encoder =
            PressureEncoder::new([(1, Injection::Pressure(ChildEncode)), (2, injection)]);
        let mut rows = Rows::default();
        let product = cook(req, &opt, &mut encoder, &mut rows).unwrap();
        assert_eq!(encoder.calls.len(), 2);
        assert!(product.texture.preferred.is_empty());
        assert_eq!(product.texture.fallback.base_dimensions, [32, 32]);
        assert!(rows.has("accept", &[("fallback_reason", reason)]));
        assert_eq!(
            rows.has("pressure", &[("decision", "close_after_retry_pressure")]),
            matches!(injection, Injection::Pressure(_))
        );
    }
}

#[test]
fn forced_pressure_and_other_hard_failures_remain_terminal() {
    let image = rgba([32, 32], [191; 4]);
    let req = image.req(TextureRole::AlphaMask);
    let opt = Options {
        targets: vec![Target::Apple],
        ..options()
    };
    let forced = Options {
        force: Some(F::Astc4x4Unorm),
        ..opt.clone()
    };
    let mut encoder = PressureEncoder::new([(1, Injection::Pressure(ChildDecode))]);
    let mut rows = Rows::default();
    let error = cook(req, &forced, &mut encoder, &mut rows).unwrap_err();
    assert_eq!(error.kind, Fault::RequiredFormat);
    assert!(
        error.detail.contains("required vk 157")
            && error.detail.contains("level 0: decode")
            && error.detail.contains("701 B")
    );
    assert!(rows.has("pressure", &[("decision", "forced_refused")]));
    assert_eq!(encoder.calls.len(), 1);
    for fault in [Fault::Limit, Fault::Io, Fault::Source, Fault::Verify] {
        for fail_at in [1, 2] {
            let mut encoder = PressureEncoder::new(
                [
                    (1, Injection::Pressure(ChildEncode)),
                    (fail_at, Injection::Failure(fault)),
                ]
                .into_iter()
                .skip(usize::from(fail_at == 1)),
            );
            let mut rows = Rows::default();
            let error = cook(req, &opt, &mut encoder, &mut rows).unwrap_err();
            assert_eq!(error.kind, fault);
            assert_eq!(encoder.calls.len(), fail_at);
            if fail_at == 1 {
                assert!(!rows.has("pressure", &[]));
            }
            assert!(!rows.has("accept", &[]));
        }
    }

    struct FailPressureAudit;
    impl Audit for FailPressureAudit {
        fn record(&mut self, event: &'static str, _: &[(&str, &str)]) -> Outcome<()> {
            if event == "pressure" {
                return Err(fail(Fault::Io, "report failed"));
            }
            Ok(())
        }
    }
    let mut encoder = PressureEncoder::new([(1, Injection::Pressure(ChildEncode))]);
    assert_eq!(
        cook(req, &opt, &mut encoder, &mut FailPressureAudit)
            .unwrap_err()
            .kind,
        Fault::Io
    );
    assert_eq!(encoder.calls.len(), 1);
}

#[test]
fn pressure_retry_obeys_alignment_whitelist_and_quality() {
    let image = rgba([12, 12], [191; 4]);
    let opt = Options {
        targets: vec![Target::Apple],
        allowed: Some(vec![F::Astc4x4Unorm]),
        ..options()
    };
    let req = image.req(TextureRole::AlphaMask);
    let mut rows = Rows::default();
    let mut encoder = PressureEncoder::new([(1, Injection::Pressure(ChildEncode))]);
    assert!(
        cook(req, &opt, &mut encoder, &mut rows)
            .unwrap()
            .texture
            .preferred
            .is_empty()
    );
    assert_eq!(encoder.calls.len(), 1);
    assert!(rows.has(
        "pressure",
        &[("decision", "skip_alignment"), ("max_native_edge", "6")]
    ));

    let image = rgba([32, 32], [190, 123, 84, 255]);
    let req = image.req(TextureRole::BaseColor);
    let opt = Options {
        allowed: Some(vec![F::Astc4x4UnormSrgb]),
        ..opt
    };
    let mut encoder = PressureEncoder::new([
        (1, Injection::Pressure(ChildEncode)),
        (2, Injection::BadStorage),
    ]);
    let mut rows = Rows::default();
    assert!(
        cook(req, &opt, &mut encoder, &mut rows)
            .unwrap()
            .texture
            .preferred
            .is_empty()
    );
    assert_eq!(encoder.calls.len(), 2);
    assert!(rows.has("reject", &[("fault", "Quality")]));
    assert!(rows.has("pressure", &[("decision", "retry_rejected")]));

    let checker = [0, 0, 0, 255, 255, 255, 255, 255].repeat(32 * 16);
    let image = Ldr::new(png(
        [32, 32],
        png::ColorType::Rgba,
        png::BitDepth::Eight,
        |_| {},
        &checker,
    ));
    let mut encoder = PressureEncoder::new([(1, Injection::Pressure(ChildEncode))]);
    let mut rows = Rows::default();
    let product = cook(
        image.req(TextureRole::BaseColor),
        &opt,
        &mut encoder,
        &mut rows,
    )
    .unwrap();
    assert!(product.texture.preferred.is_empty());
    assert_eq!(encoder.calls.len(), 1);
    assert!(rows.has("reject", &[("fault", "Quality")]));
    assert!(rows.has("pressure", &[("decision", "retry_rejected")]));
}

#[test]
fn pressure_retry_cannot_restart_an_exhausted_or_duplicate_trial() {
    let image = rgba([32, 32], [191; 4]);
    let req = image.req(TextureRole::AlphaMask);
    let opt = options();
    let mut audit = Rows::default();
    let source = samples::source(req, &opt, &mut audit).unwrap();
    let session = Session {
        req,
        opt: &opt,
        source: &source,
        mask: None,
    };
    let encoding = layout::compressed(F::Astc4x4Unorm, req.role);
    let trial = session
        .trial(
            Shape {
                base: [32, 32],
                tail: 0,
            },
            encoding,
            0,
        )
        .unwrap();
    for (attempts, decision) in [(8, "skip_trial_limit"), (1, "skip_already_tried")] {
        let mut pressure = Pressure::default();
        let mut search = PreferredSearch {
            family: "apple",
            retained: 0,
            pressure: &mut pressure,
            attempts,
            tried: [(157, [16, 16], Quality::Balanced); TRIAL_LIMIT],
        };
        let error = fail(
            Fault::ChildFootprint(ChildFootprint {
                stage: ChildEncode,
                size: [32, 32],
                allowance: 700,
                sampled: 701,
            }),
            "sample above allowance",
        );
        let mut rows = Rows::default();
        let mut checked = CheckedAudit {
            audit: &mut rows,
            failed: false,
        };
        let result = session
            .recover_pressure(&trial, error, &mut search, &mut Never, &mut checked)
            .unwrap();
        assert!(result.pressure_affected && result.accepted.is_none());
        assert!(rows.has("pressure", &[("decision", decision)]));
    }
}

#[test]
fn hdr_pressure_preserves_original_sh_and_float_staging() {
    for (value, family, format) in [
        (-0.5, Target::Bc, F::Bc6hRgbFloat),
        (2.0, Target::Apple, F::Astc6x6Hdr),
    ] {
        let image = FloatImage {
            size: [48, 48],
            precision: SourcePrecision::Float(32),
            channels: 3,
            pixels: vec![[value, 0.5, 0.25, 1.0]; 48 * 48],
        };
        let req = request(Input::Float(&image), TextureRole::EnvironmentHdr);
        let opt = Options {
            targets: vec![family],
            allowed: Some(vec![format]),
            ..options()
        };
        let raw = cook(req, &options(), &mut Never, &mut Rows::default()).unwrap();
        let mut encoder = PressureEncoder::new([(1, Injection::Pressure(ChildDecode))]);
        let product = cook(req, &opt, &mut encoder, &mut Rows::default()).unwrap();
        assert_eq!(product.texture.environment_sh, raw.texture.environment_sh);
        assert_eq!(product.texture.signed_hdr, value < 0.0);
        assert_eq!(product.blobs.last(), raw.blobs.last());
        assert_eq!(product.texture.preferred[0].base_dimensions, [24, 24]);
        assert_eq!(
            encoder.calls[0],
            (format, [48, 48], Quality::Balanced, true)
        );
        assert_eq!(
            encoder.calls[1],
            (format, [24, 24], Quality::Balanced, true)
        );
    }
}

#[test]
fn anisotropic_pressure_retry_bounds_both_failed_axes() {
    let source = [2081, 1896];
    let format = F::Astc4x4Unorm;
    let quality = Quality::Preview;
    let failed = layout::aligned(source, format, quality).unwrap().base;
    assert_eq!(failed, [2048, 1792]);
    let edge = layout::edge(failed) / 2;
    let by_longest_edge = layout::aligned(layout::scale(source, edge), format, quality).unwrap();
    assert_eq!(by_longest_edge.base, [1024, 928]);
    let cap = retry_edge(source, failed, edge);
    assert_eq!(cap, 984);
    let retry = layout::aligned(layout::scale(source, cap), format, quality).unwrap();
    assert!(
        retry
            .base
            .into_iter()
            .zip(failed)
            .all(|(next, prior)| next <= prior / 2)
    );
    assert_eq!(retry_edge([4096; 2], [4096; 2], 2048), 2048);
}
