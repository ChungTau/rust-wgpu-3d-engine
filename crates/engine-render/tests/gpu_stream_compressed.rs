//! Native texture reference independent of the streaming renderer and compiler.

#[path = "../examples/cooked_streaming/fixture.rs"]
mod fixture;
#[path = "stream_texture_demand/vectors.rs"]
mod vectors;

use std::sync::{mpsc, Arc};
use std::time::Duration;

use engine_render::streaming::codec::{BlockLayout, GpuUnsupported, Sampling, TextureFormat as F};
use engine_render::streaming::ktx2::{self, PackedTexture};
use engine_render::streaming::manifest::{AssetManifest, Limits, VariantError};
use engine_render::streaming::{FileSource, Pack, PackLimits};
use engine_render::{GpuConfig, GpuContext, GpuError, TextureRegion, UploadQueue};
use wgpu::util::DeviceExt;

const WAIT: Duration = Duration::from_secs(10);
const SHADER: &str = r"
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var repeat_linear: sampler;
@group(0) @binding(2) var<storage, read> queries: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> pixels: array<vec4<f32>>;
@compute @workgroup_size(32)
fn sample(@builtin(global_invocation_id) thread: vec3<u32>) {
    if thread.x < arrayLength(&queries) {
        let q = queries[thread.x];
        if q.w == 0.0 {
            pixels[thread.x] = textureSampleLevel(image, repeat_linear, q.xy, q.z);
        } else {
            pixels[thread.x] = textureLoad(image, vec2<i32>(q.xy), i32(q.z));
        }
    }
}
";

fn optional() -> wgpu::Features {
    use wgpu::Features as W;
    W::TEXTURE_COMPRESSION_ASTC
        | W::TEXTURE_COMPRESSION_ASTC_HDR
        | W::TEXTURE_COMPRESSION_BC
        | W::TEXTURE_COMPRESSION_ETC2
        | W::FLOAT32_FILTERABLE
}

fn context(wanted: wgpu::Features) -> Option<GpuContext> {
    let config = GpuConfig::default();
    match GpuContext::new_headless_with_textures(&config, wanted) {
        Ok(context) => Some(context),
        Err(error @ GpuError::NoAdapter(_))
            if std::env::var_os("W3D_REQUIRE_GPU").as_deref() != Some("1".as_ref()) =>
        {
            eprintln!("UNAVAILABLE native texture sampling: {error}");
            None
        }
        Err(error) => panic!("native texture test device: {error}"),
    }
}

struct Mip<'a> {
    layout: BlockLayout,
    bytes: &'a [u8],
}

struct Probe {
    query: [f32; 4],
    rgba: [f32; 4],
    tolerance: f32,
}

fn texel(x: u32, y: u32, width: u32, height: u32, mip: usize) -> [f32; 4] {
    [
        (x as f32 + 0.5) / width as f32,
        (y as f32 + 0.5) / height as f32,
        mip as f32,
        0.0,
    ]
}

struct Sampler<'a> {
    context: &'a GpuContext,
    pipeline: wgpu::ComputePipeline,
    sampler: wgpu::Sampler,
}

impl<'a> Sampler<'a> {
    fn new(context: &'a GpuContext) -> Self {
        let device = context.device();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("native texture reference shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("native texture reference pipeline"),
            layout: None,
            module: &module,
            entry_point: Some("sample"),
            compilation_options: Default::default(),
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            context,
            pipeline,
            sampler,
        }
    }

    fn upload(&self, format: F, levels: &[Mip<'_>]) -> wgpu::Texture {
        let base = levels[0].layout;
        assert!(format.can_be_gpu_base(base.width, base.height));
        let device = self.context.device();
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("validated native mip chain"),
            size: wgpu::Extent3d {
                width: base.width,
                height: base.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: levels.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: format.wgpu_format().unwrap(),
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let mut sink = UploadQueue::new();
        let mut expected_bytes = 0;
        for (level, mip) in levels.iter().enumerate() {
            let layout = mip.layout;
            assert_eq!(mip.bytes.len() as u64, layout.bytes);
            expected_bytes += layout.bytes;
            sink.stage_texture(
                &texture,
                TextureRegion {
                    mip_level: level as u32,
                    x: 0,
                    y: 0,
                    width: layout.copy_width,
                    height: layout.copy_height,
                },
                layout.bytes_per_row,
                mip.bytes,
            );
        }
        let writes = sink.flush(self.context.queue());
        assert_eq!(writes.texture_writes, levels.len() as u32);
        assert_eq!(writes.bytes, expected_bytes);
        assert_eq!(writes.buffer_writes, 0);
        texture
    }

    fn check(&self, format: F, texture: &wgpu::Texture, probes: &[Probe]) {
        let device = self.context.device();
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let queries: Vec<_> = probes.iter().map(|point| point.query).collect();
        let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("reference sample positions"),
            contents: bytemuck::cast_slice(&queries),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let size = (probes.len() * std::mem::size_of::<[f32; 4]>()) as u64;
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sampled texture pixels"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sample reference readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("native sample inputs and output"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let mut commands =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = commands.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups((probes.len() as u32).div_ceil(32), 1, 1);
        }
        commands.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
        let submission_index = self.context.queue().submit([commands.finish()]);
        let slice = readback.slice(..);
        let (tx, rx) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |status| {
            tx.send(status).unwrap();
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index,
                timeout: Some(WAIT),
            })
            .unwrap();
        let errors = self.context.errors().take();
        assert!(
            errors.is_empty(),
            "{format:?} GPU validation errors: {errors:?}"
        );
        rx.recv_timeout(WAIT).unwrap().unwrap();
        let mapped = slice.get_mapped_range().unwrap();
        let pixels: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
        assert_eq!(probes.len(), pixels.len());
        for (probe, &actual) in probes.iter().zip(pixels) {
            for (actual_channel, reference) in actual.into_iter().zip(probe.rgba) {
                assert!(
                    (actual_channel - reference).abs() <= probe.tolerance,
                    "{format:?} at {:?}: expected {:?} ± {}, read {actual:?}",
                    probe.query,
                    probe.rgba,
                    probe.tolerance
                );
            }
        }
    }
}

fn format_probes(format: F, sampler: &Sampler<'_>) -> (usize, usize) {
    let (bw, bh) = format.block_dimensions();
    let (width, height) = (bw * 3, bh * 5);
    let levels = height.ilog2() + 1;
    let palette: Vec<_> = (0..4).map(|index| vectors::vector(format, index)).collect();
    let mut data = Vec::new();
    let mut probes = Vec::new();
    for level in 0..levels {
        let w = (width >> level).max(1);
        let h = (height >> level).max(1);
        let vector_at = |x, y| &palette[((level + x / bw + 3 * (y / bh)) % 4) as usize];
        let mut bytes = Vec::new();
        for by in 0..h.div_ceil(bh) {
            for bx in 0..w.div_ceil(bw) {
                bytes.extend(&vector_at(bx * bw, by * bh).bytes);
            }
        }
        data.push(bytes);
        for y in 0..h {
            for x in 0..w {
                let reference = vector_at(x, y);
                probes.push(Probe {
                    query: texel(x, y, w, h, level as usize),
                    rgba: reference.rgba,
                    tolerance: reference.tolerance,
                });
            }
        }
        // At the repeat seam a linear filter averages the first and last
        // logical texel, including when the latter is in a partial block.
        let corner = vector_at(w - 1, h - 1);
        for (axis, opposite) in [vector_at(0, h - 1), vector_at(w - 1, 0)]
            .into_iter()
            .enumerate()
        {
            let mut query = texel(w - 1, h - 1, w, h, level as usize);
            query[axis] = 1.0;
            probes.push(Probe {
                query,
                rgba: std::array::from_fn(|channel| {
                    (opposite.rgba[channel] + corner.rgba[channel]) * 0.5
                }),
                tolerance: opposite.tolerance.max(corner.tolerance),
            });
        }
    }
    let limits = ktx2::Limits::default();
    let data: Vec<_> = data.iter().map(Vec::as_slice).collect();
    let blob = ktx2::write(format, width, height, &data, limits).unwrap();
    let file = ktx2::File::parse(&blob, limits).unwrap();
    let mips: Vec<_> = file
        .metadata()
        .levels()
        .iter()
        .enumerate()
        .map(|(index, level)| Mip {
            layout: level.layout,
            bytes: file.level_bytes(index).unwrap(),
        })
        .collect();
    let texture = sampler.upload(format, &mips);
    sampler.check(format, &texture, &probes);
    (mips.len(), probes.len())
}

#[test]
fn native_metal_and_wgpu_formats_sample_all_mips_edges_and_repeat_seams() {
    use wgpu::Features as W;
    let Some(all_features) = context(optional()) else {
        return;
    };
    let capabilities = all_features.texture_capabilities();
    let cap = capabilities.caps();
    assert_eq!(capabilities.wanted(), optional());
    assert_eq!(
        cap.device_features & optional(),
        cap.adapter_features & optional()
    );
    let info = all_features.adapter_info();
    eprintln!(
        "adapter={} backend={:?} offered={:?} enabled={:?}",
        info.name,
        info.backend,
        cap.adapter_features & optional(),
        cap.device_features & optional()
    );
    let groups: [(W, &[F]); 5] = [
        (
            W::TEXTURE_COMPRESSION_ASTC,
            &[
                F::Astc4x4Unorm,
                F::Astc4x4UnormSrgb,
                F::Astc5x5Unorm,
                F::Astc5x5UnormSrgb,
                F::Astc6x6Unorm,
                F::Astc6x6UnormSrgb,
                F::Astc8x8Unorm,
                F::Astc8x8UnormSrgb,
            ],
        ),
        (
            W::TEXTURE_COMPRESSION_ASTC_HDR,
            &[F::Astc4x4Hdr, F::Astc5x5Hdr, F::Astc6x6Hdr, F::Astc8x8Hdr],
        ),
        (
            W::TEXTURE_COMPRESSION_BC,
            &[
                F::Bc4RUnorm,
                F::Bc5RgUnorm,
                F::Bc6hRgbFloat,
                F::Bc6hRgbUfloat,
                F::Bc7RgbaUnorm,
                F::Bc7RgbaUnormSrgb,
            ],
        ),
        (
            W::TEXTURE_COMPRESSION_ETC2,
            &[
                F::Etc2Rgb8Unorm,
                F::Etc2Rgb8UnormSrgb,
                F::Etc2Rgba8Unorm,
                F::Etc2Rgba8UnormSrgb,
                F::EacR11Unorm,
                F::EacRg11Unorm,
            ],
        ),
        (W::FLOAT32_FILTERABLE, &[F::R32Float, F::Rgba32Float]),
    ];
    for (feature, formats) in groups {
        if !cap.device_features.contains(feature) {
            for &format in formats {
                assert_eq!(
                    format.gpu_eligibility(
                        Sampling::Filtering,
                        cap.adapter_features,
                        cap.device_features,
                        capabilities.format_features(format.wgpu_format().unwrap())
                    ),
                    Err(GpuUnsupported::UnsupportedFeature(feature))
                );
            }
            eprintln!(
                "UNAVAILABLE {feature:?}: no sampled formats on {}",
                info.name
            );
            continue;
        }
        let isolated = context(feature).expect("adapter available for feature-isolated device");
        assert_eq!(isolated.adapter_info(), info);
        let capabilities = isolated.texture_capabilities();
        let cap = capabilities.caps();
        assert_eq!(cap.device_features & optional(), feature);
        let sampler = Sampler::new(&isolated);
        let (mut levels, mut probes) = (0, 0);
        for &format in formats {
            assert_eq!(
                format.gpu_eligibility(
                    Sampling::Filtering,
                    cap.adapter_features,
                    cap.device_features,
                    capabilities.format_features(format.wgpu_format().unwrap())
                ),
                Ok(format.wgpu_format().unwrap())
            );
            let (sampled_levels, sample_points) = format_probes(format, &sampler);
            levels += sampled_levels;
            probes += sample_points;
        }
        eprintln!(
            "SAMPLED {feature:?}: {} formats, {levels} mip levels, {probes} texel/seam samples",
            formats.len()
        );
    }
}

#[test]
fn scene_pack_samples_native_and_forced_raw_tails_on_the_same_adapter() {
    let Some(native) = context(optional()) else {
        return;
    };
    let temp = std::env::temp_dir().join(format!("w3d-r7-gpu-{}.pack", std::process::id()));
    fixture::write_pack(&temp).unwrap();
    let source = FileSource::open(fixture::SOURCE, &temp).unwrap();
    std::fs::remove_file(&temp).unwrap();
    let pack = Pack::open(Arc::new(source), PackLimits::default()).unwrap();
    let manifest = AssetManifest::read(&pack, fixture::ASSET, Limits::default()).unwrap();
    let info = native.adapter_info();
    let offered = native.texture_capabilities().caps().adapter_features;
    for (feature, choice) in [
        (wgpu::Features::TEXTURE_COMPRESSION_ASTC, 1),
        (wgpu::Features::TEXTURE_COMPRESSION_BC, 2),
        (wgpu::Features::TEXTURE_COMPRESSION_ETC2, 3),
        (wgpu::Features::empty(), 4),
    ] {
        if !offered.contains(feature) {
            eprintln!(
                "UNAVAILABLE fixture {feature:?}: no native scene samples on {}",
                info.name
            );
            continue;
        }
        let device = context(feature).expect("second device on available adapter");
        assert_eq!(device.adapter_info(), info);
        let capabilities = device.texture_capabilities();
        let cap = capabilities.caps();
        assert_eq!(cap.adapter_features, offered);
        assert_eq!(cap.device_features & optional(), feature);
        sample_scene_tails(&device, &pack, &manifest, choice);
        eprintln!(
            "SAMPLED scene {feature:?} on {}: 5 material maps, 30 resident mip levels, 120 texel samples",
            info.name
        );
    }
}

fn sample_scene_tails(device: &GpuContext, pack: &Pack, manifest: &AssetManifest, choice: u32) {
    let capabilities = device.texture_capabilities();
    let cap = capabilities.caps();
    let sampler = Sampler::new(device);
    for (index, logical) in manifest.textures.iter().enumerate() {
        let mut rejected = Vec::new();
        let selected = logical
            .select_native(
                cap,
                |format| capabilities.format_features(format),
                |variant, reason| {
                    assert!(
                        matches!(
                            reason,
                            VariantError::Gpu(
                                GpuUnsupported::DisabledOnDevice(_)
                                    | GpuUnsupported::UnsupportedFeature(_)
                            )
                        ),
                        "{reason:?}"
                    );
                    rejected.push(variant.key.variant);
                },
            )
            .unwrap();
        assert_eq!(rejected.len(), (choice - 1) as usize);
        assert_eq!(selected.variant.key.variant, index as u32 * 4 + choice);
        let format = selected.encoding.format;
        let limits = ktx2::Limits::default();
        let variant = selected.variant;
        variant
            .preflight(limits, |key| pack.entry(key).copied())
            .unwrap();
        let packed = PackedTexture::open(
            pack,
            variant.key,
            variant.encoding,
            variant.blob_len,
            limits,
        )
        .unwrap();
        variant.check_packed(&packed).unwrap();
        let base = variant.tail_base as usize;
        let layout = &packed.metadata().levels()[base..];
        let bytes: Vec<_> = (base..base + layout.len())
            .map(|level| {
                let entry = packed.mip_entry(level).unwrap();
                let mut bytes = vec![0; entry.stored as usize];
                pack.read_into(entry.key, &mut bytes).unwrap();
                bytes
            })
            .collect();
        let mips: Vec<_> = layout
            .iter()
            .zip(&bytes)
            .map(|(level, bytes)| Mip {
                layout: level.layout,
                bytes,
            })
            .collect();
        let texture = sampler.upload(format, &mips);
        let expected = [
            [
                [87, 189, 53, 255],
                [155, 53, 121, 255],
                [53, 121, 223, 255],
                [223, 19, 87, 255],
            ],
            [
                [121, 155, 87, 255],
                [87, 223, 121, 255],
                [53, 121, 189, 255],
                [189, 53, 19, 255],
            ],
            [
                [121, 87, 248, 255],
                [87, 121, 248, 255],
                [121, 155, 252, 255],
                [155, 121, 252, 255],
            ],
            [
                [53, 87, 19, 255],
                [87, 19, 53, 255],
                [19, 53, 87, 255],
                [87, 53, 19, 255],
            ],
            [
                [121, 53, 223, 17],
                [121, 223, 53, 255],
                [223, 121, 53, 255],
                [53, 223, 121, 17],
            ],
        ][index];
        let mut probes = Vec::new();
        for (mip, level) in layout.iter().enumerate() {
            let (w, h) = (level.layout.width, level.layout.height);
            let (bw, bh) = format.block_dimensions();
            for (x, y) in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)] {
                // The stored solid block samples its quadrant at the block
                // start, even if a boundary falls inside the last block.
                let quadrant = usize::from(x / bw * bw >= w.div_ceil(2))
                    + 2 * usize::from(y / bh * bh >= h.div_ceil(2));
                let mut rgba = vectors::linear_rgba(
                    expected[(mip + quadrant) % 4],
                    matches!(index, 0 | 3 | 4),
                );
                if matches!(format, F::Bc5RgUnorm | F::EacRg11Unorm) {
                    rgba[2] = 0.0;
                }
                probes.push(Probe {
                    query: texel(x, y, w, h, mip),
                    rgba,
                    tolerance: 0.006,
                });
            }
        }
        assert_eq!(probes.len(), 24);
        sampler.check(format, &texture, &probes);
    }
}

#[test]
fn raw_rg8_height_preserves_both_u16_bytes_at_minimum_mips() {
    let Some(context) = context(wgpu::Features::empty()) else {
        return;
    };
    let codes = [0_u16, 1, 255, 256, 32768, 65535, 65534];
    let bytes: Vec<_> = codes.into_iter().flat_map(u16::to_le_bytes).collect();
    let format = F::Rg8Unorm;
    let limits = ktx2::Limits::default();
    let blob = ktx2::write(format, 3, 2, &[&bytes[..12], &bytes[12..]], limits).unwrap();
    let parsed = ktx2::File::parse(&blob, limits).unwrap();
    let levels: Vec<_> = parsed
        .metadata()
        .levels()
        .iter()
        .enumerate()
        .map(|(level, data)| Mip {
            layout: data.layout,
            bytes: parsed.level_bytes(level).unwrap(),
        })
        .collect();
    let sampler = Sampler::new(&context);
    let texture = sampler.upload(format, &levels);
    let probes: Vec<_> = codes
        .into_iter()
        .enumerate()
        .map(|(i, code)| {
            let [lo, hi] = code.to_le_bytes();
            let query = if i < 6 {
                [(i % 3) as f32, (i / 3) as f32, 0.0, 1.0]
            } else {
                [0.0, 0.0, 1.0, 1.0]
            };
            Probe {
                query,
                rgba: [f32::from(lo) / 255.0, f32::from(hi) / 255.0, 0.0, 1.0],
                tolerance: 0.25 / 255.0,
            }
        })
        .collect();
    sampler.check(format, &texture, &probes);
}
