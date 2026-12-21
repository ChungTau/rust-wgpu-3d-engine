//! Image-based lighting: baking the scene's [`Environment`] into an
//! environment cube (skybox), a GGX-prefiltered specular cube and
//! spherical-harmonic irradiance, the split-sum BRDF table, and the skybox
//! draw.
//!
//! The specular cube, the BRDF table and their sampler are bound at
//! `@group(3)` bindings 2 to 4 of every material pipeline (1×1
//! placeholders without an environment); the irradiance and the
//! environment's parameters travel in `FrameGlobals`.

mod cooked;
pub(super) use cooked::CookedEnvironmentState;

use crate::renderer::precache::metrics::PipelineDevice;

use std::collections::HashMap;
use std::sync::OnceLock;

use engine_core::environment::split_sum_table;
use engine_core::half::f32_to_f16_bits;
use engine_core::{ShIrradiance, SkyGradient};

use super::mirrors::Mirrors;
use super::shared::create_buffer;
use crate::pipeline::TargetKey;
use crate::scene::{Environment, EnvironmentSource, Scene};
use crate::shader::SHADER_PRELUDE;
use crate::upload::{TextureRegion, UploadQueue};

/// Format of the environment and specular cubes.
const CUBE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Largest face size of the specular cube.
const SPECULAR_SIZE: u32 = 128;

/// Mip levels of the specular cube (roughness 0, 0.2, ..., 1).
const SPECULAR_MIPS: u32 = 6;

/// Size and sample count of the split-sum BRDF table.
const LUT_SIZE: u32 = 64;
const LUT_SAMPLES: u32 = 128;

/// GGX samples per texel of the specular cube.
const PREFILTER_SAMPLES: u32 = 64;

/// Stride of the bake uniform slots (the minimum dynamic offset alignment).
const SLOT: u64 = 256;

const BAKE_WGSL: &str = "
struct Bake {
    face: u32,
    mode: u32,
    source_lod: f32,
    roughness: f32,
    zenith: vec4<f32>,
    horizon: vec4<f32>,
    ground: vec4<f32>,
    // x = source cube face size (prefilter) or destination face size
    // (downsample), y = samples.
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> bake: Bake;
@group(0) @binding(1) var source_2d: texture_2d<f32>;
@group(0) @binding(2) var source_cube: texture_cube<f32>;
@group(0) @binding(3) var bake_sampler: sampler;

const PI: f32 = 3.14159265358979;

struct BakeVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> BakeVertex {
    let uv = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    var out: BakeVertex;
    out.position = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}

// The direction through texel coordinate `uv` (0..1, v down) of cube face
// `face` (+X, -X, +Y, -Y, +Z, -Z).
fn face_direction(face: u32, uv: vec2<f32>) -> vec3<f32> {
    let s = uv.x * 2.0 - 1.0;
    let t = uv.y * 2.0 - 1.0;
    switch face {
        case 0u: { return normalize(vec3<f32>(1.0, -t, -s)); }
        case 1u: { return normalize(vec3<f32>(-1.0, -t, s)); }
        case 2u: { return normalize(vec3<f32>(s, 1.0, t)); }
        case 3u: { return normalize(vec3<f32>(s, -1.0, -t)); }
        case 4u: { return normalize(vec3<f32>(s, -t, 1.0)); }
        default: { return normalize(vec3<f32>(-s, -t, -1.0)); }
    }
}

fn gradient(d: vec3<f32>) -> vec3<f32> {
    let elevation = asin(clamp(d.y, -1.0, 1.0)) / (0.5 * PI);
    if elevation >= 0.0 {
        return mix(bake.horizon.rgb, bake.zenith.rgb, elevation);
    }
    return mix(bake.horizon.rgb, bake.ground.rgb, -elevation);
}

// Source radiance of the environment along `d`.
@fragment
fn fs_convert(v: BakeVertex) -> @location(0) vec4<f32> {
    let d = face_direction(bake.face, v.uv);
    if bake.mode == 1u {
        return vec4<f32>(gradient(d), 1.0);
    }
    let uv = vec2<f32>(atan2(d.x, -d.z) / (2.0 * PI) + 0.5, acos(clamp(d.y, -1.0, 1.0)) / PI);
    return vec4<f32>(textureSampleLevel(source_2d, bake_sampler, uv, bake.source_lod).rgb, 1.0);
}

// One mip level of the environment cube from the level above: four
// bilinear taps at the quarters of the destination texel. For an even size
// above, they land on the four source texels' centres (a 2x2 box); for an
// odd one (a texel covering up to 3 source texels), they reach every source
// texel it covers, where a single tap at its centre skips some.
@fragment
fn fs_downsample(v: BakeVertex) -> @location(0) vec4<f32> {
    let quarter = 0.25 / bake.params.x;
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        let offset = vec2<f32>(f32(i & 1u) * 2.0 - 1.0, f32(i >> 1u) * 2.0 - 1.0) * quarter;
        let d = face_direction(bake.face, v.uv + offset);
        sum += textureSampleLevel(source_cube, bake_sampler, d, 0.0).rgb;
    }
    return vec4<f32>(sum * 0.25, 1.0);
}

fn hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(n), f32(reverseBits(i)) * 2.3283064365386963e-10);
}

// The environment's radiance filtered by the GGX lobe of `bake.roughness`
// around `d` (with N = V = R), sampling filtered source mips to avoid
// aliasing (Colbert and Krivanek, GPU Gems 3, chapter 20).
@fragment
fn fs_prefilter(v: BakeVertex) -> @location(0) vec4<f32> {
    let n = face_direction(bake.face, v.uv);
    if bake.roughness <= 0.0 {
        return vec4<f32>(textureSampleLevel(source_cube, bake_sampler, n, 0.0).rgb, 1.0);
    }
    let a = bake.roughness * bake.roughness;
    let a2 = a * a;
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
    let tx = normalize(cross(up, n));
    let ty = cross(n, tx);
    let samples = u32(bake.params.y);
    let texel_solid_angle = 4.0 * PI / (6.0 * bake.params.x * bake.params.x);
    var sum = vec3<f32>(0.0);
    var weight = 0.0;
    for (var i = 0u; i < samples; i++) {
        let e = hammersley(i, samples);
        let phi = 2.0 * PI * e.x;
        let cos_t = sqrt((1.0 - e.y) / (1.0 + (a2 - 1.0) * e.y));
        let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
        let h = tx * (sin_t * cos(phi)) + ty * (sin_t * sin(phi)) + n * cos_t;
        let l = 2.0 * dot(n, h) * h - n;
        let n_dot_l = dot(n, l);
        if n_dot_l > 0.0 {
            let n_dot_h = max(dot(n, h), 0.0);
            let dd = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
            let distribution = a2 / (PI * dd * dd);
            // pdf = D NdotH / (4 VdotH) with V = N.
            let pdf = distribution / 4.0 + 1e-4;
            let sample_solid_angle = 1.0 / (f32(samples) * pdf);
            let lod = max(0.5 * log2(sample_solid_angle / texel_solid_angle) + 1.0, 0.0);
            sum += textureSampleLevel(source_cube, bake_sampler, l, lod).rgb * n_dot_l;
            weight += n_dot_l;
        }
    }
    return vec4<f32>(sum / max(weight, 1e-4), 1.0);
}
";

const SKY_WGSL: &str = "
@group(1) @binding(0) var sky_cube: texture_cube<f32>;
@group(1) @binding(1) var sky_sampler: sampler;

struct SkyVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> SkyVertex {
    let uv = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    var out: SkyVertex;
    // Drawn first, without depth testing or writing.
    out.position = vec4<f32>(ndc, 1.0, 1.0);
    out.ndc = ndc;
    return out;
}

@fragment
fn fs_main(v: SkyVertex) -> @location(0) vec4<f32> {
    let near = frame.inv_view_proj * vec4<f32>(v.ndc, 0.0, 1.0);
    let far = frame.inv_view_proj * vec4<f32>(v.ndc, 1.0, 1.0);
    let d = far.xyz / far.w - near.xyz / near.w;
    let radiance = textureSample(sky_cube, sky_sampler, d).rgb * frame.environment.y;
    return encode_output(vec4<f32>(radiance, 1.0));
}
";

/// One bake pass's uniform block.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct BakeParams {
    face: u32,
    mode: u32,
    source_lod: f32,
    roughness: f32,
    zenith: [f32; 4],
    horizon: [f32; 4],
    ground: [f32; 4],
    params: [f32; 4],
}

use super::streaming::CubeShape;

#[derive(Clone, Copy)]
enum BakeLevel {
    Convert,
    Downsample(u32),
    Prefilter(u32),
}

struct BakePlan {
    env: CubeShape,
    specular: CubeShape,
    stride: u64,
    source_lod: f32,
    gradient: Option<[[f32; 4]; 3]>,
}

impl BakePlan {
    fn new(
        device: &wgpu::Device,
        environment: &Environment,
        source_width: u32,
        stride: u64,
    ) -> Self {
        let size = environment
            .cube_size
            .min(device.limits().max_texture_dimension_2d);
        let specular = size.min(SPECULAR_SIZE);
        let gradient = match environment.source {
            EnvironmentSource::Gradient(sky) => {
                Some([sky.zenith, sky.horizon, sky.ground].map(|c| [c.r, c.g, c.b, 1.0]))
            }
            EnvironmentSource::Equirect(_) => None,
        };
        Self {
            env: CubeShape {
                size,
                mips: crate::texture::mip_level_count(size, size),
            },
            specular: CubeShape {
                size: specular,
                mips: SPECULAR_MIPS.min(crate::texture::mip_level_count(specular, specular)),
            },
            stride,
            source_lod: if source_width > 0 {
                (source_width as f32 / (4.0 * size as f32)).log2().max(0.0)
            } else {
                0.0
            },
            gradient,
        }
    }

    fn uniform_size(&self) -> u64 {
        u64::from(6 * (self.env.mips + self.specular.mips)) * self.stride
    }

    fn params(&self, level: BakeLevel, face: u32) -> BakeParams {
        let (source_lod, roughness, face_size) = match level {
            BakeLevel::Convert => (self.source_lod, 0.0, self.env.size),
            BakeLevel::Downsample(mip) => (0.0, 0.0, (self.env.size >> mip).max(1)),
            BakeLevel::Prefilter(mip) => (
                0.0,
                mip as f32 / (self.specular.mips - 1).max(1) as f32,
                self.env.size,
            ),
        };
        let [zenith, horizon, ground] = self.gradient.unwrap_or_default();
        BakeParams {
            face,
            mode: u32::from(self.gradient.is_some()),
            source_lod,
            roughness,
            zenith,
            horizon,
            ground,
            params: [face_size as f32, PREFILTER_SAMPLES as f32, 0.0, 0.0],
        }
    }

    fn create_cubes(&self, device: &wgpu::Device) -> [wgpu::Texture; 2] {
        let mut usage =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        if cfg!(test) {
            usage |= wgpu::TextureUsages::COPY_SRC;
        }
        [
            texture(
                device,
                "engine environment",
                self.env.size,
                6,
                self.env.mips,
                usage,
            ),
            texture(
                device,
                "engine environment specular",
                self.specular.size,
                6,
                self.specular.mips,
                usage,
            ),
        ]
    }
}

struct BakeInput<'a> {
    source: SourceKey,
    sh: ShIrradiance,
    source_view: Option<&'a wgpu::TextureView>,
    plan: BakePlan,
    textures: [wgpu::Texture; 2],
    params: &'a wgpu::Buffer,
    cooked: Option<cooked::Conversion<'a>>,
    cube_size: u32,
}

/// What an environment was baked from.
#[derive(Debug, PartialEq)]
enum SourceKey {
    Gradient(SkyGradient),
    Cooked(Box<cooked::CookedSourceKey>),
    Texture {
        index: u32,
        generation: u32,
        revision: u64,
    },
}

/// A baked environment.
pub(super) struct BakedEnvironment {
    source: SourceKey,
    cube_size: u32,
    /// Unique per bake, for the `@group(3)` bind group cache.
    pub(super) id: u64,
    pub(super) sh: ShIrradiance,
    /// The environment cube, all mips (the skybox's source).
    sky_group: wgpu::BindGroup,
    pub(super) specular_view: wgpu::TextureView,
    _textures: [wgpu::Texture; 2],
    pub(super) cubes: Option<Box<super::streaming::BakeCubes>>,
}

/// Per-device IBL objects: the BRDF table, the bake and skybox pipelines.
pub(super) struct IblResources {
    pub(super) lut_view: wgpu::TextureView,
    pub(super) sampler: wgpu::Sampler,
    bake_layout: wgpu::BindGroupLayout,
    convert: wgpu::RenderPipeline,
    downsample: wgpu::RenderPipeline,
    prefilter: wgpu::RenderPipeline,
    sky_layout: wgpu::BindGroupLayout,
    sky_pipeline_layout: wgpu::PipelineLayout,
    sky_module: wgpu::ShaderModule,
    sky_pipelines: HashMap<TargetKey, wgpu::RenderPipeline>,
    placeholder_2d: wgpu::TextureView,
    placeholder_cube: wgpu::TextureView,
    cooked_convert: Option<Box<cooked::CookedConvert>>,
}

/// The BRDF table as `Rgba16Float` bytes (scale, bias, 0, 1), computed once
/// per process.
fn lut_bytes() -> &'static [u8] {
    static LUT: OnceLock<Vec<u8>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut bytes = Vec::with_capacity((LUT_SIZE * LUT_SIZE * 8) as usize);
        for (a, b) in split_sum_table(LUT_SIZE, LUT_SAMPLES) {
            for v in [a, b, 0.0, 1.0] {
                bytes.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
        }
        bytes
    })
}

fn texture(
    device: &wgpu::Device,
    label: &str,
    size: u32,
    layers: u32,
    mips: u32,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: layers,
        },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: CUBE_FORMAT,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: Some(if layers == 6 {
            wgpu::TextureViewDimension::Cube
        } else {
            wgpu::TextureViewDimension::D2
        }),
    })
}

fn cube_view(texture: &wgpu::Texture, base_mip: u32, mips: Option<u32>) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("engine environment cube"),
        dimension: Some(wgpu::TextureViewDimension::Cube),
        base_mip_level: base_mip,
        mip_level_count: mips,
        ..Default::default()
    })
}

fn face_view(texture: &wgpu::Texture, face: u32, mip: u32) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("engine environment face"),
        dimension: Some(wgpu::TextureViewDimension::D2),
        base_mip_level: mip,
        mip_level_count: Some(1),
        base_array_layer: face,
        array_layer_count: Some(1),
        ..Default::default()
    })
}

/// Placeholders bound at `@group(3)` without an environment: a black cube
/// and a 1×1 BRDF table.
pub(super) fn placeholders(device: &wgpu::Device) -> (wgpu::TextureView, wgpu::TextureView) {
    let usage = wgpu::TextureUsages::TEXTURE_BINDING;
    let cube = cube_view(
        &texture(device, "engine environment placeholder", 1, 6, 1, usage),
        0,
        None,
    );
    let flat = texture(device, "engine environment placeholder", 1, 1, 1, usage)
        .create_view(&wgpu::TextureViewDescriptor::default());
    (cube, flat)
}

/// The environment's filtering sampler (trilinear, clamped).
pub(super) fn environment_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("engine environment"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    })
}

impl IblResources {
    pub(super) fn new(
        device: &wgpu::Device,
        uploads: &mut UploadQueue,
        frame_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let lut = texture(
            device,
            "engine split-sum BRDF",
            LUT_SIZE,
            1,
            1,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        uploads.stage_texture(
            &lut,
            TextureRegion {
                mip_level: 0,
                x: 0,
                y: 0,
                width: LUT_SIZE,
                height: LUT_SIZE,
            },
            LUT_SIZE * 8,
            lut_bytes(),
        );
        let lut_view = lut.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = environment_sampler(device);

        let texture_entry = |binding, view_dimension| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension,
                multisampled: false,
            },
            count: None,
        };
        let sampler_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let bake_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("engine environment bake"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<BakeParams>() as u64
                        ),
                    },
                    count: None,
                },
                texture_entry(1, wgpu::TextureViewDimension::D2),
                texture_entry(2, wgpu::TextureViewDimension::Cube),
                sampler_entry(3),
            ],
        });
        let bake_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("engine environment bake"),
            source: wgpu::ShaderSource::Wgsl(BAKE_WGSL.into()),
        });
        let bake_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("engine environment bake"),
            bind_group_layouts: &[Some(&bake_layout)],
            immediate_size: 0,
        });
        let bake_pipeline = |entry: &str| {
            device.create_feature_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("engine environment bake"),
                layout: Some(&bake_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &bake_module,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &bake_module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(CUBE_FORMAT.into())],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let convert = bake_pipeline("fs_convert");
        let downsample = bake_pipeline("fs_downsample");
        let prefilter = bake_pipeline("fs_prefilter");

        let sky_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("engine skybox"),
            entries: &[
                texture_entry(0, wgpu::TextureViewDimension::Cube),
                sampler_entry(1),
            ],
        });
        let sky_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("engine skybox"),
            bind_group_layouts: &[Some(frame_layout), Some(&sky_layout)],
            immediate_size: 0,
        });
        let sky_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("engine skybox"),
            source: wgpu::ShaderSource::Wgsl(format!("{SHADER_PRELUDE}\n{SKY_WGSL}").into()),
        });
        let (placeholder_cube, placeholder_2d) = placeholders(device);
        Self {
            lut_view,
            sampler,
            bake_layout,
            convert,
            downsample,
            prefilter,
            sky_layout,
            sky_pipeline_layout,
            sky_module,
            sky_pipelines: HashMap::new(),
            placeholder_2d,
            placeholder_cube,
            cooked_convert: None,
        }
    }

    /// The skybox pipeline for a main-pass target.
    fn sky_pipeline(&mut self, device: &wgpu::Device, target: &TargetKey) -> &wgpu::RenderPipeline {
        self.sky_pipelines.entry(*target).or_insert_with(|| {
            device.create_feature_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("engine skybox"),
                layout: Some(&self.sky_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &self.sky_module,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: target.depth.map(|format| wgpu::DepthStencilState {
                    format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: target.samples,
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.sky_module,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &crate::pipeline::color_targets(
                        target,
                        Some(target.color.into()),
                        false,
                    ),
                }),
                multiview_mask: None,
                cache: None,
            })
        })
    }

    /// Bakes `environment`: creates the cubes, stages the pass parameters
    /// and records the passes into `encoder`. `None` if its texture has no
    /// GPU copy or CPU pixels yet.
    pub(super) fn bake(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        uploads: &mut UploadQueue,
        scene: &Scene,
        mirrors: &Mirrors,
        environment: &Environment,
    ) -> Option<BakedEnvironment> {
        let (source, sh, source_view, source_width) = match environment.source {
            EnvironmentSource::Gradient(sky) => (
                SourceKey::Gradient(sky),
                ShIrradiance::from_fn(128, 64, |d| sky.radiance(d)),
                None,
                0,
            ),
            EnvironmentSource::Equirect(handle) => {
                let entry = scene.textures.get(handle.index(), handle.generation())?;
                let image = scene.texture(handle)?;
                let mirror = super::mirrors::lookup(
                    &mirrors.textures,
                    handle.index(),
                    handle.generation(),
                    |m| m.generation,
                )?;
                (
                    SourceKey::Texture {
                        index: handle.index(),
                        generation: handle.generation(),
                        revision: entry.revision,
                    },
                    ShIrradiance::from_equirect(image),
                    Some(mirror.view.clone()),
                    image.width,
                )
            }
        };
        let plan = BakePlan::new(device, environment, source_width, SLOT);
        let [env, specular] = plan.create_cubes(device);
        let params = create_buffer(
            device,
            "engine environment bake",
            plan.uniform_size(),
            wgpu::BufferUsages::UNIFORM,
        );
        let bake = BakeInput {
            source,
            sh,
            source_view: source_view.as_ref(),
            plan,
            textures: [env, specular],
            params: &params,
            cooked: None,
            cube_size: environment.cube_size,
        };
        self.encode_bake(device, encoder, bake, Some(uploads))
    }

    fn encode_bake(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        bake: BakeInput<'_>,
        mut uploads: Option<&mut UploadQueue>,
    ) -> Option<BakedEnvironment> {
        let BakeInput {
            source,
            sh,
            source_view,
            plan,
            textures: [env, specular],
            params,
            cooked,
            cube_size,
        } = bake;
        let mut slot = 0u64;
        let mut stage = |p: BakeParams| -> Option<u32> {
            let offset = slot * plan.stride;
            if let Some(uploads) = &mut uploads {
                uploads
                    .stage_buffer(params, offset, bytemuck::bytes_of(&p))
                    .ok()?;
            }
            slot += 1;
            u32::try_from(offset).ok()
        };
        let group = |source_2d: &wgpu::TextureView,
                     source_cube: &wgpu::TextureView,
                     layout: &wgpu::BindGroupLayout,
                     sampler: &wgpu::Sampler| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("engine environment bake"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: params,
                            offset: 0,
                            size: wgpu::BufferSize::new(std::mem::size_of::<BakeParams>() as u64),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(source_2d),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(source_cube),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ],
            })
        };
        let pass = |encoder: &mut wgpu::CommandEncoder,
                    pipeline: &wgpu::RenderPipeline,
                    target: &wgpu::TextureView,
                    group: &wgpu::BindGroup,
                    offset: u32| {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("engine environment bake"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, Some(group), &[offset]);
            pass.draw(0..3, 0..1);
        };

        // Level 0 from the source, then each level from the one above.
        let (layout, pipeline, sampler) = match cooked {
            Some(convert) => (convert.layout, convert.pipeline, convert.sampler),
            None => (&self.bake_layout, &self.convert, &self.sampler),
        };
        let convert_group = group(
            source_view.unwrap_or(&self.placeholder_2d),
            &self.placeholder_cube,
            layout,
            sampler,
        );
        for face in 0..6 {
            let offset = stage(plan.params(BakeLevel::Convert, face))?;
            pass(
                encoder,
                pipeline,
                &face_view(&env, face, 0),
                &convert_group,
                offset,
            );
        }
        for mip in 1..plan.env.mips {
            let above = group(
                &self.placeholder_2d,
                &cube_view(&env, mip - 1, Some(1)),
                &self.bake_layout,
                &self.sampler,
            );
            for face in 0..6 {
                let offset = stage(plan.params(BakeLevel::Downsample(mip), face))?;
                pass(
                    encoder,
                    &self.downsample,
                    &face_view(&env, face, mip),
                    &above,
                    offset,
                );
            }
        }
        let env_view = cube_view(&env, 0, None);
        let prefilter_group = group(
            &self.placeholder_2d,
            &env_view,
            &self.bake_layout,
            &self.sampler,
        );
        for mip in 0..plan.specular.mips {
            for face in 0..6 {
                let offset = stage(plan.params(BakeLevel::Prefilter(mip), face))?;
                pass(
                    encoder,
                    &self.prefilter,
                    &face_view(&specular, face, mip),
                    &prefilter_group,
                    offset,
                );
            }
        }
        let sky_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine skybox"),
            layout: &self.sky_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&env_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        Some(BakedEnvironment {
            source,
            cube_size,
            id: 0,
            sh,
            sky_group,
            specular_view: cube_view(&specular, 0, None),
            _textures: [env, specular],
            cubes: None,
        })
    }

    /// The skybox pipeline for `target` and the bind group of `baked`.
    pub(super) fn sky(
        &mut self,
        device: &wgpu::Device,
        target: &TargetKey,
        baked: &BakedEnvironment,
    ) -> (wgpu::RenderPipeline, wgpu::BindGroup) {
        (
            self.sky_pipeline(device, target).clone(),
            baked.sky_group.clone(),
        )
    }
}

impl super::Renderer {
    /// Bakes the scene's environment when it changed (or the device is
    /// new), returning the frame's command encoder with the bake recorded at
    /// its start. Without an environment, or while its texture is not ready,
    /// the frame has none.
    pub(super) fn prepare_environment(
        &mut self,
        device: &wgpu::Device,
        scene: &Scene,
        uploads: &mut UploadQueue,
        stats: &mut super::RenderStats,
        readback: bool,
    ) -> Result<Option<wgpu::CommandEncoder>, crate::RenderError> {
        self.discard_cooked_bake();
        let Some(environment) = scene.environment() else {
            self.clear_cooked_environment();
            self.environment = None;
            return Ok(None);
        };
        if matches!(environment.source, EnvironmentSource::Equirect(handle) if scene.cooked_texture(handle).is_some())
        {
            return self.prepare_cooked_environment(
                device,
                scene,
                environment,
                uploads,
                stats,
                readback,
            );
        }
        self.clear_cooked_environment();
        if self
            .environment
            .as_ref()
            .is_some_and(|baked| baked.matches(scene, environment))
        {
            return Ok(None);
        }
        self.environment = None;
        let Some(core) = self.core.as_ref() else {
            return Ok(None);
        };
        let ibl = self
            .ibl
            .get_or_insert_with(|| IblResources::new(device, uploads, &core.frame_layout));
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("engine frame"),
        });
        let Some(mut baked) = ibl.bake(
            device,
            &mut encoder,
            uploads,
            scene,
            &self.mirrors,
            environment,
        ) else {
            // A texture released after upload before it became the
            // environment has no CPU image to compute the irradiance from:
            // say so once, until the texture is replaced.
            if let EnvironmentSource::Equirect(handle) = environment.source {
                let key = (handle.index(), handle.generation());
                let released =
                    scene.texture_info(handle).is_some() && scene.texture(handle).is_none();
                if released && self.unbakeable_environment != Some(key) {
                    self.unbakeable_environment = Some(key);
                    self.record(crate::RenderError::ResourceUnavailable(format!(
                        "texture {} of the environment was released after upload; \
                         replace it with Scene::update_texture to bake the environment",
                        handle.index()
                    )));
                }
            }
            return Ok(None);
        };
        self.unbakeable_environment = None;
        self.next_group3_id += 1;
        baked.id = self.next_group3_id;
        self.environment = Some(baked);
        stats.environment_bakes += 1;
        Ok(Some(encoder))
    }
}

impl BakedEnvironment {
    /// Each completed bake records all six faces of each allocated mip.
    pub(super) fn record_passes(&self, diagnostics: &mut super::FrameDiagnostics) {
        use super::{AttachmentLoad, FrameAttachment, FramePass, FrameResource, FrameWork};

        let reads: &[FrameResource] = match self.source {
            SourceKey::Gradient(_) => &[],
            SourceKey::Texture { .. } | SourceKey::Cooked(_) => &[FrameResource::EnvironmentSource],
        };
        diagnostics.record(
            FramePass::EnvironmentConvert,
            6,
            reads,
            &[],
            &[Some(FrameAttachment::stored(
                FrameResource::EnvironmentSky,
                AttachmentLoad::Clear,
            ))],
            FrameWork::fullscreen(6),
        );
        let [sky, specular] = &self._textures;
        for (pass, count, output) in [
            (
                FramePass::EnvironmentDownsample,
                6 * (sky.mip_level_count() - 1),
                FrameResource::EnvironmentSky,
            ),
            (
                FramePass::EnvironmentPrefilter,
                6 * specular.mip_level_count(),
                FrameResource::EnvironmentSpecular,
            ),
        ] {
            diagnostics.record(
                pass,
                count,
                &[FrameResource::EnvironmentSky],
                &[],
                &[Some(FrameAttachment::stored(output, AttachmentLoad::Clear))],
                FrameWork::fullscreen(count),
            );
        }
    }

    /// Whether this bake is still current for `environment`.
    pub(super) fn matches(&self, scene: &Scene, environment: &Environment) -> bool {
        if self.cube_size != environment.cube_size {
            return false;
        }
        match (environment.source, &self.source) {
            (EnvironmentSource::Gradient(a), SourceKey::Gradient(b)) => a == *b,
            (
                EnvironmentSource::Equirect(handle),
                SourceKey::Texture {
                    index,
                    generation,
                    revision,
                },
            ) => {
                handle.index() == *index
                    && handle.generation() == *generation
                    && scene
                        .textures
                        .get(*index, *generation)
                        .is_some_and(|e| e.revision == *revision)
            }
            _ => false,
        }
    }

    /// Mip levels of the specular cube minus 1 (the roughness-1 level).
    pub(super) fn max_specular_lod(&self) -> f32 {
        let size = self.cube_size.min(SPECULAR_SIZE);
        (SPECULAR_MIPS.min(crate::texture::mip_level_count(size, size)) - 1) as f32
    }
}

impl IblResources {
    pub(super) fn inventory(&self, collector: &mut super::budget::Collector) {
        use super::budget::TextureOwner;
        for view in [&self.lut_view, &self.placeholder_2d, &self.placeholder_cube] {
            collector.view(TextureOwner::Environment, view);
        }
        collector.pipelines(3 + self.sky_pipelines.len(), 0, 0, 3);
    }
}

impl BakedEnvironment {
    pub(super) fn inventory(&self, collector: &mut super::budget::Collector) {
        // Cooked cubes are retained and charged by their device leases.
        if !self.is_cooked() {
            for texture in &self._textures {
                collector.texture(super::budget::TextureOwner::Environment, texture);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use engine_core::half::f16_bits_to_f32;

    /// The red channel of a face's texels at one mip of the baked
    /// environment cube.
    fn face_red(engine: &crate::Engine, face: u32, mip: u32, size: u32) -> Vec<f32> {
        let device = engine.device();
        let baked = engine
            .renderer()
            .environment
            .as_ref()
            .expect("baked environment");
        let row = (size * 8).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("environment readback"),
            size: u64::from(row * size),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &baked._textures[0],
                mip_level: mip,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: face,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(size),
                },
            },
            wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
        );
        engine.queue().submit([encoder.finish()]);
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.expect("map"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let bytes = buffer
            .slice(..)
            .get_mapped_range()
            .expect("mapped")
            .to_vec();
        (0..size)
            .flat_map(|y| (0..size).map(move |x| (x, y)))
            .map(|(x, y)| {
                let at = (y * row + x * 8) as usize;
                f16_bits_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
            })
            .collect()
    }

    /// A cube of 20 has a 5 × 5 mip above a 2 × 2 one. A bright meridian
    /// through -Z lights only the middle column of the 5 × 5 level of the
    /// -Z face; the 2 × 2 level below must still see it.
    #[test]
    fn odd_cube_mips_reach_every_texel_above() {
        use crate::{
            Engine, EngineConfig, Environment, EnvironmentSource, GpuConfig, TextureOptions,
        };
        use engine_core::prelude::*;

        let config = EngineConfig {
            headless_size: (8, 8),
            ..EngineConfig::default()
        };
        let mut engine = match Engine::new_headless(&GpuConfig::default(), config) {
            Ok(engine) => engine,
            Err(e) if std::env::var_os("W3D_REQUIRE_GPU").is_some() => {
                panic!("engine creation failed: {e}")
            }
            Err(_) => return,
        };
        let (w, h) = (64, 32);
        // u = 0.5 is the -Z direction: columns 31 and 32 straddle it.
        let texels: Vec<[f32; 4]> = (0..w * h)
            .map(|i| {
                if matches!(i % w, 31 | 32) {
                    [4.0, 0.0, 0.0, 1.0]
                } else {
                    [0.0, 0.0, 0.0, 1.0]
                }
            })
            .collect();
        let image = ImageData::from_rgba_f32(w, h, &texels).expect("image");
        let scene = engine.scene_mut();
        let texture = scene
            .add_texture(image, TextureOptions::default())
            .expect("texture");
        assert!(scene.set_environment(Some(Environment {
            cube_size: 20,
            ..Environment::new(EnvironmentSource::Equirect(texture))
        })));
        engine.render_to_image(8, 8).expect("render");
        assert!(engine.take_errors().is_empty());
        const NEG_Z: u32 = 5;
        // The 5 × 5 level: light only in the middle column.
        let level = face_red(&engine, NEG_Z, 2, 5);
        for (i, red) in level.iter().enumerate() {
            assert_eq!(*red > 0.0, i % 5 == 2, "5 × 5 texel {i}: {red}");
        }
        // The 2 × 2 level averages it in, on both sides of the middle.
        let level = face_red(&engine, NEG_Z, 3, 2);
        assert!(level.iter().all(|red| *red > 0.0), "{level:?}");
    }
}
