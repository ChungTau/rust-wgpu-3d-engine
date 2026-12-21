//! Bloom: the bright part of the HDR scene colour, blurred at several scales
//! for the tone-mapping pass to add.
//!
//! The scene colour is filtered into a chain of half-resolution mips with a
//! 13-tap downsample (Jimenez, "Next Generation Post Processing in Call of
//! Duty: Advanced Warfare", SIGGRAPH 2014); the first level also applies the
//! exposure, the soft threshold and a Karis average against fireflies. The
//! chain is then summed from the smallest level up with a 3×3 tent filter,
//! so mip 0 ends up holding every level. The tone-mapping pass adds mip 0 ×
//! intensity / levels.

use crate::error::{RenderError, ShaderError};
use crate::postfx::FullscreenPass;
use crate::scene::Bloom;
use crate::upload::UploadQueue;

use super::shared::create_buffer;
use super::tone_map::HDR_FORMAT;
use super::{BloomWork, FeatureJobs, FeaturePass, FeatureResults, PassJob};

/// Most levels in the chain.
pub const MAX_BLOOM_LEVELS: u32 = 7;

const BLOOM_WGSL: &str = "
struct BloomParams {
    threshold: f32,
    knee: f32,
    exposure: f32,
    radius: f32,
};

@group(0) @binding(0) var bloom_source: texture_2d<f32>;
@group(0) @binding(1) var bloom_sampler: sampler;
@group(0) @binding(2) var<uniform> bloom: BloomParams;

fn tap(uv: vec2<f32>, texel: vec2<f32>, x: f32, y: f32) -> vec3<f32> {
    // Clamped: a half-float overflow would spread infinity.
    let c = textureSampleLevel(bloom_source, bloom_sampler, uv + texel * vec2<f32>(x, y), 0.0).rgb;
    return clamp(c, vec3<f32>(0.0), vec3<f32>(65000.0));
}

struct Taps {
    centre: vec3<f32>,
    top_left: vec3<f32>,
    top_right: vec3<f32>,
    bottom_left: vec3<f32>,
    bottom_right: vec3<f32>,
};

// The five overlapping 2x2 boxes of the 13-tap downsample, each averaged.
fn taps(uv: vec2<f32>) -> Taps {
    let texel = 1.0 / vec2<f32>(textureDimensions(bloom_source));
    let a = tap(uv, texel, -2.0, -2.0);
    let b = tap(uv, texel, 0.0, -2.0);
    let c = tap(uv, texel, 2.0, -2.0);
    let d = tap(uv, texel, -1.0, -1.0);
    let e = tap(uv, texel, 1.0, -1.0);
    let f = tap(uv, texel, -2.0, 0.0);
    let g = tap(uv, texel, 0.0, 0.0);
    let h = tap(uv, texel, 2.0, 0.0);
    let i = tap(uv, texel, -1.0, 1.0);
    let j = tap(uv, texel, 1.0, 1.0);
    let k = tap(uv, texel, -2.0, 2.0);
    let l = tap(uv, texel, 0.0, 2.0);
    let m = tap(uv, texel, 2.0, 2.0);
    var t: Taps;
    t.centre = (d + e + i + j) * 0.25;
    t.top_left = (a + b + f + g) * 0.25;
    t.top_right = (b + c + g + h) * 0.25;
    t.bottom_left = (f + g + k + l) * 0.25;
    t.bottom_right = (g + h + l + m) * 0.25;
    return t;
}

fn karis_weight(c: vec3<f32>) -> f32 {
    return 1.0 / (1.0 + dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)));
}

// The part of `c` above the threshold, with a quadratic knee below it.
fn bright_part(c: vec3<f32>) -> vec3<f32> {
    let brightness = max(c.r, max(c.g, c.b));
    var soft = clamp(brightness - bloom.threshold + bloom.knee, 0.0, 2.0 * bloom.knee);
    soft = soft * soft / (4.0 * bloom.knee + 1e-5);
    let contribution = max(soft, brightness - bloom.threshold) / max(brightness, 1e-5);
    return c * max(contribution, 0.0);
}

// The first level: exposure, Karis-weighted 13 taps, threshold.
@fragment
fn fs_prefilter(v: FullscreenVertex) -> @location(0) vec4<f32> {
    let t = taps(v.uv);
    let w = vec4<f32>(
        karis_weight(t.top_left),
        karis_weight(t.top_right),
        karis_weight(t.bottom_left),
        karis_weight(t.bottom_right),
    ) * 0.125;
    let wc = karis_weight(t.centre) * 0.5;
    let sum = t.centre * wc + t.top_left * w.x + t.top_right * w.y + t.bottom_left * w.z
        + t.bottom_right * w.w;
    let c = sum / (wc + w.x + w.y + w.z + w.w) * bloom.exposure;
    return vec4<f32>(bright_part(c), 1.0);
}

@fragment
fn fs_downsample(v: FullscreenVertex) -> @location(0) vec4<f32> {
    let t = taps(v.uv);
    let c = t.centre * 0.5 + (t.top_left + t.top_right + t.bottom_left + t.bottom_right) * 0.125;
    return vec4<f32>(c, 1.0);
}

// The level below, tent-filtered, added to this level (additive blending).
@fragment
fn fs_upsample(v: FullscreenVertex) -> @location(0) vec4<f32> {
    let texel = bloom.radius / vec2<f32>(textureDimensions(bloom_source));
    var c = tap(v.uv, texel, 0.0, 0.0) * 4.0;
    c += (tap(v.uv, texel, -1.0, 0.0) + tap(v.uv, texel, 1.0, 0.0)
        + tap(v.uv, texel, 0.0, -1.0) + tap(v.uv, texel, 0.0, 1.0)) * 2.0;
    c += tap(v.uv, texel, -1.0, -1.0) + tap(v.uv, texel, 1.0, -1.0)
        + tap(v.uv, texel, -1.0, 1.0) + tap(v.uv, texel, 1.0, 1.0);
    return vec4<f32>(c / 16.0, 1.0);
}
";

/// The uniform block of [`BLOOM_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct BloomParams {
    threshold: f32,
    knee: f32,
    exposure: f32,
    radius: f32,
}

/// Levels of the chain for a scene colour of `width × height`: halving from
/// half resolution down to about 4 texels, at most [`MAX_BLOOM_LEVELS`].
pub(crate) fn levels(width: u32, height: u32) -> u32 {
    let smallest = (width / 2).min(height / 2).max(1);
    (smallest.ilog2().saturating_sub(1)).clamp(1, MAX_BLOOM_LEVELS)
}

/// The mip chain of one scene-colour size.
struct Chain {
    size: (u32, u32),
    levels: u32,
    /// One view per mip, for rendering and sampling.
    mips: Vec<wgpu::TextureView>,
    /// Bind groups sampling mip i (index i), for the level below or above.
    groups: Vec<wgpu::BindGroup>,
    /// Unique per chain, for the tone-mapping pass's bind group.
    id: u64,
    _texture: wgpu::Texture,
}

/// The bloom passes of one device.
pub(crate) struct Bloomer {
    layout: wgpu::BindGroupLayout,
    prefilter: FullscreenPass,
    downsample: FullscreenPass,
    upsample: FullscreenPass,
    params: wgpu::Buffer,
    sampler: wgpu::Sampler,
    chain: Option<Chain>,
    /// The prefilter's bind group and the scene-colour generation it binds.
    source_group: Option<(u64, wgpu::BindGroup)>,
    next_id: u64,
}

/// The result of [`Bloomer::encode`], for the tone-mapping pass.
pub(crate) struct BloomOutput<'a> {
    pub view: &'a wgpu::TextureView,
    pub id: u64,
    pub work: BloomWork,
}

/// A [`Bloomer`] whose pipelines are being created
/// ([`super::Renderer::with_feature_passes`]).
pub(crate) struct BloomPlan {
    layout: wgpu::BindGroupLayout,
    prefilter: PassJob,
    downsample: PassJob,
    upsample: PassJob,
}

impl Bloomer {
    /// Makes the bind group layout and describes the passes (made by
    /// [`BloomPlan::finish`]).
    pub(super) fn plan(device: &wgpu::Device, jobs: &mut FeatureJobs) -> BloomPlan {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("engine bloom"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<BloomParams>() as u64
                        ),
                    },
                    count: None,
                },
            ],
        });
        let mut pass = |entry: &'static str, blend: Option<wgpu::BlendState>| {
            jobs.pass(FeaturePass {
                label: "engine bloom",
                fragment_wgsl: BLOOM_WGSL.to_owned(),
                fragment_entry: Some(entry),
                format: HDR_FORMAT,
                blend,
                layouts: Some(vec![layout.clone()]),
            })
        };
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::REPLACE,
        };
        BloomPlan {
            prefilter: pass("fs_prefilter", None),
            downsample: pass("fs_downsample", None),
            upsample: pass("fs_upsample", Some(additive)),
            layout,
        }
    }
}

impl BloomPlan {
    /// The passes, once their pipelines were created: the first error in
    /// the order prefilter, downsample, upsample.
    pub(super) fn finish(
        self,
        device: &wgpu::Device,
        created: &mut FeatureResults,
    ) -> Result<Bloomer, ShaderError> {
        let label = "engine bloom";
        Ok(Bloomer {
            prefilter: created.pass(self.prefilter, label)?,
            downsample: created.pass(self.downsample, label)?,
            upsample: created.pass(self.upsample, label)?,
            params: create_buffer(
                device,
                "engine bloom params",
                std::mem::size_of::<BloomParams>() as u64,
                wgpu::BufferUsages::UNIFORM,
            ),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("engine bloom"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            layout: self.layout,
            chain: None,
            source_group: None,
            next_id: 1,
        })
    }
}

impl Bloomer {
    fn group(&self, device: &wgpu::Device, source: &wgpu::TextureView) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine bloom"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.params.as_entire_binding(),
                },
            ],
        })
    }

    /// The chain for a scene colour of `size`, re-created when the size
    /// changes.
    fn ensure_chain(&mut self, device: &wgpu::Device, size: (u32, u32), levels: u32) {
        if self
            .chain
            .as_ref()
            .is_none_or(|c| c.size != size || c.levels != levels)
        {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("engine bloom"),
                size: wgpu::Extent3d {
                    width: (size.0 / 2).max(1),
                    height: (size.1 / 2).max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: levels,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
            });
            let mips: Vec<wgpu::TextureView> = (0..levels)
                .map(|mip| {
                    texture.create_view(&wgpu::TextureViewDescriptor {
                        label: Some("engine bloom level"),
                        base_mip_level: mip,
                        mip_level_count: Some(1),
                        ..Default::default()
                    })
                })
                .collect();
            let groups = mips.iter().map(|view| self.group(device, view)).collect();
            let id = self.next_id;
            self.next_id += 1;
            self.chain = Some(Chain {
                size,
                levels,
                mips,
                groups,
                id,
                _texture: texture,
            });
        }
    }

    /// Stages the parameters and records the chain from `scene_hdr` (of
    /// `size`, identified by `generation`). `None` only if the chain could
    /// not be kept, which does not happen.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        uploads: &mut UploadQueue,
        scene_hdr: &wgpu::TextureView,
        generation: u64,
        size: (u32, u32),
        bloom: &Bloom,
        exposure: f32,
        max_levels: u32,
    ) -> Result<Option<BloomOutput<'_>>, RenderError> {
        let levels = levels(size.0, size.1).min(max_levels);
        let texture_bytes = chain_bytes(size, levels)
            .ok_or_else(|| RenderError::InvalidTarget("bloom mip chain is too large".to_owned()))?;
        let params = BloomParams {
            threshold: bloom.threshold,
            knee: bloom.knee,
            exposure,
            radius: bloom.radius,
        };
        uploads.stage_buffer(&self.params, 0, bytemuck::bytes_of(&params))?;
        if self
            .source_group
            .as_ref()
            .is_none_or(|(g, _)| *g != generation)
        {
            self.source_group = Some((generation, self.group(device, scene_hdr)));
        }
        self.ensure_chain(device, size, levels);
        // Both were just set.
        let (Some((_, source)), Some(chain)) = (&self.source_group, &self.chain) else {
            return Ok(None);
        };
        let black = Some(wgpu::Color::BLACK);
        let draw = |pass: &mut FullscreenPass,
                    encoder: &mut wgpu::CommandEncoder,
                    target: &wgpu::TextureView,
                    group: &wgpu::BindGroup,
                    clear: Option<wgpu::Color>| {
            pass.draw(device, encoder, target, HDR_FORMAT, &[group], clear)
                .map_err(RenderError::Shader)
        };
        draw(&mut self.prefilter, encoder, &chain.mips[0], source, black)?;
        for mip in 1..chain.levels as usize {
            draw(
                &mut self.downsample,
                encoder,
                &chain.mips[mip],
                &chain.groups[mip - 1],
                black,
            )?;
        }
        for mip in (0..chain.levels as usize - 1).rev() {
            draw(
                &mut self.upsample,
                encoder,
                &chain.mips[mip],
                &chain.groups[mip + 1],
                None,
            )?;
        }
        Ok(Some(BloomOutput {
            view: &chain.mips[0],
            id: chain.id,
            work: BloomWork {
                base_extent: [chain._texture.width(), chain._texture.height()],
                levels: chain.levels,
                texture_bytes,
            },
        }))
    }

    /// Drops the chain (re-created by the next frame with bloom).
    pub(crate) fn trim(&mut self) {
        self.chain = None;
        self.source_group = None;
    }
}

impl Bloomer {
    pub(super) fn plan_gpu_growth(
        existing: Option<&Self>,
        size: (u32, u32),
        max_levels: u32,
    ) -> Option<u64> {
        let params = if existing.is_none() {
            size_of::<BloomParams>() as u64
        } else {
            0
        };
        let levels = levels(size.0, size.1).min(max_levels);
        if existing
            .and_then(|bloom| bloom.chain.as_ref())
            .is_some_and(|chain| chain.size == size && chain.levels == levels)
        {
            return Some(params);
        }
        chain_bytes(size, levels)?.checked_add(params)
    }

    pub(super) fn inventory(&self, collector: &mut super::budget::Collector) {
        if let Some(chain) = &self.chain {
            collector.texture(super::budget::TextureOwner::PostProcessing, &chain._texture);
            collector.vec(&chain.mips);
            collector.vec(&chain.groups);
        }
        collector.buffer(&self.params);
        collector.pipelines(3, 0, 0, 1);
    }
}

fn chain_bytes(size: (u32, u32), levels: u32) -> Option<u64> {
    super::budget::texture_2d_bytes(
        (size.0 / 2).max(1),
        (size.1 / 2).max(1),
        levels,
        1,
        HDR_FORMAT,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::postfx::{FULLSCREEN_OUTPUT_WGSL, FULLSCREEN_VERTEX_WGSL};
    use crate::shader::validate_wgsl_with_info;

    #[test]
    fn the_shader_validates() {
        let source = format!(
            "const FULLSCREEN_ENCODE_SRGB: bool = false;\n{FULLSCREEN_VERTEX_WGSL}\n\
             {FULLSCREEN_OUTPUT_WGSL}\n{BLOOM_WGSL}"
        );
        validate_wgsl_with_info("bloom", &source).unwrap();
        assert_eq!(std::mem::size_of::<BloomParams>(), 16);
    }

    #[test]
    fn levels_go_down_to_about_four_texels() {
        assert_eq!(levels(1, 1), 1);
        assert_eq!(levels(15, 15), 1);
        assert_eq!(levels(128, 128), 5); // 64, 32, 16, 8, 4
        assert_eq!(levels(128, 96), 4); // 48 high: 48, 24, 12, 6
        assert_eq!(levels(1920, 1080), MAX_BLOOM_LEVELS);
        assert_eq!(levels(8192, 8192), MAX_BLOOM_LEVELS);
    }
}
