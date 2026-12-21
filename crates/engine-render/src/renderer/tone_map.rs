//! High dynamic range rendering: [`ToneMapping`] and the built-in pass that
//! maps the floating-point scene colour into the frame's output.

use crate::error::{RenderError, ShaderError};
use crate::postfx::FullscreenPass;
use crate::upload::UploadQueue;

use super::shared::create_buffer;
use super::{FeatureJobs, FeaturePass, FeatureResults, PassJob};

/// Format of the scene colour while tone mapping is on.
pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// How the renderer turns scene colours into output colours.
///
/// With [`ToneMapping::None`] (the default) the main pass renders straight
/// into the output, and colours above 1 clip there. With any other value the
/// main pass renders into an engine-owned [`HDR_FORMAT`] texture (MSAA
/// resolves into it), and a built-in pass multiplies every pixel by the
/// scene's exposure ([`Scene::exposure`](crate::Scene::exposure)), applies
/// the curve and writes the output, sRGB-encoded where the output format
/// needs it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ToneMapping {
    /// No floating-point scene colour, no tone mapping.
    #[default]
    None,
    /// Exposure only, then clipped to 0..1: for checking an HDR scene
    /// against the unmapped image.
    Clamp,
    /// `c / (1 + c)` per channel.
    Reinhard,
    /// An analytic fit of the ACES filmic curve (Krzysztof Narkowicz, 2015),
    /// applied per channel after scaling by 0.6. Contrasty and saturated:
    /// bright colours shift towards white and hue.
    Aces,
    /// The Khronos PBR Neutral curve: keeps hue and saturation up to a
    /// shoulder near 0.76 and compresses only above it, so material base
    /// colours stay recognisable.
    Neutral,
}

impl ToneMapping {
    /// The value of `tone_operator` that [`TONE_MAPPING_WGSL`]'s
    /// `tone_map` takes for this mapping (`None` has none).
    pub fn wgsl_operator(self) -> Option<u32> {
        match self {
            ToneMapping::None => None,
            ToneMapping::Clamp => Some(0),
            ToneMapping::Reinhard => Some(1),
            ToneMapping::Aces => Some(2),
            ToneMapping::Neutral => Some(3),
        }
    }
}

/// WGSL of the tone-mapping curves, for application post-processing passes
/// that do their own tone mapping (for example hooks that request an
/// intermediate format, where the renderer leaves the output to them).
///
/// `tone_map(color: vec3<f32>, tone_operator: u32) -> vec3<f32>` takes a
/// linear colour (already multiplied by the exposure) and returns a linear
/// colour in 0..1; encode it for the output, e.g. with
/// [`FULLSCREEN_OUTPUT_WGSL`](crate::postfx::FULLSCREEN_OUTPUT_WGSL)'s
/// `fullscreen_output`. `tone_operator` is
/// [`ToneMapping::wgsl_operator`]. The individual curves are
/// `tone_map_reinhard`, `tone_map_aces` and `tone_map_neutral`.
pub const TONE_MAPPING_WGSL: &str = "
fn tone_map_reinhard(c: vec3<f32>) -> vec3<f32> {
    return c / (vec3<f32>(1.0) + c);
}

// Analytic fit of the ACES filmic curve by Krzysztof Narkowicz (2015),
// with his suggested input scale of 0.6.
fn tone_map_aces(color: vec3<f32>) -> vec3<f32> {
    let c = color * 0.6;
    return clamp(
        (c * (2.51 * c + vec3<f32>(0.03))) / (c * (2.43 * c + vec3<f32>(0.59)) + vec3<f32>(0.14)),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
}

// The Khronos PBR Neutral tone mapper, implemented from its published
// specification: a small toe offset, then a shoulder that compresses only
// the brightest channel's excess and desaturates towards white.
fn tone_map_neutral(color: vec3<f32>) -> vec3<f32> {
    let start_compression = 0.8 - 0.04;
    let desaturation = 0.15;
    let x = min(color.r, min(color.g, color.b));
    var offset = 0.04;
    if x < 0.08 {
        offset = x - 6.25 * x * x;
    }
    var c = color - vec3<f32>(offset);
    let peak = max(c.r, max(c.g, c.b));
    if peak < start_compression {
        return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let d = 1.0 - start_compression;
    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    c = c * (new_peak / peak);
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return clamp(mix(c, vec3<f32>(new_peak), g), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tone_map(color: vec3<f32>, tone_operator: u32) -> vec3<f32> {
    let c = max(color, vec3<f32>(0.0));
    switch tone_operator {
        case 1u: { return tone_map_reinhard(c); }
        case 2u: { return tone_map_aces(c); }
        case 3u: { return tone_map_neutral(c); }
        default: { return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)); }
    }
}
";

/// The fragment shader of the built-in tone-mapping pass. The scene colour
/// has the output's size, so each pixel loads its own texel. The bloom (a
/// black 1×1 texture without bloom) is already multiplied by the exposure.
const PASS_WGSL: &str = "
struct ToneParams {
    exposure: f32,
    tone_operator: u32,
    bloom_intensity: f32,
    _pad: u32,
};

@group(0) @binding(0) var scene_hdr: texture_2d<f32>;
@group(0) @binding(1) var<uniform> tone: ToneParams;
@group(0) @binding(2) var bloom_texture: texture_2d<f32>;
@group(0) @binding(3) var bloom_sampler: sampler;

@fragment
fn fs_main(v: FullscreenVertex) -> @location(0) vec4<f32> {
    let texel = textureLoad(scene_hdr, vec2<i32>(v.position.xy), 0);
    let glow = textureSampleLevel(bloom_texture, bloom_sampler, v.uv, 0.0).rgb;
    let hdr = texel.rgb * tone.exposure + glow * tone.bloom_intensity;
    let rgb = tone_map(hdr, tone.tone_operator);
    return fullscreen_output(vec4<f32>(rgb, clamp(texel.a, 0.0, 1.0)));
}
";

fn graded_source() -> String {
    let pass = PASS_WGSL.replace(
        "let rgb = tone_map(hdr, tone.tone_operator);",
        "let rgb = color_grade(tone_map(hdr, tone.tone_operator));",
    );
    let strip = include_str!("grade/strip.wgsl");
    format!("{TONE_MAPPING_WGSL}\n{strip}\n{pass}")
}

/// The uniform block of [`PASS_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct ToneParams {
    exposure: f32,
    tone_operator: u32,
    bloom_intensity: f32,
    pad: u32,
}

/// The bloom the tone-mapping pass adds: mip 0 of the chain, its id (for
/// the bind group cache) and its weight.
pub(crate) struct BloomInput<'a> {
    pub view: &'a wgpu::TextureView,
    pub id: u64,
    pub intensity: f32,
}

pub(super) struct GradeInput<'a> {
    pub(super) view: &'a wgpu::TextureView,
    pub(super) epoch: u64,
}

#[derive(Debug, PartialEq, Eq)]
struct ToneBindings {
    scene: u64,
    bloom: u64,
    grade: Option<u64>,
}

/// The built-in tone-mapping pass of one device.
#[derive(Debug)]
pub(crate) struct ToneMapper {
    pass: FullscreenPass,
    graded: Option<FullscreenPass>,
    params: wgpu::Buffer,
    sampler: wgpu::Sampler,
    /// Bound instead of the bloom when there is none.
    no_bloom: wgpu::TextureView,
    /// The inputs of the active output transform.
    group: Option<(ToneBindings, wgpu::BindGroup)>,
}

/// A [`ToneMapper`] whose pipeline is being created
/// ([`super::Renderer::with_feature_passes`]).
pub(crate) struct ToneMapPlan {
    pass: PassJob,
}

impl ToneMapper {
    /// Describes the pass with a pipeline for `format` (made by
    /// [`ToneMapPlan::finish`]).
    pub(super) fn plan(jobs: &mut FeatureJobs, format: wgpu::TextureFormat) -> ToneMapPlan {
        ToneMapPlan {
            pass: jobs.pass(FeaturePass {
                label: "engine tone mapping",
                fragment_wgsl: format!("{TONE_MAPPING_WGSL}\n{PASS_WGSL}"),
                fragment_entry: None,
                format,
                blend: None,
                layouts: None,
            }),
        }
    }

    pub(super) fn plan_grade(jobs: &mut FeatureJobs, format: wgpu::TextureFormat) -> ToneMapPlan {
        ToneMapPlan {
            pass: jobs.pass(FeaturePass {
                label: "engine graded tone mapping",
                fragment_wgsl: graded_source(),
                fragment_entry: None,
                format,
                blend: None,
                layouts: None,
            }),
        }
    }

    pub(super) fn has_grade(&self) -> bool {
        self.graded.is_some()
    }

    pub(super) fn finish_grade(
        &mut self,
        plan: ToneMapPlan,
        created: &mut FeatureResults,
    ) -> Result<(), ShaderError> {
        self.graded = Some(created.pass(plan.pass, "engine graded tone mapping")?);
        Ok(())
    }

    pub(super) fn clear_grade_binding(&mut self) {
        if self
            .group
            .as_ref()
            .is_some_and(|(key, _)| key.grade.is_some())
        {
            self.group = None;
        }
    }
}

pub(super) const fn allocation_bytes() -> u64 {
    size_of::<ToneParams>() as u64 + 8
}

impl ToneMapPlan {
    /// The pass, once its pipeline was created.
    pub(super) fn finish(
        self,
        device: &wgpu::Device,
        created: &mut FeatureResults,
    ) -> Result<ToneMapper, ShaderError> {
        let pass = created.pass(self.pass, "engine tone mapping")?;
        let params = create_buffer(
            device,
            "engine tone mapping params",
            std::mem::size_of::<ToneParams>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let no_bloom = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("engine no bloom"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("engine bloom composite"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Ok(ToneMapper {
            pass,
            graded: None,
            params,
            sampler,
            no_bloom,
            group: None,
        })
    }
}

impl ToneMapper {
    /// Stages this frame's parameters and records the pass from `scene_hdr`
    /// (identified by `generation`, see
    /// [`FrameContext::scene_color_generation`](crate::FrameContext::scene_color_generation))
    /// into `output`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        uploads: &mut UploadQueue,
        scene_hdr: &wgpu::TextureView,
        generation: u64,
        output: &wgpu::TextureView,
        output_format: wgpu::TextureFormat,
        mapping: ToneMapping,
        exposure: f32,
        bloom: Option<BloomInput<'_>>,
        grade: Option<GradeInput<'_>>,
    ) -> Result<bool, RenderError> {
        let Some(tone_operator) = mapping.wgsl_operator() else {
            return Ok(false);
        };
        let params = ToneParams {
            exposure,
            tone_operator,
            bloom_intensity: bloom.as_ref().map_or(0.0, |b| b.intensity),
            pad: 0,
        };
        uploads.stage_buffer(&self.params, 0, bytemuck::bytes_of(&params))?;
        let pass = if grade.is_some() {
            self.graded.as_mut().ok_or_else(|| {
                RenderError::Shader(ShaderError::Interface {
                    name: "engine graded tone mapping".to_owned(),
                    message: "graded pass is unavailable".to_owned(),
                })
            })?
        } else {
            &mut self.pass
        };
        let key = ToneBindings {
            scene: generation,
            bloom: bloom.as_ref().map_or(0, |b| b.id),
            grade: grade.as_ref().map(|g| g.epoch),
        };
        if self.group.as_ref().is_none_or(|(cached, _)| *cached != key) {
            let layout = pass.bind_group_layout(0).ok_or_else(|| {
                RenderError::Shader(ShaderError::Interface {
                    name: "engine tone mapping".to_owned(),
                    message: "no bind group 0".to_owned(),
                })
            })?;
            let glow = bloom.as_ref().map_or(&self.no_bloom, |b| b.view);
            let entries = [
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(scene_hdr),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(glow),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(
                        grade.as_ref().map_or(scene_hdr, |grade| grade.view),
                    ),
                },
            ];
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("engine tone mapping"),
                layout,
                entries: &entries[..4 + usize::from(grade.is_some())],
            });
            self.group = Some((key, group));
        }
        let Some((_, group)) = &self.group else {
            return Ok(false);
        };
        pass.draw(
            device,
            encoder,
            output,
            output_format,
            &[group],
            Some(wgpu::Color::BLACK),
        )
        .map_err(RenderError::Shader)?;
        Ok(true)
    }
}

impl ToneMapper {
    pub(super) fn inventory(&self, collector: &mut super::budget::Collector) {
        collector.view(super::budget::TextureOwner::PostProcessing, &self.no_bloom);
        collector.buffer(&self.params);
        collector.pipelines(1 + usize::from(self.graded.is_some()), 0, 0, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::postfx::{FULLSCREEN_OUTPUT_WGSL, FULLSCREEN_VERTEX_WGSL};
    use crate::shader::{contains_private_var, validate_wgsl_with_info};

    #[test]
    fn the_pass_shader_validates() {
        let source = format!(
            "const FULLSCREEN_ENCODE_SRGB: bool = true;\n{FULLSCREEN_VERTEX_WGSL}\n\
             {FULLSCREEN_OUTPUT_WGSL}\n{TONE_MAPPING_WGSL}\n{PASS_WGSL}"
        );
        validate_wgsl_with_info("tone mapping", &source).unwrap();
        assert!(!contains_private_var(TONE_MAPPING_WGSL));
        assert!(!contains_private_var(PASS_WGSL));
    }

    #[test]
    fn the_graded_pass_shader_validates() {
        let graded = graded_source();
        assert!(graded.contains("color_grade(tone_map"));
        let source = format!(
            "const FULLSCREEN_ENCODE_SRGB: bool = false;\n{FULLSCREEN_VERTEX_WGSL}\n{FULLSCREEN_OUTPUT_WGSL}\n{graded}"
        );
        validate_wgsl_with_info("grade", &source).unwrap();
    }

    #[test]
    fn the_params_match_the_wgsl_block() {
        assert_eq!(std::mem::size_of::<ToneParams>(), 16);
    }

    #[test]
    fn operators_are_distinct() {
        let all = [
            ToneMapping::Clamp,
            ToneMapping::Reinhard,
            ToneMapping::Aces,
            ToneMapping::Neutral,
        ];
        let mut ops: Vec<u32> = all.iter().filter_map(|m| m.wgsl_operator()).collect();
        ops.dedup();
        assert_eq!(ops.len(), all.len());
        assert_eq!(ToneMapping::None.wgsl_operator(), None);
        assert_eq!(ToneMapping::default(), ToneMapping::None);
    }
}
