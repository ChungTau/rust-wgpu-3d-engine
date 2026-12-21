//! Order-independent transparency on Apple GPUs (experimental): weighted
//! blended transparency whose sums stay in tile memory.
//!
//! Under [`RenderSettings::order_independent_transparency`](crate::RenderSettings::order_independent_transparency)
//! the main pass has two more colour targets, memoryless: the sum of the
//! blended fragments' premultiplied colour and alpha, each weighted by depth
//! (`OIT_ACCUM_FORMAT`), and the product of their 1 − alpha
//! (`OIT_REVEAL_FORMAT`). The built-in shaders' `fs_oit` entry points add to
//! them; opaque and other draws leave them alone (empty write masks). After
//! the last such draw, one full-screen draw in the same pass reads both back
//! with Metal framebuffer fetch (an MSL fragment stage) and blends the
//! weighted average colour over the scene with coverage 1 − product. The
//! sums never leave tile memory.
//!
//! WGSL has no way to read a colour attachment, so the composite needs the
//! passthrough MSL stage, and so the experimental-metal feature, Metal and a
//! GPU with framebuffer fetch (Apple GPUs; not the iOS simulator).

#[cfg(feature = "experimental-metal")]
use crate::renderer::precache::metrics::PipelineDevice;

use std::collections::HashMap;

use crate::pipeline::TargetKey;

/// The composite's vertex stage: one triangle over the target.
#[cfg_attr(not(feature = "experimental-metal"), allow(dead_code))]
const COMPOSITE_WGSL: &str = r#"
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}
"#;

/// The composite's fragment stage. `ENCODE` turns the colour into what a
/// target that is not sRGB expects (as the built-in shaders'
/// `encode_output` does).
#[cfg_attr(not(feature = "experimental-metal"), allow(dead_code))]
const COMPOSITE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct CompositeOutput {
    float4 color [[color(0)]];
};

static float3 linear_to_srgb(float3 c) {
    float3 x = clamp(c, 0.0, 1.0);
    float3 low = x * 12.92;
    float3 high = 1.055 * pow(x, float3(1.0 / 2.4)) - 0.055;
    return select(high, low, x <= 0.0031308);
}

fragment CompositeOutput fs_main(float4 accum [[color(1)]], float reveal [[color(2)]]) {
    float coverage = 1.0 - reveal;
    float3 average = accum.rgb / max(accum.a, 1e-5);
    CompositeOutput out;
    out.color = float4(ENCODE(average), coverage);
    return out;
}
"#;

/// Whether this build includes order-independent transparency: the
/// `experimental-metal` feature, and not the iOS simulator (whose GPU has no
/// framebuffer fetch).
pub(super) const fn in_build() -> bool {
    cfg!(feature = "experimental-metal") && !cfg!(target_abi = "sim")
}

/// Whether `device` can run order-independent transparency: passthrough
/// shaders on Metal, and an Apple GPU (framebuffer fetch). Says nothing
/// about the build ([`in_build`]).
pub(super) fn on_device(device: &wgpu::Device) -> bool {
    let info = device.adapter_info();
    device
        .features()
        .contains(wgpu::Features::PASSTHROUGH_SHADERS)
        && info.backend == wgpu::Backend::Metal
        && info.name.starts_with("Apple")
}

/// Whether this build and `device` can run order-independent transparency.
#[cfg(all(test, feature = "experimental-metal"))]
pub(super) fn supported(device: &wgpu::Device) -> bool {
    in_build() && on_device(device)
}

/// The composite pipelines, per target and sRGB encoding.
#[derive(Default)]
pub(super) struct Composite {
    pipelines: HashMap<(TargetKey, bool), Option<wgpu::RenderPipeline>>,
}

impl Composite {
    /// The composite pipeline for `target` (with `encode_srgb` for targets
    /// the shaders encode themselves). `None` if it could not be created,
    /// with the error in `errors` the first time.
    pub(super) fn pipeline(
        &mut self,
        device: &wgpu::Device,
        target: &TargetKey,
        encode_srgb: bool,
        errors: &mut Vec<crate::RenderError>,
    ) -> Option<&wgpu::RenderPipeline> {
        self.pipelines
            .entry((*target, encode_srgb))
            .or_insert_with(|| {
                let (pipeline, error) =
                    crate::scope::capture(device, || create(device, target, encode_srgb));
                match (pipeline, error) {
                    (Some(pipeline), None) => Some(pipeline),
                    (_, error) => {
                        errors.push(crate::RenderError::Shader(crate::ShaderError::Device {
                            name: "engine transparency composite".to_owned(),
                            message: error.unwrap_or_else(|| {
                                "order-independent transparency is not available".to_owned()
                            }),
                        }));
                        None
                    }
                }
            })
            .as_ref()
    }

    pub(super) fn clear(&mut self) {
        self.pipelines.clear();
    }
}

#[cfg(feature = "experimental-metal")]
#[allow(unsafe_code)]
fn create(
    device: &wgpu::Device,
    target: &TargetKey,
    encode_srgb: bool,
) -> Option<wgpu::RenderPipeline> {
    let vertex = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("engine transparency composite"),
        source: wgpu::ShaderSource::Wgsl(COMPOSITE_WGSL.into()),
    });
    let msl = COMPOSITE_MSL.replace(
        "ENCODE(average)",
        if encode_srgb {
            "linear_to_srgb(average)"
        } else {
            "average"
        },
    );
    let entry_points = [wgpu::PassthroughShaderEntryPoint {
        name: "fs_main".into(),
        workgroup_size: (0, 0, 0),
    }];
    // SAFETY: the source above is a complete MSL fragment stage named in
    // `entry_points`; it reads only colour attachments 1 and 2, which every
    // pipeline of a target with `oit` has (`pipeline::color_targets`), and
    // writes attachment 0. The encode creates it only when the feature resolved
    // in effect (`features::resolve`): `on_device` checked that the device
    // takes passthrough shaders on Metal.
    let fragment = unsafe {
        device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
            label: Some("engine transparency composite"),
            entry_points: std::borrow::Cow::Borrowed(&entry_points),
            msl: Some(msl.into()),
            ..Default::default()
        })
    };
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("engine transparency composite"),
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    let targets = crate::pipeline::color_targets(
        target,
        Some(wgpu::ColorTargetState {
            format: target.color,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        }),
        false,
    );
    Some(
        device.create_feature_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("engine transparency composite"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &vertex,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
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
                module: &fragment,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        }),
    )
}

#[cfg(not(feature = "experimental-metal"))]
fn create(
    _device: &wgpu::Device,
    _target: &TargetKey,
    _encode_srgb: bool,
) -> Option<wgpu::RenderPipeline> {
    None
}

impl Composite {
    pub(super) fn inventory(&self, collector: &mut super::budget::Collector) {
        let installed = self.pipelines.values().flatten().count();
        collector.pipelines(installed, self.pipelines.len() - installed, 0, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_vertex_stage_validates() {
        let module = naga::front::wgsl::parse_str(COMPOSITE_WGSL).expect("parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("valid");
        assert!(COMPOSITE_MSL.contains("fragment CompositeOutput fs_main("));
    }

    #[cfg(feature = "experimental-metal")]
    mod gpu {
        use super::*;
        use crate::{
            BlendMode, Engine, EngineConfig, FeatureStatus, GpuConfig, Material, Node,
            OffscreenTarget, RenderError, RenderMode, RenderSettings, RenderStats, ToneMapping,
        };
        use engine_core::{
            Camera, Color, ImageData,
            glam::{Mat4, Vec2, Vec3},
            primitives,
        };

        const SIZE: u32 = 32;
        const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

        fn engine(render: RenderSettings) -> Option<Engine> {
            if !in_build() {
                return None;
            }
            let gpu = GpuConfig {
                passthrough_shaders: true,
                ..GpuConfig::default()
            };
            let config = EngineConfig {
                render,
                mode: RenderMode::OnDemand,
                headless_size: (SIZE, SIZE),
                ..EngineConfig::default()
            };
            let required = std::env::var_os("W3D_REQUIRE_GPU").is_some();
            let mut engine = match Engine::new_headless(&gpu, config) {
                Ok(engine) if supported(engine.device()) => engine,
                Ok(_) if required && cfg!(target_vendor = "apple") => {
                    panic!("Metal without order-independent transparency")
                }
                Err(e) if required && cfg!(target_vendor = "apple") => {
                    panic!("engine creation failed: {e}")
                }
                _ => return None,
            };
            let scene = engine.scene_mut();
            scene.set_camera(Camera::orthographic(2.0, 0.1, 100.0).looking_at(
                Vec3::new(0.0, 0.0, 5.0),
                Vec3::ZERO,
                Vec3::Y,
            ));
            let mesh = scene.add_mesh(primitives::quad(Vec2::ONE)).expect("mesh");
            for (colour, blend, z) in [
                (Color::rgb(1.2, 0.6, 0.2), BlendMode::Opaque, -1.0),
                (Color::new(1.0, 0.1, 0.1, 0.5), BlendMode::AlphaBlend, 0.0),
                (Color::new(0.0, 0.1, 1.0, 0.5), BlendMode::AlphaBlend, 0.5),
            ] {
                let material = scene
                    .add_material(Material::unlit(colour).with_blend(blend))
                    .expect("material");
                scene.add_node(
                    Node::new(mesh, material)
                        .with_transform(Mat4::from_translation(Vec3::new(0.0, 0.0, z))),
                );
            }
            Some(engine)
        }

        fn settings() -> RenderSettings {
            RenderSettings {
                order_independent_transparency: true,
                sample_count: 1,
                ..RenderSettings::default()
            }
        }

        fn target(engine: &Engine, size: u32) -> OffscreenTarget {
            OffscreenTarget::new(engine.device(), size, size, FORMAT).expect("target")
        }

        fn frame(engine: &mut Engine, size: u32) -> (RenderStats, ImageData) {
            let target = target(engine, size);
            let stats = engine.render_to(&target).expect("render");
            let image = target
                .read_pixels(engine.device(), engine.queue())
                .expect("pixels");
            let errors = engine.take_errors();
            assert!(errors.is_empty(), "{errors:?}");
            (stats, image)
        }

        fn attempts(engine: &Engine) -> usize {
            engine.renderer().attachments.oit_test.attempts
        }

        fn status(engine: &Engine) -> FeatureStatus {
            engine
                .effective_features()
                .expect("features of encoded frame")
                .order_independent_transparency
        }

        /// Without the composite, blended draws are drawn sorted, as without the
        /// setting, instead of adding to sums that never reach the target.
        #[test]
        fn without_the_composite_blended_draws_are_sorted() {
            let sorted_settings = RenderSettings {
                order_independent_transparency: false,
                ..settings()
            };
            let (Some(mut broken), Some(mut working), Some(mut sorted)) = (
                engine(settings()),
                engine(settings()),
                engine(sorted_settings),
            ) else {
                return;
            };
            let key = TargetKey {
                color: FORMAT,
                depth: broken.renderer().settings().depth_format,
                samples: 1,
                oit: true,
            };
            broken
                .renderer_mut()
                .composite
                .pipelines
                .insert((key, false), None);
            let (stats, image) = frame(&mut broken, SIZE);
            let (working_stats, _) = frame(&mut working, SIZE);
            let (_, expected) = frame(&mut sorted, SIZE);
            assert_eq!(working_stats.transparency_draw_calls, 2);
            assert_eq!(stats.transparency_draw_calls, 0);
            assert_eq!(image.pixels, expected.pixels);
            assert_eq!(status(&broken), FeatureStatus::UnsupportedDevice);
        }

        #[test]
        fn rejected_attachments_keep_sorted_pixels_and_base_samples() {
            let sorted_settings = RenderSettings {
                order_independent_transparency: false,
                ..settings()
            };
            let (Some(mut rejected), Some(mut sorted)) =
                (engine(settings()), engine(sorted_settings))
            else {
                return;
            };
            rejected
                .renderer_mut()
                .attachments
                .oit_test
                .reject_revealage = true;
            let mut allocations = 0;
            for tone_mapping in [ToneMapping::None, ToneMapping::Reinhard] {
                let mut resolved_counts = std::collections::BTreeSet::new();
                for requested in [1, 4, 8] {
                    let render = RenderSettings {
                        sample_count: requested,
                        tone_mapping,
                        ..sorted_settings
                    };
                    sorted.renderer_mut().set_settings(render);
                    rejected.renderer_mut().set_settings(RenderSettings {
                        order_independent_transparency: true,
                        ..render
                    });

                    let (reference, expected) = frame(&mut sorted, SIZE);
                    let samples = reference.sample_count;
                    eprintln!("{tone_mapping:?}: requested {requested}x, base {samples}x");
                    allocations += usize::from(resolved_counts.insert(samples));
                    let (stats, image) = frame(&mut rejected, SIZE);
                    assert_eq!(stats.transparency_draw_calls, 0);
                    assert_eq!(stats.sample_count, samples);
                    assert_eq!(
                        image.pixels, expected.pixels,
                        "{tone_mapping:?}, {requested}x"
                    );
                    assert_eq!(status(&rejected), FeatureStatus::UnsupportedDevice);
                    let features = rejected.renderer().effective_features().expect("features");
                    assert_eq!(features.requested_sample_count, requested);
                    assert_eq!(features.sample_count, samples);
                    assert_eq!(attempts(&rejected), allocations);

                    let generation = rejected.renderer().attachments.generation;
                    let (repeated, repeated_image) = frame(&mut rejected, SIZE);
                    assert_eq!(repeated.sample_count, samples);
                    assert_eq!(repeated_image.pixels, expected.pixels);
                    assert_eq!(rejected.renderer().attachments.generation, generation);
                    assert_eq!(attempts(&rejected), allocations);
                }
            }
        }

        #[test]
        fn attachment_rejections_follow_resize_trim_and_device_recreation() {
            let Some(mut engine) = engine(settings()) else {
                return;
            };
            engine.renderer_mut().attachments.oit_test.reject_revealage = true;
            frame(&mut engine, SIZE);
            assert_eq!(attempts(&engine), 1);
            assert_eq!(status(&engine), FeatureStatus::UnsupportedDevice);

            // A distinct size can use OIT, and revisiting the first size
            // keeps its known rejection even after allocating new base textures.
            engine.renderer_mut().attachments.oit_test.reject_revealage = false;
            assert_eq!(frame(&mut engine, SIZE + 1).0.transparency_draw_calls, 2);
            assert_eq!(status(&engine), FeatureStatus::On);
            assert_eq!(attempts(&engine), 2);
            assert_eq!(frame(&mut engine, SIZE).0.transparency_draw_calls, 0);
            assert_eq!(status(&engine), FeatureStatus::UnsupportedDevice);
            assert_eq!(attempts(&engine), 2);

            engine.renderer_mut().trim();
            assert_eq!(frame(&mut engine, SIZE).0.transparency_draw_calls, 2);
            assert_eq!(status(&engine), FeatureStatus::On);
            assert_eq!(attempts(&engine), 1);

            engine.renderer_mut().attachments.oit_test.reject_revealage = true;
            frame(&mut engine, SIZE + 1);
            assert_eq!(status(&engine), FeatureStatus::UnsupportedDevice);
            let generation = engine.renderer().device_generation();
            let previous_device = engine.device().clone();
            engine.recover_device().expect("recreate device");
            assert_ne!(engine.renderer().device_generation(), generation);
            assert_ne!(engine.device(), &previous_device);
            assert!(engine.effective_features().is_none());
            assert_eq!(frame(&mut engine, SIZE + 1).0.transparency_draw_calls, 2);
            assert_eq!(status(&engine), FeatureStatus::On);
            assert_eq!(attempts(&engine), 1);
        }

        #[test]
        fn base_and_transient_attachment_failures_still_fail_the_frame() {
            let Some(mut engine) = engine(settings()) else {
                return;
            };
            let target = target(&engine, SIZE);
            engine.renderer_mut().set_settings(RenderSettings {
                // Even on a device that supports BC1, it cannot be rendered to.
                depth_format: Some(wgpu::TextureFormat::Bc1RgbaUnorm),
                ..settings()
            });
            let error = engine
                .render_to(&target)
                .expect_err("base attachment must fail");
            assert!(
                matches!(error, RenderError::InvalidTarget(message) if message.starts_with("cannot create 32x32 attachments"))
            );
            assert_eq!(attempts(&engine), 0);

            engine.renderer_mut().set_settings(settings());
            engine.renderer_mut().attachments.oit_test.reject_revealage = true;
            let injected = [
                wgpu::Error::OutOfMemory {
                    source: "injected allocation failure".into(),
                },
                wgpu::Error::Internal {
                    source: "injected backend failure".into(),
                    description: "injected backend failure".into(),
                },
            ];
            for (i, error) in injected.into_iter().enumerate() {
                let message = error.to_string();
                engine.renderer_mut().attachments.oit_test.device_error = Some(error);
                let error = engine
                    .render_to(&target)
                    .expect_err("backend failure must reach caller");
                assert_eq!(error, RenderError::InvalidTarget(message));
                assert_eq!(attempts(&engine), i + 1);
                assert!(engine.effective_features().is_none());
            }

            // A subsequent frame can use the same target and retry the OIT
            // allocation. Neither transient error became a cached rejection.
            engine.renderer_mut().attachments.oit_test.reject_revealage = false;
            assert_eq!(frame(&mut engine, SIZE).0.transparency_draw_calls, 2);
            assert_eq!(status(&engine), FeatureStatus::On);
            assert_eq!(attempts(&engine), 3);
        }
    }
}
