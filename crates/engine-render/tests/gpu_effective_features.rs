//! GPU tests of `Renderer::effective_features` / `Engine::effective_features`: nothing is
//! reported before a frame or after new settings, hooks or a device; each optional feature
//! reports whether it was in effect and why not, and the report agrees with what the frame did
//! (`RenderStats`).

mod common;

use common::*;
use engine_render::prelude::*;
use engine_render::{
    AmbientOcclusion, BlendMode, Bloom, EffectiveFeatures, FeatureStatus, RenderFeatures,
    RenderMode,
};

const SIZE: u32 = 64;

fn settings() -> RenderSettings {
    RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    }
}

/// An engine with an opaque lit cube (which the depth prepass draws) and a blended quad in
/// front of it.
fn scene_engine(render: RenderSettings) -> Option<Engine> {
    let mut engine = engine_with(SIZE, SIZE, render)?;
    populate(&mut engine);
    Some(engine)
}

fn populate(engine: &mut Engine) {
    let scene = engine.scene_mut();
    scene.set_camera(front_camera());
    let cube = scene.add_mesh(primitives::cube(1.0)).expect("mesh");
    let lit = scene
        .add_material(Material::lit(Color::rgb(0.8, 0.4, 0.2)))
        .expect("material");
    scene.add_node(Node::new(cube, lit));
    let quad = scene
        .add_mesh(primitives::quad(Vec2::splat(1.0)))
        .expect("mesh");
    let blended = scene
        .add_material(
            Material::unlit(Color::new(0.2, 0.4, 1.0, 0.5)).with_blend(BlendMode::AlphaBlend),
        )
        .expect("material");
    scene.add_node(
        Node::new(quad, blended).with_transform(Mat4::from_translation(Vec3::new(0.0, 0.0, 1.0))),
    );
}

/// Renders a frame and returns its stats and the engine's report of it, which must agree with
/// the renderer's on everything but the requested sample count.
fn frame(engine: &mut Engine) -> (RenderStats, EffectiveFeatures) {
    frame_checked(engine, |errors| errors.is_empty())
}

/// [`frame`], with the errors the frame may leave accepted by `accept`.
fn frame_checked(
    engine: &mut Engine,
    accept: impl Fn(&[RenderError]) -> bool,
) -> (RenderStats, EffectiveFeatures) {
    let target = OffscreenTarget::new(
        engine.device(),
        SIZE,
        SIZE,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .expect("target");
    let stats = engine.render_to(&target).expect("render");
    let errors = engine.take_errors();
    assert!(accept(&errors), "{errors:?}");
    let features = engine.effective_features().expect("a frame was rendered");
    let renderer = engine
        .renderer()
        .effective_features()
        .expect("the renderer's");
    assert_eq!(
        renderer.requested_sample_count,
        engine.renderer().settings().sample_count
    );
    let mut expected = renderer;
    expected.requested_sample_count = features.requested_sample_count;
    assert_eq!(expected, features);
    assert_eq!(features.sample_count, stats.sample_count);
    assert_eq!(
        features.requested(),
        RenderFeatures::of(&engine.renderer().settings()),
        "requested() is the settings' mask"
    );
    (stats, features)
}

#[test]
fn nothing_is_reported_before_a_frame_or_after_new_settings_hooks_or_device() {
    let Some(mut engine) = scene_engine(settings()) else {
        return;
    };
    assert_eq!(engine.effective_features(), None, "before the first frame");
    assert_eq!(engine.renderer().effective_features(), None);
    let (stats, features) = frame(&mut engine);
    assert_eq!(features.requested(), RenderFeatures::NONE);
    assert_eq!(features.effective(), RenderFeatures::NONE);
    for status in [
        features.depth_prepass,
        features.occlusion_culling,
        features.tiled_lighting,
        features.order_independent_transparency,
        features.ambient_occlusion,
        features.bloom,
        features.tone_mapping,
    ] {
        assert_eq!(status, FeatureStatus::Off);
    }
    assert_eq!(stats.prepass_draw_calls, 0);
    assert_eq!(
        (features.requested_sample_count, features.sample_count),
        (1, 1)
    );

    // Equal settings keep the report; new ones clear it until the next frame.
    let same = engine.renderer().settings();
    engine.renderer_mut().set_settings(same);
    assert_eq!(engine.effective_features(), Some(features));
    engine.renderer_mut().set_settings(RenderSettings {
        depth_prepass: true,
        ..same
    });
    assert_eq!(engine.effective_features(), None, "new settings");
    let (stats, features) = frame(&mut engine);
    assert_eq!(features.depth_prepass, FeatureStatus::On);
    assert_eq!(features.effective(), RenderFeatures::DEPTH_PREPASS);
    assert!(stats.prepass_draw_calls > 0, "{stats:?}");

    engine.renderer_mut().invalidate_device();
    assert_eq!(engine.effective_features(), None, "a new device");
    frame(&mut engine);
    engine.set_hooks(Box::new(Intermediate));
    assert_eq!(engine.effective_features(), None, "new hooks");
    frame(&mut engine);
    engine.take_hooks();
    assert_eq!(engine.effective_features(), None, "hooks removed");
    frame(&mut engine);
    engine.recover_device().expect("recover");
    assert_eq!(engine.effective_features(), None, "a recovered device");
    // Recovery gives the renderer the engine's configuration again: no prepass.
    let (stats, features) = frame(&mut engine);
    assert_eq!(features.depth_prepass, FeatureStatus::Off);
    assert_eq!(stats.prepass_draw_calls, 0);
}

#[test]
fn ambient_occlusion_implies_the_depth_prepass() {
    let Some(mut engine) = scene_engine(settings()) else {
        return;
    };
    engine
        .scene_mut()
        .set_ambient_occlusion(Some(AmbientOcclusion::default()));
    let (stats, features) = frame(&mut engine);
    assert_eq!(features.ambient_occlusion, FeatureStatus::On);
    assert_eq!(features.depth_prepass, FeatureStatus::Implied);
    assert_eq!(features.requested(), RenderFeatures::NONE);
    assert_eq!(features.effective(), RenderFeatures::DEPTH_PREPASS);
    assert!(stats.prepass_draw_calls > 0, "{stats:?}");
    assert_eq!(stats.ambient_occlusion_passes, 2);
}

#[test]
fn features_that_need_depth_report_no_depth_buffer() {
    let Some(mut engine) = scene_engine(RenderSettings {
        depth_format: None,
        depth_prepass: true,
        occlusion_culling: true,
        tiled_lighting: true,
        ..settings()
    }) else {
        return;
    };
    engine
        .scene_mut()
        .set_ambient_occlusion(Some(AmbientOcclusion::default()));
    let (stats, features) = frame(&mut engine);
    for status in [
        features.depth_prepass,
        features.occlusion_culling,
        features.ambient_occlusion,
    ] {
        assert_eq!(status, FeatureStatus::NoDepthBuffer);
    }
    // Tiled lighting needs no depth.
    assert_eq!(features.tiled_lighting, FeatureStatus::On);
    assert_eq!(features.effective(), RenderFeatures::TILED_LIGHTING);
    assert_eq!(
        features.requested(),
        RenderFeatures::DEPTH_PREPASS
            .with(RenderFeatures::OCCLUSION_CULLING)
            .with(RenderFeatures::TILED_LIGHTING)
    );
    assert_eq!(stats.prepass_draw_calls, 0);
    assert_eq!(stats.ambient_occlusion_passes, 0);
    assert_eq!(stats.occlusion_tested_instances, 0);
    assert_eq!(stats.light_tiles, 0);
}

#[test]
fn culling_and_tiled_lighting_report_what_the_frame_ran() {
    let Some(mut engine) = scene_engine(RenderSettings {
        occlusion_culling: true,
        tiled_lighting: true,
        ..settings()
    }) else {
        return;
    };
    let (stats, features) = frame(&mut engine);
    if cfg!(target_vendor = "apple") {
        // Metal runs occlusion culling.
        assert_eq!(features.occlusion_culling, FeatureStatus::On);
    }
    // Tiled lighting needs nothing from the device.
    assert_eq!(features.tiled_lighting, FeatureStatus::On);
    let culling = features.occlusion_culling == FeatureStatus::On;
    if !culling {
        assert_eq!(features.occlusion_culling, FeatureStatus::UnsupportedDevice);
    }
    assert_eq!(culling, stats.occlusion_tested_instances > 0, "{stats:?}");
    // The scene has no local light, so nothing to put in a light grid.
    assert_eq!(stats.light_tiles, 0, "{stats:?}");
    // Tiled lighting no longer runs the prepass.
    let prepass = if culling {
        FeatureStatus::Implied
    } else {
        FeatureStatus::Off
    };
    assert_eq!(features.depth_prepass, prepass);
    assert_eq!(prepass.is_effective(), stats.prepass_draw_calls > 0);
}

#[test]
fn order_independent_transparency_reports_why_it_is_off() {
    let render = RenderSettings {
        order_independent_transparency: true,
        ..settings()
    };
    // The default GPU configuration has no passthrough shaders.
    let Some(mut engine) = scene_engine(render) else {
        return;
    };
    let (stats, features) = frame(&mut engine);
    let expected = if cfg!(feature = "experimental-metal") {
        FeatureStatus::UnsupportedDevice
    } else {
        FeatureStatus::UnsupportedBuild
    };
    assert_eq!(features.order_independent_transparency, expected);
    assert!(
        features
            .requested()
            .contains(RenderFeatures::ORDER_INDEPENDENT_TRANSPARENCY)
    );
    assert_eq!(features.effective(), RenderFeatures::NONE);
    assert_eq!(stats.transparency_draw_calls, 0);

    // With passthrough shaders on an Apple GPU it is in effect (with the feature).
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
    let mut engine = match Engine::new_headless(&gpu, config) {
        Ok(engine) => engine,
        Err(e) if cfg!(target_vendor = "apple") => panic!("Metal has passthrough shaders: {e}"),
        // No adapter with passthrough shaders (not Metal).
        Err(_) => return,
    };
    populate(&mut engine);
    let (stats, features) = frame(&mut engine);
    let on_device = engine.context().capabilities().msl_fragment_shaders
        && engine.context().adapter_info().name.starts_with("Apple");
    let expected = if !cfg!(feature = "experimental-metal") {
        FeatureStatus::UnsupportedBuild
    } else if !on_device {
        FeatureStatus::UnsupportedDevice
    } else {
        FeatureStatus::On
    };
    assert_eq!(features.order_independent_transparency, expected);
    assert_eq!(
        expected == FeatureStatus::On,
        stats.transparency_draw_calls > 0,
        "{stats:?}"
    );
}

/// Hooks that own the output: they render the main pass into a texture of their own.
struct Intermediate;

impl FrameHooks for Intermediate {
    fn intermediate_format(&self) -> Option<wgpu::TextureFormat> {
        Some(wgpu::TextureFormat::Rgba8Unorm)
    }
}

#[test]
fn hooks_with_an_intermediate_format_override_tone_mapping_and_bloom() {
    let Some(mut engine) = scene_engine(RenderSettings {
        tone_mapping: ToneMapping::Aces,
        ..settings()
    }) else {
        return;
    };
    assert!(engine.scene_mut().set_bloom(Some(Bloom::default())));
    let (stats, features) = frame(&mut engine);
    assert_eq!(
        (features.tone_mapping, features.bloom),
        (FeatureStatus::On, FeatureStatus::On)
    );
    assert!(stats.bloom_levels > 0, "{stats:?}");

    engine.set_hooks(Box::new(Intermediate));
    let (stats, features) = frame(&mut engine);
    assert_eq!(
        (features.tone_mapping, features.bloom),
        (FeatureStatus::Overridden, FeatureStatus::Overridden)
    );
    assert_eq!(stats.bloom_levels, 0);
}

#[test]
fn bloom_without_tone_mapping_misses_its_prerequisite() {
    let Some(mut engine) = scene_engine(settings()) else {
        return;
    };
    assert!(engine.scene_mut().set_bloom(Some(Bloom::default())));
    let (stats, features) = frame(&mut engine);
    assert_eq!(features.tone_mapping, FeatureStatus::Off);
    assert_eq!(features.bloom, FeatureStatus::MissingPrerequisite);
    assert_eq!(stats.bloom_levels, 0);
}

#[test]
fn the_sample_count_in_use_and_the_request_are_both_reported() {
    let Some(mut engine) = scene_engine(RenderSettings {
        sample_count: 8,
        ..RenderSettings::default()
    }) else {
        return;
    };
    // The adapter can claim 8x for a format whose multisampled attachments the device then
    // rejects: the renderer steps down, and every error of the rejected probes and attachments
    // (their views included) stays inside the error scopes.
    let (stats, features) = frame(&mut engine);
    assert!(
        engine.context().errors().take().is_empty(),
        "nothing reached the uncaptured-error handler"
    );
    assert_eq!(features.requested_sample_count, 8, "the engine's request");
    assert_eq!(features.sample_count, stats.sample_count);
    assert_eq!(features.sample_count, engine.sample_count());
    assert_eq!(features.sample_count_lowered(), stats.sample_count < 8);

    let (stats, features) = {
        let Some(mut engine) = scene_engine(RenderSettings::default()) else {
            return;
        };
        frame(&mut engine)
    };
    assert_eq!(
        (features.requested_sample_count, features.sample_count),
        (4, stats.sample_count)
    );
    assert!(
        !features.sample_count_lowered(),
        "4x MSAA is supported on every wgpu backend"
    );
}
