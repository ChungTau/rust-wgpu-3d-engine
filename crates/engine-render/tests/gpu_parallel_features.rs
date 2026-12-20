//! GPU tests of creating a frame's new feature passes (tone mapping, bloom,
//! ambient occlusion, occlusion culling, light tiles) on several threads,
//! while the draws are built (`Renderer::set_compile_threads`): the same
//! pixels, statistics and features as one thread for every combination,
//! the error of the first pass that fails (in the sequential order)
//! returned with nothing raised to the device, no threads once the passes
//! exist, the kill switch, and panics reaching the caller.

mod common;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU32, Ordering};

use common::*;
use engine_render::prelude::*;
use engine_render::{AmbientOcclusion, Bloom, EffectiveFeatures, RenderSettings, ShaderError};

const SIZE: u32 = 64;

/// The feature passes of a frame.
#[derive(Clone, Copy, Debug)]
struct Combo {
    tone_mapping: bool,
    bloom: bool,
    ambient_occlusion: bool,
    occlusion_culling: bool,
    tiled_lighting: bool,
}

const NONE: Combo = Combo {
    tone_mapping: false,
    bloom: false,
    ambient_occlusion: false,
    occlusion_culling: false,
    tiled_lighting: false,
};

const ALL: Combo = Combo {
    tone_mapping: true,
    bloom: true,
    ambient_occlusion: true,
    occlusion_culling: true,
    tiled_lighting: true,
};

fn settings(combo: Combo, sample_count: u32) -> RenderSettings {
    RenderSettings {
        sample_count,
        depth_prepass: true,
        tone_mapping: if combo.tone_mapping {
            ToneMapping::Aces
        } else {
            ToneMapping::None
        },
        occlusion_culling: combo.occlusion_culling,
        tiled_lighting: combo.tiled_lighting,
        ..RenderSettings::default()
    }
}

/// Lit and unlit cubes on a floor, lit by a directional light and point
/// lights, with `combo`'s passes; new pipelines are created on `threads`
/// threads.
fn engine_on(threads: usize, combo: Combo, sample_count: u32) -> Option<Engine> {
    let mut engine = engine_with(SIZE, SIZE, settings(combo, sample_count))?;
    engine.renderer_mut().set_compile_threads(threads);
    let scene = engine.scene_mut();
    scene.set_camera(Camera::default().looking_at(Vec3::new(0.0, 2.0, 4.0), Vec3::ZERO, Vec3::Y));
    scene.set_clear_color(Color::rgb(0.05, 0.05, 0.1));
    let cube = scene.add_mesh(primitives::cube(0.8)).expect("mesh");
    let floor = scene
        .add_mesh(primitives::plane(Vec2::splat(6.0), 1))
        .expect("mesh");
    let lit = scene
        .add_material(Material::lit(Color::rgb(0.8, 0.4, 0.2)))
        .expect("material");
    let pbr = scene
        .add_material(Material::pbr(Color::rgb(0.3, 0.6, 0.9)))
        .expect("material");
    let glow = scene
        .add_material(Material::unlit(Color::rgb(4.0, 3.0, 1.0)))
        .expect("material");
    scene.add_node(
        Node::new(floor, lit).with_transform(Mat4::from_translation(Vec3::new(0.0, -0.4, 0.0))),
    );
    for (i, material) in [lit, pbr, glow].into_iter().enumerate() {
        let x = i as f32 - 1.0;
        scene.add_node(
            Node::new(cube, material)
                .with_transform(Mat4::from_translation(Vec3::new(x, 0.0, 0.0))),
        );
    }
    for (x, color) in [
        (-1.5, Color::rgb(1.0, 0.6, 0.3)),
        (1.5, Color::rgb(0.3, 0.6, 1.0)),
    ] {
        scene.add_light(LocalLight::point(Vec3::new(x, 1.0, 1.0), color, 3.0).with_range(4.0));
    }
    if combo.ambient_occlusion {
        scene.set_ambient_occlusion(Some(AmbientOcclusion::default()));
    }
    if combo.bloom {
        assert!(scene.set_bloom(Some(Bloom::default())));
    }
    Some(engine)
}

/// The statistics without their timings.
fn counts(stats: RenderStats) -> RenderStats {
    RenderStats {
        encode_time: Default::default(),
        submit_time: Default::default(),
        gpu_main_pass_time: None,
        ..stats
    }
}

fn target(engine: &Engine, format: wgpu::TextureFormat) -> OffscreenTarget {
    OffscreenTarget::new(engine.device(), SIZE, SIZE, format).expect("target")
}

/// Renders a frame and returns its statistics (timings cleared), features
/// and image.
fn frame(engine: &mut Engine) -> (RenderStats, EffectiveFeatures, ImageData) {
    let target = target(engine, wgpu::TextureFormat::Rgba8UnormSrgb);
    let stats = engine.render_to(&target).expect("render");
    let errors = engine.take_errors();
    assert!(errors.is_empty(), "{errors:?}");
    let image = target
        .read_pixels(engine.device(), engine.queue())
        .expect("readback");
    let features = engine
        .renderer()
        .effective_features()
        .expect("a frame was rendered");
    (counts(stats), features, image)
}

#[test]
fn every_combination_matches_one_thread() {
    let one_by_one = [
        Combo {
            tone_mapping: true,
            ..NONE
        },
        Combo {
            tone_mapping: true,
            bloom: true,
            ..NONE
        },
        Combo {
            ambient_occlusion: true,
            ..NONE
        },
        Combo {
            occlusion_culling: true,
            ..NONE
        },
        Combo {
            tiled_lighting: true,
            ..NONE
        },
    ];
    let cases = one_by_one
        .iter()
        .map(|&combo| (combo, 1))
        .chain([(NONE, 1), (ALL, 1), (ALL, 4)]);
    for (combo, samples) in cases {
        let Some(mut one) = engine_on(1, combo, samples) else {
            return;
        };
        let Some(mut four) = engine_on(4, combo, samples) else {
            return;
        };
        let (stats_one, features_one, image_one) = frame(&mut one);
        let (stats_four, features_four, image_four) = frame(&mut four);
        let case = format!("{combo:?}, {samples} samples");
        assert_eq!(stats_one, stats_four, "{case}");
        assert_eq!(features_one, features_four, "{case}");
        assert!(image_one.pixels == image_four.pixels, "same pixels: {case}");
        assert_eq!(
            one.renderer().resource_counts(),
            four.renderer().resource_counts(),
            "{case}"
        );
        // The passes ran.
        let on = |status: engine_render::FeatureStatus| status.is_effective();
        assert_eq!(on(features_one.tone_mapping), combo.tone_mapping, "{case}");
        assert_eq!(stats_one.bloom_levels > 0, combo.bloom, "{case}");
        assert_eq!(
            stats_one.ambient_occlusion_passes > 0,
            combo.ambient_occlusion,
            "{case}"
        );
        if cfg!(target_vendor = "apple") {
            assert_eq!(
                stats_one.occlusion_tested_instances > 0,
                combo.occlusion_culling,
                "{case}"
            );
        }
        // Two local lights are too few for the light grid, with or without
        // tiled lighting.
        assert_eq!(stats_one.light_tiles, 0, "{case}");
        assert!(
            count(&image_one, |p| brightness(p) > 0.3) > 0,
            "something lit: {case}"
        );

        // The second frame creates nothing, grows nothing and is the same.
        let growth = four.renderer().scratch_growth_events();
        let (again_one, _, again_image) = frame(&mut one);
        let (again_four, _, _) = frame(&mut four);
        assert_eq!(again_one.pipelines_created, 0, "{case}");
        assert_eq!(again_one, again_four, "{case}");
        assert!(again_image.pixels == image_one.pixels, "{case}");
        let (_, _, _) = frame(&mut four);
        assert_eq!(four.renderer().scratch_growth_events(), growth, "{case}");
    }
}

static BLOOM_SPAWNS: AtomicU32 = AtomicU32::new(0);

#[test]
fn new_passes_are_created_together_and_existing_ones_need_no_threads() {
    let combo = Combo {
        tone_mapping: true,
        ..NONE
    };
    let Some(mut engine) = engine_on(4, combo, 1) else {
        return;
    };
    frame(&mut engine);
    engine.renderer_mut().set_compile_thread_setup(Some(|| {
        BLOOM_SPAWNS.fetch_add(1, Ordering::SeqCst);
    }));
    // Cached: no threads.
    let (stats, _, before) = frame(&mut engine);
    assert_eq!(stats.pipelines_created, 0);
    assert_eq!(BLOOM_SPAWNS.load(Ordering::SeqCst), 0);
    // Bloom's three pipelines (and no material pipeline): two threads help
    // the calling one.
    assert!(engine.scene_mut().set_bloom(Some(Bloom::default())));
    let (stats, _, after) = frame(&mut engine);
    assert_eq!(stats.pipelines_created, 0);
    assert!(stats.bloom_levels > 0);
    assert!(before.pixels != after.pixels, "bloom shows");
    assert_eq!(BLOOM_SPAWNS.load(Ordering::SeqCst), 2);
    for _ in 0..2 {
        frame(&mut engine);
    }
    assert_eq!(BLOOM_SPAWNS.load(Ordering::SeqCst), 2, "no more threads");
}

static KILL_SWITCH_SPAWNS: AtomicU32 = AtomicU32::new(0);

#[test]
fn one_thread_spawns_nothing_and_gives_the_same_frames() {
    let Some(mut one) = engine_on(1, ALL, 4) else {
        return;
    };
    let Some(mut automatic) = engine_on(0, ALL, 4) else {
        return;
    };
    one.renderer_mut().set_compile_thread_setup(Some(|| {
        KILL_SWITCH_SPAWNS.fetch_add(1, Ordering::SeqCst);
    }));
    for _ in 0..2 {
        let (stats_one, features_one, image_one) = frame(&mut one);
        let (stats_auto, features_auto, image_auto) = frame(&mut automatic);
        assert_eq!(stats_one, stats_auto);
        assert_eq!(features_one, features_auto);
        assert!(image_one.pixels == image_auto.pixels);
    }
    assert_eq!(KILL_SWITCH_SPAWNS.load(Ordering::SeqCst), 0);
}

/// Renders into a target whose format the tone-mapping pipeline cannot
/// write (an integer format), so tone mapping, the first pass, fails.
fn failing_frame(engine: &mut Engine) -> RenderError {
    let target = target(engine, wgpu::TextureFormat::R8Uint);
    engine
        .render_to(&target)
        .expect_err("tone mapping cannot write an integer target")
}

#[test]
fn the_first_failing_pass_is_reported_and_nothing_reaches_the_device() {
    let Some(mut one) = engine_on(1, ALL, 4) else {
        return;
    };
    let Some(mut four) = engine_on(4, ALL, 4) else {
        return;
    };
    let error_one = failing_frame(&mut one);
    let error_four = failing_frame(&mut four);
    match &error_one {
        RenderError::Shader(ShaderError::Device { name, .. }) => {
            assert_eq!(name, "engine tone mapping");
        }
        other => panic!("unexpected error: {other}"),
    }
    // The same error, message included, though every pass's pipelines were
    // created on other threads in the meantime (and the failing one there
    // too, inside that thread's error scopes).
    assert_eq!(error_one.to_string(), error_four.to_string());
    for engine in [&mut one, &mut four] {
        assert!(engine.take_errors().is_empty());
        assert!(
            engine.context().errors().take().is_empty(),
            "nothing reached the uncaptured-error handler"
        );
    }
    // A target tone mapping can write: every pass is created and the frames
    // are the same.
    let (stats_one, features_one, image_one) = frame(&mut one);
    let (stats_four, features_four, image_four) = frame(&mut four);
    assert_eq!(stats_one, stats_four);
    assert_eq!(features_one, features_four);
    assert!(image_one.pixels == image_four.pixels);
    assert!(stats_one.bloom_levels > 0 && stats_one.ambient_occlusion_passes > 0);
    // The failure is not cached: the integer target fails again, the
    // same way.
    assert_eq!(
        failing_frame(&mut one).to_string(),
        failing_frame(&mut four).to_string()
    );
}

#[test]
fn a_panic_on_a_feature_thread_reaches_the_caller() {
    let Some(mut engine) = engine_on(4, NONE, 1) else {
        return;
    };
    frame(&mut engine);
    engine
        .renderer_mut()
        .set_compile_thread_setup(Some(|| panic!("feature thread setup failed")));
    engine
        .scene_mut()
        .set_ambient_occlusion(Some(AmbientOcclusion::default()));
    let target = target(&engine, wgpu::TextureFormat::Rgba8UnormSrgb);
    let result = catch_unwind(AssertUnwindSafe(|| engine.render_to(&target)));
    let panic = result.expect_err("the panic reaches the caller");
    let message = panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or_default();
    assert_eq!(message, "feature thread setup failed");
}
