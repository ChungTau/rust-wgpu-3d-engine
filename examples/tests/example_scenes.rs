//! Offscreen regression tests of the example scenes.
//!
//! Every example scene is built with the same `Example::build` used by the
//! windowed binaries, rendered headlessly at a small size and checked for
//! semantic properties (coverage, dominant colours, reactions to state
//! changes) rather than exact pixels.

#[allow(dead_code)]
#[path = "../custom-shader/scene.rs"]
mod custom_shader;
#[allow(dead_code)]
#[path = "../mesh-viewer/scene.rs"]
mod mesh_viewer;
#[allow(dead_code)]
#[path = "../offscreen-rendering/scene.rs"]
mod offscreen;
#[allow(dead_code)]
#[path = "../on-demand-rendering/scene.rs"]
mod on_demand;
mod support;
#[allow(dead_code)]
#[path = "../textured-cube/scene.rs"]
mod textured_cube;
#[allow(dead_code)]
#[path = "../triangle/scene.rs"]
mod triangle;

use std::time::Duration;

use engine_render::{Engine, EngineConfig, FrameOutcome, GpuConfig, RenderMode, SkipReason};
use examples_common::Example;
use support::*;

const W: u32 = 160;
const H: u32 = 120;

#[test]
fn triangle_covers_the_centre_with_three_primary_corners() {
    let Some(mut h) = headless::<triangle::Triangle>(W, H) else {
        return;
    };
    let image = render(&mut h);
    save("triangle", &image);
    let c = coverage(&image);
    assert!((0.12..0.35).contains(&c), "coverage {c}");
    // The centre is covered, the corners are background.
    assert!(is_foreground(image.get_pixel(W / 2, H / 2).expect("pixel")));
    assert!(!is_foreground(image.get_pixel(2, 2).expect("pixel")));
    // Red, green and blue regions all exist.
    for (channel, name) in [(0, "red"), (1, "green"), (2, "blue")] {
        let dominant = fraction(&image, |p| {
            (0..3)
                .filter(|&i| i != channel)
                .all(|i| p[channel] > p[i].saturating_add(80))
        });
        assert!(dominant > 0.005, "{name} region {dominant}");
    }
    // Red at the bottom left, blue at the top.
    let red = bbox(&image, |p| p[0] > 200 && p[1] < 80 && p[2] < 80).expect("red pixels");
    let blue = bbox(&image, |p| p[2] > 200 && p[0] < 80 && p[1] < 80).expect("blue pixels");
    assert!(red.0 < W / 2 && red.3 > H / 2, "red bbox {red:?}");
    assert!(blue.1 < H / 2, "blue bbox {blue:?}");
}

#[test]
fn textured_cube_shows_both_checker_tones_and_rotates() {
    let Some(mut h) = headless::<textured_cube::TexturedCube>(W, H) else {
        return;
    };
    let image = render_at(&mut h, 1.1);
    save("textured_cube", &image);
    let c = coverage(&image);
    assert!((0.08..0.6).contains(&c), "coverage {c}");
    // Cream cells (bright, warm) and terracotta cells (red-dominant).
    let cream = fraction(&image, |p| p[0] > 150 && p[1] > 110 && p[0] >= p[2]);
    let terracotta = fraction(&image, |p| {
        u16::from(p[0]) > u16::from(p[1]) * 3 / 2 && p[0] > 90
    });
    assert!(cream > 0.02, "cream {cream}");
    assert!(terracotta > 0.02, "terracotta {terracotta}");
    // Lighting: the faces are not all equally bright.
    let lit = fraction(&image, |p| p[0] > 200);
    let shaded = fraction(&image, |p| is_foreground(p) && p[0] < 150);
    assert!(lit > 0.0 && shaded > 0.0, "lit {lit}, shaded {shaded}");

    let later = render_at(&mut h, 2.0);
    assert!(diff_count(&image, &later, 8) > 500, "the cube rotates");
}

#[test]
fn mesh_viewer_shows_each_shape_centred_and_toggles_projection() {
    let Some(mut h) = headless::<mesh_viewer::MeshViewer>(W, H) else {
        return;
    };
    let saturated = |p: [u8; 4]| chroma(p) > 60;
    let mut images = Vec::new();
    for index in 0..5 {
        h.example.select(h.engine.scene_mut(), index);
        let image = render(&mut h);
        save(&format!("mesh_viewer_{index}"), &image);
        let s = fraction(&image, saturated);
        assert!(
            (0.02..0.6).contains(&s),
            "shape {index}: coloured fraction {s}"
        );
        let (x0, y0, x1, y1) = bbox(&image, saturated).expect("shape visible");
        let (cx, cy) = ((x0 + x1) / 2, (y0 + y1) / 2);
        assert!(
            cx.abs_diff(W / 2) < W / 4 && cy.abs_diff(H / 2) < H / 4,
            "shape {index} centred at ({cx}, {cy})"
        );
        // The ground plane (grey) is visible too.
        let ground = fraction(&image, |p| chroma(p) < 20 && p[0] > 70);
        assert!(ground > 0.05, "shape {index}: ground {ground}");
        images.push(image);
    }
    for i in 0..images.len() {
        for j in i + 1..images.len() {
            assert!(
                diff_count(&images[i], &images[j], 10) > 200,
                "shapes {i} and {j} look the same"
            );
        }
    }

    // Orthographic projection: different image, shape still visible.
    h.example.select(h.engine.scene_mut(), 0);
    let perspective = render(&mut h);
    let mut camera = *h.engine.scene().camera();
    h.example.toggle_projection(&mut camera);
    h.engine.scene_mut().set_camera(camera);
    let ortho = render(&mut h);
    save("mesh_viewer_ortho", &ortho);
    assert!(camera.projection.is_orthographic());
    assert!(diff_count(&perspective, &ortho, 10) > 200);
    assert!(fraction(&ortho, saturated) > 0.02);

    // Zooming far out shrinks the shape; framing (F) brings it back.
    h.example.orbit.zoom_camera(&mut camera, 1.0 / 6.0);
    h.engine.scene_mut().set_camera(camera);
    let far = fraction(&render(&mut h), saturated);
    h.example.frame(&mut camera, W as f32 / H as f32);
    h.engine.scene_mut().set_camera(camera);
    let framed_image = render(&mut h);
    let framed = fraction(&framed_image, saturated);
    assert!(framed > far * 4.0, "framed {framed} vs far {far}");
    // Framed: the sphere fills much of the view but stays inside it.
    let (x0, y0, x1, y1) = bbox(&framed_image, saturated).expect("visible");
    assert!(
        x0 > 0 && y0 > 0 && x1 < W - 1 && y1 < H - 1,
        "inside the view"
    );
}

#[test]
fn custom_shader_reacts_to_buffer_compute_and_post_processing() {
    let Some(mut h) = headless::<custom_shader::CustomShader>(W, H) else {
        return;
    };
    let base = render_at(&mut h, 2.6);
    save("custom_shader", &base);
    let c = coverage(&base);
    assert!((0.2..0.95).contains(&c), "coverage {c}");
    // The colour ramp is blue/teal: blue dominates red on most of the field.
    let cool = fraction(&base, |p| is_foreground(p) && p[2] > p[0]);
    assert!(cool > 0.4 * c, "cool fraction {cool} of {c}");

    // A different displacement table (a later time) changes the image...
    let later = render_at(&mut h, 3.4);
    assert!(
        diff_count(&base, &later, 10) > 1000,
        "storage buffer change"
    );
    // ...and so does flattening the waves in the same buffer.
    h.example.amplitude = 0.0;
    let flat = render_at(&mut h, 2.6);
    save("custom_shader_flat", &flat);
    assert!(diff_count(&base, &flat, 10) > 1000, "amplitude change");
    h.example.amplitude = 1.0;
    // Three frames at one size: the post pass made its bind group once.
    let hooks = h
        .engine
        .hooks::<custom_shader::FieldHooks>()
        .expect("the example's hooks");
    let pass = hooks.post_pass().expect("post pass created");
    assert_eq!(pass.bind_groups_created(), 1);

    // Post-processing off: different image, brighter corners (no vignette).
    h.engine
        .hooks_mut::<custom_shader::FieldHooks>()
        .expect("the example's hooks")
        .post = false;
    let plain = render_at(&mut h, 2.6);
    save("custom_shader_no_post", &plain);
    assert!(
        diff_count(&base, &plain, 10) > 1000,
        "post-processing toggle"
    );
    let corner = |img| mean_brightness(img, 0, 0, 12, 12);
    assert!(
        corner(&plain) > corner(&base) + 3.0,
        "vignette darkens corners: {} vs {}",
        corner(&plain),
        corner(&base)
    );
    assert!(h.engine.take_errors().is_empty());

    // The compute pass writes the per-tile lift the draw reads: a fresh
    // example without it differs from one with it.
    let Some(mut no_compute) = headless::<custom_shader::CustomShader>(W, H) else {
        return;
    };
    no_compute
        .engine
        .hooks_mut::<custom_shader::FieldHooks>()
        .expect("the example's hooks")
        .compute = false;
    let without = render_at(&mut no_compute, 2.6);
    save("custom_shader_no_compute", &without);
    assert!(
        diff_count(&base, &without, 10) > 500,
        "compute pass output is used"
    );
}

#[test]
fn offscreen_scene_renders_the_instanced_spiral() {
    let config = EngineConfig {
        headless_size: (W, H),
        ..EngineConfig::default()
    };
    let Some(mut engine) =
        skip_or_panic(Engine::new_headless(&GpuConfig::default(), config).map_err(Into::into))
    else {
        return;
    };
    offscreen::build_scene(engine.scene_mut()).expect("scene");
    let image = engine.render_to_image(W, H).expect("render");
    save("offscreen", &image);
    assert!(engine.take_errors().is_empty());
    assert!(coverage(&image) > 0.5, "ground and objects fill the view");
    // Tinted cube instances (coral to sky blue) are visible.
    let tinted = fraction(&image, |p| chroma(p) > 60);
    assert!(tinted > 0.01, "tinted instances {tinted}");
    // Ground, sphere and all cubes: three draw calls, one of them instanced.
    match engine.render_frame(Duration::ZERO).expect("frame") {
        FrameOutcome::Rendered(stats) => {
            assert_eq!(stats.draw_calls, 3);
            assert_eq!(stats.instances as usize, 2 + offscreen::CUBES);
        }
        other => panic!("expected a frame, got {other:?}"),
    }
}

#[test]
fn on_demand_idle_check_passes_headless() {
    let Some(mut h) = headless::<on_demand::OnDemand>(W, H) else {
        return;
    };
    let report = h.idle_check(60).expect("idle check");
    assert_eq!(report.after_mutation, report.baseline + 1);
    assert_eq!(report.final_submissions, report.after_mutation);
}

#[test]
fn on_demand_scene_modes_and_pause() {
    let Some(mut h) = headless::<on_demand::OnDemand>(W, H) else {
        return;
    };
    let image = render(&mut h);
    save("on_demand", &image);
    assert!(coverage(&image) > 0.4);
    // Four saturated shapes.
    assert!(fraction(&image, |p| chroma(p) > 60) > 0.05);

    let ms = |n: u64| Duration::from_millis(n);
    let engine = &mut h.engine;
    assert!(matches!(
        engine.render_frame(ms(0)),
        Ok(FrameOutcome::Rendered(_))
    ));
    let settled = engine.submissions();
    for t in 1..30 {
        h.example.update(engine, t as f32 * 0.016);
        assert_eq!(
            engine.render_frame(ms(16 * t)).expect("frame"),
            FrameOutcome::Skipped(SkipReason::Idle)
        );
    }
    assert_eq!(engine.submissions(), settled, "idle ticks submit nothing");

    // Continuous mode: every tick renders (and the torus spins).
    engine.set_render_mode(RenderMode::Continuous);
    for t in 30..40 {
        h.example.update(engine, t as f32 * 0.016);
        assert!(matches!(
            engine.render_frame(ms(16 * t)),
            Ok(FrameOutcome::Rendered(_))
        ));
    }
    assert_eq!(engine.submissions(), settled + 10);

    // Paused: nothing, whatever the mode.
    engine.pause();
    for t in 40..50 {
        h.example.update(engine, t as f32 * 0.016);
        assert_eq!(
            engine.render_frame(ms(16 * t)).expect("frame"),
            FrameOutcome::Skipped(SkipReason::Paused)
        );
    }
    assert_eq!(engine.submissions(), settled + 10);
}
