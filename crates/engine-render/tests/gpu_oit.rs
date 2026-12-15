//! GPU tests of order-independent transparency
//! (`RenderSettings::order_independent_transparency`): blended surfaces of
//! the built-in shaders give the same picture whatever order they are drawn
//! in; one layer matches sorted blending; overlapping layers are averaged
//! with weights that favour the nearer one; everything else is drawn as
//! without it, and it is ignored where the device cannot run it.

mod common;

use common::*;
use engine_render::prelude::*;
use engine_render::{BlendMode, RenderMode};

const SIZE: u32 = 64;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

fn settings(sample_count: u32, oit: bool) -> RenderSettings {
    RenderSettings {
        sample_count,
        order_independent_transparency: oit,
        ..RenderSettings::default()
    }
}

/// A headless engine with passthrough shaders (which the transparency
/// composite needs), or `None` (test skipped) without a GPU or off Apple
/// GPUs, where the setting is ignored.
fn engine_oit(render: RenderSettings) -> Option<Engine> {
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
    match Engine::new_headless(&gpu, config) {
        Ok(engine) if engine.context().capabilities().msl_fragment_shaders => Some(engine),
        _ if !cfg!(target_vendor = "apple") => {
            eprintln!("SKIPPED (not Metal)");
            None
        }
        Ok(_) => panic!("Metal without passthrough shaders"),
        Err(e) => panic!("engine creation failed: {e}"),
    }
}

fn frame(engine: &mut Engine, format: wgpu::TextureFormat) -> (RenderStats, ImageData) {
    let target = OffscreenTarget::new(engine.device(), SIZE, SIZE, format).expect("target");
    let stats = engine.render_to(&target).expect("render");
    let image = target
        .read_pixels(engine.device(), engine.queue())
        .expect("pixels");
    let errors = engine.take_errors();
    assert!(errors.is_empty(), "{errors:?}");
    (stats, image)
}

/// Largest difference of any channel of any pixel.
fn max_difference(a: &ImageData, b: &ImageData) -> u8 {
    a.pixels
        .iter()
        .zip(&b.pixels)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

fn assert_close(actual: &ImageData, expected: &ImageData, tolerance: u8, what: &str) {
    let difference = max_difference(actual, expected);
    if difference > tolerance {
        save_png(&format!("oit-{what}-actual"), actual);
        save_png(&format!("oit-{what}-expected"), expected);
    }
    assert!(
        difference <= tolerance,
        "{what}: channels differ by up to {difference}"
    );
}

fn quad() -> MeshData {
    MeshBuilder::new()
        .positions(&[
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
        ])
        .normals(&[[0.0, 0.0, 1.0]; 4])
        .indices_u16(&[0, 1, 2, 0, 2, 3])
        .build()
        .expect("mesh")
}

/// Placement of a quad spanning `x0..x1` × `y0..y1` at depth `z`.
fn rect(x0: f32, x1: f32, y0: f32, y1: f32, z: f32) -> Mat4 {
    Mat4::from_translation(Vec3::new((x0 + x1) / 2.0, (y0 + y1) / 2.0, z))
        * Mat4::from_scale(Vec3::new(x1 - x0, y1 - y0, 1.0))
}

fn add(scene: &mut Scene, material: Material, transform: Mat4) -> NodeHandle {
    let mesh = scene.add_mesh(quad()).expect("mesh");
    let material = scene.add_material(material).expect("material");
    scene.add_node(Node::new(mesh, material).with_transform(transform))
}

fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// The weight the built-in shaders give a fragment of alpha `a` at view
/// depth `z`.
fn weight(a: f32, z: f32) -> f32 {
    a * (10.0 / (1e-5 + (z / 5.0).powi(2) + (z / 200.0).powi(6))).clamp(1e-2, 3e2)
}

/// Pixel column or row of world coordinate `v` (-1..1) in the orthographic
/// view.
fn pixel(v: f32) -> u32 {
    ((v + 1.0) * 0.5 * SIZE as f32) as u32
}

/// Three translucent quads of three materials crossing one another, two of
/// them at the same distance (so sorting falls back to the order they were
/// added in), over an opaque one.
fn crossing(scene: &mut Scene, reversed: bool) {
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::new(0.1, 0.1, 0.1, 1.0));
    add(
        scene,
        Material::lit(Color::rgb(0.9, 0.9, 0.9)),
        rect(-1.0, 1.0, -1.0, 0.0, -1.0),
    );
    let mut quads = vec![
        (
            Material::unlit(Color::new(1.0, 0.2, 0.1, 0.5)).with_blend(BlendMode::AlphaBlend),
            rect(-0.8, 0.4, -0.6, 0.6, 0.0),
        ),
        (
            Material::lit(Color::new(0.1, 0.3, 1.0, 0.6)).with_blend(BlendMode::AlphaBlend),
            rect(-0.4, 0.8, -0.8, 0.4, 0.0),
        ),
        (
            // Premultiplied: colour already scaled by alpha 0.4.
            Material::unlit(Color::new(0.0, 0.32, 0.08, 0.4)).with_blend(BlendMode::Premultiplied),
            rect(-0.6, 0.6, -0.2, 0.9, 0.3),
        ),
    ];
    if reversed {
        quads.reverse();
    }
    for (material, transform) in quads {
        add(scene, material, transform);
    }
}

#[test]
fn drawing_order_does_not_change_the_picture() {
    for samples in [1, 4] {
        let Some(mut forward) = engine_oit(settings(samples, true)) else {
            return;
        };
        let Some(mut backward) = engine_oit(settings(samples, true)) else {
            return;
        };
        crossing(forward.scene_mut(), false);
        crossing(backward.scene_mut(), true);
        let (stats, a) = frame(&mut forward, FORMAT);
        let (_, b) = frame(&mut backward, FORMAT);
        assert_eq!(stats.transparency_draw_calls, 3);
        // Opaque quad, three blended quads, the composite.
        assert_eq!(stats.draw_calls, 5);
        assert_close(&a, &b, 0, &format!("order-{samples}"));

        // Sorted blending, by contrast, depends on the order of the two
        // quads at the same distance.
        let Some(mut sorted_forward) = engine_with(SIZE, SIZE, settings(samples, false)) else {
            return;
        };
        let Some(mut sorted_backward) = engine_with(SIZE, SIZE, settings(samples, false)) else {
            return;
        };
        crossing(sorted_forward.scene_mut(), false);
        crossing(sorted_backward.scene_mut(), true);
        let (_, c) = frame(&mut sorted_forward, FORMAT);
        let (_, d) = frame(&mut sorted_backward, FORMAT);
        assert!(max_difference(&c, &d) > 8);
    }
}

#[test]
fn one_layer_matches_sorted_blending() {
    // Every built-in shader, both blend modes it adds to the sums, an sRGB
    // and a linear target (where the shaders encode sRGB themselves), tone
    // mapping (a floating-point scene colour), with and without MSAA. On
    // the linear target the premultiplied quad stays sorted.
    let materials = [
        Material::unlit(Color::new(1.0, 0.5, 0.2, 0.6)).with_blend(BlendMode::AlphaBlend),
        Material::lit(Color::new(0.2, 0.8, 0.4, 0.3)).with_blend(BlendMode::AlphaBlend),
        PbrMaterial::new(Color::new(0.3, 0.4, 0.9, 0.7))
            .into_material()
            .with_blend(BlendMode::AlphaBlend),
        Material::unlit(Color::new(0.35, 0.15, 0.0, 0.5)).with_blend(BlendMode::Premultiplied),
    ];
    let cases = [
        (1, FORMAT, ToneMapping::None, 4),
        (4, FORMAT, ToneMapping::None, 4),
        (4, wgpu::TextureFormat::Rgba8Unorm, ToneMapping::None, 3),
        (1, wgpu::TextureFormat::Bgra8Unorm, ToneMapping::Aces, 4),
    ];
    for (samples, format, tone_mapping, summed) in cases {
        let scene = |scene: &mut Scene| {
            scene.set_camera(ortho_camera());
            scene.set_clear_color(Color::new(0.2, 0.3, 0.1, 1.0));
            scene.set_directional(DirectionalLight::new(
                Vec3::new(-0.3, -0.5, -1.0),
                Color::WHITE,
                2.0,
            ));
            add(
                scene,
                Material::lit(Color::rgb(0.8, 0.7, 0.6)),
                rect(-1.0, 0.0, -1.0, 1.0, -1.0),
            );
            for (i, material) in materials.iter().enumerate() {
                let y = -1.0 + 0.5 * i as f32;
                add(
                    scene,
                    material.clone(),
                    rect(-0.75, 0.75, y + 0.05, y + 0.45, 0.2 * i as f32),
                );
            }
        };
        let render = |oit| RenderSettings {
            tone_mapping,
            ..settings(samples, oit)
        };
        let Some(mut oit) = engine_oit(render(true)) else {
            return;
        };
        let Some(mut sorted) = engine_with(SIZE, SIZE, render(false)) else {
            return;
        };
        scene(oit.scene_mut());
        scene(sorted.scene_mut());
        let (stats, actual) = frame(&mut oit, format);
        let (_, expected) = frame(&mut sorted, format);
        assert_eq!(stats.transparency_draw_calls, summed);
        assert_close(
            &actual,
            &expected,
            2,
            &format!("one-layer-{samples}-{format:?}"),
        );
    }
}

#[test]
fn overlapping_layers_are_averaged_nearer_first() {
    let Some(mut engine) = engine_oit(settings(1, true)) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::new(0.0, 0.0, 0.0, 1.0));
    // The camera is at z = 5: red of alpha 0.5 at view depth 5 in front of
    // blue of alpha 0.7 at 9, overlapping in the middle.
    let (a_red, a_blue) = (0.5, 0.7);
    add(
        scene,
        Material::unlit(Color::new(1.0, 0.0, 0.0, a_red)).with_blend(BlendMode::AlphaBlend),
        rect(-1.0, 0.5, -1.0, 1.0, 0.0),
    );
    add(
        scene,
        Material::unlit(Color::new(0.0, 0.0, 1.0, a_blue)).with_blend(BlendMode::AlphaBlend),
        rect(-0.5, 1.0, -1.0, 1.0, -4.0),
    );
    let (_, image) = frame(&mut engine, FORMAT);
    // Each layer adds its premultiplied colour and its alpha, both times
    // its weight; the composite divides the sums and covers 1 - the
    // product of 1 - alpha.
    let (near, far) = (a_red * weight(a_red, 5.0), a_blue * weight(a_blue, 9.0));
    let coverage = 1.0 - (1.0 - a_red) * (1.0 - a_blue);
    let level = |c: f32| (linear_to_srgb(c) * 255.0).round() as u8;
    let red = near / (near + far) * coverage;
    let blue = far / (near + far) * coverage;
    let both = px(&image, pixel(0.0), pixel(0.0));
    assert!(near > far, "the nearer layer weighs more");
    assert!(both[0] > both[2], "{both:?}");
    assert_px(
        &image,
        pixel(0.0),
        pixel(0.0),
        [level(red), 0, level(blue)],
        2,
    );
    // One layer alone: its colour at its alpha.
    assert_px(&image, pixel(-0.75), pixel(0.0), [level(a_red), 0, 0], 2);
    assert_px(&image, pixel(0.75), pixel(0.0), [0, 0, level(a_blue)], 2);
}

#[test]
fn other_draws_are_unchanged_and_come_after_the_sums() {
    // Opaque draws, additive draws and custom blended shaders are drawn as
    // without order-independent transparency: the additive quad in front
    // after the composite, so the picture matches sorted blending.
    let scene = |scene: &mut Scene| {
        scene.set_camera(ortho_camera());
        scene.set_clear_color(Color::new(0.05, 0.05, 0.1, 1.0));
        scene.set_directional(DirectionalLight::new(
            Vec3::new(0.2, -0.4, -1.0),
            Color::WHITE,
            1.5,
        ));
        add(
            scene,
            Material::lit(Color::rgb(0.5, 0.6, 0.7)),
            rect(-1.0, 1.0, -1.0, 0.0, -1.0),
        );
        add(
            scene,
            PbrMaterial::new(Color::rgb(0.9, 0.4, 0.2)).into_material(),
            rect(-0.5, 0.5, -0.5, 0.5, -0.5),
        );
        add(
            scene,
            Material::unlit(Color::new(0.2, 0.9, 0.3, 0.5)).with_blend(BlendMode::AlphaBlend),
            rect(-0.8, 0.2, -0.8, 0.8, 0.0),
        );
        add(
            scene,
            Material::unlit(Color::new(0.6, 0.1, 0.6, 0.8)).with_blend(BlendMode::Additive),
            rect(-0.2, 0.8, -0.3, 0.3, 0.5),
        );
    };
    for samples in [1, 4] {
        let Some(mut oit) = engine_oit(settings(samples, true)) else {
            return;
        };
        let Some(mut sorted) = engine_with(SIZE, SIZE, settings(samples, false)) else {
            return;
        };
        scene(oit.scene_mut());
        scene(sorted.scene_mut());
        let (stats, actual) = frame(&mut oit, FORMAT);
        let (_, expected) = frame(&mut sorted, FORMAT);
        assert_eq!(stats.transparency_draw_calls, 1);
        assert_eq!(stats.draw_calls, 5);
        assert_close(&actual, &expected, 2, &format!("mixed-{samples}"));
    }

    // Without blended draws of the built-in shaders there is no composite,
    // and opaque pictures are identical.
    let opaque = |scene: &mut Scene| {
        scene.set_camera(ortho_camera());
        add(
            scene,
            Material::lit(Color::rgb(0.5, 0.6, 0.7)),
            rect(-1.0, 1.0, -1.0, 0.0, -1.0),
        );
        add(
            scene,
            PbrMaterial::new(Color::rgb(0.9, 0.4, 0.2)).into_material(),
            rect(-0.5, 0.5, -0.5, 0.5, -0.5),
        );
    };
    let Some(mut oit) = engine_oit(settings(4, true)) else {
        return;
    };
    let Some(mut sorted) = engine_with(SIZE, SIZE, settings(4, false)) else {
        return;
    };
    opaque(oit.scene_mut());
    opaque(sorted.scene_mut());
    let (stats, actual) = frame(&mut oit, FORMAT);
    let (_, expected) = frame(&mut sorted, FORMAT);
    assert_eq!((stats.transparency_draw_calls, stats.draw_calls), (0, 2));
    assert_close(&actual, &expected, 0, "opaque");
}

#[test]
fn transparency_follows_settings_resizes_and_device_recovery() {
    let Some(mut engine) = engine_oit(settings(4, true)) else {
        return;
    };
    crossing(engine.scene_mut(), false);
    let (stats, on) = frame(&mut engine, FORMAT);
    assert_eq!(stats.transparency_draw_calls, 3);

    // Off: sorted blending, as an engine that never had it.
    let mut settings_off = engine.renderer().settings();
    settings_off.order_independent_transparency = false;
    engine.renderer_mut().set_settings(settings_off);
    let (stats, off) = frame(&mut engine, FORMAT);
    assert_eq!(stats.transparency_draw_calls, 0);
    let Some(mut sorted) = engine_with(SIZE, SIZE, settings(4, false)) else {
        return;
    };
    crossing(sorted.scene_mut(), false);
    assert_close(&off, &frame(&mut sorted, FORMAT).1, 0, "off");

    // On again, after device recovery.
    let mut settings_on = settings_off;
    settings_on.order_independent_transparency = true;
    engine.renderer_mut().set_settings(settings_on);
    engine.renderer_mut().invalidate_device();
    let (stats, again) = frame(&mut engine, FORMAT);
    assert_eq!(stats.transparency_draw_calls, 3);
    assert_close(&again, &on, 0, "recovered");

    // Without depth and MSAA.
    engine.renderer_mut().set_settings(RenderSettings {
        sample_count: 1,
        depth_format: None,
        ..settings_on
    });
    let (stats, _) = frame(&mut engine, FORMAT);
    assert_eq!(stats.transparency_draw_calls, 3);
}

#[test]
fn transparency_is_ignored_without_passthrough_shaders() {
    let Some(mut engine) = engine_with(SIZE, SIZE, settings(4, true)) else {
        return;
    };
    let Some(mut sorted) = engine_with(SIZE, SIZE, settings(4, false)) else {
        return;
    };
    crossing(engine.scene_mut(), false);
    crossing(sorted.scene_mut(), false);
    let (stats, actual) = frame(&mut engine, FORMAT);
    assert_eq!(stats.transparency_draw_calls, 0);
    assert_close(&actual, &frame(&mut sorted, FORMAT).1, 0, "unsupported");
}

#[test]
fn summed_draws_merge_like_opaque_ones() {
    // Eight translucent quads of one mesh and two materials, alternating
    // with distance: sorted, each is a draw; summed, their order does not
    // matter, so they are one instanced draw per material.
    let scene = |scene: &mut Scene| {
        scene.set_camera(ortho_camera());
        let mesh = scene.add_mesh(quad()).expect("mesh");
        let materials = [
            Color::new(0.9, 0.6, 0.1, 0.3),
            Color::new(0.1, 0.6, 0.9, 0.3),
        ]
        .map(|c| {
            scene
                .add_material(Material::unlit(c).with_blend(BlendMode::AlphaBlend))
                .expect("material")
        });
        for i in 0..8 {
            let x = -0.8 + 0.2 * i as f32;
            scene.add_node(Node::new(mesh, materials[i % 2]).with_transform(rect(
                x,
                x + 0.5,
                -0.5,
                0.5,
                i as f32 * 0.1,
            )));
        }
    };
    let Some(mut oit) = engine_oit(settings(4, true)) else {
        return;
    };
    let Some(mut sorted) = engine_with(SIZE, SIZE, settings(4, false)) else {
        return;
    };
    scene(oit.scene_mut());
    scene(sorted.scene_mut());
    let (stats, _) = frame(&mut oit, FORMAT);
    assert_eq!(
        (
            stats.draw_calls,
            stats.transparency_draw_calls,
            stats.instances
        ),
        (3, 2, 8)
    );
    let (stats, _) = frame(&mut sorted, FORMAT);
    assert_eq!((stats.draw_calls, stats.instances), (8, 8));
}
