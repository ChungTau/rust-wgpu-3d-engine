//! GPU tests of the depth prepass: it changes no pixel (with and without MSAA, with blended,
//! alpha-cutout, non-writing, `<`-compared and custom-shader materials in the scene, none of which
//! may take part),
//! only eligible draws take part, it needs the setting and a depth buffer, it follows setting
//! changes and device recovery, and a depth mask occludes the same surfaces with and without it.

mod common;

use std::f32::consts::FRAC_PI_2;

use common::*;
use engine_render::prelude::*;
use engine_render::shader::SHADER_PRELUDE;
use engine_render::{
    AmbientOcclusion, BlendMode, DepthCompare, OffscreenTarget, RenderSettings, RenderState,
    RenderStats,
};

const SIZE: u32 = 96;

/// Nodes the prepass may draw (each its own draw call).
const ELIGIBLE: u32 = 4;

fn settings(sample_count: u32, depth_prepass: bool) -> RenderSettings {
    RenderSettings {
        sample_count,
        depth_prepass,
        ..RenderSettings::default()
    }
}

fn add(engine: &mut Engine, mesh: MeshData, material: Material, transform: Mat4) {
    let scene = engine.scene_mut();
    let mesh = scene.add_mesh(mesh).expect("mesh");
    let material = scene.add_material(material).expect("material");
    scene.add_node(Node::new(mesh, material).with_transform(transform));
}

/// A quad of `size` facing the camera (+Z) at `at`.
fn quad(engine: &mut Engine, size: f32, at: Vec3, material: Material) {
    add(
        engine,
        primitives::plane(Vec2::splat(size), 1),
        material,
        Mat4::from_translation(at) * Mat4::from_rotation_x(FRAC_PI_2),
    );
}

/// Overlapping opaque surfaces of every built-in shader, plus the kinds of
/// material the prepass must leave to the main pass, each in front of
/// something it would hide if the prepass drew its depth.
fn populate(engine: &mut Engine) {
    engine.scene_mut().set_camera(front_camera());
    // Eligible: a lit wall, a PBR sphere, an unlit cube, a lit sphere.
    quad(
        engine,
        6.0,
        Vec3::new(0.0, 0.0, -1.0),
        Material::lit(Color::rgb(0.2, 0.6, 0.3)),
    );
    add(
        engine,
        primitives::uv_sphere(0.5, 24, 12),
        Material::pbr(Color::rgb(0.8, 0.3, 0.2)),
        Mat4::from_translation(Vec3::new(-0.5, 0.0, 0.0)),
    );
    add(
        engine,
        primitives::cube(0.6),
        Material::unlit(Color::rgb(0.2, 0.3, 0.9)),
        Mat4::from_translation(Vec3::new(0.5, 0.0, -0.3)) * Mat4::from_rotation_y(0.5),
    );
    add(
        engine,
        primitives::uv_sphere(0.3, 24, 12),
        Material::lit(Color::rgb(0.9, 0.9, 0.2)),
        Mat4::from_translation(Vec3::new(0.2, 0.2, 0.4)),
    );
    // Not eligible. Blended: what is behind it must still show through.
    quad(
        engine,
        0.6,
        Vec3::new(-0.3, -0.4, 0.9),
        // Depth writes are asked for but ignored for blended materials.
        Material::unlit(Color::new(1.0, 0.0, 0.0, 0.5)).with_render_state(RenderState {
            blend: BlendMode::AlphaBlend,
            depth_write: true,
            ..RenderState::default()
        }),
    );
    // An alpha cutoff above the colour's alpha: discarded entirely.
    quad(
        engine,
        0.6,
        Vec3::new(0.4, 0.4, 0.9),
        Material::lit(Color::new(1.0, 1.0, 1.0, 0.4)).with_alpha_cutoff(0.5),
    );
    // Opaque without depth writes: later surfaces behind it cover it.
    quad(
        engine,
        0.5,
        Vec3::new(0.6, -0.5, 0.5),
        Material::unlit(Color::rgb(1.0, 0.0, 1.0)).with_render_state(RenderState {
            depth_write: false,
            ..RenderState::default()
        }),
    );
    // Compared with `<`: it would fail against its own prepass depth.
    add(
        engine,
        primitives::uv_sphere(0.25, 16, 8),
        Material::lit(Color::rgb(0.0, 1.0, 1.0)).with_render_state(RenderState {
            depth_compare: DepthCompare::Less,
            ..RenderState::default()
        }),
        Mat4::from_translation(Vec3::new(-0.7, 0.6, 0.3)),
    );
    // A custom shader that discards every other row, with a parameter
    // block the size of the built-in one (whose cutoff field reads 0).
    let shader = engine
        .scene_mut()
        .add_shader("striped", &format!("{SHADER_PRELUDE}\n{STRIPED_WGSL}"))
        .expect("shader");
    quad(
        engine,
        0.5,
        Vec3::new(-0.6, -0.6, 0.6),
        Material::custom(shader).with_params(vec![0; 32]),
    );
}

const STRIPED_WGSL: &str = "
@vertex
fn vs_main(@location(0) position: vec3<f32>, instance: InstanceInput) -> @builtin(position) vec4<f32> {
    return frame.view_proj * instance_model(instance) * vec4<f32>(position, 1.0);
}
@fragment
fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    if (u32(position.y) & 1u) == 0u {
        discard;
    }
    return encode_output(vec4<f32>(1.0, 0.5, 0.0, 1.0));
}
";

fn render_stats(engine: &mut Engine) -> (ImageData, RenderStats) {
    let target = OffscreenTarget::new(
        engine.device(),
        SIZE,
        SIZE,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .expect("target");
    let stats = engine.render_to(&target).expect("render");
    let image = target
        .read_pixels(engine.device(), engine.queue())
        .expect("pixels");
    let errors = engine.take_errors();
    assert!(errors.is_empty(), "{errors:?}");
    (image, stats)
}

fn assert_same(a: &ImageData, b: &ImageData, what: &str) {
    let differing = a
        .pixels
        .chunks(4)
        .zip(b.pixels.chunks(4))
        .filter(|(p, q)| p != q)
        .count();
    if differing > 0 {
        save_png(&format!("prepass-{what}-off"), a);
        save_png(&format!("prepass-{what}-on"), b);
    }
    assert_eq!(differing, 0, "{what}: pixels differ");
}

#[test]
fn the_prepass_changes_no_pixel() {
    for samples in [1, 4] {
        let Some(mut engine) = engine_with(SIZE, SIZE, settings(samples, false)) else {
            return;
        };
        populate(&mut engine);
        let (without, stats) = render_stats(&mut engine);
        assert_eq!(stats.prepass_draw_calls, 0);
        // Every kind of surface is in the picture.
        let red = |p: [u8; 4]| p[0] > 120 && p[1] < 90 && p[2] < 90;
        assert!(count(&without, red) > 20, "blended quad");
        assert!(
            count(&without, |p| p[0] > 200 && p[2] > 200 && p[1] < 60) > 20,
            "magenta quad"
        );

        engine.renderer_mut().set_settings(settings(samples, true));
        let (with, stats) = render_stats(&mut engine);
        assert_eq!(stats.prepass_draw_calls, ELIGIBLE, "{samples} samples");
        assert_eq!(stats.draw_calls, 9, "the main pass still draws everything");
        assert_same(&without, &with, &format!("{samples}x"));
    }
}

#[test]
fn the_prepass_needs_the_setting_and_a_depth_buffer() {
    let Some(mut engine) = engine_with(SIZE, SIZE, settings(1, false)) else {
        return;
    };
    populate(&mut engine);
    let (_, stats) = render_stats(&mut engine);
    assert_eq!(stats.prepass_draw_calls, 0);

    let no_depth = RenderSettings {
        depth_format: None,
        ..settings(1, true)
    };
    engine.renderer_mut().set_settings(no_depth);
    let (image, stats) = render_stats(&mut engine);
    assert_eq!(stats.prepass_draw_calls, 0);
    assert_eq!(stats.draw_calls, 9);
    assert!(
        count(&image, |p| p[1] > 100) > 100,
        "the scene is still drawn"
    );
}

#[test]
fn materials_change_whether_they_take_part() {
    let Some(mut engine) = engine_with(SIZE, SIZE, settings(1, true)) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(front_camera());
    let mesh = scene.add_mesh(primitives::cube(0.5)).expect("mesh");
    let material = scene
        .add_material(Material::lit(Color::WHITE))
        .expect("material");
    scene.add_node(Node::new(mesh, material));
    let (_, stats) = render_stats(&mut engine);
    assert_eq!(stats.prepass_draw_calls, 1);

    // A cutoff makes the material's fragments discardable: it leaves.
    let cut = Material::lit(Color::WHITE).with_alpha_cutoff(0.5);
    assert!(engine.scene_mut().set_material(material, cut).expect("set"));
    let (_, stats) = render_stats(&mut engine);
    assert_eq!(stats.prepass_draw_calls, 0);

    // Blended: it leaves too.
    let blended = Material::lit(Color::WHITE).with_blend(BlendMode::Additive);
    assert!(
        engine
            .scene_mut()
            .set_material(material, blended)
            .expect("set")
    );
    let (_, stats) = render_stats(&mut engine);
    assert_eq!(stats.prepass_draw_calls, 0);

    // Back to plain opaque.
    assert!(
        engine
            .scene_mut()
            .set_material(material, Material::lit(Color::WHITE))
            .expect("set")
    );
    let (_, stats) = render_stats(&mut engine);
    assert_eq!(stats.prepass_draw_calls, 1);
}

#[test]
fn the_prepass_follows_setting_changes_and_device_recovery() {
    let Some(mut engine) = engine_with(SIZE, SIZE, settings(4, true)) else {
        return;
    };
    populate(&mut engine);
    let (first, stats) = render_stats(&mut engine);
    assert_eq!(stats.prepass_draw_calls, ELIGIBLE);

    engine.renderer_mut().set_settings(settings(4, false));
    let (off, stats) = render_stats(&mut engine);
    assert_eq!(stats.prepass_draw_calls, 0);
    assert_same(&off, &first, "toggled-off");

    engine.renderer_mut().set_settings(settings(4, true));
    engine.recover_device().expect("recover");
    let (again, stats) = render_stats(&mut engine);
    assert_eq!(stats.prepass_draw_calls, ELIGIBLE);
    assert_same(&first, &again, "recovered");
}

/// How the depth prepass runs in [`a_depth_mask_occludes_the_same_with_and_without_the_prepass`].
#[derive(Clone, Copy, Debug)]
enum Prepass {
    Off,
    /// [`RenderSettings::depth_prepass`].
    Explicit,
    /// Ambient occlusion, which runs the prepass for its depth.
    ForAmbientOcclusion,
}

/// A green quad, a depth mask (a lit material without colour, so another
/// pipeline) in front of its centre and a red quad in front of the mask
/// covering only its right part; the mask is added first or last.
fn masked_scene(engine: &mut Engine, mask_first: bool) {
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let mut mask = Material::lit(Color::WHITE);
    mask.render_state.color_write = false;
    let mask = (primitives::quad(Vec2::splat(0.5)), mask, Vec3::Z);
    let others = [
        (
            primitives::quad(Vec2::splat(1.0)),
            Material::unlit(Color::GREEN),
            Vec3::ZERO,
        ),
        (
            primitives::quad(Vec2::splat(1.0)),
            Material::unlit(Color::RED),
            Vec3::new(0.75, 0.0, 2.0),
        ),
    ];
    let mut nodes = Vec::new();
    if mask_first {
        nodes.push(mask.clone());
    }
    nodes.extend(others);
    if !mask_first {
        nodes.push(mask);
    }
    for (mesh, material, at) in nodes {
        add(engine, mesh, material, Mat4::from_translation(at));
    }
}

#[test]
fn a_depth_mask_occludes_the_same_with_and_without_the_prepass() {
    for samples in [1, 4] {
        let mut reference: Option<ImageData> = None;
        for prepass in [
            Prepass::Off,
            Prepass::Explicit,
            Prepass::ForAmbientOcclusion,
        ] {
            for mask_first in [true, false] {
                let explicit = matches!(prepass, Prepass::Explicit);
                let Some(mut engine) = engine_with(SIZE, SIZE, settings(samples, explicit)) else {
                    return;
                };
                masked_scene(&mut engine, mask_first);
                if matches!(prepass, Prepass::ForAmbientOcclusion) {
                    assert!(
                        engine
                            .scene_mut()
                            .set_ambient_occlusion(Some(AmbientOcclusion::default()))
                    );
                }
                let (image, stats) = render_stats(&mut engine);
                let what = format!("{samples}x-{prepass:?}-mask-first-{mask_first}");
                assert_eq!(stats.nodes_drawn, 3, "{what}");
                assert_eq!(
                    stats.prepass_draw_calls > 0,
                    !matches!(prepass, Prepass::Off),
                    "{what}"
                );
                // The mask hides the green quad's centre; the red quad in
                // front of it shows; the green quad shows around the mask.
                let centre = SIZE / 2;
                assert_px(&image, centre, centre, [0, 0, 0], 1);
                assert_px(&image, SIZE * 5 / 6, centre, [255, 0, 0], 1);
                assert_px(&image, SIZE * 5 / 16, centre, [0, 255, 0], 1);
                match &reference {
                    None => reference = Some(image),
                    Some(reference) => assert_same(reference, &image, &what),
                }
            }
        }
    }
}
