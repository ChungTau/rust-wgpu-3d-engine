//! GPU tests of screen-space ambient occlusion: the floor at the base of a cube is darkened while
//! open floor, the cube's top and direct light are not (with and without MSAA, perspective and
//! orthographic cameras); intensity 0, no depth buffer and no setting leave the image alone; a
//! surface in front of a crease is not darkened by it; the standard, PBR and custom shaders
//! receive it; it follows size changes and device recovery.

mod common;

use common::*;
use engine_core::{AmbientLight, Camera, DirectionalLight};
use engine_render::prelude::*;
use engine_render::shader::SHADER_PRELUDE;
use engine_render::{AmbientOcclusion, OffscreenTarget, RenderSettings, RenderStats};

const SIZE: u32 = 96;

fn camera() -> Camera {
    Camera::default().looking_at(Vec3::new(0.0, 2.5, 3.5), Vec3::new(0.0, 0.3, 0.0), Vec3::Y)
}

fn ortho() -> Camera {
    Camera::orthographic(4.0, 0.1, 50.0).looking_at(
        Vec3::new(0.0, 2.5, 3.5),
        Vec3::new(0.0, 0.3, 0.0),
        Vec3::Y,
    )
}

/// Points of the scene, on the floor (y = 0) unless named otherwise.
const CREASE: Vec3 = Vec3::new(0.0, 0.0, 0.56);
const OPEN: Vec3 = Vec3::new(1.6, 0.0, 1.2);
const CUBE_TOP: Vec3 = Vec3::new(0.0, 1.0, 0.0);

fn engine(samples: u32, camera: Camera) -> Option<Engine> {
    let mut engine = engine_with(
        SIZE,
        SIZE,
        RenderSettings {
            sample_count: samples,
            ..RenderSettings::default()
        },
    )?;
    let scene = engine.scene_mut();
    scene.set_camera(camera);
    scene.set_directional(DirectionalLight::new(Vec3::NEG_Y, Color::WHITE, 0.0));
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.6));
    Some(engine)
}

fn add(engine: &mut Engine, mesh: MeshData, material: Material, transform: Mat4) {
    let scene = engine.scene_mut();
    let mesh = scene.add_mesh(mesh).expect("mesh");
    let material = scene.add_material(material).expect("material");
    scene.add_node(Node::new(mesh, material).with_transform(transform));
}

/// A floor and a unit cube standing on it at the origin.
fn populate(engine: &mut Engine, material: impl Fn() -> Material) {
    add(
        engine,
        primitives::plane(Vec2::splat(12.0), 1),
        material(),
        Mat4::IDENTITY,
    );
    add(
        engine,
        primitives::cube(1.0),
        material(),
        Mat4::from_translation(Vec3::new(0.0, 0.5, 0.0)),
    );
}

fn render_sized(engine: &mut Engine, size: u32) -> (ImageData, RenderStats) {
    let target = OffscreenTarget::new(
        engine.device(),
        size,
        size,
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

fn render_stats(engine: &mut Engine) -> (ImageData, RenderStats) {
    render_sized(engine, SIZE)
}

fn at(engine: &Engine, image: &ImageData, point: Vec3) -> [u8; 4] {
    let (x, y) = project(
        &engine.scene().camera().clone(),
        point,
        image.width,
        image.height,
    );
    px(image, x, y)
}

fn set_occlusion(engine: &mut Engine, occlusion: Option<AmbientOcclusion>) {
    engine.scene_mut().set_ambient_occlusion(occlusion);
}

/// The largest difference of any channel of any pixel.
fn max_difference(a: &ImageData, b: &ImageData) -> u8 {
    a.pixels
        .iter()
        .zip(&b.pixels)
        .map(|(p, q)| p.abs_diff(*q))
        .max()
        .unwrap_or(0)
}

/// Renders without and with occlusion: the crease darkens by at least 8%, open floor and the cube's top stay as they were.
fn check_crease(mut engine: Engine, what: &str) {
    let (off, stats) = render_stats(&mut engine);
    assert_eq!(stats.ambient_occlusion_passes, 0);
    set_occlusion(&mut engine, Some(AmbientOcclusion::default()));
    let (on, stats) = render_stats(&mut engine);
    assert_eq!(stats.ambient_occlusion_passes, 2, "{what}");
    let crease = (at(&engine, &off, CREASE), at(&engine, &on, CREASE));
    let open = (at(&engine, &off, OPEN), at(&engine, &on, OPEN));
    let top = (at(&engine, &off, CUBE_TOP), at(&engine, &on, CUBE_TOP));
    if (brightness(crease.1) > brightness(crease.0) * 0.92)
        || open.0 != open.1
        || top.0.iter().zip(top.1).any(|(a, b)| a.abs_diff(b) > 1)
    {
        save_png(&format!("ssao-{what}-off"), &off);
        save_png(&format!("ssao-{what}-on"), &on);
    }
    assert!(
        brightness(crease.1) <= brightness(crease.0) * 0.92,
        "{what}: crease {crease:?}"
    );
    assert_eq!(open.0, open.1, "{what}: open floor");
    assert!(
        top.0.iter().zip(top.1).all(|(a, b)| a.abs_diff(b) <= 1),
        "{what}: cube top {top:?}"
    );
}

#[test]
fn creases_darken_and_open_surfaces_do_not() {
    for samples in [1, 4] {
        let Some(mut engine) = engine(samples, camera()) else {
            return;
        };
        populate(&mut engine, || Material::lit(Color::WHITE));
        check_crease(engine, &format!("perspective-{samples}x"));
    }
    let Some(mut engine) = engine(4, ortho()) else {
        return;
    };
    populate(&mut engine, || Material::lit(Color::WHITE));
    check_crease(engine, "orthographic");
}

#[test]
fn pbr_receives_it() {
    let Some(mut engine) = engine(4, camera()) else {
        return;
    };
    populate(&mut engine, || Material::pbr(Color::WHITE));
    check_crease(engine, "pbr");
}

#[test]
fn a_flat_floor_alone_is_unchanged() {
    let Some(mut engine) = engine(4, camera()) else {
        return;
    };
    add(
        &mut engine,
        primitives::plane(Vec2::splat(12.0), 8),
        Material::lit(Color::WHITE),
        Mat4::IDENTITY,
    );
    let (off, _) = render_stats(&mut engine);
    set_occlusion(&mut engine, Some(AmbientOcclusion::default()));
    let (on, _) = render_stats(&mut engine);
    assert!(max_difference(&off, &on) <= 1);
}

#[test]
fn a_floor_seen_at_a_grazing_angle_is_unchanged() {
    // Far and flat: only the bias keeps the depth buffer's rounding from
    // occluding it.
    let low = Camera::default().looking_at(
        Vec3::new(0.0, 0.4, 6.0),
        Vec3::new(0.0, 0.0, -20.0),
        Vec3::Y,
    );
    let Some(mut engine) = engine(1, low) else {
        return;
    };
    add(
        &mut engine,
        primitives::plane(Vec2::splat(60.0), 8),
        Material::lit(Color::WHITE),
        Mat4::IDENTITY,
    );
    let (off, _) = render_stats(&mut engine);
    set_occlusion(&mut engine, Some(AmbientOcclusion::default()));
    let (on, _) = render_stats(&mut engine);
    let difference = max_difference(&off, &on);
    if difference > 1 {
        save_png("ssao-grazing-off", &off);
        save_png("ssao-grazing-on", &on);
    }
    assert!(difference <= 1, "{difference}");
}

#[test]
fn a_surface_in_front_of_a_crease_keeps_its_edges() {
    // An opaque quad floating near the camera, over the crease on screen:
    // nothing is within the radius of it, and the blur must not carry the
    // crease's occlusion onto its edges.
    let Some(mut engine) = engine(1, camera()) else {
        return;
    };
    populate(&mut engine, || Material::lit(Color::WHITE));
    let towards = (camera().position() - CREASE).normalize();
    let at = CREASE + towards * 1.6;
    add(
        &mut engine,
        primitives::plane(Vec2::new(0.6, 0.08), 1),
        Material::lit(Color::rgb(0.5, 0.5, 1.0)),
        Mat4::from_translation(at) * Mat4::from_quat(Quat::from_rotation_arc(Vec3::Y, towards)),
    );
    let (off, _) = render_stats(&mut engine);
    set_occlusion(&mut engine, Some(AmbientOcclusion::default()));
    let (on, _) = render_stats(&mut engine);
    let quad = |p: &[u8]| p[2] > p[0] + 40;
    let mut changed = 0;
    let mut pixels = 0;
    for (a, b) in off.pixels.chunks(4).zip(on.pixels.chunks(4)) {
        if quad(a) {
            pixels += 1;
            if a.iter().zip(b).any(|(x, y)| x.abs_diff(*y) > 1) {
                changed += 1;
            }
        }
    }
    assert!(pixels > 20, "the quad is in the picture");
    if changed > 0 {
        save_png("ssao-edges-off", &off);
        save_png("ssao-edges-on", &on);
    }
    assert_eq!(changed, 0, "of {pixels} quad pixels");
}

#[test]
fn convex_edges_are_not_occluded() {
    // Lit from above, the cube's top is the brightest surface; nothing
    // rises above it, up to its edges, where the normal must come from the
    // top's own pixels rather than the faces beyond the silhouette.
    let Some(mut engine) = engine(1, camera()) else {
        return;
    };
    engine
        .scene_mut()
        .set_directional(DirectionalLight::new(Vec3::NEG_Y, Color::WHITE, 0.5));
    add(
        &mut engine,
        primitives::plane(Vec2::splat(12.0), 1),
        Material::lit(Color::rgb(0.3, 0.3, 0.3)),
        Mat4::IDENTITY,
    );
    add(
        &mut engine,
        primitives::cube(1.0),
        Material::lit(Color::WHITE),
        Mat4::from_translation(Vec3::new(0.0, 0.5, 0.0)),
    );
    let (off, _) = render_stats(&mut engine);
    set_occlusion(&mut engine, Some(AmbientOcclusion::default()));
    let (on, _) = render_stats(&mut engine);
    let top = at(&engine, &off, CUBE_TOP);
    let mut pixels = 0;
    let mut changed = 0;
    for (a, b) in off.pixels.chunks(4).zip(on.pixels.chunks(4)) {
        // The top: the white cube's brightest face.
        if a[0] >= top[0] - 1 {
            pixels += 1;
            if a.iter().zip(b).any(|(x, y)| x.abs_diff(*y) > 1) {
                changed += 1;
            }
        }
    }
    assert!(pixels > 100, "{pixels}");
    if changed > 0 {
        save_png("ssao-convex-off", &off);
        save_png("ssao-convex-on", &on);
    }
    assert_eq!(changed, 0, "of {pixels}");
}

#[test]
fn the_bias_ignores_shallow_valleys() {
    // Two floor halves rising from a valley at 160 degrees along the X
    // axis.
    let bend = |bias: f32| -> Option<f32> {
        let mut engine = engine(1, camera())?;
        for side in [-1.0f32, 1.0] {
            let tilt = Mat4::from_rotation_x(-side * 10f32.to_radians());
            add(
                &mut engine,
                primitives::plane(Vec2::new(6.0, 3.0), 4),
                Material::lit(Color::WHITE),
                tilt * Mat4::from_translation(Vec3::new(0.0, 0.0, side * 1.5)),
            );
        }
        let (off, _) = render_stats(&mut engine);
        set_occlusion(
            &mut engine,
            Some(AmbientOcclusion {
                bias,
                ..AmbientOcclusion::default()
            }),
        );
        let (on, _) = render_stats(&mut engine);
        let point = Vec3::new(0.0, 0.0, 0.05);
        Some(brightness(at(&engine, &on, point)) / brightness(at(&engine, &off, point)))
    };
    let (Some(unbiased), Some(biased)) = (bend(0.0), bend(0.3)) else {
        return;
    };
    assert!(
        unbiased < 0.99,
        "a bend occludes a little without bias: {unbiased}"
    );
    assert!(biased > 0.995, "and not at all with a large bias: {biased}");
}

#[test]
fn direct_light_is_not_occluded() {
    let Some(mut engine) = engine(4, camera()) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.0));
    scene.set_directional(DirectionalLight::new(
        Vec3::new(-0.3, -1.0, -0.5),
        Color::WHITE,
        1.0,
    ));
    populate(&mut engine, || Material::lit(Color::WHITE));
    let (off, _) = render_stats(&mut engine);
    set_occlusion(&mut engine, Some(AmbientOcclusion::default()));
    let (on, stats) = render_stats(&mut engine);
    assert_eq!(stats.ambient_occlusion_passes, 2);
    assert_eq!(max_difference(&off, &on), 0);
}

#[test]
fn nothing_changes_without_intensity_or_depth() {
    let Some(mut engine) = engine(4, camera()) else {
        return;
    };
    populate(&mut engine, || Material::lit(Color::WHITE));
    let (off, _) = render_stats(&mut engine);
    set_occlusion(
        &mut engine,
        Some(AmbientOcclusion {
            intensity: 0.0,
            ..AmbientOcclusion::default()
        }),
    );
    let (zero, stats) = render_stats(&mut engine);
    assert_eq!(stats.ambient_occlusion_passes, 0);
    assert_eq!(stats.prepass_draw_calls, 0);
    assert_eq!(max_difference(&off, &zero), 0);

    set_occlusion(&mut engine, Some(AmbientOcclusion::default()));
    engine.renderer_mut().set_settings(RenderSettings {
        sample_count: 4,
        depth_format: None,
        ..RenderSettings::default()
    });
    let (_, stats) = render_stats(&mut engine);
    assert_eq!(stats.ambient_occlusion_passes, 0);
    assert_eq!(stats.prepass_draw_calls, 0);
}

#[test]
fn occlusion_runs_the_prepass() {
    let Some(mut engine) = engine(4, camera()) else {
        return;
    };
    populate(&mut engine, || Material::lit(Color::WHITE));
    set_occlusion(&mut engine, Some(AmbientOcclusion::default()));
    let (_, stats) = render_stats(&mut engine);
    assert!(!engine.renderer().settings().depth_prepass);
    assert_eq!(stats.prepass_draw_calls, 2);
}

#[test]
fn surfaces_in_front_of_a_crease_are_not_darkened() {
    let Some(mut engine) = engine(4, camera()) else {
        return;
    };
    populate(&mut engine, || Material::lit(Color::WHITE));
    // A lit quad hovering in front of the crease, facing the camera, left
    // out of the prepass by its (never reached) alpha cutoff.
    let towards = (camera().position() - CREASE).normalize();
    let at = CREASE + towards * 0.8;
    add(
        &mut engine,
        primitives::plane(Vec2::splat(0.3), 1),
        Material::lit(Color::rgb(0.5, 0.5, 1.0)).with_alpha_cutoff(0.01),
        Mat4::from_translation(at) * Mat4::from_quat(Quat::from_rotation_arc(Vec3::Y, towards)),
    );
    let (off, _) = render_stats(&mut engine);
    set_occlusion(&mut engine, Some(AmbientOcclusion::default()));
    let (on, _) = render_stats(&mut engine);
    let quad = (self::at(&engine, &off, at), self::at(&engine, &on, at));
    assert!(
        quad.0[2] > quad.0[0] + 40,
        "the quad is in the picture: {quad:?}"
    );
    assert_eq!(quad.0, quad.1);
}

const PROBE_WGSL: &str = "
struct VertexOutput {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
};
@vertex
fn vs_main(@location(0) position: vec3<f32>, instance: InstanceInput) -> VertexOutput {
    let world = instance_model(instance) * vec4<f32>(position, 1.0);
    var out: VertexOutput;
    out.clip = frame.view_proj * world;
    out.world = world.xyz;
    return out;
}
@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let v = screen_ambient_occlusion(in.clip, in.world);
    return encode_output(vec4<f32>(vec3<f32>(v), 1.0));
}
";

#[test]
fn custom_shaders_can_read_it() {
    let Some(mut engine) = engine(4, camera()) else {
        return;
    };
    let shader = engine
        .scene_mut()
        .add_shader(
            "occlusion-probe",
            &format!("{SHADER_PRELUDE}\n{PROBE_WGSL}"),
        )
        .expect("shader");
    // Custom shaders are not in the prepass: a lit floor and cube give the
    // depth, and the probe floor, drawn over the lit one, shows the
    // occlusion computed for it.
    populate(&mut engine, || Material::lit(Color::WHITE));
    add(
        &mut engine,
        primitives::plane(Vec2::splat(12.0), 1),
        Material::custom(shader),
        Mat4::IDENTITY,
    );
    let (off, _) = render_stats(&mut engine);
    assert_eq!(at(&engine, &off, CREASE)[0], 255, "1 without occlusion");
    set_occlusion(&mut engine, Some(AmbientOcclusion::default()));
    let (on, _) = render_stats(&mut engine);
    assert!(
        at(&engine, &on, CREASE)[0] < 240,
        "{:?}",
        at(&engine, &on, CREASE)
    );
    assert_eq!(at(&engine, &on, OPEN)[0], 255);
}

#[test]
fn occlusion_follows_size_changes_and_device_recovery() {
    let Some(mut engine) = engine(4, camera()) else {
        return;
    };
    populate(&mut engine, || Material::lit(Color::WHITE));
    set_occlusion(&mut engine, Some(AmbientOcclusion::default()));
    let (first, _) = render_stats(&mut engine);
    let (bigger, stats) = render_sized(&mut engine, SIZE + 32);
    assert_eq!(stats.ambient_occlusion_passes, 2);
    assert!(
        brightness(at(&engine, &bigger, CREASE)) < brightness(at(&engine, &bigger, OPEN)) * 0.92
    );
    engine.recover_device().expect("recover");
    let (again, _) = render_stats(&mut engine);
    assert_eq!(max_difference(&first, &again), 0);
}
