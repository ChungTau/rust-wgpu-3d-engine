//! GPU tests of point and spot light shadows: occluders shadow the ground on every side of a point
//! light (four cube faces) and inside a spot cone, exactly where rays towards the light hit them;
//! receivers without occluders keep their unshadowed colour across face seams (no acne); casters
//! outside the camera's view still cast; shadows are opt-in per light and per renderer; the layer
//! budget is respected; PBR and custom shaders receive them; the map follows size changes and
//! device recovery.

mod common;

use common::*;
use engine_core::color::linear_to_srgb;
use engine_core::{AmbientLight, Camera, DirectionalLight, LocalLight};
use engine_render::prelude::*;
use engine_render::shader::SHADER_PRELUDE;
use engine_render::{OffscreenTarget, RenderSettings, RenderStats, ShadowSettings};

const SIZE: u32 = 64;
/// World units the camera sees across.
const VIEW: f32 = 6.0;
const AMBIENT: f32 = 0.05;

fn engine_with_map(map: u32) -> Option<Engine> {
    let mut engine = engine_with(
        SIZE,
        SIZE,
        RenderSettings {
            sample_count: 1,
            local_shadow_map_size: map,
            ..RenderSettings::default()
        },
    )?;
    let scene = engine.scene_mut();
    scene.set_camera(top_camera());
    scene.set_directional(DirectionalLight::new(Vec3::NEG_Y, Color::WHITE, 0.0));
    scene.set_ambient(AmbientLight::new(Color::WHITE, AMBIENT));
    Some(engine)
}

/// An orthographic camera looking straight down at the origin (+X to the
/// right, -Z up the image).
fn top_camera() -> Camera {
    Camera::orthographic(VIEW, 0.1, 100.0).looking_at(
        Vec3::new(0.0, 6.0, 0.0),
        Vec3::ZERO,
        Vec3::NEG_Z,
    )
}

/// Pixel of a ground point.
fn pixel_of(p: Vec3) -> (u32, u32) {
    let d = p / VIEW + Vec3::splat(0.5);
    ((d.x * SIZE as f32) as u32, (d.z * SIZE as f32) as u32)
}

/// The ground point under the centre of pixel (x, y).
fn ground_at(x: u32, y: u32) -> Vec3 {
    let u = (x as f32 + 0.5) / SIZE as f32 - 0.5;
    let v = (y as f32 + 0.5) / SIZE as f32 - 0.5;
    Vec3::new(u * VIEW, 0.0, v * VIEW)
}

fn add(engine: &mut Engine, mesh: MeshData, material: Material, transform: Mat4) -> NodeHandle {
    let scene = engine.scene_mut();
    let mesh = scene.add_mesh(mesh).expect("mesh");
    let material = scene.add_material(material).expect("material");
    scene.add_node(Node::new(mesh, material).with_transform(transform))
}

/// A white ground plane, 12 × 12, at y = 0.
fn add_ground(engine: &mut Engine, material: Material) {
    add(
        engine,
        primitives::plane(Vec2::splat(12.0), 1),
        material,
        Mat4::IDENTITY,
    );
}

/// A 0.4 cube centred at `at`.
fn add_cube(engine: &mut Engine, at: Vec3) -> NodeHandle {
    add(
        engine,
        primitives::cube(0.4),
        Material::lit(Color::WHITE),
        Mat4::from_translation(at),
    )
}

fn to_byte(v: f32) -> u8 {
    (linear_to_srgb(v.clamp(0.0, 1.0)) * 255.0).round() as u8
}

/// Unshadowed colour of the white Lambert ground at the centre of the pixel
/// showing `p`, under a point light (or inside a spot's inner cone).
fn lit_by(light: &LocalLight, p: Vec3) -> u8 {
    let (x, y) = pixel_of(p);
    let to_light = light.position - ground_at(x, y);
    let d = to_light.length();
    to_byte(AMBIENT + light.intensity * (to_light.y / d) / (d * d))
}

fn shadowed() -> u8 {
    to_byte(AMBIENT)
}

fn render_with_stats(engine: &mut Engine) -> (RenderStats, ImageData) {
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
    assert!(engine.take_errors().is_empty());
    (stats, image)
}

fn ground(image: &ImageData, p: Vec3) -> u8 {
    let (x, y) = pixel_of(p);
    px(image, x, y)[0]
}

/// A point light half a unit above the origin.
fn low_point() -> LocalLight {
    LocalLight::point(Vec3::new(0.0, 0.5, 0.0), Color::WHITE, 6.0).with_shadows(true)
}

/// Cubes on the four sides of [`low_point`], each 1.5 away along ±X / ±Z,
/// from y 0.05 to 0.45. A ray from the ground at distance 2.5 along their
/// axis towards the light passes through them; one 0.8 to the side does
/// not.
const SIDES: [Vec3; 4] = [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z];

#[test]
fn point_lights_cast_on_every_side() {
    let Some(mut engine) = engine_with_map(512) else {
        return;
    };
    add_ground(&mut engine, Material::lit(Color::WHITE));
    for side in SIDES {
        add_cube(&mut engine, side * 1.5 + Vec3::new(0.0, 0.25, 0.0));
    }
    let light = low_point();
    engine.scene_mut().add_light(light);
    let (stats, image) = render_with_stats(&mut engine);
    assert_eq!(stats.local_shadow_lights, 1);
    assert_eq!(stats.local_shadow_layers, 6);
    assert_eq!(stats.local_shadow_casters, 5);
    assert!(stats.local_shadow_draw_calls >= 4);
    for side in SIDES {
        let across = Vec3::new(side.z, 0.0, side.x);
        let behind = side * 2.5;
        let value = ground(&image, behind);
        assert!(value.abs_diff(shadowed()) <= 2, "{side}: {value}");
        let beside = behind + across * 0.8;
        let value = ground(&image, beside);
        assert!(
            value.abs_diff(lit_by(&light, beside)) <= 2,
            "{side}: {value}, expected {}",
            lit_by(&light, beside)
        );
        // In front of the cube (between it and the light) stays lit.
        let front = side * 1.0;
        let value = ground(&image, front);
        assert!(
            value.abs_diff(lit_by(&light, front)) <= 2,
            "{side}: {value}"
        );
    }
}

#[test]
fn unoccluded_receivers_are_unchanged_across_face_seams() {
    // Every ground pixel, including the seams between the cube faces (the
    // diagonals and the ring half a unit from the light's foot), must match
    // the same frame without shadows.
    let render_ground = |map: u32, light: LocalLight| {
        let mut engine = engine_with_map(map)?;
        add_ground(&mut engine, Material::lit(Color::WHITE));
        engine.scene_mut().add_light(light);
        Some(render_with_stats(&mut engine))
    };
    for light in [
        low_point(),
        LocalLight::point(Vec3::new(0.7, 1.5, -0.3), Color::WHITE, 8.0).with_shadows(true),
        LocalLight::spot(
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(0.3, -1.0, 0.1),
            Color::WHITE,
            10.0,
            0.6,
            0.9,
        )
        .with_shadows(true),
    ] {
        let Some((stats, with)) = render_ground(256, light) else {
            return;
        };
        assert!(stats.local_shadow_layers > 0);
        let (_, without) = render_ground(0, light).expect("engine");
        let mut worst = (0, 0, 0);
        for y in 0..SIZE {
            for x in 0..SIZE {
                let d = px(&with, x, y)[0].abs_diff(px(&without, x, y)[0]);
                if d > worst.0 {
                    worst = (d, x, y);
                }
            }
        }
        assert!(
            worst.0 <= 1,
            "{light:?}: {} at {}",
            worst.0,
            ground_at(worst.1, worst.2)
        );
    }
}

#[test]
fn spot_lights_cast_inside_their_cone() {
    let Some(mut engine) = engine_with_map(512) else {
        return;
    };
    add_ground(&mut engine, Material::lit(Color::WHITE));
    // Spans y 1.3..1.7: shadows the ground for |x|, |z| up to
    // 0.2 * 3 / 1.3 ≈ 0.46.
    add_cube(&mut engine, Vec3::new(0.0, 1.5, 0.0));
    let light = LocalLight::spot(
        Vec3::new(0.0, 3.0, 0.0),
        Vec3::NEG_Y,
        Color::WHITE,
        30.0,
        0.35,
        0.5,
    )
    .with_shadows(true);
    engine.scene_mut().add_light(light);
    let (stats, image) = render_with_stats(&mut engine);
    assert_eq!(stats.local_shadow_layers, 1);
    assert_eq!(stats.local_shadow_casters, 2);
    for p in [Vec3::new(0.35, 0.0, 0.0), Vec3::new(0.0, 0.0, -0.35)] {
        let value = ground(&image, p);
        assert!(value.abs_diff(shadowed()) <= 2, "{p}: {value}");
    }
    // Lit, inside the inner cone (radius 3 tan 0.35 ≈ 1.09).
    for p in [Vec3::new(0.7, 0.0, 0.0), Vec3::new(-0.6, 0.0, 0.5)] {
        let value = ground(&image, p);
        assert!(value.abs_diff(lit_by(&light, p)) <= 2, "{p}: {value}");
    }
}

#[test]
fn casters_outside_the_view_still_cast() {
    let Some(mut engine) = engine_with_map(512) else {
        return;
    };
    add_ground(&mut engine, Material::lit(Color::WHITE));
    // Light and cube both right of the view (x > 3): the cube shadows the
    // ground towards -X from x ≈ 3.4 down to past the view's left edge.
    let light = LocalLight::point(Vec3::new(4.0, 0.5, 0.0), Color::WHITE, 6.0).with_shadows(true);
    add_cube(&mut engine, Vec3::new(3.3, 0.25, 0.0));
    engine.scene_mut().add_light(light);
    let (stats, image) = render_with_stats(&mut engine);
    assert_eq!(stats.local_shadow_casters, 2);
    let value = ground(&image, Vec3::new(2.0, 0.0, 0.0));
    assert!(value.abs_diff(shadowed()) <= 2, "{value}");
    let beside = Vec3::new(2.0, 0.0, 1.0);
    let value = ground(&image, beside);
    assert!(value.abs_diff(lit_by(&light, beside)) <= 2, "{value}");
}

#[test]
fn shadows_are_opt_in_per_light_and_per_renderer() {
    let probe = Vec3::new(2.5, 0.0, 0.0);
    let run = |map: u32, shadows: bool| {
        let mut engine = engine_with_map(map)?;
        add_ground(&mut engine, Material::lit(Color::WHITE));
        add_cube(&mut engine, Vec3::new(1.5, 0.25, 0.0));
        engine
            .scene_mut()
            .add_light(low_point().with_shadows(shadows));
        let (stats, image) = render_with_stats(&mut engine);
        Some((stats, ground(&image, probe)))
    };
    let Some((stats, value)) = run(512, true) else {
        return;
    };
    assert_eq!(stats.local_shadow_lights, 1);
    assert!(value.abs_diff(shadowed()) <= 2, "{value}");
    assert_eq!(RenderSettings::default().local_shadow_map_size, 0);
    assert!(!LocalLight::point(Vec3::ZERO, Color::WHITE, 1.0).shadows);
    for (map, shadows) in [(0, true), (512, false)] {
        let (stats, value) = run(map, shadows).expect("engine");
        assert_eq!(
            (stats.local_shadow_lights, stats.local_shadow_layers),
            (0, 0)
        );
        assert_eq!(stats.local_shadow_draw_calls, 0);
        assert!(
            value.abs_diff(lit_by(&low_point(), probe)) <= 2,
            "{map} {shadows}: {value}"
        );
    }
}

#[test]
fn the_layer_budget_shadows_the_nearest_lights_first() {
    let Some(mut engine) = engine_with_map(128) else {
        return;
    };
    add_ground(&mut engine, Material::lit(Color::WHITE));
    // The camera is at (0, 6, 0): nearest first.
    for (i, y) in [4.0, 3.5, 3.0, 2.5].into_iter().enumerate() {
        let light = if i == 1 {
            LocalLight::spot(
                Vec3::new(1.0, y, 0.0),
                Vec3::NEG_Y,
                Color::WHITE,
                1.0,
                0.2,
                0.4,
            )
        } else {
            LocalLight::point(Vec3::new(i as f32, y, 0.0), Color::WHITE, 1.0)
        };
        engine.scene_mut().add_light(light.with_shadows(true));
    }
    // 6 + 1 + 6 = 13; the last point light (6 more) does not fit.
    let (stats, _) = render_with_stats(&mut engine);
    assert_eq!(stats.local_shadow_lights, 3);
    assert_eq!(stats.local_shadow_layers, 13);
}

#[test]
fn pbr_materials_receive_shadows() {
    let Some(mut engine) = engine_with_map(512) else {
        return;
    };
    add_ground(&mut engine, Material::pbr(Color::WHITE));
    add_cube(&mut engine, Vec3::new(1.5, 0.25, 0.0));
    let light = engine.scene_mut().add_light(low_point());
    let image = render(&mut engine);
    let shadow = ground(&image, Vec3::new(2.5, 0.0, 0.0));
    let beside = ground(&image, Vec3::new(2.5, 0.0, 0.8));
    engine
        .scene_mut()
        .set_light(
            light,
            LocalLight {
                intensity: 0.0,
                ..low_point()
            },
        )
        .expect("light");
    let dark = render(&mut engine);
    let unlit = ground(&dark, Vec3::new(2.5, 0.0, 0.0));
    assert!(shadow.abs_diff(unlit) <= 2, "{shadow} vs {unlit}");
    assert!(beside > unlit + 20, "{beside} vs {unlit}");
}

/// A custom material that outputs the prelude's lookup for local light 0 as
/// grey.
const SHADOW_PROBE_WGSL: &str = "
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
    let s = local_light_shadow(0u, in.world, vec3<f32>(0.0, 1.0, 0.0));
    return encode_output(vec4<f32>(vec3<f32>(s), 1.0));
}
";

#[test]
fn custom_shaders_can_read_the_shadow() {
    let Some(mut engine) = engine_with_map(512) else {
        return;
    };
    let shader = engine
        .scene_mut()
        .add_shader(
            "local-shadow-probe",
            &format!("{SHADER_PRELUDE}\n{SHADOW_PROBE_WGSL}"),
        )
        .expect("shader");
    add_ground(&mut engine, Material::custom(shader));
    add_cube(&mut engine, Vec3::new(1.5, 0.25, 0.0));
    engine.scene_mut().add_light(low_point());
    let image = render(&mut engine);
    assert!(engine.take_errors().is_empty());
    assert_eq!(ground(&image, Vec3::new(2.5, 0.0, 0.0)), 0);
    assert_eq!(ground(&image, Vec3::new(2.5, 0.0, 0.8)), 255);
    assert_eq!(ground(&image, Vec3::new(-2.5, 0.0, 0.0)), 255);
}

#[test]
fn shadows_survive_device_recovery_and_map_resizes() {
    let Some(mut engine) = engine_with_map(512) else {
        return;
    };
    add_ground(&mut engine, Material::lit(Color::WHITE));
    let cube = add_cube(&mut engine, Vec3::new(1.5, 0.25, 0.0));
    engine.scene_mut().add_light(low_point());
    let before = render(&mut engine);
    engine.recover_device().expect("recover");
    let after = render(&mut engine);
    assert_eq!(before.pixels, after.pixels);
    // A different size takes effect on the next frame (0 turns the shadows
    // off); the cube moves to another side each time, so a stale map shows.
    for ((size, expected), side) in [(256, true), (0, false), (1024, true), (64, true)]
        .into_iter()
        .zip(SIDES)
    {
        let mut settings = engine.renderer().settings();
        settings.local_shadow_map_size = size;
        engine.renderer_mut().set_settings(settings);
        engine
            .scene_mut()
            .set_node_transform(
                cube,
                Mat4::from_translation(side * 1.5 + Vec3::new(0.0, 0.25, 0.0)),
            )
            .expect("move");
        let (stats, image) = render_with_stats(&mut engine);
        let value = ground(&image, side * 2.5);
        assert_eq!(value.abs_diff(shadowed()) <= 2, expected, "{size}: {value}");
        let opposite = ground(&image, -side * 2.5);
        assert!(opposite > shadowed() + 20, "{size}: {opposite}");
        assert_eq!(stats.local_shadow_layers > 0, expected);
    }
}

#[test]
fn the_faces_above_and_below_a_point_light_cast() {
    // The probe shows light 0's lookup on the ground whatever the light's
    // side. Light above the ground with a cube between (the -Y face), then
    // below the ground (the +Y face; the ground itself does not cast).
    for sign in [1.0, -1.0] {
        let Some(mut engine) = engine_with_map(512) else {
            return;
        };
        let shader = engine
            .scene_mut()
            .add_shader(
                "local-shadow-probe",
                &format!("{SHADER_PRELUDE}\n{SHADOW_PROBE_WGSL}"),
            )
            .expect("shader");
        let scene = engine.scene_mut();
        let mesh = scene
            .add_mesh(primitives::plane(Vec2::splat(12.0), 1))
            .expect("mesh");
        let material = scene
            .add_material(Material::custom(shader))
            .expect("material");
        scene.add_node(Node::new(mesh, material).with_cast_shadows(false));
        // Spans 0.8..1.2 from the ground: shadows |x|, |z| up to 0.5.
        add_cube(&mut engine, Vec3::new(0.0, sign, 0.0));
        engine.scene_mut().add_light(
            LocalLight::point(Vec3::new(0.0, 2.0 * sign, 0.0), Color::WHITE, 1.0)
                .with_shadows(true),
        );
        let (stats, image) = render_with_stats(&mut engine);
        assert_eq!(stats.local_shadow_layers, 6);
        // From above, the camera sees the cube's top over |x| < 0.2.
        assert_eq!(ground(&image, Vec3::new(0.35, 0.0, 0.0)), 0, "{sign}");
        assert_eq!(ground(&image, Vec3::new(0.0, 0.0, -0.35)), 0, "{sign}");
        assert_eq!(ground(&image, Vec3::new(0.9, 0.0, 0.0)), 255, "{sign}");
        assert_eq!(ground(&image, Vec3::new(-2.0, 0.0, 1.0)), 255, "{sign}");
    }
}

#[test]
fn the_scene_shadow_biases_apply() {
    let run = |depth_bias: f32, normal_bias: f32| {
        let mut engine = engine_with_map(512)?;
        engine.scene_mut().set_shadows(ShadowSettings {
            depth_bias,
            normal_bias,
            ..ShadowSettings::default()
        });
        add_ground(&mut engine, Material::lit(Color::WHITE));
        add_cube(&mut engine, Vec3::new(1.5, 0.25, 0.0));
        engine.scene_mut().add_light(low_point());
        Some(render_with_stats(&mut engine).1)
    };
    let Some(default) = run(1.0, 1.5) else {
        return;
    };
    // Close behind the cube (a ray to the light passes through it at
    // y 0.05..0.16).
    let contact = Vec3::new(1.95, 0.0, 0.0);
    assert!(ground(&default, contact).abs_diff(shadowed()) <= 2);
    // Pushed 100 texels (about 0.8) towards the light, the lookup lands in
    // front of the cube: the shadow detaches.
    let far = run(100.0, 1.5).expect("engine");
    let value = ground(&far, contact);
    assert!(
        value.abs_diff(lit_by(&low_point(), contact)) <= 2,
        "{value}"
    );
    // Without any bias, the open ground shadows itself somewhere (acne).
    let none = run(0.0, 0.0).expect("engine");
    let acne = (0..SIZE)
        .flat_map(|y| (0..SIZE).map(move |x| (x, y)))
        .filter(|&(x, y)| {
            let p = ground_at(x, y);
            // Away from the cube and its shadow.
            (p.x < 1.0 || p.z.abs() > 1.0)
                && u16::from(px(&none, x, y)[0]) + 3 < u16::from(px(&default, x, y)[0])
        })
        .count();
    assert!(acne > 0);
}

#[test]
fn local_and_directional_shadows_work_together() {
    let Some(mut engine) = engine_with(
        SIZE,
        SIZE,
        RenderSettings {
            sample_count: 1,
            shadow_map_size: 512,
            local_shadow_map_size: 512,
            ..RenderSettings::default()
        },
    ) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(top_camera());
    scene.set_ambient(AmbientLight::new(Color::WHITE, AMBIENT));
    // Straight down: a cube's shadow from the sun hides right under it.
    let sun = 0.3;
    scene.set_directional(DirectionalLight::new(Vec3::NEG_Y, Color::WHITE, sun));
    // Added first so that it comes first in the sun's casters: outside the
    // spot light's layer, so the two shadow maps' casters differ.
    add_cube(&mut engine, Vec3::new(-2.0, 0.25, -2.0));
    // Instanced (unknown bounds: casts into every layer).
    let scene = engine.scene_mut();
    let mesh = scene.add_mesh(primitives::cube(0.4)).expect("mesh");
    let material = scene
        .add_material(Material::lit(Color::WHITE))
        .expect("material");
    scene.add_node(
        Node::new(mesh, material)
            .with_transform(Mat4::from_translation(Vec3::new(-1.5, 1.0, 1.0)))
            .with_instances(vec![
                InstanceTransform::new(Mat4::IDENTITY),
                InstanceTransform::new(Mat4::from_translation(Vec3::new(0.0, 0.0, 1.0))),
            ]),
    );
    add_ground(&mut engine, Material::lit(Color::WHITE));
    // Floats at y 1.05..1.45 under the spot light: shadows the ground for
    // |dx|, |dz| up to 0.2 * 2.5 / 1.05 ≈ 0.48 from the light's foot.
    add_cube(&mut engine, Vec3::new(1.5, 1.25, 0.0));
    let spot = LocalLight::spot(
        Vec3::new(1.5, 2.5, 0.0),
        Vec3::NEG_Y,
        Color::WHITE,
        8.0,
        0.35,
        0.5,
    )
    .with_shadows(true);
    engine.scene_mut().add_light(spot);
    let (stats, image) = render_with_stats(&mut engine);
    assert_eq!(stats.shadow_casters, 4);
    assert_eq!(stats.local_shadow_casters, 3);
    // In the spot's shadow, outside the sun's: ambient and sun.
    for p in [Vec3::new(1.85, 0.0, 0.0), Vec3::new(1.5, 0.0, -0.35)] {
        let value = ground(&image, p);
        assert!(value.abs_diff(to_byte(AMBIENT + sun)) <= 2, "{p}: {value}");
    }
    // Lit by both.
    let p = Vec3::new(2.3, 0.0, 0.0);
    let to_light = spot.position - p;
    let d = to_light.length();
    let expected = to_byte(AMBIENT + sun + spot.intensity * (to_light.y / d) / (d * d));
    let value = ground(&image, p);
    assert!(value.abs_diff(expected) <= 2, "{value} vs {expected}");
}
