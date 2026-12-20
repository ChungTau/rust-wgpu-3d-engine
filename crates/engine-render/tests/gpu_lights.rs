//! GPU tests of local (point and spot) lights: the standard shader matches a CPU reference of the
//! falloff, range window and spot cone across a lit quad, the PBR shader shades a point light like
//! the equivalent directional light, the frame keeps the nearest `MAX_LOCAL_LIGHTS`, and custom
//! shaders that declare the shorter frame block of earlier versions still work.

mod common;

use common::*;
use engine_core::color::linear_to_srgb;
use engine_core::{AmbientLight, DirectionalLight, LocalLight};
use engine_render::prelude::*;
use engine_render::{MAX_LOCAL_LIGHTS, OffscreenTarget, RenderSettings, RenderStats};

/// Odd, so the centre pixel's centre is on the view axis.
const SIZE: u32 = 21;

fn lights_engine() -> Option<Engine> {
    let mut engine = engine_with(
        SIZE,
        SIZE,
        RenderSettings {
            sample_count: 1,
            ..RenderSettings::default()
        },
    )?;
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    // Only the local lights.
    scene.set_directional(DirectionalLight::new(-Vec3::Z, Color::WHITE, 0.0));
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.0));
    Some(engine)
}

/// A 4×4 quad at z = 0 facing the camera, which sees x and y in -1..1.
fn add_quad(engine: &mut Engine, material: Material) -> NodeHandle {
    let scene = engine.scene_mut();
    let mesh = scene
        .add_mesh(primitives::quad(Vec2::splat(4.0)))
        .expect("mesh");
    let material = scene.add_material(material).expect("material");
    scene.add_node(Node::new(mesh, material))
}

/// World position of the centre of pixel (x, y) on the quad.
fn world_at(x: u32, y: u32) -> Vec3 {
    let u = (x as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
    let v = 1.0 - (y as f32 + 0.5) / SIZE as f32 * 2.0;
    Vec3::new(u, v, 0.0)
}

fn to_bytes(c: Vec3) -> [u8; 3] {
    c.to_array()
        .map(|v| (linear_to_srgb(v.clamp(0.0, 1.0)) * 255.0).round() as u8)
}

/// Lambert reference of `lights` on the quad (normal +Z) of colour `base`.
fn lambert(lights: &[LocalLight], base: Vec3, point: Vec3) -> Vec3 {
    lights.iter().fold(Vec3::ZERO, |sum, light| {
        let l = (light.position - point).normalize();
        sum + base * light.radiance_at(point) * Vec3::Z.dot(l).max(0.0)
    })
}

fn render_stats(engine: &mut Engine) -> RenderStats {
    let target = OffscreenTarget::new(
        engine.device(),
        SIZE,
        SIZE,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .expect("target");
    engine.render_to(&target).expect("render")
}

#[track_caller]
fn assert_matches(image: &ImageData, lights: &[LocalLight], base: Vec3) {
    let mut compared = 0;
    for y in (0..SIZE).step_by(2) {
        for x in (0..SIZE).step_by(2) {
            let expected = to_bytes(lambert(lights, base, world_at(x, y)));
            let pixel = px(image, x, y);
            assert!(
                near(pixel, expected, 2),
                "pixel ({x}, {y}): {pixel:?}, expected ~{expected:?}"
            );
            compared += 1;
        }
    }
    assert!(compared > 100);
}

#[test]
fn point_lights_match_a_cpu_reference() {
    let Some(mut engine) = lights_engine() else {
        return;
    };
    let base = Vec3::new(0.9, 0.7, 0.5);
    add_quad(
        &mut engine,
        Material::lit(Color::rgb(base.x, base.y, base.z)),
    );
    let lights = [
        LocalLight::point(Vec3::new(-0.5, 0.3, 0.8), Color::rgb(1.0, 0.8, 0.6), 0.4),
        // Ranged: fades out before the right edge.
        LocalLight::point(Vec3::new(0.6, -0.4, 0.3), Color::rgb(0.3, 0.6, 1.0), 0.2)
            .with_range(1.0),
    ];
    for light in lights {
        engine.scene_mut().add_light(light);
    }
    let image = render(&mut engine);
    assert!(engine.take_errors().is_empty());
    assert_matches(&image, &lights, base);
    // The range window really cuts the light: far from the second light only
    // the first lights the quad.
    let far = world_at(0, SIZE - 1);
    assert!(far.distance(lights[1].position) > 1.0);
    assert_eq!(lambert(&lights[1..], base, far), Vec3::ZERO);
}

#[test]
fn spot_lights_match_a_cpu_reference() {
    let Some(mut engine) = lights_engine() else {
        return;
    };
    let base = Vec3::splat(0.8);
    add_quad(
        &mut engine,
        Material::lit(Color::rgb(base.x, base.y, base.z)),
    );
    let spot = LocalLight::spot(
        Vec3::new(0.2, 0.1, 1.0),
        Vec3::new(-0.3, 0.2, -1.0),
        Color::WHITE,
        1.0,
        0.25,
        0.45,
    );
    engine.scene_mut().add_light(spot);
    let image = render(&mut engine);
    assert!(engine.take_errors().is_empty());
    assert_matches(&image, &[spot], base);
    // Both inside and outside the cone are on screen.
    let lit = (0..SIZE * SIZE)
        .filter(|i| px(&image, i % SIZE, i / SIZE)[0] > 20)
        .count();
    let dark = (0..SIZE * SIZE)
        .filter(|i| px(&image, i % SIZE, i / SIZE)[0] == 0)
        .count();
    assert!(lit > 10 && dark > 10, "lit {lit}, dark {dark}");
}

#[test]
fn pbr_shades_a_point_light_like_the_equivalent_directional_light() {
    let Some(mut engine) = lights_engine() else {
        return;
    };
    let material = PbrMaterial {
        metallic: 0.5,
        roughness: 0.4,
        ..PbrMaterial::new(Color::rgb(0.8, 0.5, 0.3))
    }
    .into_material();
    add_quad(&mut engine, material);
    // Straight in front of the centre pixel at distance 2, intensity 4:
    // radiance 1 along +Z there, like a directional light of intensity 1.
    let light = engine.scene_mut().add_light(LocalLight::point(
        Vec3::new(0.0, 0.0, 2.0),
        Color::WHITE,
        4.0,
    ));
    let local = render(&mut engine);
    let scene = engine.scene_mut();
    scene.remove_light(light).expect("light");
    scene.set_directional(DirectionalLight::new(-Vec3::Z, Color::WHITE, 1.0));
    let directional = render(&mut engine);
    assert!(engine.take_errors().is_empty());
    let (a, b) = (
        px(&local, SIZE / 2, SIZE / 2),
        px(&directional, SIZE / 2, SIZE / 2),
    );
    assert!(near(a, [b[0], b[1], b[2]], 1), "{a:?} vs {b:?}");
    assert!(b[0] > 40, "{b:?}");
    // Away from the centre the point light falls off.
    assert!(px(&local, 0, 0)[0] < px(&directional, 0, 0)[0]);
}

#[test]
fn the_nearest_lights_are_kept() {
    let Some(mut engine) = lights_engine() else {
        return;
    };
    add_quad(&mut engine, Material::lit(Color::WHITE));
    let extra = 5;
    for i in 0..MAX_LOCAL_LIGHTS + extra {
        // Further and further in front of the quad; dim.
        engine.scene_mut().add_light(LocalLight::point(
            Vec3::new(0.0, 0.0, 1.0 + i as f32),
            Color::WHITE,
            0.01,
        ));
    }
    // Ranged lights behind the camera that cannot reach the view: culled.
    for _ in 0..3 {
        engine.scene_mut().add_light(
            LocalLight::point(Vec3::new(0.0, 0.0, 50.0), Color::WHITE, 1.0).with_range(10.0),
        );
    }
    let stats = render_stats(&mut engine);
    assert_eq!(stats.local_lights as usize, MAX_LOCAL_LIGHTS);
    assert_eq!(stats.local_lights_dropped as usize, extra);
    // The dropped lights are the farthest: the frame matches a reference of
    // the nearest MAX_LOCAL_LIGHTS.
    let kept: Vec<_> = engine
        .scene()
        .lights()
        .map(|(_, l)| *l)
        .filter(|l| l.range == 0.0)
        .take(MAX_LOCAL_LIGHTS)
        .collect();
    let image = render(&mut engine);
    assert!(engine.take_errors().is_empty());
    assert_matches(&image, &kept, Vec3::ONE);
}

/// A custom shader that declares the 288-byte frame block of earlier
/// versions, without the local lights.
const OLD_FRAME_WGSL: &str = "
struct FrameGlobals {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_position: vec4<f32>,
    viewport: vec4<f32>,
    ambient: vec4<f32>,
    light_direction: vec4<f32>,
    light_color: vec4<f32>,
    params: vec4<f32>,
};
@group(0) @binding(0) var<uniform> frame: FrameGlobals;
struct InstanceInput {
    @location(11) model_0: vec4<f32>,
    @location(12) model_1: vec4<f32>,
    @location(13) model_2: vec4<f32>,
    @location(14) model_3: vec4<f32>,
    @location(15) tint: vec4<f32>,
};
@vertex
fn vs_main(@location(0) position: vec3<f32>, instance: InstanceInput) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(instance.model_0, instance.model_1, instance.model_2, instance.model_3);
    return frame.view_proj * model * vec4<f32>(position, 1.0);
}
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 1.0, 0.0, 1.0);
}
";

#[test]
fn shaders_with_the_earlier_frame_block_still_work() {
    let Some(mut engine) = lights_engine() else {
        return;
    };
    let shader = engine
        .scene_mut()
        .add_shader("old-frame", OLD_FRAME_WGSL)
        .expect("shader");
    add_quad(&mut engine, Material::custom(shader));
    engine
        .scene_mut()
        .add_light(LocalLight::point(Vec3::Z, Color::WHITE, 1.0));
    let image = render(&mut engine);
    assert!(engine.take_errors().is_empty());
    assert_eq!(px(&image, SIZE / 2, SIZE / 2), [0, 255, 0, 255]);
}
