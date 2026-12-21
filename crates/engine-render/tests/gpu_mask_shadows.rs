//! Real shadow passes match the alpha used by the built-in forward materials.

mod common;

use common::*;
use engine_core::{
    AmbientLight, Camera, DirectionalLight, LocalLight, PixelFormat, VertexSemantic,
};
use engine_render::prelude::*;
use engine_render::{InstanceTransform, OffscreenTarget, RenderStats, ShadowSettings};

const SIZE: u32 = 96;
const VIEW: f32 = 2.4;
const CASTER: Vec3 = Vec3::new(-2.0, 2.0, 0.0);

#[derive(Clone, Copy, Debug)]
enum Light {
    Directional,
    Spot,
    Point,
}

fn scene_for(light: Light) -> Option<Engine> {
    let directional = matches!(light, Light::Directional);
    let mut engine = engine_with(
        SIZE,
        SIZE,
        RenderSettings {
            sample_count: 1,
            depth_prepass: true,
            shadow_map_size: if directional { 1024 } else { 0 },
            local_shadow_map_size: if directional { 0 } else { 1024 },
            ..RenderSettings::default()
        },
    )?;
    let scene = engine.scene_mut();
    scene.set_camera(Camera::orthographic(VIEW, 0.1, 30.0).looking_at(
        Vec3::Y * 6.0,
        Vec3::ZERO,
        Vec3::NEG_Z,
    ));
    scene.set_shadows(ShadowSettings {
        distance: 12.0,
        cascades: 1,
        ..ShadowSettings::default()
    });
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.08));
    scene.set_directional(DirectionalLight::new(
        Vec3::new(1.0, -1.0, 0.0),
        Color::WHITE,
        if directional { 1.2 } else { 0.0 },
    ));
    let position = Vec3::new(-4.0, 4.0, 0.0);
    match light {
        Light::Directional => {}
        Light::Spot => {
            scene.add_light(
                LocalLight::spot(position, -position, Color::WHITE, 36.0, 0.5, 0.7)
                    .with_range(12.0)
                    .with_shadows(true),
            );
        }
        Light::Point => {
            scene.add_light(
                LocalLight::point(position, Color::WHITE, 36.0)
                    .with_range(12.0)
                    .with_shadows(true),
            );
        }
    }
    let mesh = scene
        .add_mesh(primitives::plane(Vec2::splat(8.0), 1))
        .unwrap();
    let material = scene.add_material(Material::lit(Color::WHITE)).unwrap();
    scene.add_node(Node::new(mesh, material).with_cast_shadows(false));
    Some(engine)
}

fn render_stats(engine: &mut Engine) -> (RenderStats, ImageData) {
    let target = OffscreenTarget::new(
        engine.device(),
        SIZE,
        SIZE,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .unwrap();
    let stats = engine.render_to(&target).unwrap();
    let image = target.read_pixels(engine.device(), engine.queue()).unwrap();
    assert!(engine.take_errors().is_empty());
    (stats, image)
}

fn sample(image: &ImageData, at: Vec2) -> u8 {
    let pixel = (at / VIEW + Vec2::splat(0.5)) * SIZE as f32;
    px(image, pixel.x as u32, pixel.y as u32)[0]
}

fn checker(scene: &mut Scene) -> TextureHandle {
    let image = ImageData::new(
        2,
        2,
        PixelFormat::Rgba8UnormSrgb,
        vec![
            255, 255, 255, 255, 255, 255, 255, 0, 255, 255, 255, 0, 255, 255, 255, 255,
        ],
    )
    .unwrap();
    scene.add_texture(image, TextureOptions::NEAREST).unwrap()
}

#[test]
fn directional_spot_and_point_project_the_texture_cutouts() {
    for (light, material) in [
        (Light::Directional, Material::unlit(Color::WHITE)),
        (Light::Spot, Material::lit(Color::WHITE)),
        (Light::Point, Material::pbr(Color::WHITE)),
    ] {
        let Some(mut engine) = scene_for(light) else {
            return;
        };
        let (_, clear) = render_stats(&mut engine);
        let scene = engine.scene_mut();
        let texture = checker(scene);
        let mesh = scene
            .add_mesh(primitives::plane(Vec2::splat(1.2), 1))
            .unwrap();
        let caster = material.with_texture(0, texture).with_alpha_cutoff(0.5);
        let handle = scene.add_material(caster.clone()).unwrap();
        scene.add_node(Node::new(mesh, handle).with_transform(Mat4::from_translation(CASTER)));
        let (stats, mask) = render_stats(&mut engine);
        assert_eq!(stats.draw_calls, 1, "{light:?}: caster must be off-camera");
        assert_eq!(stats.prepass_draw_calls, 1);
        let shadow_layers = match light {
            Light::Directional => {
                assert_eq!(stats.shadow_draw_calls, 1);
                0
            }
            Light::Spot => 1,
            Light::Point => 6,
        };
        assert_eq!(stats.local_shadow_layers, shadow_layers);
        assert_eq!(stats.local_shadow_draw_calls > 0, shadow_layers != 0);
        engine
            .scene_mut()
            .set_material(handle, caster.with_alpha_cutoff(0.0))
            .unwrap();
        let (_, solid) = render_stats(&mut engine);
        for (x, y, covered) in [
            (-0.35, -0.35, true),
            (0.35, -0.35, false),
            (-0.35, 0.35, false),
            (0.35, 0.35, true),
        ] {
            let at = Vec2::new(x, y);
            let lit = sample(&clear, at);
            let dark = sample(&solid, at);
            assert!(
                dark + 20 < lit,
                "{light:?} {at}: opaque control {dark} vs clear {lit}"
            );
            let expected = if covered { dark } else { lit };
            assert_eq!(sample(&mask, at), expected, "{light:?} {at}");
        }
    }
}

#[test]
fn missing_uv_and_color_use_forward_defaults_with_exact_cutoff_and_distinct_materials() {
    let Some(mut engine) = scene_for(Light::Directional) else {
        return;
    };
    let (_, clear) = render_stats(&mut engine);
    let scene = engine.scene_mut();
    let tex = checker(scene);
    let mut mesh = primitives::plane(Vec2::splat(0.34), 1);
    mesh.layout.attributes.retain(|attr| {
        !matches!(
            attr.semantic,
            VertexSemantic::TexCoord(0) | VertexSemantic::Color(0)
        )
    });
    let mesh = scene.add_mesh(mesh).unwrap();
    let equals = Material::unlit(Color::new(1.0, 1.0, 1.0, 0.5))
        .with_texture(0, tex)
        .with_blend(BlendMode::Opaque)
        .with_alpha_cutoff(0.25);
    let edge = scene.add_material(equals.clone()).unwrap();
    let above = scene.add_material(equals.with_alpha_cutoff(0.251)).unwrap();
    scene.add_node(
        Node::new(mesh, edge)
            .with_transform(Mat4::from_translation(CASTER))
            .with_instances(vec![
                InstanceTransform::new(Mat4::from_translation(Vec3::Z * -0.65))
                    .with_tint(Color::new(1.0, 1.0, 1.0, 0.5)),
                InstanceTransform::new(Mat4::from_translation(Vec3::Z * -0.2))
                    .with_tint(Color::new(1.0, 1.0, 1.0, 0.45)),
            ]),
    );
    scene.add_node(
        Node::new(mesh, above)
            .with_transform(Mat4::from_translation(CASTER + Vec3::Z * 0.25))
            .with_tint(Color::new(1.0, 1.0, 1.0, 0.5)),
    );
    scene.add_node(
        Node::new(mesh, edge)
            .with_transform(Mat4::from_translation(CASTER + Vec3::Z * 0.7))
            .with_tint(Color::new(1.0, 1.0, 1.0, 0.75)),
    );
    let (stats, mask) = render_stats(&mut engine);
    assert_eq!(
        stats.shadow_draw_calls, 2,
        "separate material bindings using the same pipeline"
    );
    for (z, covered) in [(-0.65, true), (-0.2, false), (0.25, false), (0.7, true)] {
        let at = Vec2::new(0.0, z);
        let expected = sample(&clear, at);
        let actual = sample(&mask, at);
        if covered {
            assert!(actual + 20 < expected, "{at}: {actual} vs {expected}");
        } else {
            assert_eq!(actual, expected, "{at}");
        }
    }
}

#[test]
fn interpolated_vertex_alpha_masks_shadows() {
    let Some(mut engine) = scene_for(Light::Directional) else {
        return;
    };
    let (_, clear) = render_stats(&mut engine);
    let scene = engine.scene_mut();
    let mut mesh = primitives::plane(Vec2::splat(1.2), 1);
    mesh.write_attribute(
        VertexSemantic::Color(0),
        0,
        &[
            [1.0_f32, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
        ],
    )
    .unwrap();
    let mesh = scene.add_mesh(mesh).unwrap();
    let material = scene
        .add_material(Material::pbr(Color::WHITE).with_alpha_cutoff(0.5))
        .unwrap();
    scene.add_node(Node::new(mesh, material).with_transform(Mat4::from_translation(CASTER)));
    let (_, mask) = render_stats(&mut engine);
    let left = Vec2::new(-0.35, 0.0);
    let right = Vec2::new(0.35, 0.0);
    assert!(sample(&mask, left) + 20 < sample(&clear, left));
    assert_eq!(sample(&mask, right), sample(&clear, right));
}
