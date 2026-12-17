//! GPU tests of the instance stream layout: each shadow caster's records are written once however
//! many cascades or local shadow layers draw it, and the draw list is sorted by compact keys. Frames
//! are compared byte for byte with the reference layout (one shadow record per caster and layer, a
//! comparison sort; `Renderer::set_reference_draw_streams`) in scenes with mixed casters, cull
//! modes, instances, levels of detail, non-casters, depth masks, blended and order-independent
//! transparency, the depth prepass and occlusion culling; and the bytes staged per frame count each
//! caster once.

mod common;

use common::*;
use engine_core::{AmbientLight, Camera, DirectionalLight, LocalLight};
use engine_render::prelude::*;
use engine_render::{
    FeatureStatus, OffscreenTarget, RenderMode, RenderSettings, RenderStats, Renderer,
    ShadowSettings, INSTANCE_STRIDE,
};

const WIDTH: u32 = 96;
const HEIGHT: u32 = 64;

/// Bytes of a shadow layer's uniform (its clip-from-world matrix).
const LAYER_UNIFORM: u64 = 64;

fn settings() -> RenderSettings {
    RenderSettings {
        sample_count: 1,
        shadow_map_size: 512,
        local_shadow_map_size: 256,
        ..RenderSettings::default()
    }
}

fn add(
    engine: &mut Engine,
    mesh: MeshHandle,
    material: Material,
    transform: Mat4,
) -> (MaterialHandle, NodeHandle) {
    let scene = engine.scene_mut();
    let material = scene.add_material(material).expect("material");
    let node = scene.add_node(Node::new(mesh, material).with_transform(transform));
    (material, node)
}

/// A perspective camera over a field of casters, so the near cascades hold
/// a few of them and the far ones most: casters are drawn into one to four
/// cascades. Casters of three meshes and two cull modes (two shadow
/// pipelines), an instanced node, a node with levels of detail, a node
/// that does not cast, depth masks and blended nodes; a point light (six
/// layers) and a spot light with shadows.
fn shadow_scene(engine: &mut Engine) {
    let scene = engine.scene_mut();
    scene.set_camera(Camera::perspective(1.0, 0.1, 60.0).looking_at(
        Vec3::new(0.0, 3.0, 7.0),
        Vec3::new(0.0, 0.0, -6.0),
        Vec3::Y,
    ));
    scene.set_directional(DirectionalLight::new(
        Vec3::new(0.4, -1.0, -0.3),
        Color::WHITE,
        0.9,
    ));
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.15));
    scene.set_shadows(ShadowSettings {
        distance: 40.0,
        cascades: 4,
        ..ShadowSettings::default()
    });
    scene.add_light(
        LocalLight::point(Vec3::new(-2.0, 2.5, -3.0), Color::rgb(1.0, 0.8, 0.6), 6.0)
            .with_range(12.0)
            .with_shadows(true),
    );
    scene.add_light(
        LocalLight::spot(
            Vec3::new(3.0, 4.0, -8.0),
            Vec3::new(-0.2, -1.0, 0.1),
            Color::rgb(0.6, 0.7, 1.0),
            8.0,
            0.3,
            0.7,
        )
        .with_range(15.0)
        .with_shadows(true),
    );
    let meshes = [
        scene.add_mesh(primitives::cube(0.8)).expect("cube"),
        scene
            .add_mesh(primitives::uv_sphere(0.5, 16, 8))
            .expect("sphere"),
        scene
            .add_mesh(primitives::torus(0.4, 0.15, 16, 8))
            .expect("torus"),
    ];
    let ground = scene
        .add_mesh(primitives::plane(Vec2::splat(60.0), 1))
        .expect("ground");
    add(
        engine,
        ground,
        Material::lit(Color::WHITE),
        Mat4::from_translation(Vec3::new(0.0, 0.0, -20.0)),
    );
    let palette = [
        Color::rgb(0.9, 0.3, 0.2),
        Color::rgb(0.2, 0.8, 0.3),
        Color::rgb(0.3, 0.4, 0.9),
        Color::rgb(0.9, 0.9, 0.3),
    ];
    // A field of casters reaching from the camera to the shadow distance;
    // every third one is drawn with both faces (another shadow pipeline).
    for i in 0..60 {
        let (x, z) = ((i % 6) as f32 * 1.6 - 4.0, -((i / 6) as f32) * 3.5 + 3.0);
        let mut material = if i % 2 == 0 {
            Material::lit(palette[i % 4])
        } else {
            Material::unlit(palette[(i + 1) % 4])
        };
        if i % 3 == 0 {
            material.render_state.cull = CullMode::None;
        }
        let transform = Mat4::from_rotation_translation(
            Quat::from_rotation_y(i as f32 * 0.7),
            Vec3::new(x, 0.6 + (i % 5) as f32 * 0.3, z),
        );
        add(engine, meshes[i % 3], material, transform);
    }
    let scene = engine.scene_mut();
    let lit = scene
        .add_material(Material::lit(Color::rgb(0.7, 0.6, 0.5)))
        .expect("material");
    // Instances spread over several cascades.
    let instances = (0..12)
        .map(|i| {
            InstanceTransform::new(Mat4::from_translation(Vec3::new(
                4.5,
                1.0,
                2.0 - i as f32 * 3.0,
            )))
        })
        .collect();
    scene.add_node(Node::new(meshes[1], lit).with_instances(instances));
    // Levels of detail: the far one casts with its coarser mesh.
    for (z, i) in [(1.0, 0), (-25.0, 1)] {
        let lod = Lod::new(vec![LodLevel::new(meshes[2], 12.0)]).expect("lod");
        scene.add_node(
            Node::new(meshes[0], lit)
                .with_lod(lod)
                .with_transform(Mat4::from_translation(Vec3::new(-5.5, 1.0 + i as f32, z))),
        );
    }
    // A node that does not cast.
    scene.add_node(
        Node::new(meshes[0], lit)
            .with_cast_shadows(false)
            .with_transform(Mat4::from_translation(Vec3::new(0.0, 1.5, -2.0))),
    );
    // Depth masks, blended nodes (not casters) and their order.
    let mut mask = Material::lit(Color::WHITE);
    mask.render_state.color_write = false;
    let mask = scene.add_material(mask).expect("mask");
    scene.add_node(
        Node::new(meshes[1], mask)
            .with_transform(Mat4::from_translation(Vec3::new(-1.0, 1.2, 1.5))),
    );
    for (k, alpha) in [0.4, 0.6, 0.5].into_iter().enumerate() {
        let glass = scene
            .add_material(
                Material::unlit(Color::new(0.2, 0.5 + 0.2 * k as f32, 1.0, alpha))
                    .with_blend(BlendMode::AlphaBlend),
            )
            .expect("glass");
        scene.add_node(
            Node::new(meshes[k], glass).with_transform(Mat4::from_translation(Vec3::new(
                0.4 * k as f32,
                1.0,
                1.0 - 0.6 * k as f32,
            ))),
        );
    }
}

fn draw(engine: &mut Engine) -> (RenderStats, ImageData) {
    let target = OffscreenTarget::new(
        engine.device(),
        WIDTH,
        HEIGHT,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .expect("target");
    let stats = engine.render_to(&target).expect("render");
    let image = target
        .read_pixels(engine.device(), engine.queue())
        .expect("readback");
    assert!(engine.take_errors().is_empty());
    (stats, image)
}

/// Draws a frame with the reference layout and one with the current one
/// (after a warm-up frame) and checks they look the same and draw the same.
/// Returns (reference, current) stats.
fn compare(engine: &mut Engine) -> (RenderStats, RenderStats) {
    draw(engine);
    Renderer::set_reference_draw_streams(true);
    let (reference, expected) = draw(engine);
    Renderer::set_reference_draw_streams(false);
    let (current, image) = draw(engine);
    assert!(
        expected.pixels == image.pixels,
        "frames differ ({} of {} bytes)",
        expected
            .pixels
            .iter()
            .zip(&image.pixels)
            .filter(|(a, b)| a != b)
            .count(),
        image.pixels.len()
    );
    let same = |s: &RenderStats| {
        (
            s.draw_calls,
            s.instances,
            s.pipeline_switches,
            s.prepass_draw_calls,
            s.transparency_draw_calls,
            s.shadow_casters,
            s.local_shadow_casters,
            s.local_shadow_layers,
        )
    };
    assert_eq!(same(&reference), same(&current));
    (reference, current)
}

#[test]
fn shadows_match_the_reference_layout_with_each_caster_written_once() {
    let Some(mut engine) = engine_with(WIDTH, HEIGHT, settings()) else {
        return;
    };
    shadow_scene(&mut engine);
    let (reference, current) = compare(&mut engine);
    eprintln!(
        "upload bytes {} -> {}; shadow draw calls {} -> {}; local {} -> {}",
        reference.upload_bytes,
        current.upload_bytes,
        reference.shadow_draw_calls,
        current.shadow_draw_calls,
        reference.local_shadow_draw_calls,
        current.local_shadow_draw_calls
    );
    assert!(current.shadow_casters > 40 && current.local_shadow_casters > 10);
    assert_eq!(current.local_shadow_layers, 7);
    // Casters drawn into several layers are written once: fewer records.
    assert!(current.upload_bytes < reference.upload_bytes);
    assert_eq!(
        (reference.upload_bytes - current.upload_bytes) % INSTANCE_STRIDE,
        0
    );
    assert!(current.shadow_draw_calls >= 1 && current.local_shadow_draw_calls >= 1);

    // The shadows are in the picture: without them it differs.
    let (_, shadowed) = draw(&mut engine);
    engine.renderer_mut().set_settings(RenderSettings {
        shadow_map_size: 0,
        local_shadow_map_size: 0,
        ..settings()
    });
    let (_, unshadowed) = draw(&mut engine);
    assert!(shadowed.pixels != unshadowed.pixels);
}

#[test]
fn frames_match_the_reference_order_with_every_pass() {
    for (prepass, culling, transparency, samples) in [
        (true, false, false, 1),
        (true, true, false, 4),
        (false, false, true, 1),
        (true, true, true, 4),
    ] {
        // The transparency composite uses a passthrough shader.
        let gpu = GpuConfig {
            passthrough_shaders: true,
            ..GpuConfig::default()
        };
        let config = EngineConfig {
            render: RenderSettings {
                sample_count: samples,
                depth_prepass: prepass,
                occlusion_culling: culling,
                order_independent_transparency: transparency,
                ..settings()
            },
            mode: RenderMode::OnDemand,
            headless_size: (WIDTH, HEIGHT),
            ..EngineConfig::default()
        };
        let Some(mut engine) = engine_from(&gpu, config) else {
            return;
        };
        let capabilities = engine.context().capabilities();
        let expected_transparency = if !transparency {
            FeatureStatus::Off
        } else if !cfg!(feature = "experimental-metal") || cfg!(target_abi = "sim") {
            FeatureStatus::UnsupportedBuild
        } else if capabilities.msl_fragment_shaders
            && capabilities.adapter_name.starts_with("Apple")
        {
            // The composite also needs framebuffer fetch, which Apple GPUs support.
            FeatureStatus::On
        } else {
            FeatureStatus::UnsupportedDevice
        };

        shadow_scene(&mut engine);
        // More blended layers over each other, where the order shows.
        let scene = engine.scene_mut();
        let quad = scene
            .add_mesh(primitives::quad(Vec2::splat(2.5)))
            .expect("quad");
        for k in 0..6 {
            let glass = scene
                .add_material(
                    Material::unlit(Color::new(
                        (k % 3) as f32 * 0.45,
                        0.3,
                        1.0 - (k % 2) as f32 * 0.7,
                        0.35 + 0.1 * (k % 3) as f32,
                    ))
                    .with_blend(BlendMode::AlphaBlend),
                )
                .expect("glass");
            scene.add_node(
                Node::new(quad, glass).with_transform(Mat4::from_translation(Vec3::new(
                    -0.3 + 0.12 * k as f32,
                    1.4,
                    2.5 - 0.35 * k as f32,
                ))),
            );
        }
        let (_, current) = compare(&mut engine);
        assert!(current.draw_calls > 10);
        assert_eq!(current.occlusion_culled_draws > 0, culling);
        let features = engine
            .effective_features()
            .expect("encoded frame reports effective features");
        assert_eq!(
            features.order_independent_transparency,
            expected_transparency,
            "depth prepass={prepass}, culling={culling}, transparency={transparency}, samples={samples}"
        );
        assert_eq!(
            current.transparency_draw_calls > 0,
            expected_transparency == FeatureStatus::On,
            "{current:?}"
        );
    }
}

/// A row of single-instance cubes and a node of `INSTANCES` cubes in front
/// of the camera. Returns the number of instance records.
fn row_scene(engine: &mut Engine) -> u64 {
    const CUBES: u64 = 8;
    const INSTANCES: u64 = 5;
    let scene = engine.scene_mut();
    scene.set_camera(Camera::perspective(1.0, 0.1, 30.0).looking_at(
        Vec3::new(0.0, 6.0, 8.0),
        Vec3::ZERO,
        Vec3::Y,
    ));
    scene.set_directional(DirectionalLight::new(Vec3::NEG_Y, Color::WHITE, 1.0));
    scene.set_shadows(ShadowSettings {
        distance: 30.0,
        cascades: 3,
        ..ShadowSettings::default()
    });
    let cube = scene.add_mesh(primitives::cube(0.5)).expect("cube");
    let lit = scene
        .add_material(Material::lit(Color::WHITE))
        .expect("material");
    for i in 0..CUBES {
        scene.add_node(
            Node::new(cube, lit).with_transform(Mat4::from_translation(Vec3::new(
                i as f32 - 3.5,
                0.5,
                0.0,
            ))),
        );
    }
    let instances = (0..INSTANCES)
        .map(|i| {
            InstanceTransform::new(Mat4::from_translation(Vec3::new(i as f32 - 2.0, 0.5, 1.5)))
        })
        .collect();
    scene.add_node(Node::new(cube, lit).with_instances(instances));
    CUBES + INSTANCES
}

#[test]
fn staged_bytes_hold_each_shadow_caster_once() {
    let staged = |shadows: bool, reference: bool| {
        let mut engine = engine_with(
            WIDTH,
            HEIGHT,
            RenderSettings {
                shadow_map_size: if shadows { 256 } else { 0 },
                local_shadow_map_size: 0,
                ..settings()
            },
        )?;
        let records = row_scene(&mut engine);
        draw(&mut engine);
        Renderer::set_reference_draw_streams(reference);
        let (stats, _) = draw(&mut engine);
        Renderer::set_reference_draw_streams(false);
        Some((stats, records))
    };
    let Some((plain, records)) = staged(false, false) else {
        return;
    };
    let (current, _) = staged(true, false).expect("engine");
    let (reference, _) = staged(true, true).expect("engine");
    assert_eq!((current.shadow_casters, reference.shadow_casters), (9, 9));
    let uniforms = 3 * LAYER_UNIFORM;
    // Every record once, and a uniform per cascade.
    assert_eq!(
        current.upload_bytes - plain.upload_bytes,
        records * INSTANCE_STRIDE + uniforms
    );
    // The reference layout: every record once per cascade it is drawn
    // into (the far cascades hold every caster, the nearest not all).
    let extra = reference.upload_bytes - plain.upload_bytes - uniforms;
    assert_eq!(extra % INSTANCE_STRIDE, 0);
    assert!(
        (2 * records + 1..=3 * records).contains(&(extra / INSTANCE_STRIDE)),
        "{extra}"
    );
    // One pipeline and mesh, casters of nested cascades: one draw per
    // cascade either way.
    assert_eq!(current.shadow_draw_calls, reference.shadow_draw_calls);
    assert!(current.shadow_draw_calls <= 3);
}
