//! Clipped mesh decal projection and actual depth-tested blending.

mod common;

use common::*;
use engine_core::{DirectionalLight, PixelFormat, StandardVertex, VertexSemantic};
use engine_render::prelude::*;
use engine_render::{
    DecalProjector, MeshDecalError, MeshDecalHandle, MeshDecalStatus, MeshUsage, OffscreenTarget,
    RenderStats,
};

const SIZE: u32 = 96;

fn setup(settings: RenderSettings) -> Option<Engine> {
    let mut engine = engine_with(SIZE, SIZE, settings)?;
    engine.scene_mut().set_camera(ortho_camera());
    engine.scene_mut().set_clear_color(Color::BLACK);
    Some(engine)
}

fn mesh(positions: &[[f32; 3]]) -> MeshData {
    MeshData::from_standard_vertices(
        positions
            .iter()
            .map(|p| StandardVertex::new(*p, [0.0, 0.0, 1.0], [0.0; 2], [1.0; 4]))
            .collect(),
        None,
    )
    .unwrap()
}

fn add(scene: &mut Scene, mesh: MeshData, material: Material, transform: Mat4) -> NodeHandle {
    let mesh = scene.add_mesh(mesh).unwrap();
    let material = scene.add_material(material).unwrap();
    scene.add_node(Node::new(mesh, material).with_transform(transform))
}

fn solid_quad(scene: &mut Scene, color: Color, size: f32, offset: Vec3) -> NodeHandle {
    add(
        scene,
        primitives::quad(Vec2::splat(size)),
        Material::unlit(color),
        Mat4::from_translation(offset),
    )
}

fn projector(extents: Vec3) -> DecalProjector {
    DecalProjector::new(Mat4::from_scale(extents))
}

fn draw(engine: &mut Engine) -> (ImageData, RenderStats) {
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
    (image, stats)
}

fn at(image: &ImageData, x: f32, y: f32) -> [u8; 4] {
    let (u, v) = project(&ortho_camera(), Vec3::new(x, y, 0.0), SIZE, SIZE);
    px(image, u, v)
}

fn plain(engine: &mut Engine) -> (NodeHandle, MeshDecalHandle) {
    let scene = engine.scene_mut();
    let receiver = solid_quad(scene, Color::rgb(0.1, 0.1, 0.1), 1.5, Vec3::ZERO);
    let decal = scene
        .project_mesh_decal(
            scene.scoped(receiver),
            projector(Vec3::splat(0.5)),
            Color::RED,
            None,
        )
        .unwrap()
        .unwrap();
    (receiver, decal)
}

#[test]
fn clipped_receiver_boundary_and_projector_uvs_match_the_rasterized_decal() {
    let Some(mut engine) = setup(RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    }) else {
        return;
    };
    let scene = engine.scene_mut();
    let receiver = add(
        scene,
        mesh(&[[-0.65, -0.55, 0.0], [0.8, -0.55, 0.0], [-0.65, 0.75, 0.0]]),
        Material::unlit(Color::rgb(0.1, 0.1, 0.1)),
        Mat4::IDENTITY,
    );
    let texture = scene
        .add_texture(
            ImageData::new(
                2,
                2,
                PixelFormat::Rgba8Unorm,
                vec![
                    255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255,
                ],
            )
            .unwrap(),
            TextureOptions::NEAREST,
        )
        .unwrap();
    let decal = scene
        .project_mesh_decal(
            scene.scoped(receiver),
            projector(Vec3::new(0.45, 0.45, 0.1)),
            Color::WHITE,
            Some(scene.scoped(texture)),
        )
        .unwrap()
        .unwrap();
    let clipped = scene.mesh_decal_geometry(decal).unwrap();
    assert!(clipped.triangle_count() >= 2);
    let uv = clipped
        .read_attribute::<[f32; 2]>(VertexSemantic::TexCoord(0))
        .unwrap();
    for (world, [u, v]) in clipped.positions().zip(uv) {
        assert!(world.x.abs() <= 0.450001 && world.y.abs() <= 0.450001);
        assert!((world.z - 0.001).abs() < 1e-6);
        assert!((u - (world.x / 0.9 + 0.5)).abs() < 1e-6);
        assert!((v - (0.5 - world.y / 0.9)).abs() < 1e-6);
        assert!((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v));
    }
    let (image, _) = draw(&mut engine);
    assert_eq!(at(&image, -0.30, 0.10), [255, 0, 0, 255], "upper left");
    assert_eq!(at(&image, -0.30, -0.30), [0, 0, 255, 255], "lower left");
    assert_eq!(at(&image, 0.10, -0.30), [255, 255, 0, 255], "lower right");
    assert_eq!(
        at(&image, 0.35, 0.30),
        [0, 0, 0, 255],
        "inside projector, outside receiver"
    );
    let outside = at(&image, -0.55, -0.40);
    assert_eq!(outside[0], outside[1], "inside receiver, outside projector");
    assert!(outside[0] > 70 && outside[0] < 100, "{outside:?}");
}

#[test]
fn an_oblique_receiver_is_also_clipped_at_the_front_and_back_planes() {
    let Some(mut engine) = setup(RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    }) else {
        return;
    };
    let scene = engine.scene_mut();
    let tilted = Mat4::from_rotation_y(0.57);
    let receiver = add(
        scene,
        primitives::quad(Vec2::splat(2.0)),
        Material::unlit(Color::rgb(0.1, 0.1, 0.1)),
        tilted,
    );
    let decal = scene
        .project_mesh_decal(
            scene.scoped(receiver),
            projector(Vec3::new(0.9, 0.9, 0.18)),
            Color::RED,
            None,
        )
        .unwrap()
        .unwrap();
    let geometry = scene.mesh_decal_geometry(decal).unwrap();
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for vertex in geometry.positions() {
        min = min.min(vertex.z);
        max = max.max(vertex.z);
    }
    // The small post-clip normal offset is retained.
    assert!(
        (min + 0.18).abs() < 0.002 && (max - 0.18).abs() < 0.002,
        "{min}..{max}"
    );
    let (image, _) = draw(&mut engine);
    assert_eq!(at(&image, 0.0, 0.0), [255, 0, 0, 255]);
    let outside = at(&image, 0.5, 0.0);
    assert_eq!(outside[0], outside[1]);
    assert!(outside[0] > 70 && outside[0] < 100, "{outside:?}");
}

#[test]
fn decals_test_depth_but_leave_depth_and_shadow_writes_to_the_receiver() {
    let Some(mut engine) = setup(RenderSettings {
        sample_count: 1,
        depth_prepass: true,
        shadow_map_size: 64,
        ..RenderSettings::default()
    }) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_directional(DirectionalLight::new(Vec3::NEG_Z, Color::WHITE, 1.0));
    let receiver = solid_quad(scene, Color::rgb(0.1, 0.1, 0.1), 1.6, Vec3::ZERO);
    solid_quad(scene, Color::BLUE, 0.18, Vec3::new(0.24, 0.0, 0.15));
    // This overlay sorts closer than the decal as a whole. Its left edge
    // lies behind the offset decal but in front of the receiver depth.
    add(
        scene,
        mesh(&[
            [-0.4, -0.3, 0.0005],
            [0.4, -0.3, 0.0025],
            [0.4, 0.3, 0.0025],
            [-0.4, -0.3, 0.0005],
            [0.4, 0.3, 0.0025],
            [-0.4, 0.3, 0.0005],
        ]),
        Material::unlit(Color::new(0.0, 1.0, 0.0, 0.5)),
        Mat4::IDENTITY,
    );
    let (_, before) = draw(&mut engine);
    assert!(before.prepass_draw_calls > 0 && before.shadow_draw_calls > 0);
    let scene = engine.scene_mut();
    scene
        .project_mesh_decal(
            scene.scoped(receiver),
            projector(Vec3::splat(0.55)),
            Color::RED,
            None,
        )
        .unwrap()
        .unwrap();
    let (image, stats) = draw(&mut engine);
    assert_eq!(stats.prepass_draw_calls, before.prepass_draw_calls);
    assert_eq!(stats.shadow_draw_calls, before.shadow_draw_calls);
    assert_eq!(stats.shadow_casters, before.shadow_casters);
    assert_eq!(at(&image, 0.24, 0.0), [0, 0, 255, 255], "opaque occluder");
    let mixed = at(&image, -0.32, 0.0);
    assert!(
        mixed[0] > 150 && mixed[1] > 150,
        "decal must not test the overlay against its own depth: {mixed:?}"
    );
}

#[test]
fn moved_or_removed_receivers_and_missing_depth_suppress_the_decal() {
    let Some(mut engine) = setup(RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    }) else {
        return;
    };
    let (receiver, decal) = plain(&mut engine);
    assert_eq!(at(&draw(&mut engine).0, 0.0, 0.0), [255, 0, 0, 255]);
    engine
        .scene_mut()
        .set_node_transform(receiver, Mat4::from_translation(Vec3::X * 2.0))
        .unwrap();
    assert_eq!(at(&draw(&mut engine).0, 0.0, 0.0), [0, 0, 0, 255]);
    assert_eq!(
        engine.scene().mesh_decal_status(decal),
        Some(MeshDecalStatus::ReceiverChanged)
    );
    engine
        .scene_mut()
        .set_node_transform(receiver, Mat4::IDENTITY)
        .unwrap();
    assert_eq!(at(&draw(&mut engine).0, 0.0, 0.0), [255, 0, 0, 255]);

    engine.renderer_mut().set_settings(RenderSettings {
        sample_count: 1,
        depth_format: None,
        ..RenderSettings::default()
    });
    let image = draw(&mut engine).0;
    assert_eq!(at(&image, 0.0, 0.0)[0], at(&image, 0.6, 0.0)[0]);
    engine.renderer_mut().set_settings(RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    });

    let scene = engine.scene_mut();
    scene.remove_node(receiver).unwrap();
    assert_eq!(at(&draw(&mut engine).0, 0.0, 0.0), [0, 0, 0, 255]);
    let scene = engine.scene_mut();
    assert_eq!(
        (
            scene.mesh_count(),
            scene.material_count(),
            scene.node_count()
        ),
        (2, 2, 1)
    );
    scene.remove_mesh_decal(decal).unwrap();
    assert_eq!(
        (
            scene.mesh_count(),
            scene.material_count(),
            scene.node_count()
        ),
        (1, 1, 0)
    );
    assert_eq!(
        scene.remove_mesh_decal(decal),
        Err(MeshDecalError::StaleDecal)
    );
}

#[test]
fn invalid_or_degenerate_projections_do_not_install_partial_resources() {
    let mut scene = Scene::new();
    let degenerate = add(
        &mut scene,
        mesh(&[[0.0, 0.0, 0.0]; 3]),
        Material::unlit(Color::WHITE),
        Mat4::IDENTITY,
    );
    let other = Scene::new();
    assert_eq!(
        scene.project_mesh_decal(
            other.scoped(degenerate),
            projector(Vec3::ONE),
            Color::RED,
            None
        ),
        Err(MeshDecalError::UnsupportedReceiver)
    );
    assert_eq!(
        scene.project_mesh_decal(
            scene.scoped(degenerate),
            projector(Vec3::ZERO),
            Color::RED,
            None
        ),
        Err(MeshDecalError::InvalidProjector)
    );
    assert_eq!(
        scene.project_mesh_decal(
            scene.scoped(degenerate),
            projector(Vec3::ONE),
            Color::RED,
            None
        ),
        Ok(None)
    );
    let dynamic = scene
        .add_mesh_with(primitives::quad(Vec2::ONE), MeshUsage::Dynamic)
        .unwrap();
    let material = scene.add_material(Material::unlit(Color::WHITE)).unwrap();
    let node = scene.add_node(Node::new(dynamic, material));
    assert_eq!(
        scene.project_mesh_decal(scene.scoped(node), projector(Vec3::ONE), Color::RED, None),
        Err(MeshDecalError::UnsupportedReceiver)
    );
    assert_eq!(
        (
            scene.node_count(),
            scene.mesh_count(),
            scene.material_count()
        ),
        (2, 2, 2)
    );
}

#[cfg(all(feature = "experimental-metal", target_vendor = "apple"))]
#[test]
fn decals_remain_sorted_with_active_order_independent_transparency_attachments() {
    let make = |oit| {
        let gpu = GpuConfig {
            passthrough_shaders: true,
            ..GpuConfig::default()
        };
        let config = EngineConfig {
            render: RenderSettings {
                sample_count: 1,
                order_independent_transparency: oit,
                ..RenderSettings::default()
            },
            headless_size: (SIZE, SIZE),
            ..EngineConfig::default()
        };
        let mut engine = engine_from(&gpu, config)?;
        engine.scene_mut().set_camera(ortho_camera());
        plain(&mut engine);
        solid_quad(
            engine.scene_mut(),
            Color::new(0.0, 0.0, 1.0, 0.5),
            0.25,
            Vec3::new(0.7, 0.0, 0.3),
        );
        Some(engine)
    };
    let Some(mut oit) = make(true) else { return };
    let Some(mut sorted) = make(false) else {
        return;
    };
    let (actual, stats) = draw(&mut oit);
    assert!(
        oit.renderer()
            .effective_features()
            .unwrap()
            .order_independent_transparency
            .is_effective()
    );
    assert_eq!(
        stats.transparency_draw_calls, 1,
        "only the ordinary translucent quad accumulates"
    );
    let (reference, _) = draw(&mut sorted);
    assert_eq!(at(&actual, 0.0, 0.0), at(&reference, 0.0, 0.0));
    assert_eq!(at(&actual, 0.0, 0.0), [255, 0, 0, 255]);
}

#[test]
fn a_removed_decal_texture_hides_the_decal_instead_of_binding_white() {
    let Some(mut engine) = setup(RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    }) else {
        return;
    };
    let scene = engine.scene_mut();
    let receiver = solid_quad(scene, Color::BLUE, 1.5, Vec3::ZERO);
    let red = scene
        .add_texture(
            ImageData::new(1, 1, PixelFormat::Rgba8Unorm, vec![255, 0, 0, 255]).unwrap(),
            TextureOptions::NEAREST,
        )
        .unwrap();
    let decal = scene
        .project_mesh_decal(
            scene.scoped(receiver),
            projector(Vec3::splat(0.5)),
            Color::WHITE,
            Some(scene.scoped(red)),
        )
        .unwrap()
        .unwrap();
    assert_eq!(scene.mesh_decal_status(decal), Some(MeshDecalStatus::Ready));
    assert_eq!(at(&draw(&mut engine).0, 0.0, 0.0), [255, 0, 0, 255]);

    let scene = engine.scene_mut();
    scene.remove_texture(red).unwrap();
    scene
        .add_texture(
            ImageData::new(1, 1, PixelFormat::Rgba8Unorm, vec![0, 255, 0, 255]).unwrap(),
            TextureOptions::NEAREST,
        )
        .unwrap();
    assert_eq!(
        scene.mesh_decal_status(decal),
        Some(MeshDecalStatus::TextureRemoved)
    );
    assert_eq!(at(&draw(&mut engine).0, 0.0, 0.0), [0, 0, 255, 255]);
}
