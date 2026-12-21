//! Metal/wgpu pixel and lifecycle coverage for an opt-in baked PBR receiver.

mod common;

use std::sync::Arc;

use common::*;
use engine_core::color::linear_to_srgb;
use engine_core::{AmbientLight, DirectionalLight, ShIrradiance, SkyGradient};
use engine_render::baked::{
    AtlasChart, BakedAsset, BakedAssetData, BakedFallback, BakedInstallation, BakedLightingStatus,
    BakedPlacement, BakedReceiver, MeshSource, ProbeBox, ReflectionProbe, ShGrid, TimeBlend,
    TimeOfDay, Uv1Corner, Uv1Triangle,
};
use engine_render::prelude::*;
use engine_render::{
    BudgetLimit, Environment, EnvironmentSource, NoHooks, ResourceBudget, ResourceRetention,
    TextureOwner,
};

const SIZE: u32 = 33;
const ATLAS: [u32; 2] = [8, 8];
const DAY: TimeBlend = TimeBlend::at(TimeOfDay::Day);
const DUSK: TimeBlend = TimeBlend::at(TimeOfDay::Dusk);
const NIGHT: TimeBlend = TimeBlend::at(TimeOfDay::Night);

fn settings(samples: u32) -> RenderSettings {
    RenderSettings {
        sample_count: samples,
        ..Default::default()
    }
}

fn scene_lights(scene: &mut Scene) {
    scene.set_camera(ortho_camera());
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.0));
    scene.set_directional(DirectionalLight::new(Vec3::NEG_Z, Color::WHITE, 0.0));
}

fn fixture_asset(mesh: &MeshData) -> BakedAssetData {
    let source = MeshSource::of(11, 1, mesh).unwrap();
    let uv = [
        [0.875, 0.875],
        [0.125, 0.875],
        [0.125, 0.125],
        [0.875, 0.125],
    ]
    .map(Vec2::from_array);
    let triangles = mesh
        .triangles()
        .map(|indices| Uv1Triangle {
            chart: 0,
            corners: indices.map(|vertex| Uv1Corner {
                source_vertex: vertex,
                uv: uv[vertex as usize],
            }),
        })
        .collect();
    let atlas = [
        (0..64)
            .map(|i| {
                if i % 8 < 4 {
                    Vec3::Z * 0.6
                } else {
                    Vec3::X * 0.6
                }
            })
            .collect(),
        vec![Vec3::Y * 0.6; 64],
        vec![Vec3::splat(0.1); 64],
    ];
    BakedAssetData {
        atlas_size: ATLAS,
        atlas,
        placements: vec![BakedPlacement {
            id: 1,
            source,
            world_from_local: Mat4::IDENTITY,
            charts: vec![AtlasChart {
                origin: [1, 1],
                size: [6, 6],
                padding: 1,
            }],
            triangles,
        }],
        sh_grid: None,
        probes: Vec::new(),
    }
}

fn node_for(scene: &mut Scene, mesh: MeshData, material: Material) -> NodeHandle {
    let mesh = scene.add_mesh(mesh).unwrap();
    let material = scene.add_material(material).unwrap();
    scene.add_node(Node::new(mesh, material))
}

fn atlas_fixture(scene: &mut Scene, material: Material) -> (NodeHandle, BakedInstallation) {
    let mesh = primitives::quad(Vec2::splat(2.0));
    let data = fixture_asset(&mesh);
    let receiver = BakedReceiver::Atlas {
        placement: 1,
        source: data.placements[0].source,
    };
    let asset = BakedAsset::new(data).unwrap();
    let node = node_for(scene, mesh, material);
    let bytes = asset.to_bytes().unwrap();
    scene.set_baked_lighting_asset(Some(Arc::new(BakedAsset::from_bytes(&bytes).unwrap())));
    let installed = scene
        .install_baked_receiver(scene.scoped(node), receiver)
        .unwrap();
    (node, installed)
}

fn check(engine: &mut Engine, x: u32, y: u32, expected: Vec3) {
    let image = render(engine);
    let errors = engine.take_errors();
    assert!(errors.is_empty(), "{errors:?}");
    let rgb = expected
        .to_array()
        .map(|c| (linear_to_srgb(c) * 255.0).round() as u8);
    assert_px(&image, x, y, rgb, 2);
}

#[test]
fn verified_uv1_atlas_time_endpoints_midpoint_and_msaa_hit_metal_pixels() {
    let Some(mut engine) = engine_with(SIZE, SIZE, settings(4)) else {
        return;
    };
    #[cfg(target_os = "macos")]
    assert_eq!(
        engine.context().adapter_info().backend,
        wgpu::Backend::Metal
    );
    let scene = engine.scene_mut();
    scene_lights(scene);
    let (_, bound) = atlas_fixture(scene, Material::pbr(Color::WHITE));
    check(&mut engine, 1, SIZE / 2, Vec3::X * 0.6);
    assert_eq!(
        engine.renderer().baked_lighting_status(bound.material),
        Some(BakedLightingStatus::Atlas)
    );
    check(&mut engine, SIZE - 2, SIZE / 2, Vec3::Z * 0.6);
    check(&mut engine, SIZE / 2, SIZE / 2, (Vec3::X + Vec3::Z) * 0.3);
    engine.scene_mut().set_baked_lighting_time(DUSK);
    check(&mut engine, SIZE / 2, SIZE / 2, Vec3::Y * 0.6);
    let midpoint = TimeBlend::between(TimeOfDay::Dusk, TimeOfDay::Night, 0.5).unwrap();
    engine.scene_mut().set_baked_lighting_time(midpoint);
    check(
        &mut engine,
        SIZE / 2,
        SIZE / 2,
        Vec3::splat(0.05) + Vec3::Y * 0.3,
    );
    assert_eq!(
        engine
            .sample_resource_inventory()
            .uploads
            .last_flush
            .texture_writes,
        0
    );
    engine.scene_mut().set_baked_lighting_time(NIGHT);
    check(&mut engine, SIZE / 2, SIZE / 2, Vec3::splat(0.1));

    let bytes = engine.renderer().baked_lighting_gpu_bytes();
    let inventory = engine.sample_resource_inventory();
    let textures: Vec<_> = inventory
        .textures
        .iter()
        .filter(|item| item.owner == TextureOwner::BakedLighting)
        .collect();
    assert_eq!(textures.len(), 2);
    assert_eq!(
        bytes - textures.iter().map(|item| item.bytes.unwrap()).sum::<u64>(),
        11_344
    );
    assert!(
        textures
            .iter()
            .any(|item| item.size.depth_or_array_layers == 3)
    );
}

fn grid_fixture(
    scene: &mut Scene,
    data: BakedAssetData,
    material: Material,
) -> (NodeHandle, BakedInstallation) {
    let node = node_for(scene, primitives::quad(Vec2::splat(2.0)), material);
    scene.set_baked_lighting_asset(Some(Arc::new(BakedAsset::new(data).unwrap())));
    (
        node,
        scene
            .install_baked_receiver(scene.scoped(node), BakedReceiver::Grid)
            .unwrap(),
    )
}

fn lighting_only() -> BakedAssetData {
    BakedAssetData {
        atlas_size: [1, 1],
        atlas: std::array::from_fn(|_| vec![Vec3::ZERO]),
        placements: Vec::new(),
        sh_grid: None,
        probes: Vec::new(),
    }
}

#[test]
fn sh_grid_uses_world_positions_and_preserves_global_ibl_at_missing_cells() {
    let Some(mut engine) = engine_with(SIZE, SIZE, settings(1)) else {
        return;
    };
    let scene = engine.scene_mut();
    scene_lights(scene);
    let white = ShIrradiance::from_fn(48, 24, |_| Vec3::ONE);
    let origin = Vec3::new(-0.5, 0.0, 0.0);
    let mut data = lighting_only();
    data.sh_grid = Some(ShGrid {
        origin,
        spacing: Vec3::new(1.0, 2.0, 2.0),
        dimensions: [2, 1, 1],
        cells: vec![
            Some([white.scaled(0.8), white.scaled(0.4), white.scaled(0.2)]),
            None,
        ],
    });
    let (_, bound) = grid_fixture(scene, data, Material::pbr(Color::WHITE));
    check(&mut engine, SIZE / 2, SIZE / 2, Vec3::splat(0.4));
    assert_eq!(
        engine.renderer().baked_lighting_status(bound.material),
        Some(BakedLightingStatus::Grid)
    );
    engine.scene_mut().set_baked_lighting_time(DUSK);
    check(&mut engine, SIZE / 2, SIZE / 2, Vec3::splat(0.2));
    assert!(engine.scene_mut().set_environment(Some(Environment {
        source: EnvironmentSource::Gradient(SkyGradient::uniform(Color::rgb(0.05, 0.14, 0.3))),
        intensity: 1.0,
        skybox: false,
        cube_size: 16,
    })));
    let enabled = render(&mut engine);
    assert!(engine.scene_mut().set_baked_lighting_asset(None));
    let regular = render(&mut engine);
    // X is +0.85, where the two neighboring samples are both absent.
    assert_eq!(px(&enabled, 30, SIZE / 2), px(&regular, 30, SIZE / 2));
    // X is -0.49, where baked diffuse mostly replaces global diffuse.
    assert!(px(&enabled, 8, SIZE / 2)[0] > px(&regular, 8, SIZE / 2)[0] + 65);
    assert_eq!(
        engine.renderer().baked_lighting_status(bound.material),
        Some(BakedLightingStatus::Fallback(BakedFallback::Disabled))
    );
    assert!(engine.take_errors().is_empty());
}

fn probe(
    id: u64,
    priority: i32,
    size: u32,
    capture_x: f32,
    bright_face: usize,
    color: Vec3,
) -> ReflectionProbe {
    let bounds = ProbeBox {
        id,
        min: Vec3::NEG_ONE,
        max: Vec3::new(1.0, 1.0, 0.2),
        center: Vec3::new(capture_x, 0.0, 0.0),
        priority,
        fade_distance: 0.0,
    };
    let pixels = (0..=size.ilog2())
        .flat_map(|mip| {
            (0..6).flat_map(move |face| {
                let rgb = if mip == 0 && face == bright_face {
                    color
                } else if mip > 0 {
                    color * 0.5
                } else {
                    Vec3::ZERO
                };
                std::iter::repeat_n(rgb, ((size >> mip) as usize).pow(2))
            })
        })
        .collect::<Vec<_>>();
    ReflectionProbe {
        bounds,
        size,
        texels: [
            pixels.clone(),
            pixels.iter().map(|c| *c * 0.5).collect(),
            pixels.iter().map(|c| *c * 0.25).collect(),
        ],
    }
}

fn fit_for_white_metal(roughness: f32) -> f32 {
    let r = [
        1.0 - roughness,
        0.0425 - 0.0275 * roughness,
        1.04 - 0.572 * roughness,
        -0.04 + 0.022 * roughness,
    ];
    let a004 = (r[0] * r[0]).min(2.0_f32.powf(-9.28)) * r[0] + r[1];
    (-1.04 * a004 + r[2]) + (1.04 * a004 + r[3])
}

#[test]
fn mixed_size_cube_faces_mips_box_projection_and_two_probe_selection_match_cpu() {
    let Some(mut engine) = engine_with(SIZE, SIZE, settings(1)) else {
        return;
    };
    let scene = engine.scene_mut();
    scene_lights(scene);
    let roughness = 0.25;
    let material = PbrMaterial {
        metallic: 1.0,
        roughness,
        ..PbrMaterial::new(Color::WHITE)
    }
    .into_material();
    let mut data = lighting_only();
    // The lower priority green cube never wins. Larger cube plus positive X
    // capture shifts its sample from the black +Z face to the red -X face.
    data.probes = vec![
        probe(2, 1, 4, 0.0, 4, Vec3::Y),
        probe(4, 5, 4, 0.7, 1, Vec3::X),
        probe(3, 5, 2, -0.7, 0, Vec3::Z),
    ];
    let oracle = BakedAsset::new(data.clone()).unwrap();
    let (_, bound) = grid_fixture(scene, data, material);
    for time in [
        DAY,
        DUSK,
        TimeBlend::between(TimeOfDay::Dusk, TimeOfDay::Night, 0.5).unwrap(),
        NIGHT,
    ] {
        engine.scene_mut().set_baked_lighting_time(time);
        let reflected = oracle.reflection(Vec3::ZERO, Vec3::Z, roughness, time, Vec3::ZERO);
        assert!(reflected.x > 0.05 && reflected.z > 0.05 && reflected.y == 0.0);
        check(
            &mut engine,
            SIZE / 2,
            SIZE / 2,
            reflected * fit_for_white_metal(roughness),
        );
    }
    assert_eq!(
        engine.renderer().baked_lighting_status(bound.material),
        Some(BakedLightingStatus::Grid)
    );
}

#[test]
fn invalid_placements_fall_back_and_device_reset_reloads_verified_geometry() {
    let Some(mut engine) = engine_with(SIZE, SIZE, settings(1)) else {
        return;
    };
    let scene = engine.scene_mut();
    scene_lights(scene);
    let (node, bound) = atlas_fixture(scene, Material::pbr(Color::WHITE));
    scene.set_retention(ResourceRetention::ReleaseAfterUpload);
    check(&mut engine, 2, SIZE / 2, Vec3::X * 0.6);
    let duplicate = engine
        .scene()
        .node(node)
        .unwrap()
        .clone()
        .with_visible(false);
    let new_node = engine.scene_mut().add_node(duplicate);
    check(&mut engine, 2, SIZE / 2, Vec3::ZERO);
    assert_eq!(
        engine.renderer().baked_lighting_status(bound.material),
        Some(BakedLightingStatus::Fallback(BakedFallback::SharedMaterial))
    );
    engine.scene_mut().remove_node(new_node).unwrap();
    check(&mut engine, 2, SIZE / 2, Vec3::X * 0.6);
    engine
        .scene_mut()
        .set_node_transform(node, Mat4::from_translation(Vec3::X * 0.02))
        .unwrap();
    check(&mut engine, 4, SIZE / 2, Vec3::ZERO);
    assert_eq!(
        engine.renderer().baked_lighting_status(bound.material),
        Some(BakedLightingStatus::Fallback(BakedFallback::StaleBinding))
    );
    engine
        .scene_mut()
        .set_node_transform(node, Mat4::IDENTITY)
        .unwrap();
    check(&mut engine, 2, SIZE / 2, Vec3::X * 0.6);
    engine.renderer_mut().trim();
    assert_eq!(engine.renderer().baked_lighting_gpu_bytes(), 0);
    check(&mut engine, 2, SIZE / 2, Vec3::X * 0.6);
    engine.recover_device().unwrap();
    // The original mesh is checked every frame via its stamp and retained
    // rendered UV1 geometry is available after the device reset.
    let image = render(&mut engine);
    assert_px(
        &image,
        2,
        SIZE / 2,
        [(linear_to_srgb(0.6) * 255.0).round() as u8, 0, 0],
        2,
    );
    let ordinary_mesh = engine
        .scene_mut()
        .add_mesh(primitives::quad(Vec2::splat(2.0)))
        .unwrap();
    engine
        .scene_mut()
        .set_node_mesh(node, ordinary_mesh)
        .unwrap();
    let image = render(&mut engine);
    assert_px(&image, 2, SIZE / 2, [0, 0, 0], 2);
    assert_eq!(
        engine.renderer().baked_lighting_status(bound.material),
        Some(BakedLightingStatus::Fallback(BakedFallback::MissingUv1))
    );
}

#[test]
fn staged_baked_layers_survive_deferral_and_are_rebuilt_after_discard_and_scene_swap() {
    let Some(context) = context() else { return };
    let device = context.device();
    let mut renderer = Renderer::new(device, settings(1));
    let mut scene = Scene::new();
    scene_lights(&mut scene);
    let (_, bound) = atlas_fixture(&mut scene, Material::pbr(Color::WHITE));
    let target = OffscreenTarget::new(device, SIZE, SIZE, wgpu::TextureFormat::Bgra8Unorm).unwrap();
    let encode = |renderer: &mut Renderer, scene: &mut Scene, uploads: &mut UploadQueue| {
        renderer
            .encode(device, scene, &target.frame_target(), &mut NoHooks, uploads)
            .unwrap()
    };
    let mut discarded = UploadQueue::new();
    let frame = encode(&mut renderer, &mut scene, &mut discarded);
    drop(frame);
    discarded.discard();

    let mut deferred = UploadQueue::new();
    let frame = encode(&mut renderer, &mut scene, &mut deferred);
    drop(frame);
    renderer.frame_dropped();
    let mut live = UploadQueue::new();
    deferred.defer_into(&mut live);
    scene.set_baked_lighting_time(DUSK);
    let frame = encode(&mut renderer, &mut scene, &mut live);
    let staged = live.flush(context.queue());
    assert!(staged.texture_writes >= 3);
    context.queue().submit([frame.commands]);
    let image = target.read_pixels(device, context.queue()).unwrap();
    assert_px(
        &image,
        2,
        SIZE / 2,
        [0, (linear_to_srgb(0.6) * 255.0).round() as u8, 0],
        2,
    );

    let mut second = Scene::new();
    scene_lights(&mut second);
    node_for(
        &mut second,
        primitives::quad(Vec2::splat(2.0)),
        Material::pbr(Color::WHITE),
    );
    let frame = encode(&mut renderer, &mut second, &mut live);
    live.flush(context.queue());
    context.queue().submit([frame.commands]);
    let image = target.read_pixels(device, context.queue()).unwrap();
    assert_px(&image, 2, SIZE / 2, [0, 0, 0], 0);
    assert_eq!(renderer.baked_lighting_status(bound.material), None);
    assert_eq!(renderer.baked_lighting_gpu_bytes(), 0);
    assert!(renderer.take_errors().is_empty());
    assert!(context.errors().take().is_empty());
}

#[test]
fn baked_uploads_respect_staging_cap_and_hard_gpu_admission() {
    let Some(mut engine) = engine_with(SIZE, SIZE, settings(1)) else {
        return;
    };
    let scene = engine.scene_mut();
    scene_lights(scene);
    let (_, bound) = atlas_fixture(scene, Material::pbr(Color::WHITE));
    engine.renderer_mut().set_resource_budget(ResourceBudget {
        ordinary_upload_bytes_per_frame: Some(8_000),
        ..ResourceBudget::default()
    });
    check(&mut engine, 2, SIZE / 2, Vec3::ZERO);
    assert_eq!(
        engine.renderer().baked_lighting_status(bound.material),
        Some(BakedLightingStatus::Fallback(BakedFallback::UploadBudget))
    );
    assert_eq!(engine.renderer().baked_lighting_gpu_bytes(), 0);
    engine
        .renderer_mut()
        .set_resource_budget(ResourceBudget::default());
    check(&mut engine, 2, SIZE / 2, Vec3::X * 0.6);
    engine.renderer_mut().set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(u64::MAX),
        ..ResourceBudget::default()
    });
    assert!(engine.render_to_image(SIZE, SIZE).is_err());
    let failure = engine.renderer().resource_budget_violation().unwrap();
    assert_eq!(failure.limit, BudgetLimit::Unsupported);
    assert_eq!(failure.operation, "GPU allocation plan for baked lighting");
}

#[test]
fn baked_pbr_preserves_normal_mapping_direct_light_depth_and_shadow_passes() {
    use engine_core::image::PixelFormat;
    let Some(mut engine) = engine_with(
        SIZE,
        SIZE,
        RenderSettings {
            depth_prepass: true,
            shadow_map_size: 128,
            ..settings(1)
        },
    ) else {
        return;
    };
    let scene = engine.scene_mut();
    scene_lights(scene);
    scene.set_directional(DirectionalLight::new(Vec3::NEG_X, Color::WHITE, 0.3));
    let normal = scene
        .add_texture(
            ImageData::new(1, 1, PixelFormat::Rgba8Unorm, vec![255, 128, 128, 255]).unwrap(),
            TextureOptions::NEAREST,
        )
        .unwrap();
    let mesh = primitives::quad(Vec2::splat(2.0))
        .with_tangent_attribute()
        .unwrap();
    let data = fixture_asset(&mesh);
    let receiver = BakedReceiver::Atlas {
        placement: 1,
        source: data.placements[0].source,
    };
    let material = PbrMaterial {
        normal_texture: Some(normal),
        ..PbrMaterial::new(Color::WHITE)
    }
    .into_material();
    let node = node_for(scene, mesh, material);
    let control = render(&mut engine);
    assert!(px(&control, SIZE / 2, SIZE / 2)[0] > 100);
    let scene = engine.scene_mut();
    let mut black = data;
    black
        .atlas
        .iter_mut()
        .for_each(|layer| layer.fill(Vec3::ZERO));
    scene.set_baked_lighting_asset(Some(Arc::new(BakedAsset::new(black).unwrap())));
    let bound = scene
        .install_baked_receiver(scene.scoped(node), receiver)
        .unwrap();
    let baked = render(&mut engine);
    assert_eq!(
        px(&baked, SIZE / 2, SIZE / 2),
        px(&control, SIZE / 2, SIZE / 2)
    );
    assert_eq!(
        engine.renderer().baked_lighting_status(bound.material),
        Some(BakedLightingStatus::Atlas)
    );
    engine.request_frame();
    let FrameOutcome::Rendered(stats) = engine.render_frame(std::time::Duration::ZERO).unwrap()
    else {
        panic!("expected the explicit draw request to be submitted");
    };
    assert!(stats.prepass_draw_calls > 0);
    assert!(stats.shadow_draw_calls > 0);
    assert!(engine.take_errors().is_empty());
}
