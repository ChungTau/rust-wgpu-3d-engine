//! Native shadow layer reuse and invalidation, compared pixel-for-pixel against full redraw.

mod common;

use common::*;
use engine_core::{AmbientLight, Camera, DirectionalLight, LocalLight, PixelFormat};
use engine_render::prelude::*;
use engine_render::{
    FramePass, FrameResource, InstanceTransform, MeshUsage, NoHooks, OffscreenTarget,
    ResourcePressure, ShadowReuseReport, ShadowReuseStatus, ShadowSettings, UploadQueue,
};

const SIZE: u32 = 64;
const MAP: u32 = 128;

fn camera(x: f32) -> Camera {
    Camera::orthographic(16.0, 0.1, 40.0).looking_at(
        Vec3::new(x, 12.0, 0.0),
        Vec3::new(x, 0.0, 0.0),
        Vec3::NEG_Z,
    )
}

fn settings(local: bool) -> RenderSettings {
    RenderSettings {
        sample_count: 1,
        shadow_map_size: MAP,
        local_shadow_map_size: if local { MAP } else { 0 },
        ..RenderSettings::default()
    }
}

fn target(device: &wgpu::Device, size: u32) -> OffscreenTarget {
    OffscreenTarget::new(device, size, size, wgpu::TextureFormat::Rgba8UnormSrgb).unwrap()
}

fn draw(engine: &mut Engine, target: &OffscreenTarget) -> (RenderStats, Vec<u8>) {
    let stats = engine.render_to(target).unwrap();
    let pixels = target
        .read_pixels(engine.device(), engine.queue())
        .unwrap()
        .pixels;
    let errors = engine.take_errors();
    assert!(errors.is_empty(), "{errors:?}");
    (stats, pixels)
}

fn report(engine: &Engine) -> ShadowReuseReport {
    engine.renderer().shadow_reuse_report()
}

fn diagnostics_count(engine: &Engine, kind: FramePass) -> u32 {
    engine
        .renderer()
        .frame_diagnostics()
        .unwrap()
        .passes()
        .iter()
        .filter(|pass| pass.kind == kind)
        .map(|pass| pass.count)
        .sum()
}

fn two_engines(local: bool) -> Option<(Engine, Engine)> {
    let mut reuse = engine_with(SIZE, SIZE, settings(local))?;
    let mut cold = engine_with(SIZE, SIZE, settings(local))?;
    reuse.renderer_mut().set_shadow_reuse(true);
    for engine in [&mut reuse, &mut cold] {
        engine.renderer_mut().set_frame_diagnostics_enabled(true);
    }
    Some((reuse, cold))
}

fn scene_base(scene: &mut Scene) {
    scene.set_camera(camera(0.02));
    scene.set_shadows(ShadowSettings {
        distance: 24.0,
        cascades: 3,
        ..ShadowSettings::default()
    });
    scene.set_directional(DirectionalLight::new(Vec3::NEG_Y, Color::WHITE, 0.35));
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.10));
    let ground = scene
        .add_mesh(primitives::plane(Vec2::splat(40.0), 1))
        .unwrap();
    let material = scene.add_material(Material::lit(Color::WHITE)).unwrap();
    scene.add_node(Node::new(ground, material).with_cast_shadows(false));
}

fn alpha_texture(alpha: u8) -> ImageData {
    ImageData::new(
        1,
        1,
        PixelFormat::Rgba8UnormSrgb,
        vec![255, 255, 255, alpha],
    )
    .unwrap()
}

fn mask_scene(scene: &mut Scene) -> (NodeHandle, TextureHandle, MaterialHandle, MeshHandle) {
    scene_base(scene);
    let texture = scene
        .add_texture(alpha_texture(255), TextureOptions::NEAREST)
        .unwrap();
    let material = scene
        .add_material(
            Material::lit(Color::WHITE)
                .with_alpha_cutoff(0.5)
                .with_texture(0, texture),
        )
        .unwrap();
    let mesh = scene.add_mesh(primitives::cube(2.0)).unwrap();
    let node = scene.add_node(
        Node::new(mesh, material).with_transform(Mat4::from_translation(Vec3::new(-2.0, 2.0, 0.0))),
    );
    scene.add_light(
        LocalLight::point(Vec3::new(-5.0, 5.0, 0.0), Color::WHITE, 18.0)
            .with_range(12.0)
            .with_shadows(true),
    );
    scene.add_light(spot(3.0));
    (node, texture, material, mesh)
}

fn spot(x: f32) -> LocalLight {
    LocalLight::spot(
        Vec3::new(x, 4.0, 0.0),
        Vec3::NEG_Y,
        Color::WHITE,
        24.0,
        0.30,
        0.52,
    )
    .with_range(6.0)
    .with_shadows(true)
}

#[test]
fn stable_cascades_and_local_faces_skip_every_pass_and_repaint_changed_dependencies() {
    let Some((mut reuse, mut cold)) = two_engines(true) else {
        return;
    };
    let handles_a = mask_scene(reuse.scene_mut());
    let handles_b = mask_scene(cold.scene_mut());
    let out = target(reuse.device(), SIZE);
    let reference = target(cold.device(), SIZE);
    let (_, first) = draw(&mut reuse, &out);
    assert_eq!(first, draw(&mut cold, &reference).1);
    let initial = report(&reuse);
    assert!(initial.submitted);
    assert_eq!(
        (initial.directional.recorded, initial.local.recorded),
        (3, 7)
    );
    let (hit, pixels) = draw(&mut reuse, &out);
    let (reference_stats, _) = draw(&mut cold, &reference);
    assert_eq!(pixels, first);
    let stable = report(&reuse);
    assert_eq!((stable.directional.reused, stable.local.reused), (3, 7));
    assert_eq!((stable.directional.recorded, stable.local.recorded), (0, 0));
    assert_eq!(
        (
            hit.shadow_casters,
            hit.shadow_draw_calls,
            hit.local_shadow_casters,
            hit.local_shadow_layers,
            hit.local_shadow_lights,
            hit.local_shadow_draw_calls
        ),
        (0, 0, 0, 0, 0, 0)
    );
    assert!(hit.upload_bytes < reference_stats.upload_bytes);
    assert_eq!(diagnostics_count(&reuse, FramePass::DirectionalShadows), 0);
    assert_eq!(diagnostics_count(&reuse, FramePass::LocalShadows), 0);
    let diagnostics = reuse.renderer().frame_diagnostics().unwrap();
    let forward = diagnostics
        .passes()
        .iter()
        .find(|pass| pass.kind == FramePass::Forward)
        .unwrap();
    assert!(forward.reads.contains(FrameResource::DirectionalShadow));
    assert!(forward.reads.contains(FrameResource::LocalShadow));

    for (engine, (node, _, _, _)) in [(&mut reuse, handles_a), (&mut cold, handles_b)] {
        engine
            .scene_mut()
            .set_node_transform(node, Mat4::from_translation(Vec3::new(1.0, 2.0, 0.0)))
            .unwrap();
    }
    let (_, moved) = draw(&mut reuse, &out);
    assert_eq!(moved, draw(&mut cold, &reference).1);
    assert_ne!(moved, first);
    assert!(report(&reuse).directional.recorded > 0);
    assert!(report(&reuse).local.recorded > 0);

    for (engine, (node, _, _, _)) in [(&mut reuse, handles_a), (&mut cold, handles_b)] {
        engine
            .scene_mut()
            .set_node_instances(
                node,
                Some(vec![
                    InstanceTransform::new(Mat4::from_translation(Vec3::X))
                        .with_tint(Color::new(1.0, 1.0, 1.0, 0.8)),
                ]),
            )
            .unwrap();
    }
    assert_eq!(draw(&mut reuse, &out).1, draw(&mut cold, &reference).1);
    assert!(report(&reuse).local.recorded > 0);

    for (engine, (_, texture, _, _)) in [(&mut reuse, handles_a), (&mut cold, handles_b)] {
        engine
            .scene_mut()
            .update_texture(texture, alpha_texture(0))
            .unwrap();
    }
    let (_, discarded) = draw(&mut reuse, &out);
    assert_eq!(discarded, draw(&mut cold, &reference).1);
    assert!(report(&reuse).directional.recorded > 0 && report(&reuse).local.recorded > 0);

    for (engine, (_, _, material, mesh)) in [(&mut reuse, handles_a), (&mut cold, handles_b)] {
        let scene = engine.scene_mut();
        scene
            .set_material(material, Material::lit(Color::WHITE))
            .unwrap();
        scene.replace_mesh(mesh, primitives::cube(3.0)).unwrap();
    }
    let (_, opaque) = draw(&mut reuse, &out);
    assert_eq!(opaque, draw(&mut cold, &reference).1);
    assert_ne!(opaque, discarded);
    assert!(report(&reuse).directional.recorded > 0 && report(&reuse).local.recorded > 0);

    for (engine, (node, _, _, _)) in [(&mut reuse, handles_a), (&mut cold, handles_b)] {
        engine.scene_mut().remove_node(node).unwrap();
    }
    assert_eq!(draw(&mut reuse, &out).1, draw(&mut cold, &reference).1);
    assert_eq!(report(&reuse).local.recorded, 7);
    assert_eq!(report(&reuse).directional.recorded, 3);
}

#[test]
fn unrelated_local_layers_remain_valid_and_assignments_follow_light_identity() {
    let Some((mut reuse, mut cold)) = two_engines(true) else {
        return;
    };
    let mut left_nodes = Vec::new();
    let mut left_lights = Vec::new();
    for engine in [&mut reuse, &mut cold] {
        let scene = engine.scene_mut();
        scene_base(scene);
        left_lights.push(scene.add_light(spot(-4.0)));
        scene.add_light(spot(4.0));
        let mesh = scene.add_mesh(primitives::cube(1.0)).unwrap();
        let material = scene.add_material(Material::lit(Color::WHITE)).unwrap();
        for x in [-4.0_f32, 4.0] {
            let node = scene.add_node(
                Node::new(mesh, material)
                    .with_transform(Mat4::from_translation(Vec3::new(x, 1.0, 0.0))),
            );
            if x < 0.0 {
                left_nodes.push(node);
            }
        }
    }
    let out = target(reuse.device(), SIZE);
    let reference = target(cold.device(), SIZE);
    draw(&mut reuse, &out);
    for (engine, node) in [&mut reuse, &mut cold].into_iter().zip(left_nodes) {
        engine
            .scene_mut()
            .set_node_transform(node, Mat4::from_translation(Vec3::new(-4.0, 0.9, 0.12)))
            .unwrap();
    }
    assert_eq!(draw(&mut reuse, &out).1, draw(&mut cold, &reference).1);
    let mixed = report(&reuse).local;
    assert_eq!((mixed.recorded, mixed.reused), (1, 1));
    assert_eq!(diagnostics_count(&reuse, FramePass::LocalShadows), 1);

    for (engine, light) in [&mut reuse, &mut cold].into_iter().zip(left_lights) {
        let scene = engine.scene_mut();
        scene.remove_light(light).unwrap();
        let next = scene.add_light(spot(-4.0));
        assert_ne!(next, light);
    }
    assert_eq!(draw(&mut reuse, &out).1, draw(&mut cold, &reference).1);
    let replaced = report(&reuse).local;
    assert_eq!((replaced.recorded, replaced.reused), (1, 1));

    for engine in [&mut reuse, &mut cold] {
        engine.scene_mut().set_camera(camera(-2.0));
    }
    assert_eq!(draw(&mut reuse, &out).1, draw(&mut cold, &reference).1);
    assert_eq!(
        (report(&reuse).local.recorded, report(&reuse).local.reused),
        (2, 0)
    );
}

#[test]
fn sub_texel_translation_reuses_depth_until_the_next_grid_cell_or_resize() {
    let Some((mut reuse, mut cold)) = two_engines(false) else {
        return;
    };
    for engine in [&mut reuse, &mut cold] {
        mask_scene(engine.scene_mut());
    }
    let a = target(reuse.device(), SIZE);
    let cold_a = target(cold.device(), SIZE);
    draw(&mut reuse, &a);
    for engine in [&mut reuse, &mut cold] {
        engine.scene_mut().set_camera(camera(0.025));
    }
    assert_eq!(draw(&mut reuse, &a).1, draw(&mut cold, &cold_a).1);
    assert_eq!(report(&reuse).directional.reused, 3);
    for engine in [&mut reuse, &mut cold] {
        engine.scene_mut().set_camera(camera(0.60));
    }
    assert_eq!(draw(&mut reuse, &a).1, draw(&mut cold, &cold_a).1);
    assert_eq!(report(&reuse).directional.recorded, 3);
    let b = target(reuse.device(), SIZE + 8);
    let cold_b = target(cold.device(), SIZE + 8);
    assert_eq!(draw(&mut reuse, &b).1, draw(&mut cold, &cold_b).1);
    assert_eq!(report(&reuse).directional.recorded, 3);
}

struct Hook;
impl FrameHooks for Hook {}

#[test]
fn raw_drop_hooks_pressure_trim_and_device_reset_do_not_authorize_reuse() {
    let Some(mut engine) = engine_with(SIZE, SIZE, settings(true)) else {
        return;
    };
    engine.renderer_mut().set_shadow_reuse(true);
    mask_scene(engine.scene_mut());
    let out = target(engine.device(), SIZE);
    let (_, original) = draw(&mut engine, &out);
    draw(&mut engine, &out);
    assert_eq!(report(&engine).directional.reused, 3);

    let mut scene = std::mem::take(engine.scene_mut());
    let device = engine.device().clone();
    let mut uploads = UploadQueue::new();
    let frame = engine
        .renderer_mut()
        .encode(
            &device,
            &mut scene,
            &out.frame_target(),
            &mut NoHooks,
            &mut uploads,
        )
        .unwrap();
    assert_eq!(
        report(&engine).status,
        ShadowReuseStatus::UnprovenSubmission
    );
    assert_eq!(report(&engine).directional.recorded, 3);
    drop(frame);
    engine.renderer_mut().frame_dropped();
    uploads.discard();
    assert_eq!(report(&engine).status, ShadowReuseStatus::Unsubmitted);
    *engine.scene_mut() = scene;
    assert_eq!(draw(&mut engine, &out).1, original);
    assert_eq!(report(&engine).directional.recorded, 3);

    engine.set_hooks(Box::new(Hook));
    assert_eq!(draw(&mut engine, &out).1, original);
    assert_eq!(report(&engine).status, ShadowReuseStatus::CustomHooks);
    assert_eq!(report(&engine).directional.reused, 0);
    engine.set_hooks(Box::new(NoHooks));

    engine.relieve_resource_pressure(ResourcePressure::Elevated);
    assert_eq!(draw(&mut engine, &out).1, original);
    assert_eq!(report(&engine).status, ShadowReuseStatus::ResourcePressure);
    engine.relieve_resource_pressure(ResourcePressure::Normal);
    assert_eq!(draw(&mut engine, &out).1, original);
    assert_eq!(report(&engine).directional.recorded, 3);
    assert!(report(&engine).directional.external_writes);

    engine.renderer_mut().trim();
    assert_eq!(draw(&mut engine, &out).1, original);
    assert_eq!(report(&engine).directional.recorded, 3);
    assert!(!report(&engine).directional.external_writes);
    draw(&mut engine, &out);
    assert_eq!(report(&engine).directional.reused, 3);
    engine.recover_device().unwrap();
    let new_out = target(engine.device(), SIZE);
    assert_eq!(draw(&mut engine, &new_out).1, original);
    assert_eq!(
        (
            report(&engine).directional.recorded,
            report(&engine).local.recorded
        ),
        (3, 7)
    );
}

#[test]
fn dynamic_meshes_and_record_overflow_keep_full_shadow_passes() {
    let Some(mut engine) = engine_with(SIZE, SIZE, settings(false)) else {
        return;
    };
    engine.renderer_mut().set_shadow_reuse(true);
    let scene = engine.scene_mut();
    scene_base(scene);
    let mat = scene.add_material(Material::lit(Color::WHITE)).unwrap();
    let dynamic = scene
        .add_mesh_with(primitives::cube(0.5), MeshUsage::Dynamic)
        .unwrap();
    let node = scene.add_node(Node::new(dynamic, mat));
    let out = target(engine.device(), SIZE);
    for _ in 0..2 {
        draw(&mut engine, &out);
        assert_eq!(report(&engine).directional.untracked, 3);
        assert_eq!(report(&engine).directional.reused, 0);
    }
    let scene = engine.scene_mut();
    scene.remove_node(node).unwrap();
    let ordinary = scene.add_mesh(primitives::cube(0.5)).unwrap();
    scene.add_node(Node::new(ordinary, mat).with_instances(vec![
        InstanceTransform::new(
            Mat4::from_translation(Vec3::splat(10_000.0))
        );
        4097
    ]));
    for _ in 0..2 {
        draw(&mut engine, &out);
        let counts = report(&engine).directional;
        assert_eq!((counts.capacity, counts.recorded, counts.reused), (3, 3, 0));
    }
}

#[test]
fn a_selected_lod_change_invalidates_depth_without_moving_the_camera() {
    use engine_render::{Lod, LodLevel};

    let Some((mut reuse, mut cold)) = two_engines(false) else {
        return;
    };
    for engine in [&mut reuse, &mut cold] {
        let scene = engine.scene_mut();
        scene_base(scene);
        let near = scene.add_mesh(primitives::cube(1.0)).unwrap();
        let far = scene.add_mesh(primitives::cube(3.0)).unwrap();
        let mat = scene.add_material(Material::lit(Color::WHITE)).unwrap();
        let lod = Lod::new(vec![LodLevel::new(far, 18.0)]).unwrap();
        scene.add_node(
            Node::new(near, mat)
                .with_lod(lod)
                .with_transform(Mat4::from_translation(Vec3::Y)),
        );
    }
    let out = target(reuse.device(), SIZE);
    let reference = target(cold.device(), SIZE);
    let before = draw(&mut reuse, &out).1;
    draw(&mut reuse, &out);
    assert_eq!(report(&reuse).directional.reused, 3);
    for engine in [&mut reuse, &mut cold] {
        engine.scene_mut().set_lod_bias(0.4);
    }
    let after = draw(&mut reuse, &out).1;
    assert_eq!(after, draw(&mut cold, &reference).1);
    assert_ne!(after, before);
    assert!(report(&reuse).directional.recorded > 0);
}

#[test]
fn attached_streaming_keeps_every_shadow_pass_and_its_dependencies() {
    use engine_render::streaming::session::{SessionLimits, StreamSession};
    use engine_render::streaming::{Budget, Cost, StreamHub, StreamLimits};

    let Some(mut engine) = engine_with(SIZE, SIZE, settings(true)) else {
        return;
    };
    engine.renderer_mut().set_shadow_reuse(true);
    mask_scene(engine.scene_mut());
    let out = target(engine.device(), SIZE);
    let before = draw(&mut engine, &out).1;
    draw(&mut engine, &out);
    assert_eq!(report(&engine).local.reused, 7);
    let capacity = Cost {
        cpu: 8 << 20,
        staging: 8 << 20,
        gpu: 8 << 20,
        slots: 128,
    };
    let hub = StreamHub::new(
        Budget::new(capacity),
        StreamLimits {
            max_page_bytes: 64 << 10,
            max_root_bytes: 64 << 10,
            cache_low_water_bytes: 1 << 20,
            ..StreamLimits::default()
        },
    )
    .unwrap();
    engine
        .attach_streaming(
            StreamSession::new(
                hub.subscribe(std::sync::Arc::new(|| {})).unwrap(),
                Budget::new(capacity),
                SessionLimits::default(),
            )
            .unwrap(),
        )
        .unwrap();
    for _ in 0..2 {
        assert_eq!(draw(&mut engine, &out).1, before);
        let counts = report(&engine);
        assert_eq!(counts.status, ShadowReuseStatus::Streaming);
        assert_eq!((counts.directional.recorded, counts.local.recorded), (3, 7));
        assert_eq!((counts.directional.reused, counts.local.reused), (0, 0));
    }
}

#[test]
fn a_budget_refusal_and_a_new_scene_require_fresh_depth() {
    use engine_render::{BudgetLimit, ResourceBudget, TextureOwner};

    let Some(mut engine) = engine_with(SIZE, SIZE, settings(true)) else {
        return;
    };
    engine.renderer_mut().set_shadow_reuse(true);
    mask_scene(engine.scene_mut());
    let out = target(engine.device(), SIZE);
    let initial = draw(&mut engine, &out).1;
    let shadow_allocations = |engine: &mut Engine| {
        let mut bytes = engine
            .sample_resource_inventory()
            .textures
            .into_iter()
            .filter(|entry| entry.owner == TextureOwner::Shadow)
            .filter_map(|entry| entry.bytes)
            .collect::<Vec<_>>();
        bytes.sort_unstable();
        bytes
    };
    let arrays = shadow_allocations(&mut engine);
    assert!(!arrays.is_empty());
    assert_eq!(draw(&mut engine, &out).1, initial);
    assert_eq!(report(&engine).local.reused, 7);
    assert_eq!(shadow_allocations(&mut engine), arrays);

    engine.set_resource_budget(ResourceBudget {
        ordinary_upload_bytes_per_frame: Some(0),
        ..ResourceBudget::default()
    });
    assert!(engine.render_to(&out).is_err());
    assert_eq!(
        engine.renderer().resource_budget_violation().unwrap().limit,
        BudgetLimit::OrdinaryUpload
    );
    assert_eq!(report(&engine).status, ShadowReuseStatus::Unsubmitted);
    assert!(!report(&engine).submitted);
    engine.set_resource_budget(ResourceBudget::default());
    assert_eq!(draw(&mut engine, &out).1, initial);
    assert_eq!(
        (
            report(&engine).directional.recorded,
            report(&engine).local.recorded
        ),
        (3, 7)
    );

    let mut replacement = Scene::new();
    mask_scene(&mut replacement);
    *engine.scene_mut() = replacement;
    assert_eq!(draw(&mut engine, &out).1, initial);
    assert_eq!(
        (
            report(&engine).directional.recorded,
            report(&engine).local.recorded
        ),
        (3, 7)
    );
}

#[test]
fn a_held_raw_frame_cannot_poison_a_later_ordered_shadow_hit() {
    let Some(mut engine) = engine_with(SIZE, SIZE, settings(true)) else {
        return;
    };
    mask_scene(engine.scene_mut());
    let out = target(engine.device(), SIZE);
    let (_, expected) = draw(&mut engine, &out);

    // The caller has no caster. It can clear the same maps long after
    // flushing the uploads. Exposure is tracked even before reuse is on.
    let mut raw = Scene::new();
    let (node, _, _, _) = mask_scene(&mut raw);
    raw.remove_node(node).unwrap();
    let device = engine.device().clone();
    let mut uploads = UploadQueue::new();
    let raw_target = target(&device, SIZE);
    let held = engine
        .renderer_mut()
        .encode(
            &device,
            &mut raw,
            &raw_target.frame_target(),
            &mut NoHooks,
            &mut uploads,
        )
        .unwrap();
    uploads.flush(engine.queue());

    engine.renderer_mut().set_shadow_reuse(true);
    assert_eq!(draw(&mut engine, &out).1, expected);
    assert!(report(&engine).directional.external_writes);
    assert!(report(&engine).local.external_writes);
    assert!(engine.queue().submit([held.commands]).is_some());
    assert_eq!(draw(&mut engine, &out).1, expected);
    let redraw = report(&engine);
    assert_eq!((redraw.directional.reused, redraw.local.reused), (0, 0));
    assert_eq!((redraw.directional.recorded, redraw.local.recorded), (3, 7));

    engine.renderer_mut().trim();
    assert_eq!(draw(&mut engine, &out).1, expected);
    assert_eq!(draw(&mut engine, &out).1, expected);
    assert_eq!(
        (
            report(&engine).directional.reused,
            report(&engine).local.reused
        ),
        (3, 7)
    );
}
