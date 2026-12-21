#![cfg(test)]

use super::super::tests::{TestGpu, quad_scene};
use super::*;
use crate::{
    BudgetLimit, MaterialHandle, NoHooks, Node, NodeHandle, RenderSettings, ResourceBudget,
    ShadowSettings, TextureHandle, TextureOptions,
};
use engine_core::glam::{Mat4, Vec3};
use engine_core::{AmbientLight, Camera, Color, DirectionalLight, ImageData, PixelFormat};

const MATERIALS: usize = 192;

fn compare_frame(
    gpu: &TestGpu,
    table: &mut Renderer,
    legacy: &mut Renderer,
    scene: &mut Scene,
    deferred: &mut UploadQueue,
) -> (RenderStats, crate::UploadStats, ImageData) {
    let mut render = |renderer: &mut Renderer| {
        let mut uploads = UploadQueue::new();
        let frame = gpu.encode(renderer, scene, &mut uploads);
        deferred.flush(gpu.gpu.queue());
        let stats = uploads.flush(gpu.gpu.queue());
        gpu.gpu.queue().submit([frame.commands]);
        let image = gpu
            .target
            .read_pixels(gpu.gpu.device(), gpu.gpu.queue())
            .unwrap();
        let errors = renderer.take_errors();
        assert!(errors.is_empty(), "{errors:?}");
        (frame.stats, stats, image)
    };
    let actual = render(table);
    let reference = render(legacy);
    assert_eq!(actual.2, reference.2, "table color differs from legacy");
    assert_eq!(actual.0.triangles, reference.0.triangles);
    assert_eq!(actual.0.instances, reference.0.instances);
    assert_eq!(actual.0.nodes_drawn, reference.0.nodes_drawn);
    assert_eq!(actual.0.nodes_skipped, reference.0.nodes_skipped);
    assert!(gpu.gpu.errors().take().is_empty());
    actual
}

type TestMaterial = (MaterialHandle, NodeHandle);

fn test_scene() -> (Scene, Vec<TestMaterial>, TextureHandle) {
    let (mut scene, _) = quad_scene();
    let mesh = scene
        .add_mesh(engine_core::primitives::quad(
            engine_core::glam::Vec2::splat(0.145),
        ))
        .unwrap();
    let texture = scene
        .add_texture(
            ImageData::new(1, 1, PixelFormat::Rgba8UnormSrgb, vec![220, 141, 75, 255]).unwrap(),
            TextureOptions::default(),
        )
        .unwrap();
    let handles = (0..MATERIALS)
        .map(|i| {
            let color = Color::rgb((i % 8) as f32 / 7.0, 0.7, 0.5);
            let material = if i == MATERIALS / 2 {
                Material::unlit_textured(color, texture)
            } else {
                Material::unlit(color).with_alpha_cutoff(if i % 3 == 0 { 0.6 } else { 0.0 })
            };
            let material = scene.add_material(material).unwrap();
            let x = (i % 16) as f32 * 0.12 - 0.9;
            let y = (i / 16) as f32 * 0.15 - 0.85;
            let node = scene.add_node(
                Node::new(mesh, material)
                    .with_transform(Mat4::from_translation(Vec3::new(x, y, 0.0)))
                    .with_tint(Color::new(
                        0.9,
                        0.8,
                        0.7,
                        if i % 2 == 0 { 0.5 } else { 0.9 },
                    )),
            );
            (material, node)
        })
        .collect();
    (scene, handles, texture)
}

#[test]
fn table_limit_check_covers_storage_and_stride() {
    let mut limits = wgpu::Limits::default();
    assert!(capacity(&limits) >= (MIN_BATCHES * PARAMS_BYTES) as u64);
    limits.max_storage_buffer_binding_size = 4099;
    assert_eq!(capacity(&limits), 4096);
    limits.max_buffer_size = 100;
    assert_eq!(capacity(&limits), 96);
    limits.max_storage_buffers_per_shader_stage = 0;
    assert_eq!(capacity(&limits), 0);
}

#[test]
fn unlit_table_matches_legacy_across_updates_reveal_churn_and_fallback() {
    let Some(gpu) = TestGpu::new() else { return };
    let device = gpu.gpu.device();
    let settings = RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    };
    let mut table = Renderer::new(device, settings);
    let mut legacy = Renderer::new(device, settings);
    legacy.set_unlit_material_table(false);
    let (mut scene, mut handles, texture) = test_scene();
    let mut deferred = UploadQueue::new();
    let (first, _, before) =
        compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut deferred);
    assert!(first.draw_calls < 10, "table did not batch: {first:?}");
    assert_eq!(first.pipelines_created, 2);
    let (_, quiet, _) = compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut deferred);
    assert_eq!(quiet.buffer_writes, 2);

    for (material, _) in &handles {
        scene.set_material_color(*material, Color::BLUE).unwrap();
    }
    let (_, dirty, after) = compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut deferred);
    assert!(dirty.buffer_writes <= 5);
    assert_ne!(before, after);

    let (hidden, node) = handles[MATERIALS - 1];
    scene.set_node_visible(node, false).unwrap();
    compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut deferred);
    scene.set_material_color(hidden, Color::GREEN).unwrap();
    let (_, invisible, _) = compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut deferred);
    assert_eq!(invisible.buffer_writes, 2);
    scene.set_node_visible(node, true).unwrap();
    let (_, reveal, _) = compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut deferred);
    assert_eq!(reveal.buffer_writes, 3);

    scene.remove_material(hidden).unwrap();
    let replacement = scene.add_material(Material::unlit(Color::RED)).unwrap();
    assert_eq!(replacement.index(), hidden.index());
    assert_ne!(replacement.generation(), hidden.generation());
    scene.set_node_material(node, replacement).unwrap();
    handles[MATERIALS - 1].0 = replacement;
    scene
        .set_material_texture(handles[1].0, 0, Some(texture))
        .unwrap();
    compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut deferred);

    // A global opt-out refreshes even off-camera uniforms before legacy
    // passes can consume them.
    scene.set_node_visible(handles[0].1, false).unwrap();
    scene
        .set_material_color(handles[0].0, Color::GREEN)
        .unwrap();
    compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut deferred);
    assert!(
        table.mirrors.materials[handles[0].0.index() as usize]
            .as_ref()
            .unwrap()
            .legacy_params_dirty
    );
    table.set_unlit_material_table(false);
    let (fallback, _, _) = compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut deferred);
    assert_eq!(fallback.draw_calls, MATERIALS as u32 - 1);
    assert!(!table.mirrors.deferred_unlit_params);
    scene.set_node_visible(handles[0].1, true).unwrap();
    compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut deferred);

    let msaa = RenderSettings {
        sample_count: 4,
        ..settings
    };
    table.set_settings(msaa);
    legacy.set_settings(msaa);
    table.set_unlit_material_table(true);
    let (msaa_stats, _, _) =
        compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut deferred);
    assert!(msaa_stats.draw_calls < 10);

    // Pretend the private pipeline for this target failed validation. Once
    // cached, the failure must recover all stale legacy uniforms.
    table
        .core
        .as_mut()
        .unwrap()
        .unlit_table
        .shared
        .as_mut()
        .unwrap()
        .pipelines
        .values_mut()
        .for_each(|pipeline| *pipeline = None);
    scene.set_material_color(handles[0].0, Color::RED).unwrap();
    let (fallback, _, _) = compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut deferred);
    assert_eq!(fallback.draw_calls, MATERIALS as u32);
}

#[test]
fn unlit_table_recovers_discarded_and_deferred_material_updates() {
    let Some(gpu) = TestGpu::new() else { return };
    let device = gpu.gpu.device();
    let settings = RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    };
    let mut table = Renderer::new(device, settings);
    let mut legacy = Renderer::new(device, settings);
    legacy.set_unlit_material_table(false);
    let (mut scene, handles, _) = test_scene();
    let mut deferred = UploadQueue::new();
    compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut deferred);

    let mut dropped = UploadQueue::new();
    scene
        .set_material_color(handles[0].0, Color::GREEN)
        .unwrap();
    gpu.encode(&mut table, &mut scene, &mut dropped);
    dropped.discard();
    let (restored, _, _) = compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut deferred);
    assert!(restored.draw_calls < 10);

    scene.set_material_color(handles[1].0, Color::RED).unwrap();
    gpu.encode(&mut table, &mut scene, &mut dropped);
    let old = table
        .core
        .as_ref()
        .unwrap()
        .unlit_table
        .allocation
        .as_ref()
        .unwrap()
        .buffer
        .clone();
    dropped.defer_into(&mut deferred);
    scene
        .set_material_color(handles[1].0, Color::GREEN)
        .unwrap();
    let (restored, _, _) = compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut deferred);
    assert!(restored.draw_calls < 10);
    assert_ne!(
        table
            .core
            .as_ref()
            .unwrap()
            .unlit_table
            .allocation
            .as_ref()
            .unwrap()
            .buffer,
        old
    );
}

#[test]
fn sparse_visibility_allocates_only_the_legacy_draws_and_reports_actual_bytes() {
    let Some(gpu) = TestGpu::new() else { return };
    let device = gpu.gpu.device();
    let settings = RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    };
    let mut table = Renderer::new(device, settings);
    let mut legacy = Renderer::new(device, settings);
    legacy.set_unlit_material_table(false);
    let (mut scene, mesh) = quad_scene();
    let mut first_hidden = None;
    for i in 0..10_000 {
        let material = scene.add_material(Material::unlit(Color::RED)).unwrap();
        if i < 24 {
            scene.add_node(Node::new(mesh, material));
        }
        if i == 24 {
            first_hidden = Some(material);
        }
    }
    let hidden = first_hidden.unwrap();
    let mut uploads = UploadQueue::new();
    let (stats, _, original) =
        compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut uploads);
    assert_eq!(stats.draw_calls, 24);
    let inventory = table.material_uniform_inventory();
    let legacy_inventory = legacy.material_uniform_inventory();
    assert_eq!(inventory.legacy_buffers, 24);
    assert_eq!(inventory.deferred_unlit, 9_976);
    assert_eq!(inventory.unlit_table_bytes, 0);
    assert_eq!(legacy_inventory.legacy_buffers, 10_000);
    let stride = u64::from(crate::shader::MAX_PARAMS_SIZE);
    assert_eq!(inventory.legacy_buffer_bytes, 24 * stride);
    assert_eq!(legacy_inventory.legacy_buffer_bytes, 10_000 * stride);
    let actual = table.sample_resource_inventory(&scene, &uploads);
    let reference = legacy.sample_resource_inventory(&scene, &uploads);
    assert_eq!(reference.ordinary.gpu - actual.ordinary.gpu, 9_976 * stride);

    scene.set_material_color(hidden, Color::GREEN).unwrap();
    let (_, writes, unseen) =
        compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut uploads);
    assert_eq!(writes.buffer_writes, 2);
    assert_eq!(unseen, original);
    assert_eq!(table.material_uniform_inventory(), inventory);

    scene.add_node(Node::new(mesh, hidden));
    let (_, writes, revealed) =
        compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut uploads);
    assert_eq!(writes.buffer_writes, 3);
    assert_ne!(revealed, original);
    assert_eq!(table.material_uniform_inventory().legacy_buffers, 25);
    table.trim();
    assert_eq!(table.material_uniform_inventory().legacy_buffers, 25);
    let (_, _, trimmed) = compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut uploads);
    assert_eq!(trimmed, revealed);
    assert_eq!(table.material_uniform_inventory().legacy_buffers, 25);

    table.invalidate_device();
    assert_eq!(table.material_uniform_inventory(), Default::default());
    let (_, _, rebuilt) = compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut uploads);
    assert_eq!(rebuilt, revealed);
    assert_eq!(table.material_uniform_inventory().deferred_unlit, 9_975);
}

#[test]
fn fallback_charges_deferred_uniforms_before_allocation_and_recovers_rejected_upload() {
    let Some(gpu) = TestGpu::new() else { return };
    let device = gpu.gpu.device();
    let settings = RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    };
    let mut table = Renderer::new(device, settings);
    let mut legacy = Renderer::new(device, settings);
    legacy.set_unlit_material_table(false);
    let (mut scene, _, _) = test_scene();
    let mut uploads = UploadQueue::new();
    let (_, _, reference) = compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut uploads);
    let uniform = table.material_uniform_inventory();
    let bytes = table
        .sample_resource_inventory(&scene, &uploads)
        .ordinary
        .gpu;
    assert_eq!(uniform.deferred_unlit, MATERIALS - 1);
    assert_eq!(uniform.legacy_buffers, 1);
    assert!(uniform.unlit_table_bytes >= MATERIALS as u64 * PARAMS_BYTES as u64);

    table.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(bytes),
        ..ResourceBudget::default()
    });
    let mut staged = UploadQueue::new();
    assert!(
        table
            .encode(
                device,
                &mut scene,
                &gpu.target.frame_target(),
                &mut NoHooks,
                &mut staged
            )
            .is_err()
    );
    let failure = table.resource_budget_violation().unwrap();
    assert_eq!(failure.limit, BudgetLimit::RendererGpu);
    let needed = failure.required.unwrap();
    assert!(needed >= bytes + (MATERIALS - 1) as u64 * u64::from(crate::shader::MAX_PARAMS_SIZE));
    assert_eq!(staged.pending_bytes(), 0);
    assert_eq!(table.material_uniform_inventory(), uniform);

    table.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(needed),
        ordinary_upload_bytes_per_frame: Some(0),
        ..ResourceBudget::default()
    });
    assert!(
        table
            .encode(
                device,
                &mut scene,
                &gpu.target.frame_target(),
                &mut NoHooks,
                &mut staged
            )
            .is_err()
    );
    assert_eq!(
        table.resource_budget_violation().unwrap().limit,
        BudgetLimit::OrdinaryUpload
    );
    assert_eq!(staged.pending_bytes(), 0);
    assert_eq!(table.material_uniform_inventory(), uniform);
    staged.discard();

    // The discarded batch forces a rebuild. Keep room for old raw-renderer
    // handles that cannot be retired without a completion acknowledgement.
    let recovery_cap = needed + bytes;
    table.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(recovery_cap),
        ..ResourceBudget::default()
    });
    let (stats, _, fallback) =
        compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut uploads);
    assert_eq!(stats.draw_calls, MATERIALS as u32);
    assert_eq!(fallback, reference);
    assert_eq!(table.material_uniform_inventory().legacy_buffers, MATERIALS);
    assert_eq!(table.material_uniform_inventory().deferred_unlit, 0);
    assert!(
        table
            .sample_resource_inventory(&scene, &uploads)
            .ordinary
            .gpu
            <= recovery_cap
    );
}

#[test]
fn deferred_unlit_mask_can_appear_in_shadows_without_a_camera_draw() {
    let Some(gpu) = TestGpu::new() else { return };
    let device = gpu.gpu.device();
    let settings = RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    };
    let mut table = Renderer::new(device, settings);
    let mut legacy = Renderer::new(device, settings);
    legacy.set_unlit_material_table(false);
    let (mut scene, _) = quad_scene();
    scene.set_camera(Camera::orthographic(2.4, 0.1, 30.0).looking_at(
        Vec3::Y * 6.0,
        Vec3::ZERO,
        Vec3::NEG_Z,
    ));
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.08));
    scene.set_directional(DirectionalLight::new(
        Vec3::new(1.0, -1.0, 0.0),
        Color::WHITE,
        1.2,
    ));
    scene.set_shadows(ShadowSettings {
        distance: 12.0,
        cascades: 1,
        ..ShadowSettings::default()
    });
    let plane = scene
        .add_mesh(engine_core::primitives::plane(
            engine_core::glam::Vec2::splat(8.0),
            1,
        ))
        .unwrap();
    let receiver = scene.add_material(Material::lit(Color::WHITE)).unwrap();
    scene.add_node(Node::new(plane, receiver).with_cast_shadows(false));
    let caster_mesh = scene
        .add_mesh(engine_core::primitives::plane(
            engine_core::glam::Vec2::splat(1.2),
            1,
        ))
        .unwrap();
    let mask = scene
        .add_material(
            Material::unlit(Color::TRANSPARENT)
                .with_blend(BlendMode::Opaque)
                .with_alpha_cutoff(0.5),
        )
        .unwrap();
    scene.add_node(
        Node::new(caster_mesh, mask)
            .with_transform(Mat4::from_translation(Vec3::new(-2.0, 2.0, 0.0))),
    );
    for _ in 1..MATERIALS {
        scene.add_material(Material::unlit(Color::WHITE)).unwrap();
    }
    let mut deferred = UploadQueue::new();
    let (first, _, _) = compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut deferred);
    assert_eq!(first.draw_calls, 1);
    assert_eq!(table.material_uniform_inventory().deferred_unlit, MATERIALS);

    let shadows = RenderSettings {
        shadow_map_size: 512,
        depth_prepass: true,
        ..settings
    };
    table.set_settings(shadows);
    legacy.set_settings(shadows);
    let (clear, _, transparent) =
        compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut deferred);
    assert_eq!(clear.draw_calls, 1, "caster must remain off camera");
    assert_eq!(clear.prepass_draw_calls, 1);
    assert_eq!(clear.shadow_draw_calls, 1);
    assert_eq!(table.material_uniform_inventory().deferred_unlit, 0);
    scene.set_material_color(mask, Color::WHITE).unwrap();
    let (shadow, _, opaque) =
        compare_frame(&gpu, &mut table, &mut legacy, &mut scene, &mut deferred);
    assert_eq!(shadow.draw_calls, 1);
    assert_ne!(transparent, opaque);
}

#[test]
fn sparse_ranges_preserve_bytes_and_cap_fragmentation() {
    let current: Vec<_> = (0..40)
        .map(|first| Span {
            material: first,
            generation: 1,
            binding_revision: 1,
            revision: 1,
            first,
            count: 1,
        })
        .collect();
    let mut previous = current.clone();
    let mut ranges = [(0, 0); MAX_WRITES];
    assert_eq!(dirty_ranges(&current, Some(&previous), &mut ranges), 0);
    for index in [2, 3, 12, 19, 20, 39] {
        previous[index].revision = 0;
    }
    let count = dirty_ranges(&current, Some(&previous), &mut ranges);
    assert_eq!(&ranges[..count], &[(2, 4), (12, 13), (19, 21), (39, 40)]);
    for span in previous.iter_mut().step_by(2) {
        span.revision = 0;
    }
    assert_eq!(dirty_ranges(&current, Some(&previous), &mut ranges), 1);
    assert_eq!(ranges[0], (0, current.len()));
}
