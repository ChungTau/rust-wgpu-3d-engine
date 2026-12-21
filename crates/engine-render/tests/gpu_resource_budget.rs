//! Real-GPU admission and retirement on the raw and Engine paths.

mod common;

use common::*;
use engine_render::prelude::*;
use engine_render::{
    AmbientOcclusion, Bloom, BudgetLimit, NoHooks, ResourceBudget, ResourcePressure,
    ResourceRetention, TextureOwner, ToneMapping, UploadQueue,
};

fn forward_single() -> RenderSettings {
    RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    }
}

fn cube(scene: &mut Scene) {
    scene.set_camera(front_camera());
    let mesh = scene.add_mesh(primitives::cube(1.0)).unwrap();
    let material = scene.add_material(Material::lit(Color::WHITE)).unwrap();
    scene.add_node(Node::new(mesh, material));
}

fn target(device: &wgpu::Device, size: u32) -> OffscreenTarget {
    OffscreenTarget::new(device, size, size, wgpu::TextureFormat::Rgba8UnormSrgb).unwrap()
}

fn refused(engine: &Engine, limit: BudgetLimit) {
    assert_eq!(
        engine.renderer().resource_budget_violation().unwrap().limit,
        limit
    );
}

#[test]
fn checked_caps_refuse_gpu_and_pipeline_creation_and_recover() {
    let Some(mut engine) = engine_with(16, 16, forward_single()) else {
        return;
    };
    cube(engine.scene_mut());
    let output = target(engine.device(), 16);
    assert_eq!(
        engine.renderer().resource_budget(),
        ResourceBudget::default()
    );
    engine.set_resource_budget(ResourceBudget {
        scene_cpu_bytes: Some(0),
        ..ResourceBudget::default()
    });
    assert!(engine.render_to(&output).is_err());
    refused(&engine, BudgetLimit::SceneCpu);
    assert_eq!(engine.renderer().resource_counts().meshes, 0);

    engine.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(0),
        ..ResourceBudget::default()
    });
    assert!(engine.render_to(&output).is_err());
    refused(&engine, BudgetLimit::RendererGpu);
    let inventory = engine.sample_resource_inventory();
    assert!(
        inventory
            .textures
            .iter()
            .all(|texture| texture.owner == TextureOwner::Offscreen)
    );
    assert_eq!(inventory.pipelines.successful, 0);

    engine.set_resource_budget(ResourceBudget {
        material_pipelines: Some(0),
        ..ResourceBudget::default()
    });
    assert!(engine.render_to(&output).is_err());
    refused(&engine, BudgetLimit::MaterialPipelines);
    assert_eq!(engine.renderer().resource_counts().pipelines, 0);

    engine.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(2 * 1024 * 1024),
        material_pipelines: Some(1),
        ..ResourceBudget::default()
    });
    let stats = engine.render_to(&output).unwrap();
    assert_eq!(stats.draw_calls, 1);
    assert!(engine.renderer().resource_budget_violation().is_none());
    assert!(engine.take_errors().is_empty());
}

#[test]
fn ordinary_upload_refusal_stages_no_excess_and_allows_retry() {
    let Some(context) = context() else { return };
    let device = context.device();
    let output = target(device, 16);
    let mut scene = Scene::new();
    cube(&mut scene);
    let mut renderer = Renderer::new(device, forward_single());
    let mut uploads = UploadQueue::new();
    renderer.set_resource_budget(ResourceBudget {
        ordinary_upload_bytes_per_frame: Some(0),
        ..ResourceBudget::default()
    });
    let result = renderer.encode(
        device,
        &mut scene,
        &output.frame_target(),
        &mut NoHooks,
        &mut uploads,
    );
    assert!(result.is_err());
    assert_eq!(uploads.pending_bytes(), 0);
    assert_eq!(
        renderer.resource_budget_violation().unwrap().limit,
        BudgetLimit::OrdinaryUpload
    );
    uploads.discard();
    renderer.set_resource_budget(ResourceBudget {
        ordinary_upload_bytes_per_frame: Some(32 * 1024),
        ..ResourceBudget::default()
    });
    let frame = renderer
        .encode(
            device,
            &mut scene,
            &output.frame_target(),
            &mut NoHooks,
            &mut uploads,
        )
        .unwrap();
    assert!(uploads.pending_bytes() > 0);
    assert_eq!(frame.stats.draw_calls, 1);
    uploads.flush(context.queue());
    assert!(context.queue().submit([frame.commands]).is_some());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
}

#[test]
fn raw_renderer_quarantines_old_attachments_until_there_is_completion_proof() {
    let Some(context) = context() else { return };
    let device = context.device();
    let small = target(device, 16);
    let large = target(device, 32);
    let mut scene = Scene::new();
    cube(&mut scene);
    let mut renderer = Renderer::new(device, forward_single());
    let mut uploads = UploadQueue::new();
    renderer.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(2 * 1024 * 1024),
        ..ResourceBudget::default()
    });
    let first = renderer
        .encode(
            device,
            &mut scene,
            &small.frame_target(),
            &mut NoHooks,
            &mut uploads,
        )
        .unwrap();
    uploads.flush(context.queue());
    let baseline = renderer
        .sample_resource_inventory(&scene, &uploads)
        .ordinary
        .gpu;
    let overlap = baseline + 32 * 32 * 4;
    renderer.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(overlap - 1),
        ..ResourceBudget::default()
    });
    let blocked = renderer.encode(
        device,
        &mut scene,
        &large.frame_target(),
        &mut NoHooks,
        &mut uploads,
    );
    assert!(blocked.is_err());
    let refusal = renderer.resource_budget_violation().unwrap();
    assert_eq!(refusal.limit, BudgetLimit::RendererGpu);
    assert_eq!(refusal.required, Some(overlap));
    assert_eq!(
        renderer
            .sample_resource_inventory(&scene, &uploads)
            .ordinary
            .gpu,
        baseline
    );
    renderer.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(overlap),
        ..ResourceBudget::default()
    });
    let second = renderer
        .encode(
            device,
            &mut scene,
            &large.frame_target(),
            &mut NoHooks,
            &mut uploads,
        )
        .unwrap();
    let pending = renderer.sample_resource_inventory(&scene, &uploads);
    assert_eq!(pending.renderer_retirement.textures, 1);
    assert_eq!(pending.renderer_retirement.bytes, 16 * 16 * 4);
    assert_eq!(pending.ordinary.gpu, overlap);
    // The caller may still submit the first frame. Resolving uploads was no proof.
    uploads.discard();
    drop((first, second));
}

#[test]
fn engine_completion_releases_retirement_and_pressure_preserves_released_mirrors() {
    let Some(mut engine) = engine_with(16, 16, forward_single()) else {
        return;
    };
    cube(engine.scene_mut());
    engine
        .scene_mut()
        .set_retention(ResourceRetention::ReleaseAfterUpload);
    engine.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(2 * 1024 * 1024),
        idle_upload_bytes: Some(0),
        ..ResourceBudget::default()
    });
    let small = target(engine.device(), 16);
    let large = target(engine.device(), 32);
    engine.render_to(&small).unwrap();
    engine.render_to(&large).unwrap();
    engine
        .device()
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let completed = engine.sample_resource_inventory();
    assert_eq!(completed.renderer_retirement.bytes, 0);
    assert_eq!(completed.uploads.owned_capacity_bytes, 0);
    let count = engine.renderer().resource_counts().meshes;
    assert!(
        engine
            .relieve_resource_pressure(ResourcePressure::Critical)
            .escalated
    );
    assert!(
        !engine
            .relieve_resource_pressure(ResourcePressure::Critical)
            .escalated
    );
    assert_eq!(engine.renderer().resource_counts().meshes, count);
    assert_eq!(engine.render_to(&small).unwrap().draw_calls, 1);
    assert!(engine.take_errors().is_empty());
    engine.relieve_resource_pressure(ResourcePressure::Normal);
    assert_eq!(
        engine.renderer().resource_pressure(),
        ResourcePressure::Normal
    );
}

#[test]
fn bounded_hdr_ao_and_bloom_match_the_unbounded_output() {
    let Some(mut engine) = engine_with(
        32,
        32,
        RenderSettings {
            tone_mapping: ToneMapping::Aces,
            shadow_map_size: 32,
            ..forward_single()
        },
    ) else {
        return;
    };
    cube(engine.scene_mut());
    engine
        .scene_mut()
        .set_ambient_occlusion(Some(AmbientOcclusion::default()));
    engine.scene_mut().set_bloom(Some(Bloom::default()));
    let expected = engine.render_to_image(32, 32).unwrap();
    engine.trim();
    engine.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(2 * 1024 * 1024),
        ..ResourceBudget::default()
    });
    let bounded = engine.render_to_image(32, 32).unwrap();
    assert_eq!(expected.pixels, bounded.pixels);
    let snapshot = engine.sample_resource_inventory();
    assert!(
        snapshot
            .textures
            .iter()
            .any(|texture| texture.owner == TextureOwner::AmbientOcclusion)
    );
    assert!(
        snapshot
            .textures
            .iter()
            .any(|texture| texture.owner == TextureOwner::Shadow)
    );
    assert!(engine.take_errors().is_empty());
}

#[test]
fn a_later_engine_completion_cannot_retire_a_raw_frame() {
    let Some(mut engine) = engine_with(16, 16, forward_single()) else {
        return;
    };
    engine.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(2 * 1024 * 1024),
        ..ResourceBudget::default()
    });
    let device = engine.device().clone();
    let small = target(&device, 16);
    let large = target(&device, 32);
    let mut external_scene = Scene::new();
    cube(&mut external_scene);
    let mut uploads = UploadQueue::new();
    let frame = engine
        .renderer_mut()
        .encode(
            &device,
            &mut external_scene,
            &small.frame_target(),
            &mut NoHooks,
            &mut uploads,
        )
        .unwrap();
    uploads.flush(engine.queue());

    cube(engine.scene_mut());
    engine.render_to(&large).unwrap();
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let snapshot = engine.sample_resource_inventory();
    // The earlier raw command is still held and never belonged to that submission.
    assert!(snapshot.renderer_retirement.bytes >= 16 * 16 * 4);
    assert!(snapshot.renderer_retirement.textures > 0);
    drop(frame);
}

#[test]
fn a_feature_without_an_allocation_plan_is_refused_before_creating_objects() {
    let Some(mut engine) = engine_with(16, 16, forward_single()) else {
        return;
    };
    cube(engine.scene_mut());
    engine.scene_mut().add_light(
        engine_core::LocalLight::point(Vec3::new(2.0, 2.0, 2.0), Color::WHITE, 1.0).with_range(5.0),
    );
    engine.set_forward_lighting_mode(engine_render::ForwardLightingMode::ViewGpu);
    engine.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(1024 * 1024),
        ..ResourceBudget::default()
    });
    let output = target(engine.device(), 16);
    assert!(engine.render_to(&output).is_err());
    let reason = engine.renderer().resource_budget_violation().unwrap();
    assert_eq!(reason.limit, BudgetLimit::Unsupported);
    assert!(reason.operation.contains("view-space lighting"));
    assert_eq!(engine.renderer().resource_counts().meshes, 0);
    assert!(engine.renderer().effective_features().is_none());
}

#[test]
fn a_lightless_view_mode_admits_without_a_dynamic_light_grid() {
    let Some(mut engine) = engine_with(16, 16, forward_single()) else {
        return;
    };
    cube(engine.scene_mut());
    engine.set_forward_lighting_mode(engine_render::ForwardLightingMode::ViewGpu);
    engine.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(1024 * 1024),
        ..ResourceBudget::default()
    });
    let output = target(engine.device(), 16);
    assert_eq!(engine.render_to(&output).unwrap().draw_calls, 1);
    let lighting = engine.renderer().forward_lighting_report().unwrap();
    assert_eq!(
        lighting.fallback,
        Some(engine_render::ForwardLightingFallback::NoLocalLights)
    );
    assert_eq!(lighting.view_dispatches, 0);
}

#[test]
fn reference_shadow_layer_instances_fit_the_budget_before_masked_casters_render() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            Renderer::set_reference_draw_streams(false);
        }
    }

    let Some(mut engine) = engine_with(
        32,
        32,
        RenderSettings {
            shadow_map_size: 32,
            depth_prepass: true,
            ..forward_single()
        },
    ) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(front_camera());
    scene.set_shadows(engine_render::ShadowSettings {
        cascades: 3,
        ..engine_render::ShadowSettings::default()
    });
    let texture = scene
        .add_texture(
            ImageData::new(
                2,
                2,
                engine_core::PixelFormat::Rgba8UnormSrgb,
                vec![
                    255, 255, 255, 255, 255, 255, 255, 0, 255, 255, 255, 0, 255, 255, 255, 255,
                ],
            )
            .unwrap(),
            engine_render::TextureOptions::NEAREST,
        )
        .unwrap();
    let mesh = scene.add_mesh(primitives::quad(Vec2::splat(0.18))).unwrap();
    let material = scene
        .add_material(
            Material::lit(Color::WHITE)
                .with_texture(0, texture)
                .with_alpha_cutoff(0.5),
        )
        .unwrap();
    let instances = (0..96)
        .map(|i| {
            let column = (i % 12) as f32;
            let row = (i / 12) as f32;
            engine_render::InstanceTransform::new(Mat4::from_translation(Vec3::new(
                (column - 5.5) * 0.2,
                (row - 3.5) * 0.2,
                0.0,
            )))
        })
        .collect();
    scene.add_node(Node::new(mesh, material).with_instances(instances));
    let output = target(engine.device(), 32);
    engine.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(2 * 1024 * 1024),
        ..ResourceBudget::default()
    });
    let reference = engine.render_to(&output).unwrap();
    assert_eq!(reference.shadow_draw_calls, 3);
    assert_eq!(reference.prepass_draw_calls, 0);
    let image = output.read_pixels(engine.device(), engine.queue()).unwrap();
    let snapshot = engine.sample_resource_inventory();
    let before = snapshot.ordinary.gpu
        - snapshot
            .textures
            .iter()
            .filter(|t| t.owner == TextureOwner::Offscreen)
            .filter_map(|t| t.bytes)
            .sum::<u64>();

    Renderer::set_reference_draw_streams(true);
    let _reset = Reset;
    engine.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(before),
        ..ResourceBudget::default()
    });
    assert!(engine.render_to(&output).is_err());
    let refused = engine.renderer().resource_budget_violation().unwrap();
    assert_eq!(refused.limit, BudgetLimit::RendererGpu);
    assert!(refused.required.unwrap() > before);
    assert_eq!(
        engine.sample_resource_inventory().ordinary.gpu,
        snapshot.ordinary.gpu
    );

    engine.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: refused.required,
        ..ResourceBudget::default()
    });
    let stats = engine.render_to(&output).unwrap();
    assert_eq!(stats.shadow_draw_calls, reference.shadow_draw_calls);
    assert_eq!(stats.prepass_draw_calls, 0);
    let repeated = output.read_pixels(engine.device(), engine.queue()).unwrap();
    assert_eq!(image.pixels, repeated.pixels);
    assert!(engine.take_errors().is_empty());
}
