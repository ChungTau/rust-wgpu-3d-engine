//! Attachment reuse and command lifetimes on a live engine device.

mod common;

use common::*;
use engine_render::ext::BindEntry;
use engine_render::prelude::*;
use engine_render::{
    AmbientOcclusion, AttachmentAction, AttachmentIdleStatus, AttachmentLoad, Bloom, BudgetLimit,
    FramePass, FrameResource, FullscreenPass, FullscreenPassDesc, NoHooks, ResourceBudget,
    ResourcePressure, TextureOwner, ToneMapping, UploadQueue,
};

const CAP: u64 = 2 * 1024 * 1024;

fn setup(engine: &mut Engine) {
    let scene = engine.scene_mut();
    scene.set_camera(front_camera());
    scene.set_clear_color(Color::rgb(0.03, 0.09, 0.14));
    let mesh = scene.add_mesh(primitives::cube(1.0)).unwrap();
    let material = scene
        .add_material(Material::lit(Color::rgb(0.8, 0.4, 0.2)))
        .unwrap();
    scene.add_node(Node::new(mesh, material));
    engine.renderer_mut().set_frame_diagnostics_enabled(true);
}

fn target(
    engine: &Engine,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> OffscreenTarget {
    OffscreenTarget::new(engine.device(), width, height, format).unwrap()
}

fn draw(engine: &mut Engine, output: &OffscreenTarget) -> ImageData {
    engine.render_to(output).unwrap();
    let result = output.read_pixels(engine.device(), engine.queue()).unwrap();
    let errors = engine.take_errors();
    assert!(errors.is_empty(), "{errors:?}");
    result
}

fn renderer_bytes(engine: &mut Engine) -> u64 {
    let inventory = engine.sample_resource_inventory();
    inventory.ordinary.gpu
        - inventory
            .textures
            .iter()
            .filter(|t| t.owner == TextureOwner::Offscreen)
            .filter_map(|t| t.bytes)
            .sum::<u64>()
}

#[test]
fn hdr_ssao_bloom_a_b_a_reuses_and_matches_cold_pixels_and_operations() {
    let settings = RenderSettings {
        tone_mapping: ToneMapping::Aces,
        ..RenderSettings::default()
    };
    let Some(mut reuse) = engine_with(31, 25, settings) else {
        return;
    };
    let Some(mut cold) = engine_with(31, 25, settings) else {
        return;
    };
    for engine in [&mut cold, &mut reuse] {
        setup(engine);
        engine
            .scene_mut()
            .set_ambient_occlusion(Some(AmbientOcclusion::default()));
        engine.scene_mut().set_bloom(Some(Bloom::default()));
    }
    reuse.renderer_mut().set_attachment_idle_budget(CAP);
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let a = target(&reuse, 31, 25, format);
    let b = target(&reuse, 41, 33, format);
    let cold_a = target(&cold, 31, 25, format);
    let cold_b = target(&cold, 41, 33, format);
    let mut recent = None;
    for (view, base, action, hits, allocations) in [
        (&a, &cold_a, AttachmentAction::Allocated, 0, 1),
        (&a, &cold_a, AttachmentAction::Active, 0, 1),
        (&b, &cold_b, AttachmentAction::Allocated, 0, 2),
        (&a, &cold_a, AttachmentAction::Reused, 1, 2),
    ] {
        assert_eq!(draw(&mut reuse, view).pixels, draw(&mut cold, base).pixels);
        let diagnostics = reuse.renderer().frame_diagnostics().unwrap();
        let control = cold.renderer().frame_diagnostics().unwrap();
        assert_eq!(diagnostics.passes(), control.passes());
        assert_eq!(
            diagnostics.attachment_operations(),
            control.attachment_operations()
        );
        let operations = diagnostics.attachment_operations().unwrap();
        assert_eq!(
            operations.resolves,
            u64::from(diagnostics.features.sample_count > 1)
        );
        let forward = diagnostics
            .passes()
            .iter()
            .find(|pass| pass.kind == FramePass::Forward)
            .unwrap();
        let depth = forward
            .attachments()
            .find(|use_| use_.resource == FrameResource::Depth)
            .unwrap();
        assert_eq!(
            (depth.load, depth.store),
            (AttachmentLoad::Load, wgpu::StoreOp::Discard)
        );
        for pass in diagnostics.passes().iter().filter(|pass| {
            matches!(
                pass.kind,
                FramePass::AmbientOcclusion | FramePass::AmbientOcclusionBlur
            )
        }) {
            assert_eq!(
                pass.attachments().next().unwrap().load,
                AttachmentLoad::Clear
            );
        }
        let report = diagnostics.attachment_pool;
        assert_eq!(report.action, action);
        assert_eq!((report.hits, report.allocations), (hits, allocations));
        if let Some(generation) = recent {
            assert_eq!(
                report.generation == generation,
                action == AttachmentAction::Active
            );
        }
        recent = Some(report.generation);
    }
    let report = reuse.renderer().attachment_pool_report();
    assert!(report.idle_bytes > 0 && report.idle_bytes <= CAP);
    let snapshot = reuse.sample_resource_inventory();
    assert_eq!(
        snapshot
            .textures
            .iter()
            .filter(|t| t.owner == TextureOwner::IdleAttachment)
            .filter_map(|t| t.bytes)
            .sum::<u64>(),
        report.idle_bytes
    );
}

#[test]
fn keys_include_format_dimensions_samples_and_depth_and_cap_drops_the_idle_set() {
    let Some(mut engine) = engine_with(16, 16, RenderSettings::default()) else {
        return;
    };
    setup(&mut engine);
    engine.renderer_mut().set_attachment_idle_budget(CAP);
    let a = target(&engine, 16, 16, wgpu::TextureFormat::Rgba8UnormSrgb);
    let b = target(&engine, 16, 16, wgpu::TextureFormat::Bgra8UnormSrgb);
    let first = draw(&mut engine, &a);
    assert_eq!(first.pixels, draw(&mut engine, &b).pixels);
    assert_eq!(first.pixels, draw(&mut engine, &a).pixels);
    assert_eq!(engine.renderer().attachment_pool_report().hits, 1);

    engine.renderer_mut().set_settings(RenderSettings {
        sample_count: 1,
        depth_format: None,
        ..RenderSettings::default()
    });
    draw(&mut engine, &a);
    let report = engine.renderer().attachment_pool_report();
    assert_eq!(report.action, AttachmentAction::Allocated);
    assert_eq!(report.active_bytes, Some(0));
    let diagnostics = engine.renderer().frame_diagnostics().unwrap();
    assert_eq!(diagnostics.attachment_operations().unwrap().resolves, 0);
    assert!(
        diagnostics
            .passes()
            .iter()
            .flat_map(|pass| pass.attachments())
            .all(|a| a.resource != FrameResource::Depth)
    );

    engine
        .renderer_mut()
        .set_settings(RenderSettings::default());
    assert_eq!(first.pixels, draw(&mut engine, &a).pixels);
    assert_eq!(engine.renderer().attachment_pool_report().hits, 2);
    engine.renderer_mut().set_attachment_idle_budget(1);
    draw(&mut engine, &b);
    let report = engine.renderer().attachment_pool_report();
    assert_eq!(
        (report.idle_bytes, report.idle_status),
        (0, AttachmentIdleStatus::ByteLimit)
    );
}

#[test]
fn budget_hit_requires_no_allocation_and_completed_idle_can_make_headroom() {
    let settings = RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    };
    let Some(mut engine) = engine_with(16, 16, settings) else {
        return;
    };
    setup(&mut engine);
    engine.renderer_mut().set_attachment_idle_budget(CAP);
    engine.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(CAP),
        ..ResourceBudget::default()
    });
    let fmt = wgpu::TextureFormat::Rgba8UnormSrgb;
    let a = target(&engine, 16, 16, fmt);
    let b = target(&engine, 64, 64, fmt);
    let c = target(&engine, 48, 48, fmt);
    let too_large = target(&engine, 128, 128, fmt);
    draw(&mut engine, &a);
    draw(&mut engine, &b);
    let cap = renderer_bytes(&mut engine);
    engine.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(cap),
        ..ResourceBudget::default()
    });
    draw(&mut engine, &a);
    assert_eq!(
        engine.renderer().attachment_pool_report().action,
        AttachmentAction::Reused
    );
    draw(&mut engine, &c);
    let report = engine.renderer().attachment_pool_report();
    assert_eq!(report.action, AttachmentAction::Allocated);
    assert_eq!(report.budget_evictions, 1);
    assert!(renderer_bytes(&mut engine) <= cap);

    assert!(engine.render_to(&too_large).is_err());
    assert_eq!(
        engine.renderer().resource_budget_violation().unwrap().limit,
        BudgetLimit::RendererGpu
    );
    let previous = engine.renderer().attachment_pool_report();
    assert_eq!(previous.generation, report.generation);
    assert_eq!(previous.allocations, report.allocations);
    draw(&mut engine, &c);
    assert_eq!(
        engine.renderer().attachment_pool_report().action,
        AttachmentAction::Active
    );
}

#[test]
fn trim_pressure_and_device_reset_drop_reusable_sets() {
    let Some(mut engine) = engine_with(16, 16, RenderSettings::default()) else {
        return;
    };
    setup(&mut engine);
    engine.renderer_mut().set_attachment_idle_budget(CAP);
    let fmt = wgpu::TextureFormat::Rgba8UnormSrgb;
    let a = target(&engine, 16, 16, fmt);
    let b = target(&engine, 23, 23, fmt);
    let expected = draw(&mut engine, &a);
    draw(&mut engine, &b);
    assert!(engine.renderer().attachment_pool_report().idle_bytes > 0);
    engine.relieve_resource_pressure(ResourcePressure::Elevated);
    let report = engine.renderer().attachment_pool_report();
    assert_eq!(
        (report.idle_bytes, report.idle_status),
        (0, AttachmentIdleStatus::Pressure)
    );
    assert_eq!(expected.pixels, draw(&mut engine, &a).pixels);
    let report = engine.renderer().attachment_pool_report();
    assert_eq!((report.hits, report.idle_bytes), (0, 0));
    engine.relieve_resource_pressure(ResourcePressure::Normal);
    draw(&mut engine, &b);
    assert_eq!(expected.pixels, draw(&mut engine, &a).pixels);
    assert_eq!(engine.renderer().attachment_pool_report().hits, 1);
    engine.trim();
    assert_eq!(
        engine.renderer().attachment_pool_report().active_bytes,
        Some(0)
    );
    assert_eq!(engine.renderer().attachment_pool_report().idle_bytes, 0);
    draw(&mut engine, &b);
    assert_eq!(
        engine.renderer().attachment_pool_report().action,
        AttachmentAction::Allocated
    );

    engine.recover_device().unwrap();
    assert_eq!(
        engine.renderer().attachment_pool_report().idle_cap_bytes,
        CAP
    );
    let new_a = target(&engine, 16, 16, fmt);
    assert_eq!(expected.pixels, draw(&mut engine, &new_a).pixels);
    let report = engine.renderer().attachment_pool_report();
    assert_eq!(
        (report.action, report.idle_bytes),
        (AttachmentAction::Allocated, 0)
    );
}

#[test]
fn raw_frames_bypass_idle_reuse_even_when_the_upload_queue_is_flushed() {
    let Some(context) = context() else { return };
    let device = context.device();
    let mut renderer = Renderer::new(device, RenderSettings::default());
    renderer.set_attachment_idle_budget(CAP);
    let a = OffscreenTarget::new(device, 17, 17, wgpu::TextureFormat::Rgba8UnormSrgb).unwrap();
    let b = OffscreenTarget::new(device, 29, 29, wgpu::TextureFormat::Rgba8UnormSrgb).unwrap();
    let mut scene = Scene::new();
    let mut uploads = UploadQueue::new();
    for target in [&a, &b, &a] {
        let frame = renderer
            .encode(
                device,
                &mut scene,
                &target.frame_target(),
                &mut NoHooks,
                &mut uploads,
            )
            .unwrap();
        uploads.flush(context.queue());
        assert!(context.queue().submit([frame.commands]).is_some());
        let report = renderer.attachment_pool_report();
        assert_eq!(report.action, AttachmentAction::Allocated);
        assert_eq!(
            (report.idle_status, report.idle_bytes),
            (AttachmentIdleStatus::SubmissionUnproven, 0)
        );
    }
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
}

#[derive(Default)]
struct CaptureHook {
    pass: Option<FullscreenPass>,
    generations: Vec<u64>,
}

impl FrameHooks for CaptureHook {
    fn intermediate_format(&self) -> Option<wgpu::TextureFormat> {
        Some(wgpu::TextureFormat::Rgba8Unorm)
    }

    fn after_main_pass(&mut self, ctx: &mut FrameContext<'_>) {
        self.generations.push(ctx.scene_color_generation);
        let pass = self.pass.get_or_insert_with(|| {
            FullscreenPass::new(
                ctx.gpu,
                &FullscreenPassDesc {
                    label: "copy hook intermediate",
                    fragment_wgsl: "
                @group(0) @binding(0) var rendered: texture_2d<f32>;
                @fragment fn fs_main(v: FullscreenVertex) -> @location(0) vec4<f32> {
                    return textureLoad(rendered, vec2<i32>(v.position.xy), 0);
                }",
                    fragment_entry: None,
                    format: ctx.output_format,
                    blend: None,
                    bind_group_layouts: None,
                },
            )
            .unwrap()
        });
        let group = pass
            .bind_group(ctx.scene_color_generation, |pass| {
                ctx.gpu.create_bind_group(
                    Some("hook source"),
                    &pass.bind_group_layout(0).unwrap(),
                    &[BindEntry::texture_view(0, ctx.scene_color)],
                )
            })
            .unwrap();
        pass.draw_to_output(ctx, &[(&group).into()], None).unwrap();
    }
}

#[test]
fn custom_intermediate_stays_cold_and_refreshes_the_hook_identity() {
    let settings = RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    };
    let Some(mut engine) = engine_with(16, 16, settings) else {
        return;
    };
    setup(&mut engine);
    engine.set_hooks(Box::new(CaptureHook::default()));
    let fmt = wgpu::TextureFormat::Rgba8UnormSrgb;
    let a = target(&engine, 16, 16, fmt);
    let b = target(&engine, 25, 25, fmt);
    let expected = draw(&mut engine, &a);
    let (pixels, remainder) = expected.pixels.as_chunks::<4>();
    assert!(remainder.is_empty());
    assert!(pixels.iter().any(|pixel| pixel != &pixels[0]));
    engine.renderer_mut().set_attachment_idle_budget(CAP);
    draw(&mut engine, &b);
    assert_eq!(expected.pixels, draw(&mut engine, &a).pixels);
    let report = engine.renderer().attachment_pool_report();
    assert_eq!(
        (report.action, report.idle_status),
        (
            AttachmentAction::Allocated,
            AttachmentIdleStatus::CustomHooks
        )
    );
    assert_eq!(report.idle_bytes, 0);
    let hook = engine.hooks_mut::<CaptureHook>().unwrap();
    assert!(hook.generations.windows(2).all(|pair| pair[0] != pair[1]));
}

#[test]
fn invalid_replacement_preserves_the_previous_validated_set() {
    let settings = RenderSettings::default();
    let Some(mut engine) = engine_with(16, 16, settings) else {
        return;
    };
    setup(&mut engine);
    engine.renderer_mut().set_attachment_idle_budget(CAP);
    let output = target(&engine, 16, 16, wgpu::TextureFormat::Rgba8UnormSrgb);
    let expected = draw(&mut engine, &output);
    let original = engine.renderer().attachment_pool_report();

    engine.renderer_mut().set_settings(RenderSettings {
        depth_format: Some(wgpu::TextureFormat::Bc1RgbaUnorm),
        ..settings
    });
    let error = engine.render_to(&output).unwrap_err();
    assert!(matches!(error, RenderError::InvalidTarget(_)));
    let refused = engine.renderer().attachment_pool_report();
    assert_eq!(refused.action, AttachmentAction::Rejected);
    assert_eq!(refused.active_bytes, original.active_bytes);
    assert_eq!(refused.generation, original.generation);
    assert_eq!(refused.allocations, original.allocations);

    engine.renderer_mut().set_settings(settings);
    assert_eq!(expected.pixels, draw(&mut engine, &output).pixels);
    let recovered = engine.renderer().attachment_pool_report();
    assert_eq!(recovered.action, AttachmentAction::Active);
    assert_eq!(recovered.generation, original.generation);
}
