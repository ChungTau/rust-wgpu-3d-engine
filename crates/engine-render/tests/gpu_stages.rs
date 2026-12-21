//! GPU tests of frame stages ([`FrameHooks::stages`]): hooks that record
//! into command buffers of their own, submitted between the frame's others.
//! The stages here clear a texture with wgpu; each clears with its own
//! colour, so the final image shows which stage ran last on which texture.

mod common;

use common::*;
use engine_render::ext::{ColorAttachment, RenderPassDesc};
use engine_render::prelude::*;
use engine_render::{FrameContext, FrameHooks, FrameStage, FrameStages, UploadQueue};

const SIZE: u32 = 32;

const RED: Color = Color::rgb(1.0, 0.0, 0.0);

fn clear_value(stage: FrameStage) -> (wgpu::Color, [u8; 3]) {
    match stage {
        FrameStage::BeforeMainPass => (wgpu::Color::GREEN, [0, 255, 0]),
        FrameStage::AfterMainPass => (wgpu::Color::BLUE, [0, 0, 255]),
        FrameStage::AfterFrame => (wgpu::Color::WHITE, [255, 255, 255]),
    }
}

/// Clears the scene colour (or, after the frame, the output) in each stage.
#[derive(Default)]
struct Clears {
    stages: FrameStages,
    stage_queries: usize,
    fail: Option<FrameStage>,
    calls: Vec<FrameStage>,
    after_main_pass: u32,
}

impl FrameHooks for Clears {
    fn stages(&mut self) -> FrameStages {
        self.stage_queries += 1;
        self.stages
    }

    fn after_main_pass(&mut self, _ctx: &mut FrameContext<'_>) {
        self.after_main_pass += 1;
    }

    fn encode_stage(
        &mut self,
        stage: FrameStage,
        ctx: &mut FrameContext<'_>,
    ) -> Result<(), String> {
        self.calls.push(stage);
        if self.fail == Some(stage) {
            return Err("failed on purpose".into());
        }
        let view = match stage {
            FrameStage::AfterFrame => ctx.output_view,
            _ => ctx.scene_color,
        };
        let pass = ctx.encoder.render_pass(&RenderPassDesc {
            label: Some("stage clear"),
            color: &[Some(ColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear_value(stage).0),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil: None,
        });
        assert!(pass.is_recording());
        drop(pass);
        Ok(())
    }
}

fn engine_with_stages(stages: FrameStages) -> Option<Engine> {
    let mut engine = engine(SIZE, SIZE)?;
    engine.scene_mut().set_clear_color(RED);
    engine.set_hooks(Box::new(Clears {
        stages,
        ..Clears::default()
    }));
    Some(engine)
}

fn only(stage: FrameStage) -> FrameStages {
    FrameStages::NONE.with(stage)
}

#[test]
fn before_the_main_pass_is_cleared_again_by_it() {
    let Some(mut engine) = engine_with_stages(only(FrameStage::BeforeMainPass)) else {
        return;
    };
    let image = render(&mut engine);
    assert_px(&image, SIZE / 2, SIZE / 2, [255, 0, 0], 1);
    let hooks = engine.hooks::<Clears>().unwrap();
    assert_eq!(hooks.calls, [FrameStage::BeforeMainPass]);
}

#[test]
fn after_the_main_pass_runs_after_it() {
    let Some(mut engine) = engine_with_stages(only(FrameStage::AfterMainPass)) else {
        return;
    };
    let image = render(&mut engine);
    assert_px(&image, 3, 3, clear_value(FrameStage::AfterMainPass).1, 1);
}

#[test]
fn every_stage_runs_once_in_frame_order() {
    let Some(mut engine) = engine_with_stages(FrameStages::ALL) else {
        return;
    };
    engine.renderer_mut().set_frame_diagnostics_enabled(true);
    let image = render(&mut engine);
    let diagnostics = engine.renderer().frame_diagnostics().unwrap();
    assert!(diagnostics.has_custom_hooks);
    assert_eq!(diagnostics.passes().len(), 1);
    assert_eq!(
        diagnostics.passes()[0].kind,
        engine_render::FramePass::Forward
    );
    // The last stage wins: it writes the output after everything else.
    assert_px(&image, 3, 3, clear_value(FrameStage::AfterFrame).1, 1);
    let hooks = engine.hooks::<Clears>().unwrap();
    assert_eq!(hooks.calls, FrameStage::ALL);
    assert_eq!(hooks.stage_queries, 1);
    assert_eq!(hooks.after_main_pass, 1);
}

#[test]
fn a_failing_stage_fails_the_frame_and_the_next_one_draws() {
    let Some(mut engine) = engine_with_stages(FrameStages::ALL) else {
        return;
    };
    engine.hooks_mut::<Clears>().unwrap().fail = Some(FrameStage::AfterMainPass);
    let (w, h) = engine.size();
    let failed = engine.render_to_image(w, h);
    assert!(
        matches!(failed, Err(RenderError::Hook(ref message)) if message.contains("on purpose")),
        "{failed:?}"
    );
    let hooks = engine.hooks_mut::<Clears>().unwrap();
    // The frame stopped at the failing stage.
    assert_eq!(
        hooks.calls,
        [FrameStage::BeforeMainPass, FrameStage::AfterMainPass]
    );
    hooks.fail = None;
    hooks.stages = only(FrameStage::AfterMainPass);
    let image = render(&mut engine);
    assert_px(&image, 3, 3, clear_value(FrameStage::AfterMainPass).1, 1);
}

#[test]
fn a_frame_is_one_buffer_plus_two_per_stage_and_encode_refuses_stages() {
    let Some(context) = context() else {
        return;
    };
    let device = context.device();
    let target =
        OffscreenTarget::new(device, SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm).expect("target");
    let mut renderer = Renderer::new(device, RenderSettings::default());
    let mut scene = Scene::new();
    scene.set_clear_color(RED);
    let mut uploads = UploadQueue::new();
    let cases = [
        (FrameStages::NONE, 1),
        (only(FrameStage::BeforeMainPass), 3),
        (only(FrameStage::AfterMainPass), 3),
        (only(FrameStage::AfterFrame), 2),
        (FrameStages::ALL, 6),
    ];
    for (stages, expected) in cases {
        let mut hooks = Clears {
            stages,
            ..Clears::default()
        };
        let frame = renderer
            .encode_frame(
                device,
                &mut scene,
                &target.frame_target(),
                &mut hooks,
                &mut uploads,
            )
            .expect("encode_frame");
        assert_eq!(frame.commands.len(), expected, "{stages:?}");
        uploads.flush(context.queue());
        context.queue().submit(frame.commands);
    }
    let mut hooks = Clears {
        stages: only(FrameStage::AfterMainPass),
        ..Clears::default()
    };
    let refused = renderer.encode(
        device,
        &mut scene,
        &target.frame_target(),
        &mut hooks,
        &mut uploads,
    );
    assert!(matches!(refused, Err(RenderError::Hook(_))), "{refused:?}");
    assert!(hooks.calls.is_empty(), "nothing ran");
    assert_eq!(hooks.stage_queries, 1);
    uploads.discard();

    hooks.stages = FrameStages::NONE;
    let frame = renderer
        .encode(
            device,
            &mut scene,
            &target.frame_target(),
            &mut hooks,
            &mut uploads,
        )
        .expect("single command after discarded staged encode");
    assert_eq!(hooks.stage_queries, 2);
    uploads.flush(context.queue());
    context.queue().submit([frame.commands]);
    let image = target
        .read_pixels(device, context.queue())
        .expect("readback");
    assert_px(&image, SIZE / 2, SIZE / 2, [255, 0, 0], 1);
}
