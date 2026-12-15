//! Native Metal stages ([`NativeMetal`] through [`NativeMetalHooks`]) on this machine's GPU,
//! through `engine-render`'s headless engine: what native encoders record reaches the image, in
//! frame order, and a failing stage fails the frame. The host's side (the observer, the ledger
//! and the gate) is tested with the same hooks in `metal_lifecycle.rs`; a panicking stage, in
//! `metal_native_panic.rs`.
#![cfg(target_vendor = "apple")]

use std::process::Command;
use std::sync::{Arc, Mutex};

use engine_core::Color;
use engine_ios::{NativeDevice, NativeMetal, NativeMetalCaps, NativeMetalHooks, NativePass};
use engine_render::{
    Engine, EngineConfig, FrameStage, FrameStages, GpuConfig, RenderError, RenderMode,
};
use objc2_metal::{
    MTLClearColor, MTLLoadAction, MTLPixelFormat, MTLRenderPassDescriptor, MTLStoreAction,
};

const SIZE: u32 = 32;

/// What the native work saw.
#[derive(Debug, Default)]
struct Seen {
    ready: Vec<(NativeMetalCaps, MTLPixelFormat)>,
    stages: Vec<FrameStage>,
    frame_indices: Vec<u64>,
}

/// Clears the scene colour after the main pass with a native render pass; opens an empty compute
/// encoder before it and an empty blit encoder at the end of the frame.
struct Native {
    stages: FrameStages,
    clear: MTLClearColor,
    fail: bool,
    seen: Arc<Mutex<Seen>>,
}

// SAFETY: it encodes only into the encoders it is given and keeps nothing.
unsafe impl NativeMetal for Native {
    fn stages(&mut self) -> FrameStages {
        self.stages
    }

    fn device_ready(&mut self, device: &NativeDevice<'_>) {
        let mut seen = self.seen.lock().unwrap();
        seen.ready.push((device.caps, device.scene_color_format));
    }

    fn device_lost(&mut self) {}

    fn encode(&mut self, stage: FrameStage, pass: &mut NativePass<'_>) -> Result<(), String> {
        {
            let mut seen = self.seen.lock().unwrap();
            seen.stages.push(stage);
            seen.frame_indices.push(pass.info().frame_index);
        }
        if self.fail {
            return Err("failed on purpose".into());
        }
        match stage {
            FrameStage::BeforeMainPass => {
                pass.compute().ok_or("no compute encoder")?;
            }
            FrameStage::AfterMainPass => {
                let descriptor = MTLRenderPassDescriptor::new();
                let attachment =
                    unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
                attachment.setTexture(Some(pass.scene_color()));
                attachment.setLoadAction(MTLLoadAction::Clear);
                attachment.setClearColor(self.clear);
                attachment.setStoreAction(MTLStoreAction::Store);
                pass.render(&descriptor).ok_or("no render encoder")?;
                // A second encoder ends the first.
                pass.blit().ok_or("no blit encoder")?;
            }
            FrameStage::AfterFrame => {
                pass.blit().ok_or("no blit encoder")?;
            }
        }
        Ok(())
    }
}

fn engine(stages: FrameStages, fail: bool) -> (Engine, Arc<Mutex<Seen>>) {
    let config = EngineConfig {
        mode: RenderMode::OnDemand,
        headless_size: (SIZE, SIZE),
        ..EngineConfig::default()
    };
    let mut engine = Engine::new_headless(&GpuConfig::default(), config).expect("a Metal device");
    engine
        .scene_mut()
        .set_clear_color(Color::rgb(1.0, 0.0, 0.0));
    let seen = Arc::new(Mutex::new(Seen::default()));
    engine.set_hooks(Box::new(NativeMetalHooks::new(Native {
        stages,
        clear: MTLClearColor {
            red: 0.0,
            green: 0.0,
            blue: 1.0,
            alpha: 1.0,
        },
        fail,
        seen: Arc::clone(&seen),
    })));
    (engine, seen)
}

#[test]
fn a_native_render_pass_after_the_main_pass_draws_over_the_scene() {
    let (mut engine, seen) = engine(FrameStages::ALL, false);
    for _ in 0..2 {
        let image = engine.render_to_image(SIZE, SIZE).expect("render");
        for (x, y) in [(0, 0), (SIZE / 2, SIZE / 2), (SIZE - 1, SIZE - 1)] {
            let pixel = image.get_pixel(x, y).unwrap();
            assert_eq!(&pixel[..3], &[0, 0, 255], "({x}, {y})");
        }
    }
    let seen = seen.lock().unwrap();
    assert_eq!(seen.ready.len(), 1, "one device, one format: {seen:?}");
    let (caps, format) = seen.ready[0];
    assert_ne!(format, MTLPixelFormat::Invalid);
    assert!(!caps.simulator);
    println!("native caps: {caps:?}, scene colour format {format:?}");
    let all = FrameStage::ALL;
    assert_eq!(seen.stages, [all, all].concat());
    assert_eq!(seen.frame_indices, [0, 0, 0, 1, 1, 1]);
}

#[test]
fn before_the_main_pass_and_at_the_end_the_scene_is_untouched() {
    let stages = FrameStages::NONE
        .with(FrameStage::BeforeMainPass)
        .with(FrameStage::AfterFrame);
    let (mut engine, seen) = engine(stages, false);
    let image = engine.render_to_image(SIZE, SIZE).expect("render");
    assert_eq!(&image.get_pixel(3, 3).unwrap()[..3], &[255, 0, 0]);
    assert_eq!(
        seen.lock().unwrap().stages,
        [FrameStage::BeforeMainPass, FrameStage::AfterFrame]
    );
}

#[test]
fn a_failing_native_stage_fails_the_frame() {
    let (mut engine, seen) = engine(FrameStages::NONE.with(FrameStage::AfterMainPass), true);
    let failed = engine.render_to_image(SIZE, SIZE);
    assert!(
        matches!(failed, Err(RenderError::Hook(ref message)) if message.contains("on purpose")),
        "{failed:?}"
    );
    assert_eq!(seen.lock().unwrap().stages, [FrameStage::AfterMainPass]);
}

/// Opens a render encoder on the scene colour, then fails the stage with it still open.
struct FailsWithAnOpenEncoder {
    opened: Arc<Mutex<u32>>,
}

// SAFETY: it encodes only into the encoders it is given and keeps nothing.
unsafe impl NativeMetal for FailsWithAnOpenEncoder {
    fn stages(&mut self) -> FrameStages {
        FrameStages::NONE.with(FrameStage::AfterMainPass)
    }

    fn device_ready(&mut self, _: &NativeDevice<'_>) {}

    fn device_lost(&mut self) {}

    fn encode(&mut self, _: FrameStage, pass: &mut NativePass<'_>) -> Result<(), String> {
        let descriptor = MTLRenderPassDescriptor::new();
        // SAFETY: index 0 is a colour attachment of every render pass descriptor.
        let attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        attachment.setTexture(Some(pass.scene_color()));
        attachment.setLoadAction(MTLLoadAction::Load);
        attachment.setStoreAction(MTLStoreAction::Store);
        pass.render(&descriptor).ok_or("no render encoder")?;
        *self.opened.lock().unwrap() += 1;
        Err("failed on purpose with an open encoder".into())
    }
}

/// Set in the child process that [`under_metal_validation`] starts.
const VALIDATED_CHILD: &str = "W3D_METAL_NATIVE_VALIDATED_CHILD";

/// Runs `body` in a child process of this test binary with Metal's API validation on
/// (`MTL_DEBUG_LAYER`, read when the process starts), in which an encoder released while still
/// encoding aborts the process. `name` is the calling test's name.
fn under_metal_validation(name: &str, body: impl FnOnce()) {
    if std::env::var_os(VALIDATED_CHILD).is_some() {
        body();
        return;
    }
    let exe = std::env::current_exe().expect("the test binary");
    let output = Command::new(exe)
        .args([name, "--exact", "--nocapture", "--test-threads", "1"])
        .env(VALIDATED_CHILD, "1")
        .env("MTL_DEBUG_LAYER", "1")
        .output()
        .expect("the child runs");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "under Metal validation ({:?}; an abort is an encoder that was never ended):\n{stdout}\n{stderr}",
        output.status
    );
}

#[test]
fn an_encode_that_fails_with_an_open_encoder_ends_it() {
    under_metal_validation("an_encode_that_fails_with_an_open_encoder_ends_it", || {
        let config = EngineConfig {
            mode: RenderMode::OnDemand,
            headless_size: (SIZE, SIZE),
            ..EngineConfig::default()
        };
        let mut engine =
            Engine::new_headless(&GpuConfig::default(), config).expect("a Metal device");
        let opened = Arc::new(Mutex::new(0));
        engine.set_hooks(Box::new(NativeMetalHooks::new(FailsWithAnOpenEncoder {
            opened: Arc::clone(&opened),
        })));
        let failed = engine.render_to_image(SIZE, SIZE);
        assert!(
            matches!(failed, Err(RenderError::Hook(ref message)) if message.contains("open encoder")),
            "{failed:?}"
        );
        assert_eq!(*opened.lock().unwrap(), 1);
        // The failed frame's command buffers are gone by now: the encoder was ended before them.
        drop(engine);
    });
}
