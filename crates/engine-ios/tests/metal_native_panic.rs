//! A native Metal stage that panics with an encoder open, through the whole host on this
//! machine's GPU: the encoder is ended while the panic unwinds (Metal never sees an active
//! encoder released, which its validation layer turns into an abort), the render thread catches
//! the panic, and the host is poisoned for good, as for any painter panic.
//!
//! A file of its own, so a process of its own: the host is process-wide and stays poisoned. The
//! test runs itself again in a child process with Metal's API validation turned on
//! (`MTL_DEBUG_LAYER`, which Metal reads when the process starts), and that child does the work:
//! an encoder released while still encoding would abort it.
#![cfg(all(target_vendor = "apple", feature = "experimental-metal"))]

use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use engine_ios::{
    app_phase, configure, now, register_painter, status, tick, Halt, HostConfig, NativeDevice,
    NativeMetal, NativeMetalHooks, NativePass, Phase, RenderMode, ScenePainter, ScenePainterConfig,
    View,
};
use engine_render::{FrameStage, FrameStages};
use objc2::rc::Retained;
use objc2_metal::{MTLLoadAction, MTLRenderPassDescriptor, MTLStoreAction};
use objc2_quartz_core::CAMetalLayer;

/// How long the host may take to reach the panic.
const BOUND: Duration = Duration::from_secs(10);
const TICK: Duration = Duration::from_millis(16);
/// Set in the child process: it does the work.
const CHILD: &str = "W3D_NATIVE_PANIC_CHILD";
const NAME: &str = "a_panicking_native_stage_ends_its_encoder_and_poisons_the_host";

#[derive(Default)]
struct Seen {
    encoded: AtomicU64,
    opened: AtomicU64,
}

/// Opens a render encoder on the scene colour after the main pass, then panics.
struct Panicking {
    seen: Arc<Seen>,
}

// SAFETY: it encodes only into the encoders it is given and keeps nothing.
unsafe impl NativeMetal for Panicking {
    fn stages(&mut self) -> FrameStages {
        FrameStages::NONE.with(FrameStage::AfterMainPass)
    }

    fn device_ready(&mut self, _: &NativeDevice<'_>) {}

    fn device_lost(&mut self) {}

    fn encode(&mut self, _: FrameStage, pass: &mut NativePass<'_>) -> Result<(), String> {
        self.seen.encoded.fetch_add(1, Ordering::Relaxed);
        let descriptor = MTLRenderPassDescriptor::new();
        // SAFETY: index 0 is a colour attachment of every render pass descriptor.
        let attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        attachment.setTexture(Some(pass.scene_color()));
        attachment.setLoadAction(MTLLoadAction::Load);
        attachment.setStoreAction(MTLStoreAction::Store);
        if pass.render(&descriptor).is_some() {
            self.seen.opened.fetch_add(1, Ordering::Relaxed);
        }
        panic!("a native stage panicked on purpose with its encoder open");
    }
}

fn tick_once(layer: &Retained<CAMetalLayer>, painter: engine_ios::PainterId) {
    let view = View {
        in_window: true,
        hidden: false,
        size: (64, 64),
    };
    let pointer = Retained::as_ptr(layer).cast_mut().cast();
    // SAFETY: the layer is alive across the call; the caller holds it.
    unsafe { tick(pointer, view, 1.0, painter, now()) };
}

/// The child's work.
fn poison_the_host() {
    assert!(configure(HostConfig {
        settle_ns: 0,
        render_mode: RenderMode::Continuous,
        finish_timeout_ns: None,
        immediate_size: 0,
    }));
    app_phase(Phase::Active);
    let seen = Arc::new(Seen::default());
    let (painter, mut client) = ScenePainter::new(ScenePainterConfig::default());
    client.set_frame_hooks(Some(Box::new(NativeMetalHooks::new(Panicking {
        seen: Arc::clone(&seen),
    }))));
    let painter = register_painter(Box::new(painter));
    let layer = CAMetalLayer::new();
    let start = Instant::now();
    while status().halt != Halt::Poisoned {
        assert!(
            start.elapsed() < BOUND,
            "not poisoned within {BOUND:?}: {:?}",
            status()
        );
        tick_once(&layer, painter);
        std::thread::sleep(TICK);
    }
    assert_eq!(seen.encoded.load(Ordering::Relaxed), 1, "one stage ran");
    assert_eq!(
        seen.opened.load(Ordering::Relaxed),
        1,
        "with its encoder open"
    );
    // The poisoned host stays as it is: no more stages, nothing presented, no abort.
    let presented = status().presented;
    for _ in 0..10 {
        tick_once(&layer, painter);
        std::thread::sleep(TICK);
    }
    let after = status();
    assert_eq!(after.halt, Halt::Poisoned);
    assert_eq!(after.presented, presented);
    assert_eq!(seen.encoded.load(Ordering::Relaxed), 1);
    // The client lived until here, so the scene (and its hooks) stayed the painter's throughout.
    drop(client);
    println!("poisoned after the panic; the process is still alive");
}

#[test]
fn a_panicking_native_stage_ends_its_encoder_and_poisons_the_host() {
    if std::env::var_os(CHILD).is_some() {
        poison_the_host();
        return;
    }
    let exe = std::env::current_exe().expect("the test binary");
    let output = Command::new(exe)
        .args([NAME, "--exact", "--nocapture", "--test-threads", "1"])
        .env(CHILD, "1")
        .env("MTL_DEBUG_LAYER", "1")
        .output()
        .expect("the child runs");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    println!("{stdout}");
    eprintln!("{stderr}");
    assert!(
        output.status.success(),
        "the child failed ({:?}): an abort here is Metal's validation finding an encoder that was \
         never ended",
        output.status
    );
    assert!(stdout.contains("the process is still alive"), "{stdout}");
    assert!(stderr.contains("panicked on purpose"), "{stderr}");
}
