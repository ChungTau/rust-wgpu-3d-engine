//! The whole host on this machine's GPU: a window-less `CAMetalLayer`, the real render thread,
//! wgpu on Metal and the observed command queue. One test function, in order, because the host is
//! process-wide and this thread becomes its UI thread.
//!
//! A window-less layer on macOS is not an iPhone: nothing here is evidence of what iOS does when
//! an app resigns or enters the background. It checks that the pieces work together on a real
//! Metal device, and that the observer sees every command buffer wgpu makes.
#![cfg(target_vendor = "apple")]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use engine_ios::painters::TrianglePainter;
use engine_ios::{
    app_phase, close, configure, destroy, detach, diagnostics, memory_warning, now,
    register_painter, request_frame, set_render_mode, simulate_device_loss, status, tick,
    CloseReason, Destroyed, Diagnostics, HostConfig, Nanos, PaintError, PaintTarget, Painter,
    PainterId, Phase, RenderMode, State, Status, Ticked, UploadSink, View,
};
use objc2::msg_send;
use objc2::rc::Retained;
use objc2_quartz_core::CAMetalLayer;

const SETTLE_NS: u64 = 50_000_000;
const TICK: Duration = Duration::from_millis(16);
/// How long any one step may take.
const BOUND: Duration = Duration::from_secs(10);

/// What the counting painter saw.
#[derive(Default)]
struct Counts {
    ready: AtomicU64,
    encoded: AtomicU64,
    uploaded: AtomicU64,
    dropped: AtomicU64,
    trimmed: AtomicU64,
}

/// The built-in triangle, counted.
struct Counting {
    inner: TrianglePainter,
    counts: Arc<Counts>,
}

impl Painter for Counting {
    fn device_ready(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        self.counts.ready.fetch_add(1, Ordering::Relaxed);
        self.inner.device_ready(device, format);
    }

    fn device_lost(&mut self) {
        self.inner.device_lost();
    }

    fn wants_frame(&mut self) -> bool {
        self.inner.wants_frame()
    }

    fn encode(
        &mut self,
        device: &wgpu::Device,
        target: &PaintTarget<'_>,
    ) -> Result<wgpu::CommandBuffer, PaintError> {
        self.counts.encoded.fetch_add(1, Ordering::Relaxed);
        self.inner.encode(device, target)
    }

    fn upload(&mut self, sink: &UploadSink<'_>) {
        self.counts.uploaded.fetch_add(1, Ordering::Relaxed);
        self.inner.upload(sink);
    }

    fn frame_dropped(&mut self) {
        self.counts.dropped.fetch_add(1, Ordering::Relaxed);
        self.inner.frame_dropped();
    }

    fn trim(&mut self) {
        self.counts.trimmed.fetch_add(1, Ordering::Relaxed);
        self.inner.trim();
    }
}

/// The UI thread's side of a host application.
struct App {
    layer: Retained<CAMetalLayer>,
    size: (u32, u32),
    painter: PainterId,
    counts: Arc<Counts>,
    ticks: u64,
}

impl App {
    fn retains(&self) -> usize {
        // SAFETY: a method of NSObject, with its type, on a live object.
        unsafe { msg_send![&*self.layer, retainCount] }
    }

    /// One display-link tick.
    fn tick(&mut self) -> Ticked {
        let view = View {
            in_window: true,
            hidden: false,
            size: self.size,
        };
        let layer = Retained::as_ptr(&self.layer).cast_mut().cast();
        self.ticks += 1;
        // SAFETY: the layer is alive across the call; this struct holds it.
        unsafe { tick(layer, view, 2.0, self.painter, now()) }
    }

    /// Ticks until `done` holds, at most for the bound. Panics with what it saw otherwise.
    fn until(&mut self, what: &str, mut done: impl FnMut(&Status) -> bool) -> Status {
        let start = Instant::now();
        loop {
            let ticked = self.tick();
            let status = status();
            if done(&status) {
                return status;
            }
            assert!(
                start.elapsed() < BOUND,
                "{what}: not within {BOUND:?}: {ticked:?} {status:?} {:?}",
                diagnostics()
            );
            std::thread::sleep(TICK);
        }
    }

    /// Ticks `count` times, without a condition.
    fn idle(&mut self, count: u32) {
        for _ in 0..count {
            self.tick();
            std::thread::sleep(TICK);
        }
    }

    fn diagnostics(&self) -> Diagnostics {
        diagnostics().expect("published")
    }
}

fn summary(label: &str, d: &Diagnostics) {
    let l = &d.ledger;
    println!(
        "[{label}] halt={:?} acknowledged={} closed_out={} epochs_closed_out={} in_flight={} \
         refused={} device_losses={} dropped={} dropped_with_error={} retained={} | ledger: \
         devices={} created={} committed={} scheduled={} completed={} errored={} \
         commits_after_close={} commits_outside_sections={} created_after_close={} \
         frames_dropped={} unseen={} forwarded={} handlers_after_let_go={} handler_failures={} \
         listed={} missing={:?}",
        d.halt,
        d.acknowledged,
        d.closed_out,
        d.epochs_closed_out,
        d.frames_in_flight,
        d.admissions_refused,
        d.device_losses,
        d.generations_dropped,
        d.generations_dropped_with_error,
        d.generations_retained,
        l.devices,
        l.created,
        l.committed,
        l.scheduled,
        l.completed,
        l.errored,
        l.commits_after_close,
        l.commits_outside_sections,
        l.created_after_close,
        l.frames_dropped,
        l.unseen,
        l.forwarded,
        l.handlers_after_let_go,
        l.handler_failures,
        l.listed,
        l.missing,
    );
    if let Some(e) = &d.last_closed {
        println!(
            "[{label}] last closed epoch {} (generation {:?}, {:?}): in flight at close {}, \
             committed {}, after close {}, finished {}, close -> all finished {:?} ns",
            e.epoch,
            e.generation,
            e.reason,
            e.in_flight_at_close,
            e.committed,
            e.committed_after_close,
            e.finished,
            e.close_to_all_finished_ns(),
        );
    }
}

#[test]
fn the_host_runs_on_metal_through_its_whole_lifecycle() {
    let config = HostConfig {
        settle_ns: SETTLE_NS,
        render_mode: RenderMode::Continuous,
        finish_timeout_ns: None,
    };
    assert!(configure(config));
    app_phase(Phase::Active);
    let counts = Arc::new(Counts::default());
    let painter = register_painter(Box::new(Counting {
        inner: TrianglePainter::new(false),
        counts: Arc::clone(&counts),
    }));
    let mut app = App {
        layer: CAMetalLayer::new(),
        size: (256, 256),
        painter,
        counts,
        ticks: 0,
    };
    let initial_retains = app.retains();

    // 1-2. Opening, and ten frames.
    let first = app.until("ten frames", |s| s.presented >= 10);
    let handle = first.handle;
    assert_ne!(handle, 0);
    assert_eq!(first.state, State::Running);
    assert_eq!(app.counts.ready.load(Ordering::Relaxed), 1);
    assert!(
        app.retains() > initial_retains,
        "the host retains the layer"
    );
    println!("ten frames after {} ticks", app.ticks);
    summary("running", &app.diagnostics());

    // 3. A resize: reconfigured once the generation's work finished.
    app.size = (320, 200);
    let before = status().presented;
    let resized = app.until("resize", |s| {
        s.state == State::Running && s.presented >= before + 3
    });
    assert_eq!(resized.handle, handle);

    // 4. Resigning, then the background: nothing is committed after the close.
    close(CloseReason::Resign);
    app_phase(Phase::Inactive);
    close(CloseReason::Background);
    app_phase(Phase::Background);
    let closed_at = now();
    let closed = app.until("closed out", |s| {
        let d = diagnostics().unwrap();
        let epoch = d.last_closed.map_or(0, |e| e.epoch);
        epoch > 0 && d.acknowledged == epoch && d.closed_out == epoch && s.presented > 0
    });
    let background = app.diagnostics();
    app.idle(10);
    let still = app.diagnostics();
    summary("background", &still);
    assert_eq!(still.ledger.commits_after_close, 0);
    assert_eq!(still.ledger.committed, background.ledger.committed);
    assert_eq!(still.ledger.created, background.ledger.created);
    assert_eq!(status().presented, closed.presented);
    let epoch = still.last_closed.expect("a closed epoch");
    assert_eq!(epoch.committed_after_close, 0);
    assert!(epoch.closed_out_at.is_some());

    // 5. Active again: frames resume only after the settle interval.
    app_phase(Phase::Inactive);
    app_phase(Phase::Active);
    let activated = now();
    let before = status().presented;
    let resumed = app.until("resumed", |s| s.presented > before);
    let first_present = resumed.last_present.expect("presented");
    assert!(
        first_present >= Nanos(activated.get() + SETTLE_NS),
        "a frame {} ns after activation",
        first_present.get() - activated.get()
    );
    assert!(activated > closed_at);
    assert_eq!(resumed.handle, handle, "the same generation");

    // 6. On demand: an idle scene commits nothing; a request draws exactly one frame.
    set_render_mode(RenderMode::OnDemand);
    app.idle(15);
    let idle_from = (status().presented, app.diagnostics().ledger.committed);
    app.idle(20);
    let idle_to = (status().presented, app.diagnostics().ledger.committed);
    assert_eq!(idle_to, idle_from, "an idle scene commits nothing");
    request_frame();
    app.until("requested", |s| s.presented > idle_from.0);
    app.idle(15);
    assert_eq!(status().presented, idle_from.0 + 1, "exactly one frame");

    // 7. A memory warning: the painter trims and one frame follows.
    let presented = status().presented;
    memory_warning();
    app.until("trimmed", |s| s.presented > presented);
    app.idle(10);
    assert_eq!(app.counts.trimmed.load(Ordering::Relaxed), 1);
    assert_eq!(status().presented, presented + 1);

    // 8. Detach: dropped once its work finished, then retired; the retain is given back.
    detach(handle);
    let dropped = app.until("dropped", |s| s.state.is_dropped());
    assert_eq!(dropped.state, State::Dropped);
    assert_eq!(destroy(handle), Destroyed::Retired);
    assert_eq!(destroy(handle), Destroyed::Refused, "stale");
    assert_eq!(
        app.retains(),
        initial_retains,
        "the layer's retains are back"
    );

    // 9. The same layer again: a new generation, the same device and painter.
    set_render_mode(RenderMode::Continuous);
    let before = status().presented;
    let again = app.until("re-attached", |s| s.presented >= before + 5);
    assert!(again.handle > handle);
    assert_eq!(
        app.counts.ready.load(Ordering::Relaxed),
        1,
        "the same device"
    );

    // 10. The observer saw everything.
    let observed = app.diagnostics();
    assert_eq!(observed.ledger.unseen, 0);
    assert_eq!(observed.ledger.forwarded, 0);

    // 10b. A device loss, simulated: marked, destroyed, parked; the host detaches the generation
    // by itself and the next one rebuilds the device, once.
    simulate_device_loss();
    let lost_handle = again.handle;
    let before = status().presented;
    let rebuilt = app.until("rebuilt", |s| {
        s.handle > lost_handle && s.state == State::Running && s.presented >= before + 3
    });
    assert_eq!(app.counts.ready.load(Ordering::Relaxed), 2, "a new device");
    let after_loss = app.diagnostics();
    summary("after loss", &after_loss);
    assert_eq!(after_loss.device_losses, 1);
    assert_eq!(after_loss.ledger.devices, 2);
    assert_eq!(rebuilt.halt, engine_ios::Halt::None);
    let again = rebuilt;

    let end = app.diagnostics();
    assert_eq!(end.ledger.unseen, 0, "buffers made without a record");
    assert_eq!(
        end.ledger.forwarded, 0,
        "selectors forwarded to the real queue"
    );
    assert_eq!(end.ledger.missing, None);
    assert_eq!(end.ledger.commits_outside_sections, 0);
    assert_eq!(end.generations_retained, 0);

    // 11. And the end, cleanly.
    detach(again.handle);
    app.until("dropped again", |s| s.state.is_dropped());
    assert_eq!(destroy(again.handle), Destroyed::Retired);
    assert_eq!(app.retains(), initial_retains);
    let counts = &app.counts;
    println!(
        "painter: ready={} encoded={} uploaded={} dropped={} trimmed={}; ticks={}",
        counts.ready.load(Ordering::Relaxed),
        counts.encoded.load(Ordering::Relaxed),
        counts.uploaded.load(Ordering::Relaxed),
        counts.dropped.load(Ordering::Relaxed),
        counts.trimmed.load(Ordering::Relaxed),
        app.ticks,
    );
    summary("end", &app.diagnostics());
}
