use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Instant;

use engine_ios::{
    destroy, detach, diagnostics, now, register_painter, status, tick, unregister_painter, wake,
    Destroyed, Halt, PaintError, PaintFrame, Painter, PainterId, ScenePainter, UploadSink, View,
};
use engine_render::ext;
use engine_render::streaming::session::SessionStats;
use engine_render::streaming::texture::{TextureLimits, TextureStats};
use engine_render::streaming::{Budget, SourceId};
use objc2::rc::Retained;
use objc2_quartz_core::CAMetalLayer;

use super::capture::Captures;
use super::{ASSET, BOUND, SIDE};

#[derive(Default)]
struct Probe {
    session: Mutex<Option<SessionStats>>,
    service_calls: AtomicU64,
    physical_device: AtomicU64,
    dropped: AtomicBool,
}

struct Hold {
    entered: Sender<(SessionStats, TextureStats)>,
    release: Arc<(Mutex<bool>, Condvar)>,
}

impl Hold {
    fn pause(self, painter: &ScenePainter) {
        if self
            .entered
            .send((
                painter.streaming_stats().unwrap(),
                painter.texture_stats().unwrap(),
            ))
            .is_ok()
        {
            // Preserve the render thread's park token for the real host and worker wake.
            let (released, changed) = &*self.release;
            let (state, _) = changed
                .wait_timeout_while(released.lock().unwrap(), BOUND, |released| !*released)
                .unwrap();
            assert!(*state, "the test must release the held host section");
        }
    }
}

pub(super) struct Gate {
    pub(super) entered: Receiver<(SessionStats, TextureStats)>,
    release: Arc<(Mutex<bool>, Condvar)>,
}

impl Gate {
    pub(super) fn release(&self) {
        let (released, changed) = &*self.release;
        *released.lock().unwrap() = true;
        changed.notify_one();
    }
}

enum Action {
    Enable(SourceId),
    Load(SourceId),
    Unload(SourceId),
    ReplaceBudget(Budget),
    DeferredLimit(u64),
    HoldStaged {
        after: u64,
        hold: Hold,
    },
    HoldUpload {
        before: Hold,
        after: Hold,
        armed: Sender<()>,
    },
}

struct Controls {
    painter: ScenePainter,
    actions: Receiver<Action>,
    probe: Arc<Probe>,
    captures: Captures,
    replacement: Option<Budget>,
    hold_encode: Option<(u64, Hold)>,
    hold_upload: Option<(Hold, Hold)>,
}

impl Drop for Controls {
    fn drop(&mut self) {
        self.probe.dropped.store(true, Ordering::Release);
    }
}

impl Painter for Controls {
    fn device_ready(&mut self, gpu: ext::Gpu<'_>, format: wgpu::TextureFormat) {
        self.probe
            .physical_device
            .store(gpu.generation(), Ordering::Release);
        self.painter.device_ready(gpu, format);
        if let Some(budget) = self.replacement.take() {
            self.painter.replace_streaming_device(budget).unwrap();
        }
    }

    fn device_lost(&mut self) {
        self.painter.device_lost();
        self.captures.lock().unwrap().take();
    }

    fn wants_frame(&mut self) -> bool {
        self.painter.wants_frame()
    }

    fn encode(&mut self, frame: &mut PaintFrame<'_>) -> Result<(), PaintError> {
        self.painter.encode(frame)?;
        if self
            .hold_encode
            .as_ref()
            .is_some_and(|(after, _)| self.painter.texture_stats().unwrap().staged_bytes > *after)
        {
            self.hold_encode.take().unwrap().1.pause(&self.painter);
        }
        Ok(())
    }

    fn upload(&mut self, sink: &UploadSink<'_>) {
        if let Some((before, after)) = self.hold_upload.take() {
            before.pause(&self.painter);
            self.painter.upload(sink);
            after.pause(&self.painter);
        } else {
            self.painter.upload(sink);
        }
    }

    fn frame_dropped(&mut self) {
        self.painter.frame_dropped();
        self.captures.lock().unwrap().take();
    }

    fn device_error(&mut self, message: &str) {
        eprintln!("Metal cooked texture test device error: {message}");
        self.painter.device_error(message);
    }

    fn service(&mut self) -> bool {
        while let Ok(action) = self.actions.try_recv() {
            match action {
                Action::Enable(source) => {
                    self.painter
                        .enable_cooked(TextureLimits::default())
                        .unwrap();
                    self.painter.load_cooked(source, ASSET).unwrap();
                }
                Action::Load(source) => self.painter.load_cooked(source, ASSET).unwrap(),
                Action::Unload(source) => assert!(self.painter.unload_cooked(source, ASSET)),
                Action::ReplaceBudget(budget) => self.replacement = Some(budget),
                Action::DeferredLimit(bytes) => self.painter.set_deferred_limit(bytes),
                Action::HoldStaged { after, hold } => self.hold_encode = Some((after, hold)),
                Action::HoldUpload {
                    before,
                    after,
                    armed,
                } => {
                    self.hold_upload = Some((before, after));
                    let _ = armed.send(());
                }
            }
        }
        let more = self.painter.service();
        *self.probe.session.lock().unwrap() = self.painter.streaming_stats();
        self.probe.service_calls.fetch_add(1, Ordering::Release);
        more
    }
}

pub(super) struct App {
    layer: Retained<CAMetalLayer>,
    painter: PainterId,
    actions: Sender<Action>,
    probe: Arc<Probe>,
    captures: Captures,
}

impl App {
    pub(super) fn new(painter: ScenePainter, captures: Captures) -> Self {
        let (actions, inbox) = mpsc::channel();
        let probe = Arc::new(Probe::default());
        let painter = register_painter(Box::new(Controls {
            painter,
            actions: inbox,
            probe: probe.clone(),
            captures: captures.clone(),
            replacement: None,
            hold_encode: None,
            hold_upload: None,
        }));
        Self {
            layer: CAMetalLayer::new(),
            painter,
            actions,
            probe,
            captures,
        }
    }

    pub(super) fn show(&self) {
        self.tick(false, (SIDE, SIDE));
    }

    pub(super) fn tick(&self, hidden: bool, size: (u32, u32)) {
        let view = View {
            in_window: true,
            hidden,
            size,
        };
        // SAFETY: App retains the layer through all ticks and generation teardown.
        unsafe {
            tick(
                Retained::as_ptr(&self.layer).cast_mut().cast(),
                view,
                1.0,
                self.painter,
                now(),
            )
        };
    }

    fn send(&self, action: Action) {
        self.actions.send(action).unwrap();
        wake();
    }

    pub(super) fn enable(&self, source: SourceId) {
        self.send(Action::Enable(source));
    }

    pub(super) fn load(&self, source: SourceId) {
        self.send(Action::Load(source));
    }

    pub(super) fn unload(&self, source: SourceId) {
        self.send(Action::Unload(source));
    }

    pub(super) fn replace_budget(&self, budget: Budget) {
        self.send(Action::ReplaceBudget(budget));
    }

    pub(super) fn set_deferred_limit(&self, bytes: u64) {
        self.send(Action::DeferredLimit(bytes));
    }

    pub(super) fn hold_staged(&self, after: u64) -> Gate {
        let (hold, gate) = hold_pair();
        self.send(Action::HoldStaged { after, hold });
        gate
    }

    pub(super) fn hold_upload(&self) -> (Gate, Gate) {
        let (before, preflush) = hold_pair();
        let (after, postflush) = hold_pair();
        let (armed, confirmed) = mpsc::channel();
        self.send(Action::HoldUpload {
            before,
            after,
            armed,
        });
        // A request posted before service arms the holds may be taken by
        // a render pass that already drained the painter's actions.
        confirmed
            .recv_timeout(BOUND)
            .expect("render thread must arm the upload holds");
        (preflush, postflush)
    }

    pub(super) fn session(&self) -> Option<SessionStats> {
        *self.probe.session.lock().unwrap()
    }

    pub(super) fn device_generation(&self) -> u64 {
        self.probe.physical_device.load(Ordering::Acquire)
    }

    pub(super) fn services(&self) -> u64 {
        self.probe.service_calls.load(Ordering::Acquire)
    }

    pub(super) fn capture(&self) -> Option<Vec<u8>> {
        if let Ok(capture) = self.captures.try_lock() {
            return capture.as_ref()?.completed_pixels();
        }
        None
    }

    pub(super) fn retire(&self) {
        let handle = status().handle;
        assert_ne!(handle, 0);
        detach(handle);
        wait("surface retirement", || {
            destroy(handle) == Destroyed::Retired
        });
    }

    pub(super) fn unregister(&self) {
        unregister_painter(self.painter);
    }

    pub(super) fn is_dropped(&self) -> bool {
        self.probe.dropped.load(Ordering::Acquire)
    }
}

fn hold_pair() -> (Hold, Gate) {
    let (entered, reached) = mpsc::channel();
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    (
        Hold {
            entered,
            release: release.clone(),
        },
        Gate {
            entered: reached,
            release,
        },
    )
}

#[track_caller]
pub(super) fn wait(label: &str, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        let state = status();
        assert!(
            state.halt == Halt::None && start.elapsed() < BOUND,
            "{label}: {state:?} {:?}",
            diagnostics()
        );
        // Waits observe the independent render thread. They never drive its work.
        thread::sleep(std::time::Duration::from_millis(2));
    }
}
