//! The process-wide host: the functions a host application calls.
//!
//! Every function but [`register_painter`], [`unregister_painter`] and [`now`] belongs to the UI
//! thread: on iOS the main thread, elsewhere the thread that first used the host. On any other
//! thread a call is refused: it returns its failure value and changes nothing. A panic inside a
//! call is contained: the call returns its failure value and the host reports [`Halt::Failed`]
//! from then on.
//!
//! # Locks
//!
//! The UI thread and the render thread share atomics only, with two exceptions. The diagnostics
//! snapshot sits behind a mutex. The render thread only ever holds it to copy a plain value in,
//! never across a wgpu call, and uses `try_lock`, skipping one publication rather than waiting;
//! the UI thread holds it to copy the value out. So neither thread can wait on the other for
//! longer than a copy, and the render thread never waits at all. Atomics alone would need the
//! snapshot split into many words, torn between passes; a copy under a brief lock is consistent.
//!
//! The render thread's end of the painter channel sits behind a mutex too, the "desk". The render
//! thread takes it once, as its first act, to swap its own handle in for the receiver. An
//! unregistration holds it to send the cancellation and wake the render thread, or, before that
//! thread exists, to move the queued mail out and back in. It is never held across a drop, a wgpu
//! call or a wait. The UI thread only waits for the desk long enough to move the queued mail.
use std::cell::RefCell;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::{self, Thread};

use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2::{ClassType, msg_send};
use objc2_quartz_core::CAMetalLayer;

use crate::Painter;
use crate::backend::Wgpu;
use crate::barrier::{BarrierConfig, Diagnostics, Halt, View};
use crate::cadence::{CadenceStatus, CadenceTick};
use crate::gate::{CloseReason, Phase};
use crate::host::{
    self, Destroyed, HostConfig, Layer, Mailbox, Status, TickInput, Ticked, Ui, contain,
};
use crate::observer::Observer;
use crate::painter::{PainterId, PainterMail, Painters, RenderMode, settle};
use crate::render::{Owner, Pause};
use crate::sys;
use crate::time::Nanos;

impl Layer for Retained<CAMetalLayer> {
    fn address(&self) -> *const c_void {
        Retained::as_ptr(self).cast()
    }
}

type Mail = PainterMail<Box<dyn Painter>>;

static MAIL: OnceLock<Mailbox> = OnceLock::new();
/// Where painters are sent, and the render thread's end of it.
struct Channel {
    sender: Sender<Mail>,
    desk: Mutex<Desk>,
    #[cfg(test)]
    unregister_hook: Option<Box<dyn Fn(PainterId, UnregisterPoint) + Send + Sync>>,
}

#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum UnregisterPoint {
    BeforeLock,
    BeforeRequeue,
}

/// The render thread's end of the painter channel.
enum Desk {
    /// No render thread has taken it yet: an unregistration settles the queued mail itself.
    Waiting(Receiver<Mail>),
    /// The render thread took it: an unregistration wakes that thread to receive it.
    Running(Thread),
}

static PAINTERS: OnceLock<Channel> = OnceLock::new();
static NEXT_PAINTER: AtomicU64 = AtomicU64::new(1);
/// Outside iOS: the system id of the thread that first used the host.
#[cfg(not(target_os = "ios"))]
static UI_THREAD: AtomicU64 = AtomicU64::new(0);

fn mail() -> &'static Mailbox {
    MAIL.get_or_init(Mailbox::new)
}

fn painters() -> &'static Channel {
    PAINTERS.get_or_init(Channel::new)
}

impl Channel {
    fn new() -> Self {
        let (sender, receiver) = channel();
        Self {
            sender,
            desk: Mutex::new(Desk::Waiting(receiver)),
            #[cfg(test)]
            unregister_hook: None,
        }
    }

    /// The desk, locked. Only ever held to move mail or a thread handle.
    fn desk(&self) -> MutexGuard<'_, Desk> {
        self.desk.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn take_receiver(&self) -> Option<Receiver<Mail>> {
        let mut desk = self.desk();
        match std::mem::replace(&mut *desk, Desk::Running(thread::current())) {
            Desk::Waiting(receiver) => Some(receiver),
            running @ Desk::Running(_) => {
                *desk = running;
                None
            }
        }
    }

    fn unregister(&self, id: PainterId) {
        #[cfg(test)]
        self.at_unregister(id, UnregisterPoint::BeforeLock);
        let removed = {
            let desk = self.desk();
            // Serialize the send with both the replay of registrations and the handoff to
            // the render thread. A cancellation must never overtake a replayed registration.
            let _ = self.sender.send(PainterMail::Unregister(id));
            match &*desk {
                Desk::Running(thread) => {
                    thread.unpark();
                    Vec::new()
                }
                Desk::Waiting(receiver) => {
                    let (kept, removed) = settle(receiver.try_iter().collect());
                    #[cfg(test)]
                    self.at_unregister(id, UnregisterPoint::BeforeRequeue);
                    for mail in kept {
                        // Cannot fail: the receiver is right here.
                        let _ = self.sender.send(mail);
                    }
                    removed
                }
            }
        };
        // Outside the lock: a painter's destructor may call back into the host or library.
        drop(removed);
    }

    #[cfg(test)]
    fn at_unregister(&self, id: PainterId, point: UnregisterPoint) {
        if let Some(hook) = &self.unregister_hook {
            hook(id, point);
        }
    }
}

thread_local! {
    /// Thread-local, so it is only ever reached from the UI thread. Never dropped: a destructor
    /// at thread exit would release a layer that the render thread may still use.
    static UI: ManuallyDrop<RefCell<Ui<Retained<CAMetalLayer>>>> =
        ManuallyDrop::new(RefCell::new(Ui::new(mail())));
    /// A layer removed from UI may still be releasing off-borrow, where callbacks can reenter.
    static LAYER_RELEASE: RefCell<()> = const { RefCell::new(()) };
}

fn with_layer_release(release: impl FnOnce()) {
    LAYER_RELEASE.with(|state| {
        // A nested release inherits the outer borrow. Unwinding also drops the borrow.
        let _releasing = state.try_borrow_mut();
        release();
    });
}

/// Whether the calling thread is the UI thread: on iOS the main thread, elsewhere the first thread
/// that asked (this function, or any host function but [`register_painter`],
/// [`unregister_painter`] and [`now`]). Cannot panic.
pub fn is_ui_thread() -> bool {
    on_ui_thread()
}

/// Runs `body`, from any thread, and contains a panic: `None` then, and the host reports
/// [`Halt::Failed`] from then on, as after a panic inside a host function. For the entry points of
/// foreign interfaces, which must not let a panic cross them.
pub fn contained<R>(body: impl FnOnce() -> R) -> Option<R> {
    contain(mail(), None, || Some(body()))
}

/// Whether the calling thread is the UI thread. Cannot panic.
fn on_ui_thread() -> bool {
    #[cfg(target_os = "ios")]
    {
        sys::is_main_thread()
    }
    #[cfg(not(target_os = "ios"))]
    {
        host::claims(&UI_THREAD, sys::thread_id())
    }
}

/// Runs `body` on the UI thread's state, if this is the UI thread and the state is not in use
/// (a call from inside a layer's release, for example); otherwise returns `failure`.
fn with_ui<R>(failure: R, body: impl FnOnce(&mut Ui<Retained<CAMetalLayer>>) -> R) -> R {
    if !on_ui_thread() {
        return failure;
    }
    let mail = mail();
    let mut body = Some(body);
    let ran = contain(mail, None, || {
        UI.with(|ui| {
            let mut ui = ui.try_borrow_mut().ok()?;
            body.take().map(|body| body(&mut ui))
        })
    });
    ran.unwrap_or(failure)
}

fn spawn(mail: &'static Mailbox, config: HostConfig, wanted: wgpu::Features) -> Option<Thread> {
    // One render thread per process. The thread takes the receiver itself, so a failed spawn
    // leaves it (and the mail in it) where unregistrations still find it.
    if !matches!(*painters().desk(), Desk::Waiting(_)) {
        return None;
    }
    let spawned = thread::Builder::new()
        .name("w3d-render".to_owned())
        .spawn(move || run(mail, config, wanted));
    // Detached: the thread never ends.
    spawned.ok().map(|handle| handle.thread().clone())
}

fn run(mail: &'static Mailbox, config: HostConfig, wanted: wgpu::Features) -> ! {
    // First: take the painters' receiver, leaving this thread for unregistrations to wake.
    let Some(receiver) = painters().take_receiver() else {
        // Another render thread has the painters; never the case, as only one is started.
        loop {
            thread::park();
        }
    };
    sys::raise_qos();
    let barrier = BarrierConfig {
        finish_timeout_ns: config.finish_timeout_ns,
    };
    // The observer's records belong to this thread.
    let ledger = Observer::new();
    let mut owner = Owner::new(
        mail,
        barrier,
        Wgpu::new_with_textures(config.immediate_size, wanted),
        ledger,
        Painters::new(receiver),
    );
    loop {
        match owner.turn() {
            Pause::UntilWoken => thread::park(),
            Pause::For(duration) => thread::park_timeout(duration),
        }
    }
}

/// The time now on the crate's clock (`CLOCK_UPTIME_RAW`), which [`tick`] expects.
pub fn now() -> Nanos {
    sys::now()
}

/// Configures the host, once per process, before the first tick. False if it was configured
/// already (the first configuration stays) or off the UI thread. On success, starts Metal's
/// compiler service on a helper thread unless `W3D_PREWARM=0`.
pub fn configure(config: HostConfig) -> bool {
    configure_with_textures(config, wgpu::Features::empty())
}

/// Configures the host like [`configure`], with optional cooked texture features.
/// Each device, including a replacement after loss, enables only the requested texture
/// features its adapter offers. The first successful configuration sets the policy.
pub fn configure_with_textures(config: HostConfig, wanted: wgpu::Features) -> bool {
    let started_at = sys::now();
    with_ui(false, |ui| {
        if !ui.configure_with_textures(config, started_at, wanted) {
            return false;
        }
        crate::prewarm::start();
        true
    })
}

/// Records the app's phase: at launch, and on entering the foreground, becoming active, resigning
/// and entering the background. Leaving the active phase closes admission first. Use [`close`] as
/// the first statement of the handlers that must stop GPU work; this may follow it.
pub fn app_phase(phase: Phase) {
    with_ui((), |ui| ui.phase(phase, sys::now()));
}

/// Closes admission: the first statement of the will-resign-active, did-enter-background and
/// view-left-window handlers. Its first effect is one atomic operation that cannot fail; from
/// then on no new GPU work is admitted. Refused off the UI thread.
pub fn close(reason: CloseReason) {
    if !on_ui_thread() {
        return;
    }
    // No mailbox: nothing was ever opened.
    if let Some(mail) = MAIL.get() {
        contain(mail, (), || host::close(mail, reason, sys::now));
        with_ui((), |ui| ui.wake());
    }
}

/// One display-link tick, with the layer of the view that is attached or waits, or null, the
/// view's state, its scale (pixels per point), and the painter to attach a new generation with.
/// Opens an epoch if it may; the first epoch of a generation retains the layer.
///
/// # Safety
///
/// `layer` is null or a live object that the caller keeps alive across the call (a view's
/// layer); it is used only if it is a `CAMetalLayer`.
pub unsafe fn tick(
    layer: *mut c_void,
    view: View,
    scale: f32,
    painter: PainterId,
    now: Nanos,
) -> Ticked {
    // SAFETY: the legacy entry point has the same layer lifetime contract.
    unsafe { tick_common(layer, view, scale, painter, now, None) }.0
}

/// One owner display-link tick with opt-in cadence and relative clock input.
/// Geometry, layer ownership and lifecycle follow [`tick`].
///
/// The host reads its own clock on entry. The paired sample in [`CadenceTick`]
/// belongs to that clock. Invalid timing cannot request an ordinary frame.
/// To switch back to legacy pacing, deliver the next owner tick with [`tick`].
///
/// # Safety
///
/// `layer` follows the same live-or-null contract as [`tick`].
pub unsafe fn tick_timed(
    layer: *mut c_void,
    view: View,
    scale: f32,
    painter: PainterId,
    cadence: CadenceTick,
) -> Ticked {
    // SAFETY: the caller supplied a layer valid for this call.
    unsafe { tick_timed_with_mode(layer, view, scale, painter, cadence) }.0
}

/// A timed tick and the effective render mode when this tick actually applied pacing
/// to the live owner. Callers can use this mode alongside their painter's idle state.
///
/// # Safety
///
/// `layer` follows the same live-or-null contract as [`tick`].
pub unsafe fn tick_timed_with_mode(
    layer: *mut c_void,
    view: View,
    scale: f32,
    painter: PainterId,
    cadence: CadenceTick,
) -> (Ticked, Option<RenderMode>) {
    // SAFETY: the caller supplied a layer valid for this call.
    unsafe { tick_common(layer, view, scale, painter, sys::now(), Some(cadence)) }
}

unsafe fn tick_common(
    layer: *mut c_void,
    view: View,
    scale: f32,
    painter: PainterId,
    now: Nanos,
    cadence: Option<CadenceTick>,
) -> (Ticked, Option<RenderMode>) {
    let refused = Ticked {
        opened: 0,
        refusal: Some(crate::Refusal::Halted),
        handle: 0,
        state: crate::State::Opening,
        halt: Halt::Failed,
        wants_tick: false,
    };
    let (ticked, retired) = with_ui(((refused, None), Vec::new()), |ui| {
        // SAFETY: null, or live across the call by the caller's contract.
        let candidate = unsafe { metal_layer(layer) }.map(|layer| (layer, view));
        // SAFETY: as above; and it is a CAMetalLayer. The retain is the host's from here on.
        let retain = || unsafe { Retained::retain(layer.cast::<CAMetalLayer>()) };
        let config = ui.device_config();
        let start = || config.and_then(|(config, wanted)| spawn(mail(), config, wanted));
        let ticked = if cadence.is_some() {
            ui.tick_input_with_mode(
                TickInput {
                    candidate,
                    scale,
                    painter,
                    now,
                    cadence,
                },
                retain,
                start,
            )
        } else {
            (ui.tick(candidate, scale, painter, now, retain, start), None)
        };
        (ticked, ui.take_retired())
    });
    // Outside the borrow: releasing a layer may call back.
    if !retired.is_empty() {
        with_layer_release(|| drop(retired));
    }
    ticked
}

/// The layer, if it is a `CAMetalLayer`.
///
/// # Safety
///
/// `layer` is null or a live object.
unsafe fn metal_layer(layer: *mut c_void) -> Option<*mut c_void> {
    // SAFETY: null, or a live object by the caller's contract.
    let object = unsafe { layer.cast::<AnyObject>().as_ref() }?;
    // SAFETY: `isKindOfClass:` is an NSObject method with this type, sent to a live object.
    let metal: bool = unsafe { msg_send![object, isKindOfClass: CAMetalLayer::class()] };
    metal.then_some(layer)
}

/// The current generation (0 for none) for callers that must distinguish a missing surface
/// from an unavailable UI borrow. Returns None off the UI thread, during a layer release, or
/// when the UI state is already borrowed.
pub fn current_surface() -> Option<u64> {
    with_ui(None, |ui| {
        LAYER_RELEASE.with(|state| state.try_borrow().ok().map(|_| ui.handle()))
    })
}

/// Owner cadence and process counters. Returns no snapshot off the UI
/// thread or if the UI state is already borrowed.
pub fn cadence_status() -> Option<CadenceStatus> {
    with_ui(None, |ui| Some(ui.cadence_status()))
}

/// The host's status. Off the UI thread, a failure.
pub fn status() -> Status {
    let failed = Status {
        handle: 0,
        state: crate::State::Opening,
        halt: Halt::Failed,
        presented: 0,
        surface_presented: 0,
        last_present: None,
        live: false,
        admitted: false,
        drawable_unavailable: false,
        frame_times: crate::FrameTimes::default(),
        startup: crate::StartupMarks::default(),
    };
    with_ui(failed, |ui| ui.status())
}

/// Closes admission and asks for the generation to be detached, in any phase. Returns at once;
/// the status reports the rest. A stale handle changes nothing.
pub fn detach(handle: u64) {
    if !on_ui_thread() {
        return;
    }
    if let Some(mail) = MAIL.get() {
        // The close first, then the request.
        contain(mail, (), || {
            if handle != 0 && mail.generation() == handle {
                host::close(mail, CloseReason::Detach, sys::now);
            }
        });
    }
    with_ui((), |ui| ui.detach(handle, sys::now()));
}

/// Releases the layer of a detached generation whose surface the render thread dropped, and
/// says how it retired. Refused, with nothing released, before that, for a stale handle, and for
/// a retained generation.
pub fn destroy(handle: u64) -> Destroyed {
    let (destroyed, entry) = with_ui((Destroyed::Refused, None), |ui| ui.destroy(handle));
    // Outside the borrow: releasing a layer may call back.
    if entry.is_some() {
        with_layer_release(|| drop(entry));
    }
    destroyed
}

/// Asks for one frame (in either mode), from whatever painter is attached, whether or not it
/// wants one: a request of the host as a whole, for something the painters cannot see (the
/// application's own state, for example). To have a change of one painter drawn, change it
/// (a [`SceneClient`](crate::SceneClient) command, for example) and [`wake`] the render thread:
/// the painter then asks for its own frame if it is attached, and no other view draws.
pub fn request_frame() {
    with_ui((), |ui| ui.request_frame());
}

/// Wakes the render thread after a change of what a painter draws, made from outside the render
/// thread. Its next pass lets every painter apply what was sent to it ([`Painter::service`]).
///
/// No frame is requested, in either mode. In [`RenderMode::OnDemand`] the attached painter
/// decides ([`Painter::wants_frame`]), so changing a painter that is not attached, or changing
/// nothing, draws nothing. In [`RenderMode::Continuous`] the change is drawn by the next tick's
/// frame, together with every other change made before it: changes between two ticks cost no
/// frame of their own. If no tick comes in time (50 ms after the last one; one and a half tick
/// periods for ticks slower than 30 Hz, so that slow ticks still draw every change), the attached
/// painter is asked as on demand: a change of its painter is drawn even when the ticks have
/// stopped, and one of a painter that is not attached draws nothing.
/// Off the UI thread it does nothing.
pub fn wake() {
    with_ui((), |ui| ui.changed());
}

/// The system is low on memory: every painter trims, on the render thread, and one frame follows.
pub fn memory_warning() {
    with_ui((), |ui| ui.memory_warning());
}

/// Changes when frames are drawn.
pub fn set_render_mode(mode: RenderMode) {
    with_ui((), |ui| ui.set_render_mode(mode));
}

/// For testing a host application's recovery: marks the device lost and destroys it, on the
/// render thread, at its next pass outside the background. The device is rebuilt once per
/// process; a second loss, simulated or real, halts the host for good.
pub fn simulate_device_loss() {
    with_ui((), |ui| ui.simulate_device_loss());
}

/// A snapshot of the render thread's diagnostics, as of its last pass; `None` before the first.
/// The render thread publishes it under a mutex that it only ever holds to copy a plain value,
/// never across a wgpu call, and skips publishing while this reads it.
pub fn diagnostics() -> Option<Diagnostics> {
    with_ui(None, |_| MAIL.get().and_then(Mailbox::diagnostics))
}

/// Registers a painter, from any thread, without blocking. It moves to the render thread, where
/// every call to it is made.
pub fn register_painter(painter: Box<dyn Painter>) -> PainterId {
    let id = PainterId(NEXT_PAINTER.fetch_add(1, Ordering::Relaxed));
    // Fails only if the render thread's receiver is gone, which it never is.
    let _ = painters().sender.send(PainterMail::Register(id, painter));
    id
}

/// Unregisters a painter, from any thread. A generation attached with it draws nothing more.
///
/// The painter is dropped on the render thread, which is woken for it if it sleeps. If the render
/// thread has not started yet, it is dropped on the calling thread, before this returns; its
/// destructor may then call back into the host. Takes the painter desk's lock for a bounded move
/// of mail (see the module's docs), never while a painter is dropped, a wgpu call is made or the
/// GPU is waited for.
pub fn unregister_painter(id: PainterId) {
    painters().unregister(id);
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};

    use super::*;
    use crate::Refusal;

    struct ProbePainter {
        services: Arc<AtomicU64>,
        on_drop: Option<Box<dyn FnOnce() + Send>>,
    }

    impl Painter for ProbePainter {
        fn device_ready(&mut self, _: engine_render::ext::Gpu<'_>, _: wgpu::TextureFormat) {}
        fn device_lost(&mut self) {}
        fn wants_frame(&mut self) -> bool {
            false
        }
        fn encode(&mut self, _: &mut crate::PaintFrame<'_>) -> Result<(), crate::PaintError> {
            Ok(())
        }
        fn upload(&mut self, _: &crate::UploadSink<'_>) {}

        fn service(&mut self) -> bool {
            self.services.fetch_add(1, Ordering::SeqCst);
            false
        }
    }

    impl Drop for ProbePainter {
        fn drop(&mut self) {
            self.on_drop.take().unwrap()();
        }
    }

    #[test]
    fn delayed_start_gets_the_first_configuration_and_texture_request() {
        use crate::host::tests::{FakeLayer, VIEW, mailbox};

        let config = HostConfig::default();
        let other = HostConfig {
            immediate_size: 16,
            ..config
        };
        let texture = wgpu::Features::TEXTURE_COMPRESSION_ASTC;
        let empty = wgpu::Features::empty();

        for (wanted, rejected) in [(texture, empty), (empty, texture)] {
            let now = Nanos::from_millis(1_000);
            let mut ui = Ui::new(mailbox());
            assert!(ui.device_config().is_none());
            assert!(ui.configure_with_textures(config, now, wanted));
            assert!(!ui.configure_with_textures(other, now, rejected));

            let later = Nanos::from_millis(2_000);
            ui.phase(Phase::Active, now);
            let layer = FakeLayer::new();
            let device_config = ui.device_config();
            let ticked = ui.tick(
                Some((layer.pointer(), VIEW)),
                1.0,
                PainterId(1),
                later,
                || Some(layer.clone()),
                || {
                    let (accepted, saved) = device_config.expect("configured");
                    assert_eq!(accepted.immediate_size, config.immediate_size);
                    assert_eq!(saved, wanted);
                    Some(thread::current())
                },
            );
            assert_ne!(ticked.opened, 0);
        }
    }

    #[test]
    fn unregister_does_not_overtake_startup_replay() {
        let [first, second] = [PainterId(1), PainterId(2)];
        let first_drained = Arc::new(Barrier::new(2));
        let first_resume = Arc::new(Barrier::new(2));
        let second_entered = Arc::new(Barrier::new(2));
        let second_resume = Arc::new(Barrier::new(2));
        let hook = {
            let first_drained = Arc::clone(&first_drained);
            let first_resume = Arc::clone(&first_resume);
            let second_entered = Arc::clone(&second_entered);
            let second_resume = Arc::clone(&second_resume);
            move |id, point| {
                if id == first && point == UnregisterPoint::BeforeRequeue {
                    first_drained.wait();
                    first_resume.wait();
                }
                if id == second && point == UnregisterPoint::BeforeLock {
                    second_entered.wait();
                    second_resume.wait();
                }
            }
        };
        let channel = Arc::new(Channel {
            unregister_hook: Some(Box::new(hook)),
            ..Channel::new()
        });
        let services = Arc::new(AtomicU64::new(0));
        let (dropped, drops) = std::sync::mpsc::channel();
        for id in [first, second] {
            let host = Arc::downgrade(&channel);
            let dropped = dropped.clone();
            let painter = ProbePainter {
                services: Arc::clone(&services),
                on_drop: Some(Box::new(move || {
                    let host = host.upgrade().unwrap();
                    assert!(
                        host.desk.try_lock().is_ok(),
                        "the destructor can take the desk"
                    );
                    host.unregister(PainterId(3));
                    dropped.send((id, thread::current().id())).unwrap();
                })),
            };
            assert!(
                channel
                    .sender
                    .send(PainterMail::Register(id, Box::new(painter)))
                    .is_ok()
            );
        }
        let first_thread = {
            let host = Arc::clone(&channel);
            thread::spawn(move || host.unregister(first))
        };
        let first_thread_id = first_thread.thread().id();
        first_drained.wait(); // Both registrations are out of the channel.
        let second_thread = {
            let host = Arc::clone(&channel);
            thread::spawn(move || host.unregister(second))
        };
        second_entered.wait(); // The old ordering had already sent Unregister(second).
        first_resume.wait();
        first_thread.join().unwrap();

        let (take, took) = std::sync::mpsc::channel();
        let (service, ready) = std::sync::mpsc::channel();
        let render = {
            let host = Arc::clone(&channel);
            thread::spawn(move || {
                let mut painters = Painters::new(host.take_receiver().unwrap());
                take.send(()).unwrap();
                ready.recv().unwrap();
                painters.receive();
                for slot in painters.iter_mut() {
                    slot.painter.service();
                }
                assert!(painters.iter_mut().next().is_none());
            })
        };
        let render_id = render.thread().id();
        took.recv().unwrap(); // Force startup to take the desk before the second unregistration.
        second_resume.wait();
        second_thread.join().unwrap();
        service.send(()).unwrap();
        render.join().unwrap();

        assert_eq!(services.load(Ordering::SeqCst), 0);
        assert_eq!(
            drops.try_iter().collect::<Vec<_>>(),
            [(first, first_thread_id), (second, render_id)]
        );
    }

    /// The only test here that uses the process-wide host.
    #[test]
    fn calls_off_the_ui_thread_are_refused() {
        let ui = thread::spawn(|| {
            let configured = configure(HostConfig::default());
            assert!(
                !configure(HostConfig::default()),
                "only one successful configure"
            );
            app_phase(Phase::Active);
            assert_eq!(current_surface(), Some(0));
            UI.with(|ui| {
                let _borrow = ui.borrow_mut();
                assert_eq!(
                    current_surface(),
                    None,
                    "reentry cannot prove a surface is gone"
                );
            });
            with_layer_release(|| {
                assert_eq!(
                    current_surface(),
                    None,
                    "a layer release is still in flight"
                );
                with_layer_release(|| assert_eq!(current_surface(), None));
                assert_eq!(
                    current_surface(),
                    None,
                    "the outer release is still in flight"
                );
                assert_eq!(status().halt, Halt::None, "host queries can still reenter");
            });
            assert_eq!(current_surface(), Some(0));
            let panicked = std::panic::catch_unwind(|| {
                with_layer_release(|| panic!("test unwind during layer release"));
            });
            assert!(panicked.is_err());
            assert_eq!(
                current_surface(),
                Some(0),
                "the release marker was cleared on unwind"
            );
            (configured, status())
        });
        let (configured, own) = ui.join().unwrap();
        assert!(configured);
        assert_eq!((own.halt, own.handle), (Halt::None, 0));
        assert_eq!(own.startup, crate::StartupMarks::default());
        // This thread came second.
        assert!(!configure(HostConfig::default()));
        assert_eq!(current_surface(), None);
        let refused = status();
        assert_eq!(refused.halt, Halt::Failed);
        assert_eq!(refused.startup, crate::StartupMarks::default());
        assert_eq!(destroy(1), Destroyed::Refused);
        assert_eq!(diagnostics(), None);
        let layer = CAMetalLayer::new();
        let pointer = Retained::as_ptr(&layer).cast_mut().cast::<c_void>();
        // SAFETY: a method of NSObject, with its type.
        let retains = || -> usize { unsafe { msg_send![&*layer, retainCount] } };
        let before = retains();
        let view = View {
            in_window: true,
            hidden: false,
            size: (64, 64),
        };
        // SAFETY: a live layer, kept alive across the call.
        let ticked = unsafe { tick(pointer, view, 1.0, PainterId(1), now()) };
        assert_eq!(ticked.refusal, Some(Refusal::Halted));
        assert_eq!(retains(), before, "not retained");
    }

    #[test]
    fn only_a_metal_layer_is_taken() {
        let layer = CAMetalLayer::new();
        let pointer = Retained::as_ptr(&layer).cast_mut().cast::<c_void>();
        // SAFETY: a live object, kept alive across the calls.
        unsafe {
            assert_eq!(metal_layer(pointer), Some(pointer));
            assert_eq!(metal_layer(std::ptr::null_mut()), None);
            let other = objc2::runtime::NSObject::new();
            let other = Retained::as_ptr(&other).cast_mut().cast::<c_void>();
            assert_eq!(metal_layer(other), None);
        }
    }
}
