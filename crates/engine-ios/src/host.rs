//! The UI thread's side: the mailbox it shares with the render thread, the one generation, and
//! the tick. Generic over the layer's retain, so that it is tested with plain values; the
//! process-wide host in `api` instantiates it with the real layer.
//!
//! The UI thread holds no lock that the render thread holds and waits for nothing: it changes
//! atomics and wakes the render thread. (The one exception is reading the diagnostics snapshot,
//! under a mutex that the render thread holds only to copy a plain value, never across a wgpu
//! call.)
//!
//! # Layer lifetime
//!
//! The tick that opens the first epoch of a generation takes a retain of the layer, on the UI
//! thread, and keeps it here, where only that thread can reach it. The render thread borrows the
//! pointer, and wgpu takes its own retain while the surface exists. The render thread publishes
//! that the surface is dropped (a release store of the state) only after dropping it, and
//! [`Ui::destroy`] gives up this retain only after reading that (an acquire load). So the layer
//! outlives every use by wgpu, wgpu's release on the render thread is never the last one, and the
//! last one happens on the UI thread. A retained generation keeps its layer to the end of the
//! process.
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::{NonNull, null_mut};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::Thread;

use crate::barrier::{
    Diagnostics, Halt, OpenConditions, Refusal, SURFACE_RETRIES, SurfaceRetries, View, may_open,
};
use crate::cadence::{CadenceMail, CadenceStatus, CadenceTick, CadenceUi, Count};
use crate::frame_times::{FrameTimes, pack, unpack};
use crate::gate::{AppPhase, CloseReason, DEFAULT_SETTLE_NS, Gate, Phase, Settle};
use crate::painter::{PainterId, RenderMode};
use crate::time::{AtomicNanos, MILLISECOND, Nanos};

/// In [`RenderMode::Continuous`], how long after a tick a change of a painter waits for the next
/// tick to draw it, when ticks come at least this often. A change drawn by a tick costs no frame
/// of its own; a later one is drawn by the render thread itself (if the attached painter wants
/// it), so that a change is drawn even when the ticks have stopped: past the grace, changes are
/// drawn as on demand.
pub(crate) const CHANGE_GRACE_NS: u64 = 50 * MILLISECOND;

/// Ticks further apart than this count as no ticks: the period is not measured from them.
pub(crate) const MAX_TICK_PERIOD_NS: u64 = 1_000 * MILLISECOND;

/// The period of steady ticks, from the last two intervals between them: the longer, if neither
/// is longer than [`MAX_TICK_PERIOD_NS`] nor three times the other (a tick or two missed); else 0
/// (not known). One interval alone is no period, so that the first tick after a pause does not
/// pass for slow ticks.
pub(crate) const fn tick_period(last: u64, before: u64) -> u64 {
    let (short, long) = if last < before {
        (last, before)
    } else {
        (before, last)
    };
    if short == 0 || long > MAX_TICK_PERIOD_NS || long / 3 > short {
        0
    } else {
        long
    }
}

/// How long after a tick the next is waited for, given the period of the ticks (0 if not
/// known): [`CHANGE_GRACE_NS`], or one and a half periods for steady ticks slower than that
/// allows, so that ticks that keep coming, however slowly (down to one a second), draw every
/// change and the fallback adds no frame between them.
pub(crate) const fn tick_grace(period: u64) -> u64 {
    let slow = period.saturating_add(period / 2);
    if slow > CHANGE_GRACE_NS {
        slow
    } else {
        CHANGE_GRACE_NS
    }
}

/// The state of the current generation, as the render thread publishes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum State {
    /// Created by a tick; the render thread has not drawn yet.
    Opening = 1,
    /// Drawing.
    Running = 2,
    /// The view's size changed; the surface is reconfigured once the generation's GPU work has
    /// finished.
    ResizePending = 3,
    /// The surface was lost. The host detaches the generation and attaches the view again, with
    /// a backoff, at most twice per activation.
    SurfaceLost = 4,
    /// The device was lost. The host detaches the generation; the next one opens a new device,
    /// once per process.
    DeviceLost = 5,
    /// A detach was requested; the surface is dropped once its GPU work is proven finished.
    Detaching = 6,
    /// The render thread will not touch the layer again: `destroy` may release it.
    Dropped = 7,
    /// As `Dropped`, and some of its GPU work ended with an error.
    DroppedWithError = 8,
    /// The end of some GPU work cannot be proven: the surface and the layer are kept to the end
    /// of the process, and no new generation starts.
    Retained = 9,
}

impl State {
    /// The state with this numeric value; an unknown one reads as `Opening`.
    pub const fn from_u32(value: u32) -> Self {
        match value {
            2 => Self::Running,
            3 => Self::ResizePending,
            4 => Self::SurfaceLost,
            5 => Self::DeviceLost,
            6 => Self::Detaching,
            7 => Self::Dropped,
            8 => Self::DroppedWithError,
            9 => Self::Retained,
            _ => Self::Opening,
        }
    }

    /// The numeric value, stable across releases.
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// The host detaches such a generation by itself.
    pub const fn is_lost(self) -> bool {
        matches!(self, Self::SurfaceLost | Self::DeviceLost)
    }

    /// The surface is dropped: the layer may be released.
    pub const fn is_dropped(self) -> bool {
        matches!(self, Self::Dropped | Self::DroppedWithError)
    }
}

/// What became of a `destroy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Destroyed {
    /// Nothing was released: a stale handle, no detach requested, or the surface not dropped (yet,
    /// or ever, if it is retained). Ask again later.
    Refused = 0,
    /// The layer was released.
    Retired = 1,
    /// The layer was released, and some of the generation's GPU work ended with an error.
    RetiredWithError = 2,
}

/// The host's settings, given once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostConfig {
    /// How long the app must have been active, without interruption, before an epoch opens
    /// after it first leaves the active phase.
    /// Default: [`DEFAULT_SETTLE_NS`].
    pub settle_ns: u64,
    /// When frames are drawn. It can be changed later with
    /// [`set_render_mode`](crate::set_render_mode).
    pub render_mode: RenderMode,
    /// See [`BarrierConfig::finish_timeout_ns`](crate::BarrierConfig::finish_timeout_ns).
    pub finish_timeout_ns: Option<u64>,
    /// Bytes of per-draw immediate data the device enables, as
    /// [`GpuConfig::immediate_size`](engine_render::GpuConfig::immediate_size). 0 (the
    /// default) leaves it off.
    pub immediate_size: u32,
}

impl Default for HostConfig {
    fn default() -> Self {
        Self {
            settle_ns: DEFAULT_SETTLE_NS,
            render_mode: RenderMode::Continuous,
            finish_timeout_ns: None,
            immediate_size: 0,
        }
    }
}

/// Startup milestones as elapsed nanoseconds from the first successful configuration.
/// `None` means the milestone has not been reached. A milestone is kept for the process lifetime.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StartupMarks {
    /// The tick that first opened an epoch for a view.
    pub opened: Option<Nanos>,
    /// When opening the first wgpu device succeeded.
    pub device: Option<Nanos>,
    /// When the host first presented a frame.
    pub presented: Option<Nanos>,
}

/// What the host reports. Plain data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Status {
    /// The current generation; 0 for none.
    pub handle: u64,
    /// Its state, as last published by the render thread.
    pub state: State,
    /// The halt level: the render thread's, or a worse one of the UI thread's own.
    pub halt: Halt,
    /// Frames presented in the process.
    pub presented: u64,
    /// Frames presented by the current generation (or, with none, by the last one).
    pub surface_presented: u64,
    /// When the last frame was presented, on the crate's clock.
    pub last_present: Option<Nanos>,
    /// A generation is attached, or the last closed epoch's GPU work is not proven finished:
    /// keep ticking.
    pub live: bool,
    /// GPU work is admitted now: an epoch is open and was not closed.
    pub admitted: bool,
    /// The layer gave no drawable for several attempts in a row, and the render thread now
    /// retries once a second. Cleared when a drawable is acquired, the size changes or a new
    /// epoch opens.
    pub drawable_unavailable: bool,
    /// Median and 95th percentile of the CPU time and the GPU time of the last
    /// [`FrameTimes::SAMPLES`] presented frames, in the process; 0 before the first. The render
    /// thread publishes them every few frames.
    pub frame_times: FrameTimes,
    /// The first epoch, device and present, timed from the first successful configuration.
    pub startup: StartupMarks,
}

/// What one tick did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ticked {
    /// The epoch this tick opened; 0 for none.
    pub opened: u64,
    /// Why no epoch was opened, if none was.
    pub refusal: Option<Refusal>,
    /// The current generation after the tick; 0 for none.
    pub handle: u64,
    /// Its state.
    pub state: State,
    /// The halt level.
    pub halt: Halt,
    /// Whether the host needs further ticks: something is attached, waits for the GPU, or waits
    /// for time to pass (the settle interval or a surface retry).
    pub wants_tick: bool,
}

/// Shared between the UI thread and the render thread. Atomics only (and the diagnostics
/// snapshot), so neither can wait for the other.
#[derive(Debug)]
pub(crate) struct Mailbox {
    pub(crate) gate: Arc<Gate>,
    pub(crate) cadence: CadenceMail,
    pub(crate) app: AppPhase,
    // From the UI thread.
    /// Something of the UI thread's panicked: sticky.
    panicked: AtomicBool,
    /// A close took the app out of the active phase, even if it was before configuration.
    left_active: AtomicBool,
    /// The generation that the last creating open made, stored with its layer before the open.
    generation: AtomicU64,
    layer: AtomicPtr<c_void>,
    painter: AtomicU64,
    geometry: AtomicU64,
    scale: AtomicU32,
    mode: AtomicU32,
    requested: AtomicBool,
    /// In continuous mode: a painter was changed since the render thread last looked.
    changed: AtomicBool,
    /// In continuous mode: the owner's next tick is expected before this; until then a change
    /// waits for it. Unset before the first.
    next_tick: AtomicNanos,
    trim: AtomicBool,
    lose: AtomicBool,
    /// The generation to detach, and since when.
    detach: AtomicU64,
    detach_at: AtomicNanos,
    // From the render thread.
    state: AtomicU32,
    halt: AtomicU32,
    acknowledged: AtomicU64,
    closed_out: AtomicU64,
    presented: AtomicU64,
    /// Of those, the current generation's: reset by the UI thread before its open, when every
    /// present of the generation before it has happened (it was dropped).
    surface_presented: AtomicU64,
    last_present: AtomicNanos,
    first_device: AtomicNanos,
    first_present: AtomicNanos,
    drawable_unavailable: AtomicBool,
    /// Frame CPU times, median and 95th percentile, packed into one word
    /// ([`pack`](crate::frame_times::pack)) so that a reader sees a consistent pair.
    frame_cpu: AtomicU64,
    /// Frame GPU times, likewise.
    frame_gpu: AtomicU64,
    diagnostics: Mutex<Option<Diagnostics>>,
}

impl Default for Mailbox {
    fn default() -> Self {
        Self::new()
    }
}

impl Mailbox {
    pub(crate) fn new() -> Self {
        Self {
            gate: Arc::new(Gate::new()),
            cadence: CadenceMail::default(),
            app: AppPhase::new(),
            panicked: AtomicBool::new(false),
            left_active: AtomicBool::new(false),
            generation: AtomicU64::new(0),
            layer: AtomicPtr::new(null_mut()),
            painter: AtomicU64::new(0),
            geometry: AtomicU64::new(0),
            scale: AtomicU32::new(1.0f32.to_bits()),
            mode: AtomicU32::new(RenderMode::Continuous.as_u32()),
            requested: AtomicBool::new(false),
            changed: AtomicBool::new(false),
            next_tick: AtomicNanos::new(),
            trim: AtomicBool::new(false),
            lose: AtomicBool::new(false),
            detach: AtomicU64::new(0),
            detach_at: AtomicNanos::new(),
            state: AtomicU32::new(State::Opening.as_u32()),
            halt: AtomicU32::new(Halt::None.as_u32()),
            acknowledged: AtomicU64::new(0),
            closed_out: AtomicU64::new(0),
            presented: AtomicU64::new(0),
            surface_presented: AtomicU64::new(0),
            last_present: AtomicNanos::new(),
            first_device: AtomicNanos::new(),
            first_present: AtomicNanos::new(),
            drawable_unavailable: AtomicBool::new(false),
            frame_cpu: AtomicU64::new(0),
            frame_gpu: AtomicU64::new(0),
            diagnostics: Mutex::new(None),
        }
    }

    /// UI thread, before the open. The gate word's release makes it visible to the render thread.
    fn begin(&self, generation: u64, layer: *mut c_void, painter: PainterId) {
        self.layer.store(layer, Ordering::Relaxed);
        self.painter.store(painter.0, Ordering::Relaxed);
        self.state.store(State::Opening.as_u32(), Ordering::Relaxed);
        self.surface_presented.store(0, Ordering::Relaxed);
        self.generation.store(generation, Ordering::Relaxed);
    }

    /// Render thread, after it saw the epoch that the generation began with.
    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Relaxed)
    }

    pub(crate) fn layer(&self) -> Option<NonNull<c_void>> {
        NonNull::new(self.layer.load(Ordering::Relaxed))
    }

    pub(crate) fn painter(&self) -> PainterId {
        PainterId(self.painter.load(Ordering::Relaxed))
    }

    /// The latest pixel size; zero means that there is nothing to draw on.
    pub(crate) fn geometry(&self) -> (u32, u32) {
        let packed = self.geometry.load(Ordering::Acquire);
        ((packed >> 32) as u32, packed as u32)
    }

    fn set_geometry(&self, (width, height): (u32, u32), scale: f32) {
        self.scale.store(scale.to_bits(), Ordering::Relaxed);
        let packed = (u64::from(width) << 32) | u64::from(height);
        self.geometry.store(packed, Ordering::Release);
    }

    pub(crate) fn scale(&self) -> f32 {
        f32::from_bits(self.scale.load(Ordering::Relaxed))
    }

    pub(crate) fn render_mode(&self) -> RenderMode {
        RenderMode::from_u32(self.mode.load(Ordering::Relaxed)).unwrap_or_default()
    }

    pub(crate) fn set_render_mode(&self, mode: RenderMode) {
        self.mode.store(mode.as_u32(), Ordering::Relaxed);
    }

    pub(crate) fn request_frame(&self) {
        self.requested.store(true, Ordering::Release);
        self.cadence.count(Count::Mandatory);
    }

    pub(crate) fn frame_mode(&self) -> RenderMode {
        self.cadence.mode().unwrap_or_else(|| self.render_mode())
    }

    /// Takes the pending request. However many were posted, there is at most one.
    pub(crate) fn take_request(&self) -> bool {
        self.requested.swap(false, Ordering::AcqRel)
    }

    /// A painter was changed, in continuous mode: no frame is requested, the next tick draws it.
    pub(crate) fn note_change(&self) {
        self.changed.store(true, Ordering::Release);
    }

    /// Takes the change noted. However many were, there is at most one. Acquire: what was sent to
    /// a painter before is received by the `service` that follows.
    pub(crate) fn take_change(&self) -> bool {
        self.changed.swap(false, Ordering::AcqRel)
    }

    /// UI thread, at a tick of the owner that asks for a continuous frame.
    fn expect_tick_by(&self, at: Nanos) {
        self.next_tick.store(at);
    }

    /// Until when a change waits for a tick; unset (always passed) before the first tick.
    pub(crate) fn next_tick(&self) -> Nanos {
        self.next_tick.load().unwrap_or(Nanos::UNSET)
    }

    pub(crate) fn request_trim(&self) {
        self.trim.store(true, Ordering::Release);
    }

    pub(crate) fn take_trim(&self) -> bool {
        self.trim.swap(false, Ordering::AcqRel)
    }

    pub(crate) fn request_loss(&self) {
        self.lose.store(true, Ordering::Release);
    }

    pub(crate) fn take_loss(&self) -> bool {
        self.lose.swap(false, Ordering::AcqRel)
    }

    pub(crate) fn request_detach(&self, generation: u64, at: Nanos) {
        self.detach_at.store(at);
        self.detach.store(generation, Ordering::Release);
    }

    pub(crate) fn detach_request(&self, generation: u64) -> Option<Nanos> {
        if self.detach.load(Ordering::Acquire) != generation {
            return None;
        }
        self.detach_at.load()
    }

    pub(crate) fn state(&self) -> State {
        State::from_u32(self.state.load(Ordering::Acquire))
    }

    /// Release: what the render thread did before (dropping a surface) is visible to the UI
    /// thread that reads the state.
    pub(crate) fn set_state(&self, state: State) {
        self.state.store(state.as_u32(), Ordering::Release);
    }

    /// Render thread: whether the missing drawable is reported (see
    /// [`Status::drawable_unavailable`]).
    pub(crate) fn set_drawable_unavailable(&self, unavailable: bool) {
        self.drawable_unavailable
            .store(unavailable, Ordering::Relaxed);
    }

    pub(crate) fn drawable_unavailable(&self) -> bool {
        self.drawable_unavailable.load(Ordering::Relaxed)
    }

    /// At once, and not at the end of the pass.
    pub(crate) fn acknowledge(&self, epoch: u64) {
        self.acknowledged.store(epoch, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn acknowledged(&self) -> u64 {
        self.acknowledged.load(Ordering::Acquire)
    }

    pub(crate) fn set_halt(&self, halt: Halt) {
        self.halt.store(halt.as_u32(), Ordering::Release);
    }

    fn halt(&self) -> Halt {
        Halt::from_u32(self.halt.load(Ordering::Acquire))
    }

    /// The end of a pass. The closed-out epoch is stored last, after everything the render thread
    /// read of older epochs.
    pub(crate) fn report(&self, halt: Halt, closed_out: u64) {
        self.set_halt(halt);
        self.closed_out.store(closed_out, Ordering::Release);
    }

    pub(crate) fn closed_out(&self) -> u64 {
        self.closed_out.load(Ordering::Acquire)
    }

    /// Render thread: a copy of a plain value under the lock, and only if the UI thread is not
    /// reading it just now (then the next pass publishes).
    pub(crate) fn publish(&self, diagnostics: Diagnostics) {
        if let Ok(mut slot) = self.diagnostics.try_lock() {
            *slot = Some(diagnostics);
        }
    }

    /// The last published diagnostics. The lock is only ever held for a copy.
    pub(crate) fn diagnostics(&self) -> Option<Diagnostics> {
        *self
            .diagnostics
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// UI thread, after a panic of its own: for good.
    pub(crate) fn note_panic(&self) {
        self.panicked.store(true, Ordering::Relaxed);
    }

    pub(crate) fn has_panicked(&self) -> bool {
        self.panicked.load(Ordering::Relaxed)
    }

    pub(crate) fn note_device_opened(&self, at: Nanos) {
        self.first_device.store_first(at.stamp());
    }

    pub(crate) fn note_present(&self, at: Nanos) {
        self.first_present.store_first(at.stamp());
        self.last_present.store(at);
        self.surface_presented.fetch_add(1, Ordering::Relaxed);
        self.presented.fetch_add(1, Ordering::Release);
    }

    pub(crate) fn presented(&self) -> u64 {
        self.presented.load(Ordering::Acquire)
    }

    /// Render thread: the frame-time statistics. Each pair is one store; the two pairs are not
    /// published together, and need not be.
    pub(crate) fn publish_frame_times(&self, times: FrameTimes) {
        let cpu = pack((times.cpu_p50_us, times.cpu_p95_us));
        let gpu = pack((times.gpu_p50_us, times.gpu_p95_us));
        self.frame_cpu.store(cpu, Ordering::Relaxed);
        self.frame_gpu.store(gpu, Ordering::Relaxed);
    }

    /// The last published frame-time statistics.
    pub(crate) fn frame_times(&self) -> FrameTimes {
        let (cpu_p50_us, cpu_p95_us) = unpack(self.frame_cpu.load(Ordering::Relaxed));
        let (gpu_p50_us, gpu_p95_us) = unpack(self.frame_gpu.load(Ordering::Relaxed));
        FrameTimes {
            cpu_p50_us,
            cpu_p95_us,
            gpu_p50_us,
            gpu_p95_us,
        }
    }

    /// The current generation's presents. Read after [`Mailbox::presented`], whose acquire
    /// orders it.
    pub(crate) fn surface_presented(&self) -> u64 {
        self.surface_presented.load(Ordering::Relaxed)
    }
}

/// The first effect of every event that stops GPU submission: the gate closes before anything
/// else, and nothing before it can panic. Then the app phase follows: a resignation only counts
/// as one from the active phase.
pub(crate) fn close(mail: &Mailbox, reason: CloseReason, now: impl Fn() -> Nanos) {
    mail.gate.close(reason, &now);
    mail.cadence.invalidate();
    let active = mail.app.phase() == Phase::Active;
    let phase = match reason {
        CloseReason::Resign if active => Phase::Inactive,
        CloseReason::Background => Phase::Background,
        CloseReason::Resign | CloseReason::Detach => return,
    };
    if active {
        mail.left_active.store(true, Ordering::Relaxed);
    }
    mail.app.set(phase, now());
}

/// Why a tick that does not own the live generation opens nothing: the refusals of [`may_open`]
/// that concern the host as a whole (halted, detaching) or say that an epoch is open; anything
/// else about the live generation's own reopening reads as [`Refusal::Open`], since a surface
/// is attached and only its owner may use it.
fn foreign_refusal(conditions: &OpenConditions, retries: &SurfaceRetries) -> Refusal {
    match may_open(conditions, retries) {
        Err(refusal @ (Refusal::Open | Refusal::Halted | Refusal::Detaching)) => refusal,
        _ => Refusal::Open,
    }
}

/// Runs `body`, and turns a panic into `failure`. A panic on the UI thread is sticky: the host
/// reports [`Halt::Failed`] from then on, and opens nothing more.
///
/// `AssertUnwindSafe` is sound here: what the UI thread's calls change is atomics, whose every
/// change is a single store, and its own state, which a panic leaves at worst without a new
/// generation (the retain of a layer is taken in the same step that records it).
pub(crate) fn contain<R>(mail: &Mailbox, failure: R, body: impl FnOnce() -> R) -> R {
    catch_unwind(AssertUnwindSafe(body)).unwrap_or_else(|_| {
        mail.note_panic();
        failure
    })
}

/// Whether the thread `me` is the UI thread, where the UI thread is the first that asked: an
/// atomic compare-and-swap of the thread's id, which cannot fail or panic. `me` is never 0.
/// (On iOS the UI thread is the main thread, which the system says.)
#[cfg_attr(target_os = "ios", allow(dead_code))]
pub(crate) fn claims(owner: &AtomicU64, me: u64) -> bool {
    match owner.compare_exchange(0, me, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => true,
        Err(first) => first == me,
    }
}

/// What keeps a layer alive: the host's own retain. Compared by address, never messaged.
pub(crate) trait Layer {
    fn address(&self) -> *const c_void;
}

/// The current generation, the retain of its layer, and the painter it was attached with.
#[derive(Debug)]
pub(crate) struct Entry<R> {
    generation: u64,
    layer: R,
    painter: PainterId,
}

impl<R: Layer> Entry<R> {
    /// Whether a tick with `layer` and `painter` is the one that owns this generation: the same
    /// layer, attached with the same painter.
    fn owned_by(&self, layer: *mut c_void, painter: PainterId) -> bool {
        self.layer.address() == layer.cast_const() && self.painter == painter
    }
}

/// The UI thread's own state.
#[derive(Debug)]
pub(crate) struct Ui<R> {
    mail: &'static Mailbox,
    config: Option<HostConfig>,
    #[cfg(target_vendor = "apple")]
    wanted_texture_features: wgpu::Features,
    configured_at: Option<Nanos>,
    first_opened: Option<Nanos>,
    owner: Option<Thread>,
    /// The render thread could not be started.
    failed: bool,
    last: u64,
    entry: Option<Entry<R>>,
    detaching: bool,
    /// The host detached the current generation by itself, after a loss: it also retires it.
    self_detached: bool,
    settle: Settle,
    retries: SurfaceRetries,
    /// The last tick that asked for a continuous frame.
    last_tick: Nanos,
    /// The interval before it, in nanoseconds; 0 for none.
    tick_interval: u64,
    cadence: CadenceUi,
    /// Retired entries, released by the caller once it no longer borrows this.
    retired: Vec<Entry<R>>,
}

pub(crate) struct TickInput {
    pub(crate) candidate: Option<(*mut c_void, View)>,
    pub(crate) scale: f32,
    pub(crate) painter: PainterId,
    pub(crate) now: Nanos,
    pub(crate) cadence: Option<CadenceTick>,
}

impl<R: Layer> Ui<R> {
    pub(crate) fn new(mail: &'static Mailbox) -> Self {
        Self {
            mail,
            config: None,
            #[cfg(target_vendor = "apple")]
            wanted_texture_features: wgpu::Features::empty(),
            configured_at: None,
            first_opened: None,
            owner: None,
            failed: false,
            last: 0,
            entry: None,
            detaching: false,
            self_detached: false,
            settle: Settle::new(DEFAULT_SETTLE_NS),
            retries: SurfaceRetries::default(),
            last_tick: Nanos::UNSET,
            tick_interval: 0,
            cadence: CadenceUi::default(),
            retired: Vec::new(),
        }
    }

    /// The first configuration stays. It may follow phase reports: the activation already
    /// recorded is kept, and the configured settle interval is measured from it.
    pub(crate) fn configure(&mut self, config: HostConfig, now: Nanos) -> bool {
        if self.config.is_some() {
            return false;
        }
        self.settle.set_interval(config.settle_ns);
        self.mail.set_render_mode(config.render_mode);
        self.config = Some(config);
        self.configured_at = Some(now);
        true
    }

    #[cfg(target_vendor = "apple")]
    pub(crate) fn configure_with_textures(
        &mut self,
        config: HostConfig,
        now: Nanos,
        wanted: wgpu::Features,
    ) -> bool {
        if !self.configure(config, now) {
            return false;
        }
        self.wanted_texture_features = wanted;
        true
    }

    #[cfg(target_vendor = "apple")]
    pub(crate) fn device_config(&self) -> Option<(HostConfig, wgpu::Features)> {
        self.config
            .map(|config| (config, self.wanted_texture_features))
    }

    /// Wakes the render thread: sets a one-place token, which neither blocks nor queues. Asks
    /// for no frame: on demand, only a painter that wants one draws.
    pub(crate) fn wake(&self) {
        if let Some(owner) = &self.owner {
            owner.unpark();
        }
    }

    /// The app's phase. Leaving the active phase closes the gate first.
    pub(crate) fn phase(&mut self, phase: Phase, now: Nanos) {
        match phase {
            Phase::Background => close(self.mail, CloseReason::Background, || now),
            Phase::Inactive => close(self.mail, CloseReason::Resign, || now),
            Phase::Active => {}
        }
        if phase != self.mail.app.phase() || phase != Phase::Active {
            self.cadence.reset_timing(&self.mail.cadence);
        }
        if phase == Phase::Active && self.mail.app.phase() != Phase::Active {
            // `close` may have published the resignation before this phase call.
            if self.mail.left_active.load(Ordering::Relaxed) {
                self.settle.left_active();
            }
            self.settle.activated(now);
            self.retries.activated();
        }
        self.mail.app.set(phase, now);
        self.wake();
    }

    fn detach_current(&mut self, now: Nanos) {
        let Some(entry) = &self.entry else {
            return;
        };
        close(self.mail, CloseReason::Detach, || now);
        self.cadence.reset_timing(&self.mail.cadence);
        if !self.detaching {
            self.detaching = true;
            self.mail.request_detach(entry.generation, now);
        }
        self.wake();
    }

    /// Closes the gate and asks for the generation to be detached, in any phase. A stale handle
    /// changes nothing.
    pub(crate) fn detach(&mut self, handle: u64, now: Nanos) {
        if self.handle() == handle && handle != 0 {
            self.detach_current(now);
        }
        self.wake();
    }

    pub(crate) fn handle(&self) -> u64 {
        self.entry.as_ref().map_or(0, |entry| entry.generation)
    }

    /// One display-link tick: detaches a lost generation, retires one the host detached itself,
    /// opens the next epoch if it may, posts the view's size and wakes the render thread.
    /// `retain` takes the layer's retain; `spawn` starts the render thread.
    ///
    /// One surface is live per process. A tick that does not own the current generation (another
    /// layer, a null one, or another painter) is only refused: with [`Refusal::Open`], or
    /// [`Refusal::Halted`] / [`Refusal::Detaching`] when those apply. It posts no size, scale or
    /// frame request, so the live surface keeps rendering as its owner's ticks say; once that
    /// generation is detached and destroyed, the same tick may open a generation of its own.
    ///
    /// In continuous mode the owner's tick, while an epoch is open, asks for a frame and says
    /// when the next one is expected ([`tick_grace`]): changes made before then wait for it.
    pub(crate) fn tick(
        &mut self,
        candidate: Option<(*mut c_void, View)>,
        scale: f32,
        painter: PainterId,
        now: Nanos,
        retain: impl FnOnce() -> Option<R>,
        spawn: impl FnOnce() -> Option<Thread>,
    ) -> Ticked {
        self.tick_input(
            TickInput {
                candidate,
                scale,
                painter,
                now,
                cadence: None,
            },
            retain,
            spawn,
        )
    }

    pub(crate) fn tick_input(
        &mut self,
        input: TickInput,
        retain: impl FnOnce() -> Option<R>,
        spawn: impl FnOnce() -> Option<Thread>,
    ) -> Ticked {
        self.tick_input_with_mode(input, retain, spawn).0
    }

    pub(crate) fn tick_input_with_mode(
        &mut self,
        input: TickInput,
        retain: impl FnOnce() -> Option<R>,
        spawn: impl FnOnce() -> Option<Thread>,
    ) -> (Ticked, Option<RenderMode>) {
        let TickInput {
            candidate,
            scale,
            painter,
            now,
            cadence,
        } = input;
        let state = self.mail.state();
        // A surface lost more often than it may be recreated in this activation stays so, for
        // the host application to see, until the app is activated again.
        let retry = state != State::SurfaceLost || self.retries.losses() < SURFACE_RETRIES;
        if self.entry.is_some() && !self.detaching && state.is_lost() && retry {
            if state == State::SurfaceLost {
                self.retries.lost(now);
            }
            self.self_detached = true;
            self.detach_current(now);
        }
        if self.self_detached
            && let (_, Some(entry)) = self.destroy(self.handle())
        {
            self.retired.push(entry);
        }
        let conditions = OpenConditions {
            now,
            word: self.mail.gate.word(),
            view: candidate.map(|(_, view)| view),
            settled: self.settle.settled(self.mail.app.phase(), now).is_some(),
            detaching: self.entry.is_some() && self.detaching,
            // Acquire, and before the rest: what the render thread published with it is seen.
            closed_out: self.mail.closed_out(),
            halt: self.halt(),
        };
        let layer = candidate.map_or(null_mut(), |(layer, _)| layer);
        let foreign = self
            .entry
            .as_ref()
            .is_some_and(|entry| !entry.owned_by(layer, painter));
        let opened = if foreign {
            Err(foreign_refusal(&conditions, &self.retries))
        } else {
            may_open(&conditions, &self.retries)
                .and_then(|()| self.open(layer, painter, retain, spawn))
        };
        if opened.is_ok() {
            self.first_opened.get_or_insert(now);
        }
        let timed_mode = if foreign {
            None
        } else {
            let geometry_changed = self.post_geometry(candidate, scale);
            self.post_tick(cadence, geometry_changed, now)
        };
        self.wake();
        let refusal = opened.err();
        let active = self.mail.app.phase() == Phase::Active;
        let waits = match refusal {
            Some(Refusal::SurfaceRetry | Refusal::NotClosedOut) => true,
            Some(Refusal::Unsettled) => active,
            _ => false,
        };
        (
            Ticked {
                opened: opened.unwrap_or(0),
                refusal,
                handle: self.handle(),
                state: self.mail.state(),
                halt: self.halt(),
                wants_tick: self.live() || waits,
            },
            timed_mode,
        )
    }

    fn post_tick(
        &mut self,
        cadence: Option<CadenceTick>,
        geometry_changed: bool,
        now: Nanos,
    ) -> Option<RenderMode> {
        let word = self.mail.gate.word();
        let Some(cadence) = cadence else {
            if self.cadence.effective.is_some() {
                self.cadence.disable(&self.mail.cadence);
                self.last_tick = Nanos::UNSET;
                self.tick_interval = 0;
            }
            if word.is_open() && self.mail.render_mode() == RenderMode::Continuous {
                self.expect_tick(now);
                self.mail.request_frame();
            }
            return None;
        };
        let size = self.mail.geometry();
        if !word.is_open()
            || self.detaching
            || size.0 == 0
            || size.1 == 0
            || self.mail.app.phase() != Phase::Active
            || self.handle() == 0
        {
            return None;
        }
        if geometry_changed {
            self.mail.request_frame();
        }
        if let Some(next) = self.cadence.tick(
            &self.mail.cadence,
            cadence,
            now,
            word.epoch(),
            self.handle(),
        ) {
            self.mail.expect_tick_by(next);
        }
        self.cadence
            .effective
            .map(|cadence| cadence.profile.render_mode())
    }

    pub(crate) fn cadence_status(&self) -> CadenceStatus {
        CadenceStatus {
            handle: self.handle(),
            effective: self.cadence.effective,
            counts: self.mail.cadence.counts(),
        }
    }

    /// Publishes when the tick after this one is expected, from the period of the ticks before
    /// ([`tick_period`]).
    fn expect_tick(&mut self, now: Nanos) {
        let interval = self.last_tick.known().map_or(0, |last| now.since(last));
        let period = tick_period(interval, self.tick_interval);
        self.mail
            .expect_tick_by(now.saturating_add(tick_grace(period)));
        (self.last_tick, self.tick_interval) = (now, interval);
    }

    /// The render thread's halt level, or the UI thread's own if that is worse.
    fn halt(&self) -> Halt {
        let own = if self.failed || self.mail.has_panicked() {
            Halt::Failed
        } else {
            Halt::None
        };
        own.max(self.mail.halt())
    }

    /// Opens the next epoch, and with no generation creates one in the same step. From the retain
    /// to the open nothing can fail.
    fn open(
        &mut self,
        layer: *mut c_void,
        painter: PainterId,
        retain: impl FnOnce() -> Option<R>,
        spawn: impl FnOnce() -> Option<Thread>,
    ) -> Result<u64, Refusal> {
        match &self.entry {
            // Another view or painter waits until this generation is detached (`tick` refuses
            // it before this; checked again so that no path can attach it).
            Some(entry) if !entry.owned_by(layer, painter) => {
                return Err(Refusal::Open);
            }
            Some(_) => {}
            None => {
                if self.config.is_none() {
                    return Err(Refusal::Halted);
                }
                if self.owner.is_none() && !self.failed {
                    self.owner = spawn();
                    self.failed = self.owner.is_none();
                }
                if self.failed {
                    return Err(Refusal::Halted);
                }
                let retained = retain().ok_or(Refusal::NoView)?;
                self.last += 1;
                self.mail.begin(self.last, layer, painter);
                self.entry = Some(Entry {
                    generation: self.last,
                    layer: retained,
                    painter,
                });
            }
        }
        self.mail.gate.open().ok_or(Refusal::Open)
    }

    /// The size of this generation's view, or zero: nothing is acquired for a hidden one, or
    /// while it is detaching. Only the owner's tick (or one with no generation) posts.
    fn post_geometry(&mut self, candidate: Option<(*mut c_void, View)>, scale: f32) -> bool {
        let attached = self.entry.is_some() && !self.detaching;
        let size = match candidate {
            Some((_, view)) if attached && view.shows() => view.size,
            _ => (0, 0),
        };
        let scale = if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            1.0
        };
        let changed = self.mail.geometry() != size || self.mail.scale() != scale;
        if changed && self.cadence.effective.is_some() {
            self.cadence.reset_timing(&self.mail.cadence);
            self.mail.expect_tick_by(Nanos::UNSET);
        }
        self.mail.set_geometry(size, scale);
        changed
    }

    fn live(&self) -> bool {
        self.entry.is_some() || self.mail.closed_out() != self.mail.gate.word().epoch()
    }

    pub(crate) fn status(&self) -> Status {
        let presented = self.mail.presented();
        Status {
            handle: self.handle(),
            state: self.mail.state(),
            halt: self.halt(),
            presented,
            surface_presented: self.mail.surface_presented(),
            last_present: self.mail.last_present.load(),
            live: self.live(),
            admitted: self.mail.gate.word().is_open(),
            drawable_unavailable: self.mail.drawable_unavailable(),
            frame_times: self.mail.frame_times(),
            startup: self.startup_marks(presented != 0),
        }
    }

    fn startup_marks(&self, has_presented: bool) -> StartupMarks {
        let Some(origin) = self.configured_at else {
            return StartupMarks::default();
        };
        let elapsed = |at: Nanos| Nanos(at.since(origin));
        // Acquiring a nonzero frame count makes both render-thread marks visible.
        let presented = if has_presented {
            self.mail.first_present.load().map(elapsed)
        } else {
            None
        };
        StartupMarks {
            opened: self.first_opened.map(elapsed),
            device: self.mail.first_device.load().map(elapsed),
            presented,
        }
    }

    /// Forgets a generation whose surface is dropped. The caller drops the entry, and with it the
    /// layer's retain, once it no longer borrows this: releasing a layer may run code that calls
    /// back.
    pub(crate) fn destroy(&mut self, handle: u64) -> (Destroyed, Option<Entry<R>>) {
        let state = self.mail.state();
        let ours = handle != 0 && self.handle() == handle;
        if !ours || !self.detaching || !state.is_dropped() {
            return (Destroyed::Refused, None);
        }
        self.detaching = false;
        self.self_detached = false;
        self.cadence.disable(&self.mail.cadence);
        let destroyed = match state {
            State::DroppedWithError => Destroyed::RetiredWithError,
            _ => Destroyed::Retired,
        };
        (destroyed, self.entry.take())
    }

    /// The entries that ticks retired, for the caller to drop outside its borrow.
    pub(crate) fn take_retired(&mut self) -> Vec<Entry<R>> {
        std::mem::take(&mut self.retired)
    }

    /// A frame from the attached painter, whether it wants one or not: the host's global
    /// request, for what no painter can see. A change of one painter wakes the render thread
    /// instead ([`Ui::wake`]).
    pub(crate) fn request_frame(&self) {
        self.mail.request_frame();
        self.wake();
    }

    pub(crate) fn memory_warning(&self) {
        self.mail.request_trim();
        self.mail.request_frame();
        self.wake();
    }

    pub(crate) fn set_render_mode(&self, mode: RenderMode) {
        self.mail.set_render_mode(mode);
        self.wake();
    }

    /// After a change of what a painter draws, a wake: the render thread applies it at once. On
    /// demand the attached painter then decides whether it needs a frame. In continuous mode no
    /// frame is requested either: the change is noted, and the next tick's frame draws it with
    /// every other change made before it, so that changes between two ticks cost no frame of
    /// their own. If no tick comes in time ([`tick_grace`] after the last one, 50 ms at 30 Hz
    /// and faster), the render thread draws the change itself, if the attached painter wants it
    /// (a change of a painter that is not attached draws nothing), as on demand.
    pub(crate) fn changed(&self) {
        if self.mail.frame_mode() == RenderMode::Continuous {
            self.mail.note_change();
        }
        self.wake();
    }

    pub(crate) fn simulate_device_loss(&self) {
        self.mail.request_loss();
        self.wake();
    }
}

#[cfg(test)]
#[path = "host_tests.rs"]
pub(crate) mod tests;
