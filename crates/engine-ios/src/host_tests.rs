//! The UI thread's host with no render thread: the test publishes for it.
use super::*;
use std::sync::Arc;
use std::time::{Duration, Instant};

const MS: u64 = 1_000_000;

/// A layer stand-in: its retains are the strong count.
#[derive(Clone, Debug)]
pub(crate) struct FakeLayer(Arc<u8>);

impl FakeLayer {
    pub(crate) fn new() -> Self {
        Self(Arc::new(0))
    }

    pub(crate) fn pointer(&self) -> *mut c_void {
        Arc::as_ptr(&self.0).cast_mut().cast()
    }

    pub(crate) fn retains(&self) -> usize {
        Arc::strong_count(&self.0)
    }
}

impl Layer for FakeLayer {
    fn address(&self) -> *const c_void {
        Arc::as_ptr(&self.0).cast()
    }
}

pub(crate) fn mailbox() -> &'static Mailbox {
    Box::leak(Box::new(Mailbox::new()))
}

pub(crate) const VIEW: View = View {
    in_window: true,
    hidden: false,
    size: (336, 288),
};

fn at(ms: u64) -> Nanos {
    Nanos(1_000 * MS + ms * MS)
}

/// The UI thread with no render thread: the test reports for it.
struct Rig {
    ui: Ui<FakeLayer>,
    mail: &'static Mailbox,
    layer: FakeLayer,
}

impl Rig {
    fn new() -> Self {
        let mail = mailbox();
        let mut ui = Ui::new(mail);
        assert!(ui.configure(HostConfig::default()));
        let other = HostConfig {
            settle_ns: 1,
            ..HostConfig::default()
        };
        assert!(!ui.configure(other), "the first stays");
        Self {
            ui,
            mail,
            layer: FakeLayer::new(),
        }
    }

    fn active() -> Self {
        let mut rig = Self::new();
        rig.ui.phase(Phase::Active, at(0));
        rig
    }

    fn tick_with(&mut self, layer: &FakeLayer, view: View, ms: u64) -> Ticked {
        let candidate = Some((layer.pointer(), view));
        let layer = layer.clone();
        let spawn = || Some(std::thread::current());
        self.ui
            .tick(candidate, 3.0, PainterId(1), at(ms), || Some(layer), spawn)
    }

    fn tick(&mut self, ms: u64) -> Ticked {
        let layer = self.layer.clone();
        self.tick_with(&layer, VIEW, ms)
    }

    /// What the render thread publishes after a pass that acknowledged and closed out.
    fn closed_out(&self) {
        let epoch = self.mail.gate.word().epoch();
        self.mail.acknowledge(epoch);
        self.mail.report(Halt::None, epoch);
    }
}

/// Whether the calling thread was woken since: a pending unpark token makes the park return at
/// once; without one it waits the whole timeout.
fn woken() -> bool {
    let start = Instant::now();
    std::thread::park_timeout(Duration::from_millis(500));
    start.elapsed() < Duration::from_millis(250)
}

#[test]
fn the_first_tick_after_settling_opens_and_retains_the_layer() {
    let mut rig = Rig::active();
    let ticked = rig.tick(10);
    assert_eq!(
        (ticked.opened, ticked.refusal),
        (0, Some(Refusal::Unsettled))
    );
    assert!(ticked.wants_tick);
    assert_eq!(rig.layer.retains(), 1);
    let ticked = rig.tick(50);
    assert_eq!((ticked.opened, ticked.handle), (1, 1));
    assert_eq!(ticked.state, State::Opening);
    assert_eq!(rig.layer.retains(), 2);
    assert_eq!(rig.mail.generation(), 1);
    assert_eq!(
        rig.mail.layer().map(NonNull::as_ptr),
        Some(rig.layer.pointer())
    );
    assert_eq!(rig.mail.geometry(), VIEW.size);
    assert_eq!(rig.mail.scale(), 3.0);
    assert!(
        rig.mail.take_request(),
        "continuous: every tick asks for a frame"
    );
    let ticked = rig.tick(66);
    assert_eq!((ticked.refusal, ticked.handle), (Some(Refusal::Open), 1));
    assert_eq!(rig.layer.retains(), 2, "one retain per generation");
}

#[test]
fn nothing_opens_before_configure() {
    let mail = mailbox();
    let mut ui: Ui<FakeLayer> = Ui::new(mail);
    ui.phase(Phase::Active, at(0));
    let layer = FakeLayer::new();
    let candidate = Some((layer.pointer(), VIEW));
    let retain = || Some(layer.clone());
    let ticked = ui.tick(candidate, 1.0, PainterId(1), at(100), retain, || None);
    assert_eq!(ticked.refusal, Some(Refusal::Halted));
}

#[test]
fn a_render_thread_that_cannot_start_fails_the_host() {
    let mail = mailbox();
    let mut ui: Ui<FakeLayer> = Ui::new(mail);
    ui.configure(HostConfig::default());
    ui.phase(Phase::Active, at(0));
    let layer = FakeLayer::new();
    let candidate = Some((layer.pointer(), VIEW));
    let retain = || Some(layer.clone());
    let ticked = ui.tick(candidate, 1.0, PainterId(1), at(100), retain, || None);
    assert_eq!(
        (ticked.refusal, ticked.halt),
        (Some(Refusal::Halted), Halt::Failed)
    );
    assert_eq!(layer.retains(), 1);
}

#[test]
fn close_is_the_first_effect_and_only_a_resignation_from_active_counts_as_one() {
    let mut rig = Rig::active();
    rig.tick(50);
    close(rig.mail, CloseReason::Resign, || at(60));
    assert!(!rig.mail.gate.word().is_open());
    assert_eq!(rig.mail.app.phase(), Phase::Inactive);
    close(rig.mail, CloseReason::Background, || at(61));
    assert_eq!(rig.mail.app.phase(), Phase::Background);
    close(rig.mail, CloseReason::Resign, || at(62));
    assert_eq!(rig.mail.app.phase(), Phase::Background);
}

#[test]
fn a_new_epoch_waits_for_the_close_out_and_for_settling() {
    let mut rig = Rig::active();
    rig.tick(50);
    rig.ui.phase(Phase::Inactive, at(60));
    rig.ui.phase(Phase::Active, at(70));
    let ticked = rig.tick(200);
    assert_eq!(ticked.refusal, Some(Refusal::NotClosedOut));
    assert!(ticked.wants_tick);
    rig.closed_out();
    let ticked = rig.tick(201);
    assert_eq!((ticked.opened, ticked.handle), (2, 1));
}

#[test]
fn a_background_tick_does_not_ask_for_more_ticks() {
    let mut rig = Rig::new();
    rig.ui.phase(Phase::Background, at(0));
    let ticked = rig.tick(100);
    assert_eq!(ticked.refusal, Some(Refusal::Unsettled));
    assert!(!ticked.wants_tick);
}

#[test]
fn another_view_waits_for_the_detach() {
    let mut rig = Rig::active();
    rig.tick(50);
    rig.ui.phase(Phase::Inactive, at(60));
    rig.closed_out();
    rig.ui.phase(Phase::Active, at(70));
    let other = FakeLayer::new();
    let ticked = rig.tick_with(&other, VIEW, 200);
    assert_eq!((ticked.refusal, ticked.handle), (Some(Refusal::NoView), 1));
    assert_eq!(other.retains(), 1);
    assert_eq!(rig.mail.geometry(), (0, 0), "nothing to draw on");
}

#[test]
fn stale_handles_change_nothing() {
    let mut rig = Rig::active();
    rig.tick(50);
    rig.ui.detach(7, at(60));
    assert!(rig.mail.gate.word().is_open());
    assert_eq!(rig.mail.detach_request(1), None);
    assert_eq!(rig.ui.destroy(7).0, Destroyed::Refused);
    assert_eq!(rig.ui.destroy(0).0, Destroyed::Refused);
    rig.ui.detach(1, at(61));
    assert!(!rig.mail.gate.word().is_open());
    assert_eq!(rig.mail.detach_request(1), Some(at(61)));
    assert_eq!(rig.ui.destroy(1).0, Destroyed::Refused, "not dropped yet");
    rig.mail.set_state(State::Dropped);
    let (destroyed, entry) = rig.ui.destroy(1);
    assert_eq!(destroyed, Destroyed::Retired);
    drop(entry);
    assert_eq!(rig.layer.retains(), 1);
    assert_eq!(rig.ui.destroy(1).0, Destroyed::Refused, "used up");
    rig.ui.detach(1, at(62));
    assert_eq!(rig.ui.handle(), 0);
}

#[test]
fn handles_are_never_reused() {
    let mut rig = Rig::active();
    for handle in 1..=3 {
        rig.closed_out();
        let ticked = rig.tick(50 + handle * 100);
        assert_eq!(ticked.handle, handle);
        rig.ui.detach(handle, at(60 + handle * 100));
        rig.closed_out();
        rig.mail.set_state(State::Dropped);
        assert_eq!(rig.ui.destroy(handle).0, Destroyed::Retired);
    }
}

#[test]
fn a_retained_generation_is_never_destroyed() {
    let mut rig = Rig::active();
    rig.tick(50);
    rig.ui.detach(1, at(60));
    rig.mail.set_state(State::Retained);
    rig.mail.report(Halt::Retained, 0);
    assert_eq!(rig.ui.destroy(1).0, Destroyed::Refused);
    assert_eq!(rig.layer.retains(), 2);
    let status = rig.ui.status();
    assert_eq!(
        (status.state, status.halt, status.live),
        (State::Retained, Halt::Retained, true)
    );
}

#[test]
fn every_tick_phase_change_and_detach_wakes_the_render_thread() {
    let mut rig = Rig::active();
    // The render thread is this one: its wakes leave a token here.
    rig.tick(50);
    assert!(woken(), "tick");
    rig.ui.phase(Phase::Inactive, at(60));
    assert!(woken(), "phase");
    rig.ui.detach(1, at(61));
    assert!(woken(), "detach");
    rig.ui.request_frame();
    assert!(woken(), "request");
    rig.ui.memory_warning();
    assert!(woken(), "memory warning");
    assert!(!woken(), "nothing else");
}

#[test]
fn a_memory_warning_asks_for_a_trim_and_a_frame() {
    let rig = Rig::active();
    rig.ui.memory_warning();
    assert!(rig.mail.take_trim());
    assert!(rig.mail.take_request());
    assert!(!rig.mail.take_trim());
}

#[test]
fn the_ui_thread_is_the_first_that_asked() {
    let owner = AtomicU64::new(0);
    assert!(claims(&owner, 5));
    assert!(claims(&owner, 5));
    assert!(!claims(&owner, 6));
}

#[test]
fn a_panic_is_contained_and_sticky() {
    let mail = mailbox();
    let failed = contain(mail, 0, || -> u32 { panic!("injected") });
    assert_eq!(failed, 0);
    assert!(mail.has_panicked());
    assert_eq!(contain(mail, 0, || 7), 7);
    let mut ui: Ui<FakeLayer> = Ui::new(mail);
    ui.configure(HostConfig::default());
    assert_eq!(ui.status().halt, Halt::Failed);
}

#[test]
fn the_state_numbers_are_stable() {
    let states = [
        State::Opening,
        State::Running,
        State::ResizePending,
        State::SurfaceLost,
        State::DeviceLost,
        State::Detaching,
        State::Dropped,
        State::DroppedWithError,
        State::Retained,
    ];
    for (number, state) in (1..).zip(states) {
        assert_eq!(state.as_u32(), number);
        assert_eq!(State::from_u32(number), state);
    }
    assert_eq!(Destroyed::Refused as u32, 0);
    assert_eq!(Destroyed::RetiredWithError as u32, 2);
}
