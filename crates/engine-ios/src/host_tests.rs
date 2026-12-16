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
        self.tick_as(Some(layer), view, PainterId(1), 3.0, ms)
    }

    /// A tick with any layer (or none), painter and scale.
    fn tick_as(
        &mut self,
        layer: Option<&FakeLayer>,
        view: View,
        painter: PainterId,
        scale: f32,
        ms: u64,
    ) -> Ticked {
        let candidate = layer.map(|layer| (layer.pointer(), view));
        let layer = layer.cloned();
        let spawn = || Some(std::thread::current());
        self.ui
            .tick(candidate, scale, painter, at(ms), || layer, spawn)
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
fn configuring_after_an_activation_keeps_it() {
    let mail = mailbox();
    let mut ui: Ui<FakeLayer> = Ui::new(mail);
    ui.phase(Phase::Active, at(0));
    let config = HostConfig {
        settle_ns: 100 * MS,
        ..HostConfig::default()
    };
    assert!(ui.configure(config));
    let layer = FakeLayer::new();
    let mut tick = |ms| {
        let candidate = Some((layer.pointer(), VIEW));
        let retain = || Some(layer.clone());
        ui.tick(candidate, 1.0, PainterId(1), at(ms), retain, || {
            Some(std::thread::current())
        })
    };
    let early = tick(99);
    assert_eq!(early.refusal, Some(Refusal::Unsettled));
    assert!(early.wants_tick, "settling: keep ticking");
    let settled = tick(100);
    assert_eq!(
        (settled.opened, settled.refusal),
        (1, None),
        "the configured interval, measured from the activation before it"
    );
}

#[test]
fn configuring_before_the_activation_measures_from_the_activation() {
    let mail = mailbox();
    let mut ui: Ui<FakeLayer> = Ui::new(mail);
    let config = HostConfig {
        settle_ns: 100 * MS,
        ..HostConfig::default()
    };
    assert!(ui.configure(config));
    let layer = FakeLayer::new();
    let tick = |ui: &mut Ui<FakeLayer>, ms| {
        let candidate = Some((layer.pointer(), VIEW));
        let retain = || Some(layer.clone());
        ui.tick(candidate, 1.0, PainterId(1), at(ms), retain, || {
            Some(std::thread::current())
        })
    };
    let inactive = tick(&mut ui, 500);
    assert_eq!(inactive.refusal, Some(Refusal::Unsettled));
    assert!(!inactive.wants_tick, "not active: nothing to wait for");
    ui.phase(Phase::Active, at(1_000));
    assert_eq!(tick(&mut ui, 1_099).refusal, Some(Refusal::Unsettled));
    assert_eq!(tick(&mut ui, 1_100).opened, 1);
}

#[test]
fn a_tick_that_does_not_own_the_live_surface_changes_nothing_of_it() {
    let mut rig = Rig::active();
    let owner = rig.layer.clone();
    assert_eq!(rig.tick(50).opened, 1);
    assert!(rig.mail.take_request());
    let other = FakeLayer::new();
    let small = View {
        size: (64, 48),
        ..VIEW
    };
    let empty = View {
        size: (0, 0),
        ..VIEW
    };
    let hidden = View {
        hidden: true,
        ..VIEW
    };
    let foreign = [
        (
            Some(&other),
            small,
            PainterId(2),
            "another layer and painter",
        ),
        (Some(&other), small, PainterId(1), "another layer"),
        (Some(&owner), small, PainterId(2), "another painter"),
        (None, small, PainterId(1), "no layer"),
        (None, empty, PainterId(2), "no layer, no size"),
        (Some(&other), empty, PainterId(2), "a zero-sized view"),
        (Some(&other), hidden, PainterId(2), "a hidden view"),
    ];
    for (ms, (layer, view, painter, what)) in (60..).zip(foreign) {
        let ticked = rig.tick_as(layer, view, painter, 1.5, ms);
        assert_eq!(
            (ticked.opened, ticked.refusal, ticked.handle),
            (0, Some(Refusal::Open), 1),
            "{what}"
        );
        assert!(ticked.wants_tick, "{what}: a surface is live, tick again");
        assert_eq!(rig.mail.geometry(), VIEW.size, "{what}: the size stays");
        assert_eq!(rig.mail.scale(), 3.0, "{what}: the scale stays");
        assert!(!rig.mail.take_request(), "{what}: no frame is asked for");
        assert_eq!(rig.mail.painter(), PainterId(1), "{what}");
        assert_eq!(
            rig.mail.layer().map(NonNull::as_ptr),
            Some(owner.pointer()),
            "{what}"
        );
        assert!(
            rig.mail.gate.word().is_open(),
            "{what}: the epoch stays open"
        );
    }
    assert_eq!(other.retains(), 1, "never retained");
    // The owner's own ticks still post its size and visibility.
    let resized = View {
        size: (400, 300),
        ..VIEW
    };
    assert_eq!(
        rig.tick_with(&owner, resized, 80).refusal,
        Some(Refusal::Open)
    );
    assert_eq!(rig.mail.geometry(), (400, 300));
    rig.tick_with(&owner, hidden, 81);
    assert_eq!(rig.mail.geometry(), (0, 0), "hidden by its owner");
}

#[test]
fn another_view_waits_for_the_detach_and_then_opens_its_own() {
    let mut rig = Rig::active();
    rig.tick(50);
    rig.ui.phase(Phase::Inactive, at(60));
    rig.closed_out();
    rig.ui.phase(Phase::Active, at(70));
    let other = FakeLayer::new();
    let small = View {
        size: (64, 48),
        ..VIEW
    };
    // The gate is closed, and the owner would reopen it: the other view is still refused.
    let ticked = rig.tick_as(Some(&other), small, PainterId(2), 2.0, 200);
    assert_eq!((ticked.refusal, ticked.handle), (Some(Refusal::Open), 1));
    assert!(ticked.wants_tick);
    assert_eq!(other.retains(), 1);
    assert_eq!(rig.mail.geometry(), VIEW.size, "the owner's size stays");
    assert!(!rig.mail.gate.word().is_open(), "nothing opened");
    // Detaching: the other view is told so.
    rig.ui.detach(1, at(210));
    let ticked = rig.tick_as(Some(&other), small, PainterId(2), 2.0, 220);
    assert_eq!(ticked.refusal, Some(Refusal::Detaching));
    // Dropped and destroyed: the other view opens a generation of its own.
    rig.closed_out();
    rig.mail.set_state(State::Dropped);
    let (destroyed, entry) = rig.ui.destroy(1);
    assert_eq!(destroyed, Destroyed::Retired);
    drop(entry);
    let ticked = rig.tick_as(Some(&other), small, PainterId(2), 2.0, 230);
    assert_eq!((ticked.opened, ticked.handle), (2, 2));
    assert_eq!(other.retains(), 2);
    assert_eq!(rig.mail.painter(), PainterId(2));
    assert_eq!(rig.mail.geometry(), small.size);
    assert_eq!(rig.mail.scale(), 2.0);
    // Now the first view is the foreign one.
    let ticked = rig.tick_with(&rig.layer.clone(), VIEW, 240);
    assert_eq!(ticked.refusal, Some(Refusal::Open));
    assert_eq!(rig.mail.geometry(), small.size);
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
fn a_wake_sets_no_frame_request() {
    let mut rig = Rig::active();
    rig.tick(50);
    assert!(woken());
    // An on-demand tick asks for nothing; the request of a continuous one is taken here.
    let _ = rig.mail.take_request();
    rig.ui.wake();
    assert!(woken(), "woken");
    assert!(!rig.mail.take_request(), "a wake is not a frame request");
    rig.ui.request_frame();
    assert!(woken());
    assert!(rig.mail.take_request(), "the host's own request");
    // A change: in either mode only a wake. On demand the painter decides; in continuous mode
    // the change is noted, for the next tick's frame.
    rig.ui.set_render_mode(crate::RenderMode::OnDemand);
    assert!(woken());
    rig.ui.changed();
    assert!(woken());
    assert!(!rig.mail.take_request(), "the painter decides");
    assert!(!rig.mail.take_change(), "on demand nothing is noted");
    rig.ui.set_render_mode(crate::RenderMode::Continuous);
    assert!(woken());
    rig.ui.changed();
    rig.ui.changed();
    assert!(woken());
    assert!(!rig.mail.take_request(), "continuous: no frame of its own");
    assert!(rig.mail.take_change(), "but a change, for the next tick");
    assert!(!rig.mail.take_change(), "two changes are one");
}

#[test]
fn the_grace_is_50_ms_down_to_30_hz_and_one_and_a_half_periods_below() {
    assert_eq!(tick_grace(0), CHANGE_GRACE_NS);
    assert_eq!(tick_grace(8 * MS), CHANGE_GRACE_NS);
    assert_eq!(tick_grace(16_666_667), CHANGE_GRACE_NS);
    assert_eq!(tick_grace(33_333_333), CHANGE_GRACE_NS, "30 Hz");
    assert_eq!(tick_grace(40 * MS), 60 * MS);
    assert_eq!(tick_grace(100 * MS), 150 * MS);
    assert_eq!(tick_grace(MAX_TICK_PERIOD_NS), 1_500 * MS);
    assert_eq!(tick_grace(u64::MAX), u64::MAX);
}

#[test]
fn the_period_is_that_of_two_like_intervals() {
    assert_eq!(tick_period(16 * MS, 0), 0, "one interval is no period");
    assert_eq!(tick_period(0, 16 * MS), 0);
    assert_eq!(tick_period(16 * MS, 17 * MS), 17 * MS, "the longer");
    assert_eq!(tick_period(66 * MS, 33 * MS), 66 * MS, "a tick missed");
    assert_eq!(tick_period(33 * MS, 99 * MS), 99 * MS, "two missed");
    assert_eq!(
        tick_period(100 * MS, 33 * MS),
        0,
        "more than three times: a pause"
    );
    assert_eq!(tick_period(600 * MS, 16 * MS), 0);
    assert_eq!(
        tick_period(MAX_TICK_PERIOD_NS, MAX_TICK_PERIOD_NS),
        MAX_TICK_PERIOD_NS
    );
    assert_eq!(tick_period(MAX_TICK_PERIOD_NS + 1, MAX_TICK_PERIOD_NS), 0);
}

#[test]
fn a_continuous_tick_of_the_owner_says_when_the_next_is_expected() {
    let mut rig = Rig::active();
    assert_eq!(rig.mail.next_tick(), Nanos::UNSET);
    rig.tick(10);
    assert_eq!(
        rig.mail.next_tick(),
        Nanos::UNSET,
        "no epoch: no frame asked"
    );
    // The first: no period yet.
    assert_eq!(rig.tick(50).opened, 1);
    assert_eq!(rig.mail.next_tick(), at(100));
    let expected = [
        (66, 116, "one interval: no period"),
        (82, 132, "60 Hz: 50 ms"),
        (182, 232, "a pause is no period"),
        (282, 432, "10 Hz: one and a half periods"),
        (372, 522, "a little early: the longer interval"),
        (1_372, 1_422, "a pause"),
        (2_372, 3_872, "1 Hz"),
        (4_000, 4_050, "a longer interval is no period"),
    ];
    for (ms, next, what) in expected {
        rig.tick(ms);
        assert_eq!(rig.mail.next_tick(), at(next), "{what}");
    }
    // Another layer's tick, or another painter's, is not the owner's: it expects nothing.
    let other = FakeLayer::new();
    rig.tick_with(&other, VIEW, 4_016);
    rig.tick_as(Some(&rig.layer.clone()), VIEW, PainterId(2), 3.0, 4_032);
    assert_eq!(rig.mail.next_tick(), at(4_050));
    // On demand a tick asks for nothing and expects nothing.
    rig.ui.set_render_mode(crate::RenderMode::OnDemand);
    let _ = rig.mail.take_request();
    rig.tick(4_040);
    assert!(!rig.mail.take_request());
    assert_eq!(rig.mail.next_tick(), at(4_050));
    // Nor a tick of a closed epoch.
    rig.ui.set_render_mode(crate::RenderMode::Continuous);
    rig.ui.phase(Phase::Inactive, at(4_044));
    rig.tick(4_048);
    assert!(!rig.mail.take_request());
    assert_eq!(rig.mail.next_tick(), at(4_050));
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
