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
        assert!(ui.configure(HostConfig::default(), at(0)));
        let other = HostConfig {
            settle_ns: 1,
            ..HostConfig::default()
        };
        assert!(!ui.configure(other, at(7)), "the first stays");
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
fn the_first_active_tick_opens_and_retains_the_layer() {
    let mut rig = Rig::active();
    assert_eq!(rig.layer.retains(), 1);
    let ticked = rig.tick(10);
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
    ui.configure(HostConfig::default(), at(0));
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
    let ticked = rig.tick(100);
    assert_eq!(ticked.refusal, Some(Refusal::NotClosedOut));
    assert!(ticked.wants_tick);
    rig.closed_out();
    let ticked = rig.tick(119);
    assert_eq!(ticked.refusal, Some(Refusal::Unsettled));
    assert!(ticked.wants_tick);
    let ticked = rig.tick(120);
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
fn the_lock_pattern_never_opens_a_new_epoch() {
    let mut rig = Rig::active();
    assert_eq!(rig.tick(0).opened, 1);
    close(rig.mail, CloseReason::Resign, || at(60));
    rig.closed_out();
    rig.ui.phase(Phase::Active, at(70));
    assert_eq!(rig.tick(70).refusal, Some(Refusal::Unsettled));
    assert_eq!(rig.tick(89).refusal, Some(Refusal::Unsettled));
    close(rig.mail, CloseReason::Resign, || at(90));
    close(rig.mail, CloseReason::Background, || at(91));
    assert_eq!(rig.tick(120).refusal, Some(Refusal::Unsettled));
    assert_eq!(rig.mail.gate.word().epoch(), 1, "nothing new was opened");
}

#[test]
fn configuring_after_activation_keeps_it() {
    let mail = mailbox();
    let mut rig = Rig {
        ui: Ui::new(mail),
        mail,
        layer: FakeLayer::new(),
    };
    rig.ui.phase(Phase::Active, at(5));
    assert!(rig.ui.configure(HostConfig::default(), at(10)));
    assert_eq!(rig.tick(10).opened, 1);
    assert_eq!(rig.ui.status().startup.opened, Some(Nanos(0)));
}

#[test]
fn either_lifecycle_close_before_configure_makes_the_next_activation_wait() {
    for reason in [CloseReason::Resign, CloseReason::Background] {
        let mail = mailbox();
        let mut rig = Rig {
            ui: Ui::new(mail),
            mail,
            layer: FakeLayer::new(),
        };
        rig.ui.phase(Phase::Active, at(10));
        close(mail, reason, || at(20));
        rig.ui.phase(Phase::Active, at(30));
        let config = HostConfig {
            settle_ns: 100 * MS,
            ..HostConfig::default()
        };
        assert!(rig.ui.configure(config, at(40)));
        let early = rig.tick(129);
        assert_eq!(early.refusal, Some(Refusal::Unsettled), "{reason:?}");
        assert!(early.wants_tick);
        assert_eq!(rig.tick(130).opened, 1);
        assert_eq!(rig.ui.status().startup.opened, Some(Nanos::from_millis(90)));
    }
}

#[test]
fn launch_background_and_view_detach_do_not_count_as_resignations() {
    let mut rig = Rig::new();
    close(rig.mail, CloseReason::Resign, || at(1));
    close(rig.mail, CloseReason::Background, || at(2));
    assert_eq!(rig.tick(3).refusal, Some(Refusal::Unsettled));
    rig.ui.phase(Phase::Active, at(4));
    assert_eq!(rig.tick(4).opened, 1);
    close(rig.mail, CloseReason::Detach, || at(5));
    assert_eq!(rig.mail.app.phase(), Phase::Active);
    rig.closed_out();
    assert_eq!(rig.tick(6).opened, 2);
    assert!(!rig.mail.left_active.load(Ordering::Relaxed));
}

#[test]
fn a_present_mark_also_publishes_the_earlier_device_mark() {
    let mut rig = Rig::active();
    assert_eq!(rig.tick(10).opened, 1);
    assert_eq!(rig.ui.status().startup.device, None);
    let mail = rig.mail;
    std::thread::scope(|scope| {
        let render = scope.spawn(move || {
            mail.note_device_opened(at(20));
            mail.note_present(at(30));
        });
        while !render.is_finished() {
            let status = rig.ui.status();
            assert_eq!(status.presented != 0, status.startup.presented.is_some());
            assert!(status.startup.presented.is_none() || status.startup.device.is_some());
            std::hint::spin_loop();
        }
        render.join().unwrap();
    });
    assert_eq!(
        rig.ui.status().startup,
        StartupMarks {
            opened: Some(Nanos::from_millis(10)),
            device: Some(Nanos::from_millis(20)),
            presented: Some(Nanos::from_millis(30)),
        }
    );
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
    let mut rig = Rig::new();
    assert_eq!(rig.mail.next_tick(), Nanos::UNSET);
    rig.tick(10);
    assert_eq!(
        rig.mail.next_tick(),
        Nanos::UNSET,
        "no epoch: no frame asked"
    );
    // The first: no period yet.
    rig.ui.phase(Phase::Active, at(50));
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
    ui.configure(HostConfig::default(), at(0));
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

fn timed_at(ms: u64, profile: crate::CadenceProfile) -> CadenceTick {
    CadenceTick {
        policy: crate::CadencePolicy {
            profile,
            ..crate::CadencePolicy::default()
        },
        power: crate::CadencePower::default(),
        timing: crate::DisplayLinkTiming {
            host_sample: at(ms),
            timestamp_offset_ns: -(MS as i64),
            target_offset_ns: 15 * MS as i64,
            period_ns: 16 * MS,
        },
    }
}

impl Rig {
    fn timed_as(
        &mut self,
        ms: u64,
        layer: &FakeLayer,
        painter: PainterId,
        view: View,
        timed: CadenceTick,
    ) -> Ticked {
        let retained = layer.clone();
        self.ui.tick_input(
            TickInput {
                candidate: Some((layer.pointer(), view)),
                scale: 3.0,
                painter,
                now: at(ms),
                cadence: Some(timed),
            },
            || Some(retained),
            || Some(std::thread::current()),
        )
    }

    fn timed(&mut self, ms: u64, timed: CadenceTick) -> Ticked {
        let layer = self.layer.clone();
        self.timed_as(ms, &layer, PainterId(1), VIEW, timed)
    }
}

#[test]
fn only_the_owning_layer_and_painter_can_set_timed_policy() {
    use crate::CadenceProfile::*;
    let mut rig = Rig::active();
    let first = rig.timed(10, timed_at(10, Quality60));
    let initial = rig.ui.cadence_status();
    let pending = rig
        .mail
        .cadence
        .pending(first.opened, first.handle)
        .unwrap();
    let foreign = FakeLayer::new();
    assert_eq!(
        rig.timed_as(20, &foreign, PainterId(1), VIEW, timed_at(20, Saver30))
            .refusal,
        Some(Refusal::Open)
    );
    let owner = rig.layer.clone();
    assert_eq!(
        rig.timed_as(21, &owner, PainterId(2), VIEW, timed_at(21, OnDemand))
            .refusal,
        Some(Refusal::Open)
    );
    assert_eq!(rig.ui.cadence_status(), initial);
    assert_eq!(
        rig.mail.cadence.pending(first.opened, first.handle),
        Some(pending)
    );

    rig.timed(30, timed_at(30, OnDemand));
    assert_eq!(rig.mail.frame_mode(), RenderMode::OnDemand);
    assert!(
        rig.mail
            .cadence
            .pending(first.opened, first.handle)
            .is_none()
    );
    assert_eq!(rig.mail.render_mode(), RenderMode::Continuous);
    rig.tick(40);
    assert_eq!(rig.mail.frame_mode(), RenderMode::Continuous);
    assert!(rig.ui.cadence_status().effective.is_none());
}

#[test]
fn fixed_profiles_record_interference_and_adaptive_restores_only_after_stable_cool() {
    use crate::{CadenceAdaptation, CadencePower, CadenceProfile, CadenceReason, CadenceThermal};
    let mut rig = Rig::active();
    let mut fixed = timed_at(10, CadenceProfile::Quality60);
    fixed.power = CadencePower {
        low_power: true,
        thermal: CadenceThermal::Critical,
    };
    rig.timed(10, fixed);
    let current = rig.ui.cadence_status().effective.unwrap();
    assert_eq!(
        (current.profile, current.reason),
        (CadenceProfile::Quality60, CadenceReason::Requested)
    );
    assert!(current.power.interfered());

    let mut adaptive = timed_at(30, CadenceProfile::Balanced60);
    adaptive.policy.adaptation = CadenceAdaptation::Adaptive;
    adaptive.power = CadencePower {
        low_power: false,
        thermal: CadenceThermal::Serious,
    };
    rig.timed(30, adaptive);
    let effective = |rig: &Rig| rig.ui.cadence_status().effective.unwrap();
    assert_eq!(
        (effective(&rig).profile, effective(&rig).reason),
        (CadenceProfile::Saver30, CadenceReason::Thermal)
    );
    for ms in (530..=5030).step_by(500) {
        adaptive.timing = timed_at(ms, CadenceProfile::Balanced60).timing;
        adaptive.power = CadencePower {
            low_power: false,
            thermal: CadenceThermal::Nominal,
        };
        rig.timed(ms, adaptive);
        assert_eq!(effective(&rig).profile, CadenceProfile::Saver30);
        assert_eq!(effective(&rig).reason, CadenceReason::Cooling);
    }
    adaptive.timing = timed_at(5530, CadenceProfile::Balanced60).timing;
    rig.timed(5530, adaptive);
    assert_eq!(effective(&rig).profile, CadenceProfile::Balanced60);
    assert_eq!(effective(&rig).reason, CadenceReason::Requested);

    adaptive.timing = timed_at(5550, CadenceProfile::Balanced60).timing;
    adaptive.power.low_power = true;
    rig.timed(5550, adaptive);
    assert_eq!(effective(&rig).reason, CadenceReason::LowPower);
    let mut saver = timed_at(5600, CadenceProfile::Saver30);
    saver.policy.adaptation = CadenceAdaptation::Adaptive;
    saver.power.thermal = CadenceThermal::Nominal;
    rig.timed(5600, saver);
    assert_eq!(effective(&rig).requested.profile, CadenceProfile::Saver30);
    assert_eq!(
        (effective(&rig).profile, effective(&rig).reason),
        (CadenceProfile::Saver30, CadenceReason::Requested)
    );
}

#[test]
fn stale_ticks_never_post_cues_and_pause_clears_the_previous_epoch() {
    use crate::CadenceProfile::Quality60;
    let mut rig = Rig::active();
    let opened = rig.timed(10, timed_at(10, Quality60));
    let initial = rig
        .mail
        .cadence
        .pending(opened.opened, opened.handle)
        .unwrap();

    let mut expired = timed_at(30, Quality60);
    expired.timing.host_sample = at(12);
    rig.timed(30, expired);
    assert_eq!(rig.ui.cadence_status().counts.late, 1);
    assert_eq!(
        rig.mail.cadence.pending(opened.opened, opened.handle),
        Some(initial)
    );
    let mut invalid = timed_at(31, Quality60);
    invalid.timing.host_sample = at(1000);
    rig.timed(31, invalid);
    assert_eq!(rig.ui.cadence_status().counts.invalid_timing, 1);

    rig.ui.phase(Phase::Background, at(35));
    assert!(
        rig.mail
            .cadence
            .pending(opened.opened, opened.handle)
            .is_none()
    );
    rig.closed_out();
    rig.ui.phase(Phase::Active, at(50));
    let tick = rig.timed(3000, timed_at(3000, Quality60));
    assert_ne!(tick.opened, 0);
    assert_ne!(tick.opened, opened.opened);
    assert_eq!(tick.handle, opened.handle);
    assert!(
        rig.mail
            .cadence
            .pending(opened.opened, opened.handle)
            .is_none()
    );
    assert!(rig.mail.cadence.pending(tick.opened, tick.handle).is_some());
}
