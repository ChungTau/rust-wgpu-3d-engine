use super::*;
use crate::gate::{DEFAULT_SETTLE_NS, Settle};
use crate::ledger::Present;
use crate::ledger::fake::Fake;
use crate::time::MILLISECOND;
use std::sync::Arc;

fn ms(ms: u64) -> Nanos {
    Nanos::from_millis(ms)
}

/// A render thread with one device, driven step by step, and the UI thread's gate.
struct Rig {
    gate: Arc<Gate>,
    barrier: Barrier,
    fake: Fake,
    frame: u64,
    epoch: u64,
    generation: u64,
}

impl Rig {
    /// Epoch 1 open, generation 1, and its device opened at 1 ms.
    fn start(config: BarrierConfig) -> Self {
        let gate = Arc::new(Gate::new());
        let mut fake = Fake::default();
        fake.gate = Some(Arc::clone(&gate));
        fake.now = ms(1);
        let mut rig = Self {
            fake,
            gate,
            barrier: Barrier::new(config),
            frame: 0,
            epoch: 0,
            generation: 1,
        };
        rig.open();
        rig.barrier.begin(1);
        rig.open_device(SectionKind::Open);
        rig
    }

    fn at(&mut self, t: u64) {
        self.fake.now = ms(t);
    }

    fn now(&self) -> Nanos {
        self.fake.now
    }

    fn open(&mut self) -> u64 {
        self.epoch = self.gate.open().expect("closed");
        self.epoch
    }

    fn open_device(&mut self, kind: SectionKind) {
        let gate = Arc::clone(&self.gate);
        let section = self.barrier.admit(&gate, self.epoch, false, &self.fake);
        let section = section.expect("admitted");
        self.fake.section_begin(kind, self.epoch, self.generation);
        self.fake.create();
        let swept = self.fake.section_end(Present::NotApplicable);
        drop(section);
        self.barrier.section_ended(kind, self.now(), swept);
    }

    /// Encodes, and submits and presents if admitted.
    fn frame(&mut self) -> bool {
        self.frame += 1;
        let gate = Arc::clone(&self.gate);
        self.fake
            .frame_begin(self.frame, self.epoch, self.generation);
        self.fake.create();
        let Some(section) = self.barrier.admit(&gate, self.epoch, false, &self.fake) else {
            self.fake.drop_frame(self.frame);
            return false;
        };
        self.fake
            .section_begin(SectionKind::Frame, self.epoch, self.generation);
        let present = self.fake.create();
        self.fake.buffers[present].present = true;
        self.fake.commit_all();
        let swept = self.fake.section_end(Present::Ok);
        drop(section);
        self.barrier
            .section_ended(SectionKind::Frame, self.now(), swept);
        true
    }

    fn close(&self, reason: CloseReason, t: u64) {
        self.gate.close(reason, || ms(t));
    }

    fn acknowledge(&mut self) -> bool {
        let now = self.now();
        self.barrier.acknowledge(&self.gate, &mut self.fake, now)
    }

    fn close_out(&mut self) {
        let now = self.now();
        self.barrier.close_out(&self.gate, &mut self.fake, now);
    }

    fn release(&mut self) -> Release {
        self.barrier.release(&self.gate, &mut self.fake)
    }

    /// The driver finishes everything committed now, and the render thread looks.
    fn finish_all(&mut self) {
        let now = self.now();
        self.fake.finish_all(now);
        self.look(Phase::Active);
    }

    fn look(&mut self, phase: Phase) {
        let now = self.now();
        self.barrier.finish(now, phase, &mut self.fake);
    }

    fn diagnostics(&mut self) -> Diagnostics {
        self.barrier.diagnostics(&mut self.fake)
    }
}

fn rig() -> Rig {
    Rig::start(BarrierConfig::default())
}

// Acknowledging and closing out.

#[test]
fn nothing_is_acknowledged_while_open_or_in_a_section() {
    let mut rig = rig();
    assert!(!rig.acknowledge(), "open");
    let gate = Arc::clone(&rig.gate);
    let section = gate.admit(1).unwrap();
    rig.close(CloseReason::Resign, 2);
    assert!(
        !rig.acknowledge(),
        "a section admitted before the close runs"
    );
    drop(section);
    assert!(rig.acknowledge());
    assert_eq!(rig.barrier.acknowledged(), 1);
    assert!(!rig.acknowledge(), "once");
    assert_eq!(rig.fake.calls.last(), Some(&"snapshot"));
}

#[test]
fn a_close_whose_record_was_never_finished_is_never_acknowledged() {
    let mut rig = rig();
    let gate = Arc::clone(&rig.gate);
    let close = std::panic::AssertUnwindSafe(|| {
        gate.close(CloseReason::Background, || panic!("no clock"));
    });
    assert!(std::panic::catch_unwind(close).is_err());
    assert!(!gate.word().is_open(), "closed all the same");
    assert!(!rig.acknowledge());
    assert_eq!(rig.barrier.closed_out(), 0);
    // So the UI thread never opens again.
    let conditions = OpenConditions {
        now: ms(1_000),
        word: gate.word(),
        view: Some(shown()),
        settled: true,
        detaching: false,
        closed_out: rig.barrier.closed_out(),
        halt: Halt::None,
    };
    let retries = SurfaceRetries::default();
    assert_eq!(may_open(&conditions, &retries), Err(Refusal::NotClosedOut));
}

#[test]
fn an_epoch_is_closed_out_once_everything_in_flight_at_its_close_finished() {
    let mut rig = rig();
    assert!(rig.frame());
    assert!(rig.frame());
    rig.at(5);
    rig.close(CloseReason::Resign, 5);
    assert!(rig.acknowledge());
    rig.close_out();
    assert_eq!(rig.barrier.closed_out(), 0);
    assert!(rig.barrier.is_waiting(Phase::Inactive));
    rig.at(6);
    rig.fake.finish_all(ms(6));
    let last = rig.fake.buffers.len() - 1;
    rig.fake.buffers[last].completed = None;
    rig.close_out();
    assert_eq!(rig.barrier.closed_out(), 0, "one left");
    rig.fake.complete(last, ms(7));
    rig.at(7);
    rig.close_out();
    assert_eq!(rig.barrier.closed_out(), 1);
    rig.look(Phase::Inactive);
    assert!(!rig.barrier.is_waiting(Phase::Inactive));
    // The next epoch.
    assert_eq!(rig.open(), 2);
    assert_eq!(rig.barrier.closed_out(), 1);
    assert_eq!(rig.diagnostics().epochs_closed_out, 1);
}

#[test]
fn an_epoch_that_committed_nothing_closes_out_at_once() {
    let mut rig = rig();
    rig.close(CloseReason::Detach, 2);
    assert!(rig.acknowledge());
    rig.close_out();
    assert_eq!(rig.barrier.closed_out(), 1);
}

// Frames in flight and admission.

#[test]
fn at_most_two_frames_are_in_flight() {
    let mut rig = rig();
    assert!(rig.frame());
    assert!(rig.barrier.has_room_for_frame());
    assert!(rig.frame());
    assert_eq!(rig.barrier.frames_in_flight(), MAX_FRAMES_IN_FLIGHT);
    assert!(!rig.barrier.has_room_for_frame());
    assert_eq!(rig.barrier.unfinished_since(), Some(ms(1)));
    rig.at(3);
    rig.finish_all();
    assert_eq!(rig.barrier.frames_in_flight(), 0);
    assert_eq!(rig.barrier.unfinished_since(), None);
}

#[test]
fn admission_is_refused_when_the_records_are_nearly_full_or_the_device_reported() {
    let mut rig = rig();
    rig.frame += 1;
    rig.fake.frame_begin(rig.frame, 1, 1);
    while !rig.fake.nearly_full() {
        rig.fake.create();
    }
    let gate = Arc::clone(&rig.gate);
    assert!(rig.barrier.admit(&gate, 1, false, &rig.fake).is_none());
    rig.fake.drop_frame(rig.frame);
    assert!(rig.frame(), "room again");
    assert!(rig.barrier.admit(&gate, 1, true, &rig.fake).is_none());
    assert!(rig.barrier.admit(&gate, 2, false, &rig.fake).is_none());
    assert_eq!(rig.diagnostics().admissions_refused, 3);
}

#[test]
fn a_stale_frame_is_never_admitted_after_a_reopening() {
    let mut rig = rig();
    rig.close(CloseReason::Resign, 2);
    assert!(rig.acknowledge());
    rig.close_out();
    let stale = rig.epoch;
    rig.open();
    let gate = Arc::clone(&rig.gate);
    assert!(rig.barrier.admit(&gate, stale, false, &rig.fake).is_none());
    assert!(
        rig.barrier
            .admit(&gate, rig.epoch, false, &rig.fake)
            .is_some()
    );
}

// Release.

#[test]
fn a_detach_after_a_resign_drops_the_surface_once_everything_finished() {
    let mut rig = rig();
    assert!(rig.frame());
    rig.close(CloseReason::Resign, 2);
    assert!(rig.barrier.detach(ms(3)));
    assert!(!rig.barrier.detach(ms(4)), "once");
    assert!(rig.barrier.is_detaching());
    assert_eq!(rig.release(), Release::Wait, "not acknowledged");
    assert!(rig.acknowledge());
    assert_eq!(rig.release(), Release::Wait, "in flight");
    rig.at(5);
    rig.finish_all();
    assert_eq!(rig.release(), Release::Drop { errored: false });
    rig.barrier.dropped(false, ms(5));
    assert!(!rig.barrier.is_detaching());
    assert!(rig.barrier.was_asked_to_detach());
    assert_eq!(rig.release(), Release::Wait, "dropped already");
    let diagnostics = rig.diagnostics();
    assert_eq!(diagnostics.generations_dropped, 1);
    assert_eq!(diagnostics.halt, Halt::None);
}

#[test]
fn nothing_is_released_before_the_close_is_acknowledged() {
    let mut rig = rig();
    assert!(rig.frame());
    rig.at(2);
    rig.finish_all();
    rig.barrier.detach(ms(3));
    assert_eq!(rig.release(), Release::Wait, "open");
    rig.close(CloseReason::Detach, 3);
    assert_eq!(rig.release(), Release::Wait, "closed, not acknowledged");
    assert!(rig.acknowledge());
    assert_eq!(rig.release(), Release::Drop { errored: false });
    // Without a detach, nothing.
    let mut rig = Rig::start(BarrierConfig::default());
    rig.close(CloseReason::Background, 2);
    assert!(rig.acknowledge());
    assert_eq!(rig.release(), Release::Wait);
}

#[test]
fn no_time_that_passes_releases_anything() {
    let mut rig = rig();
    assert!(rig.frame());
    rig.close(CloseReason::Detach, 2);
    rig.barrier.detach(ms(2));
    assert!(rig.acknowledge());
    for hours in 1..=24 {
        rig.at(hours * 3_600_000);
        rig.look(Phase::Active);
        rig.close_out();
        assert_eq!(rig.release(), Release::Wait);
    }
    assert_eq!(rig.barrier.halt(), Halt::None, "no timeout set");
    assert_eq!(rig.barrier.closed_out(), 0);
}

#[test]
fn a_finish_timeout_quarantines_admission_until_the_buffers_finish() {
    let config = BarrierConfig {
        finish_timeout_ns: Some(1_000 * MILLISECOND),
    };
    let mut rig = Rig::start(config);
    assert!(rig.frame());
    // Not in the background.
    rig.at(5_000);
    rig.look(Phase::Background);
    assert_eq!(rig.barrier.halt(), Halt::None);
    rig.look(Phase::Active);
    assert_eq!(rig.barrier.halt(), Halt::Quarantined);
    assert!(!rig.frame(), "refused");
    rig.barrier.detach(ms(5_000));
    rig.close(CloseReason::Detach, 5_000);
    assert!(rig.acknowledge());
    assert_eq!(rig.release(), Release::Wait, "quarantine releases nothing");
    rig.finish_all();
    assert_eq!(rig.barrier.halt(), Halt::None);
    assert_eq!(rig.release(), Release::Drop { errored: false });
}

#[test]
fn a_native_error_still_drops_the_surface() {
    let mut rig = rig();
    assert!(rig.frame());
    rig.fake.buffers[1].error = true;
    rig.at(2);
    rig.finish_all();
    rig.close(CloseReason::Detach, 3);
    rig.barrier.detach(ms(3));
    assert!(rig.acknowledge());
    assert_eq!(rig.release(), Release::Drop { errored: true });
    rig.barrier.dropped(true, ms(3));
    assert_eq!(rig.diagnostics().generations_dropped_with_error, 1);
}

#[test]
fn a_missing_record_retains_the_surface_for_good() {
    let mut rig = rig();
    assert!(rig.frame());
    rig.fake.unseen(0);
    rig.close(CloseReason::Detach, 2);
    rig.barrier.detach(ms(2));
    assert!(rig.acknowledge());
    // Halted at the incomplete snapshot already, before the detach decides anything.
    assert_eq!(rig.barrier.halt(), Halt::Retained);
    assert_eq!(rig.diagnostics().generations_retained, 0);
    assert_eq!(
        rig.release(),
        Release::Wait,
        "not while known buffers may finish"
    );
    rig.at(3);
    rig.finish_all();
    let reason = MissingReason::Unseen;
    assert_eq!(rig.release(), Release::Retain(reason));
    rig.barrier.retained(reason, ms(3));
    assert_eq!(rig.barrier.halt(), Halt::Retained);
    assert!(!rig.barrier.is_detaching());
    let diagnostics = rig.diagnostics();
    assert_eq!(diagnostics.generations_retained, 1);
    assert_eq!(diagnostics.retained_reason, Some(reason));
    assert_eq!(diagnostics.ledger.missing, Some(reason));
    // No new epoch.
    rig.close_out();
    let conditions = OpenConditions {
        now: ms(1_000),
        word: rig.gate.word(),
        view: Some(shown()),
        settled: true,
        detaching: false,
        closed_out: rig.barrier.closed_out(),
        halt: rig.barrier.halt(),
    };
    let retries = SurfaceRetries::default();
    assert_eq!(may_open(&conditions, &retries), Err(Refusal::Halted));
    // A worse halt still raises it; nothing lowers it.
    rig.barrier.stop(Halt::None);
    assert_eq!(rig.barrier.halt(), Halt::Retained);
    rig.barrier.stop(Halt::Failed);
    assert_eq!(rig.barrier.halt(), Halt::Failed);
}

#[test]
fn a_record_the_test_says_is_missing_retains_too() {
    for reason in [
        MissingReason::Forwarded,
        MissingReason::HandlerAfterLetGo,
        MissingReason::Handler,
        MissingReason::Presents,
        MissingReason::Uncommitted,
    ] {
        let mut rig = rig();
        assert!(rig.frame());
        rig.fake.missing = Some(reason);
        rig.close(CloseReason::Detach, 2);
        rig.barrier.detach(ms(2));
        assert!(rig.acknowledge());
        assert_eq!(rig.barrier.halt(), Halt::Retained, "{}", reason.name());
        assert_eq!(rig.release(), Release::Wait);
        rig.finish_all();
        assert_eq!(rig.release(), Release::Retain(reason), "{}", reason.name());
        rig.barrier.retained(reason, ms(2));
        assert_eq!(rig.diagnostics().generations_retained, 1);
    }
}

// An incomplete ledger, without a detach.

/// What the UI thread would decide with the render thread's published numbers, the app settled
/// and the view shown.
fn may_reopen(rig: &Rig) -> Result<(), Refusal> {
    let conditions = OpenConditions {
        now: ms(1_000),
        word: rig.gate.word(),
        view: Some(shown()),
        settled: true,
        detaching: false,
        closed_out: rig.barrier.closed_out(),
        halt: rig.barrier.halt(),
    };
    may_open(&conditions, &SurfaceRetries::default())
}

/// The state of a barrier that may not open another epoch for lack of proof, and has retained no
/// generation (nothing was detached).
fn assert_incomplete(rig: &mut Rig, reason: MissingReason) {
    let epoch = rig.barrier.acknowledged();
    assert_eq!(rig.barrier.halt(), Halt::Retained, "{}", reason.name());
    assert_ne!(rig.barrier.closed_out(), epoch, "{}", reason.name());
    assert_eq!(may_reopen(rig), Err(Refusal::Halted), "{}", reason.name());
    let diagnostics = rig.diagnostics();
    assert_eq!(diagnostics.retained_reason, Some(reason));
    assert_eq!(diagnostics.generations_retained, 0, "nothing was detached");
    assert_eq!(diagnostics.epochs_closed_out, 0);
    assert_eq!(diagnostics.last_closed.and_then(|c| c.closed_out_at), None);
}

/// The review's reproduction (finding H2): a record goes missing in an open epoch, the app resigns
/// without detaching, every known buffer finishes and the app becomes active again.
#[test]
fn an_unseen_record_after_a_resign_opens_no_epoch() {
    let mut rig = rig();
    assert!(rig.frame());
    rig.fake.unseen(0);
    rig.close(CloseReason::Resign, 2);
    rig.at(2);
    assert!(rig.acknowledge());
    rig.at(3);
    rig.finish_all();
    rig.close_out();
    assert_eq!(
        rig.diagnostics().ledger.missing,
        Some(MissingReason::Unseen)
    );
    assert_incomplete(&mut rig, MissingReason::Unseen);
    // Nor does the gate admit anything in a newer epoch, if one were opened all the same.
    rig.open();
    assert!(!rig.frame(), "no frame without proof");
}

#[test]
fn an_incomplete_snapshot_halts_at_the_acknowledgment() {
    let mut rig = rig();
    assert!(rig.frame());
    rig.fake.unseen(0);
    rig.close(CloseReason::Resign, 2);
    assert_eq!(rig.barrier.halt(), Halt::None, "nothing looked yet");
    assert!(rig.acknowledge());
    assert_eq!(rig.barrier.halt(), Halt::Retained, "before any close-out");
    assert_eq!(rig.barrier.acknowledged(), 1, "acknowledged all the same");
    // Nothing runs any more, so nothing keeps the render thread looking.
    rig.at(2);
    rig.finish_all();
    rig.close_out();
    assert!(!rig.barrier.is_waiting(Phase::Active));
    assert_incomplete(&mut rig, MissingReason::Unseen);
}

#[test]
fn a_record_that_goes_missing_after_the_acknowledgment_blocks_the_close_out() {
    let mut rig = rig();
    assert!(rig.frame());
    rig.close(CloseReason::Resign, 2);
    assert!(rig.acknowledge());
    assert_eq!(rig.barrier.halt(), Halt::None, "complete at the snapshot");
    rig.fake.unseen(0);
    rig.at(3);
    rig.finish_all();
    rig.close_out();
    assert_incomplete(&mut rig, MissingReason::Unseen);
    // Also a record missing only after the close-out halts before the next epoch.
    let mut rig = Rig::start(BarrierConfig::default());
    assert!(rig.frame());
    rig.close(CloseReason::Resign, 2);
    assert!(rig.acknowledge());
    rig.at(3);
    rig.finish_all();
    rig.close_out();
    assert_eq!(rig.barrier.closed_out(), 1);
    rig.fake.forward(0);
    rig.close_out();
    assert_eq!(rig.barrier.halt(), Halt::Retained);
    assert_eq!(may_reopen(&rig), Err(Refusal::Halted));
    assert_eq!(
        rig.diagnostics().retained_reason,
        Some(MissingReason::Forwarded)
    );
}

#[test]
fn a_forwarded_selector_blocks_the_next_epoch() {
    for reason in [
        MissingReason::Forwarded,
        MissingReason::HandlerAfterLetGo,
        MissingReason::Handler,
        MissingReason::Presents,
        MissingReason::Uncommitted,
    ] {
        let mut rig = rig();
        assert!(rig.frame());
        rig.fake.missing = Some(reason);
        rig.close(CloseReason::Resign, 2);
        assert!(rig.acknowledge());
        rig.at(3);
        rig.finish_all();
        rig.close_out();
        assert_incomplete(&mut rig, reason);
    }
    // The observer's own count, not the test's word.
    let mut rig = rig();
    assert!(rig.frame());
    rig.fake.forward(0);
    rig.close(CloseReason::Resign, 2);
    assert!(rig.acknowledge());
    rig.at(3);
    rig.finish_all();
    rig.close_out();
    assert_incomplete(&mut rig, MissingReason::Forwarded);
}

#[test]
fn a_late_handler_failure_refuses_admission() {
    let mut rig = rig();
    assert!(rig.frame());
    rig.at(2);
    rig.finish_all();
    let refused = rig.diagnostics().admissions_refused;
    // The gate is still open: nothing was closed or acknowledged.
    rig.fake.missing = Some(MissingReason::Handler);
    let gate = Arc::clone(&rig.gate);
    assert!(
        rig.barrier
            .admit(&gate, rig.epoch, false, &rig.fake)
            .is_none()
    );
    let diagnostics = rig.diagnostics();
    assert_eq!(diagnostics.admissions_refused, refused + 1);
    assert_eq!(diagnostics.halt, Halt::Retained);
    assert_eq!(diagnostics.retained_reason, Some(MissingReason::Handler));
    // For good.
    rig.fake.missing = None;
    assert!(!rig.frame());
}

#[test]
fn a_completed_handler_that_fails_while_open_refuses_admission() {
    let mut rig = rig();
    assert!(rig.frame());
    // The frame's encoded buffer: its completed handler panics.
    rig.fake.buffers[1].panicked = true;
    rig.at(2);
    rig.look(Phase::Active);
    assert_eq!(rig.barrier.halt(), Halt::None, "nothing admitted yet");
    assert!(!rig.frame());
    assert_eq!(rig.barrier.halt(), Halt::Retained);
    assert_eq!(
        rig.diagnostics().retained_reason,
        Some(MissingReason::Handler)
    );
    // A detach still retains the generation, once the rest finished.
    rig.close(CloseReason::Detach, 3);
    rig.barrier.detach(ms(3));
    assert!(rig.acknowledge());
    rig.finish_all();
    assert_eq!(rig.release(), Release::Retain(MissingReason::Handler));
}

#[test]
fn an_incomplete_ledger_still_drains_and_a_later_detach_retains() {
    let mut rig = rig();
    assert!(rig.frame());
    assert!(rig.frame());
    rig.fake.unseen(0);
    rig.close(CloseReason::Resign, 2);
    assert!(rig.acknowledge());
    assert_eq!(rig.barrier.halt(), Halt::Retained);
    assert_eq!(rig.barrier.frames_in_flight(), 2);
    assert!(rig.barrier.is_waiting(Phase::Inactive), "known work drains");
    rig.at(3);
    rig.finish_all();
    rig.close_out();
    assert_eq!(rig.barrier.frames_in_flight(), 0, "drained");
    assert_eq!(
        rig.diagnostics().ledger.listed,
        0,
        "every known record settled"
    );
    assert!(!rig.barrier.is_waiting(Phase::Inactive));
    // The app detaches later: missing proof retains, never drops.
    rig.barrier.detach(ms(4));
    assert!(rig.barrier.is_detaching());
    assert!(rig.barrier.is_waiting(Phase::Inactive));
    assert_eq!(rig.release(), Release::Retain(MissingReason::Unseen));
    rig.barrier.retained(MissingReason::Unseen, ms(4));
    let diagnostics = rig.diagnostics();
    assert_eq!(diagnostics.generations_retained, 1);
    assert_eq!(diagnostics.generations_dropped, 0);
    assert_eq!(diagnostics.retained_reason, Some(MissingReason::Unseen));
    assert_eq!(diagnostics.halt, Halt::Retained);
    assert!(!rig.barrier.is_detaching());
}

#[test]
fn a_poisoned_render_thread_acknowledges_and_releases_nothing() {
    let mut rig = rig();
    assert!(rig.frame());
    rig.at(2);
    rig.finish_all();
    rig.barrier.detach(ms(2));
    rig.close(CloseReason::Detach, 2);
    rig.barrier.stop(Halt::Poisoned);
    assert!(!rig.acknowledge());
    assert_eq!(rig.release(), Release::Wait);

    // Also once acknowledged.
    let mut rig = Rig::start(BarrierConfig::default());
    rig.barrier.detach(ms(2));
    rig.close(CloseReason::Detach, 2);
    assert!(rig.acknowledge());
    rig.barrier.stop(Halt::Poisoned);
    assert_eq!(rig.release(), Release::Wait);
}

#[test]
fn a_failed_render_thread_still_retires_its_generation() {
    let mut rig = rig();
    assert!(rig.frame());
    rig.barrier.stop(Halt::Failed);
    assert!(!rig.frame(), "nothing new is admitted");
    rig.at(2);
    rig.finish_all();
    rig.barrier.detach(ms(2));
    rig.close(CloseReason::Detach, 2);
    assert!(rig.acknowledge());
    assert_eq!(rig.release(), Release::Drop { errored: false });
}

#[test]
fn a_device_is_rebuilt_once_and_a_second_loss_fails() {
    let mut rig = rig();
    assert!(!rig.barrier.lost_a_device());
    rig.barrier.device_lost();
    assert!(rig.barrier.lost_a_device());
    assert_eq!(rig.barrier.halt(), Halt::None);
    rig.close(CloseReason::Detach, 2);
    assert!(rig.acknowledge());
    rig.close_out();
    rig.open();
    rig.generation = 2;
    rig.barrier.begin(2);
    rig.open_device(SectionKind::Rebuild);
    assert!(rig.frame());
    rig.barrier.device_lost();
    assert_eq!(rig.barrier.halt(), Halt::Failed);
    assert_eq!(rig.diagnostics().device_losses, 2);
}

#[test]
fn a_detach_request_without_a_generation_is_nothing() {
    let mut barrier = Barrier::new(BarrierConfig::default());
    assert!(!barrier.detach(ms(1)));
    assert!(!barrier.is_detaching());
    barrier.dropped(false, ms(1));
    barrier.retained(MissingReason::Unseen, ms(1));
    assert_eq!(barrier.halt(), Halt::None);
    assert_eq!(barrier.generation(), None);
}

#[test]
fn halt_levels_round_trip_and_are_ordered() {
    let levels = [
        Halt::None,
        Halt::Quarantined,
        Halt::Retained,
        Halt::Failed,
        Halt::Poisoned,
    ];
    for level in levels {
        assert_eq!(Halt::from_u32(level.as_u32()), level);
    }
    assert!(levels.windows(2).all(|pair| pair[0] < pair[1]));
    assert_eq!(Halt::from_u32(99), Halt::Poisoned, "unknown reads as worst");
}

// Opening.

fn shown() -> View {
    View {
        in_window: true,
        hidden: false,
        size: (640, 480),
    }
}

#[test]
fn opening_needs_every_condition_and_reports_the_first_that_fails() {
    let gate = Gate::new();
    gate.open();
    let mut c = OpenConditions {
        now: ms(1_000),
        word: gate.word(),
        view: None,
        settled: false,
        detaching: true,
        closed_out: 0,
        halt: Halt::Failed,
    };
    let mut retries = SurfaceRetries::default();
    retries.lost(ms(1_000));
    assert_eq!(may_open(&c, &retries), Err(Refusal::Open));
    gate.close(CloseReason::Resign, || ms(1_000));
    c.word = gate.word();
    assert_eq!(may_open(&c, &retries), Err(Refusal::Halted));
    c.halt = Halt::Quarantined;
    assert_eq!(may_open(&c, &retries), Err(Refusal::Halted));
    c.halt = Halt::None;
    assert_eq!(may_open(&c, &retries), Err(Refusal::Detaching));
    c.detaching = false;
    assert_eq!(may_open(&c, &retries), Err(Refusal::NotClosedOut));
    c.closed_out = 1;
    assert_eq!(may_open(&c, &retries), Err(Refusal::Unsettled));
    c.settled = true;
    assert_eq!(may_open(&c, &retries), Err(Refusal::NoView));
    for view in [
        View {
            hidden: true,
            ..shown()
        },
        View {
            in_window: false,
            ..shown()
        },
        View {
            size: (0, 480),
            ..shown()
        },
    ] {
        c.view = Some(view);
        assert_eq!(may_open(&c, &retries), Err(Refusal::NoView));
    }
    c.view = Some(shown());
    assert_eq!(may_open(&c, &retries), Err(Refusal::SurfaceRetry));
    c.now = ms(1_100);
    assert_eq!(may_open(&c, &retries), Ok(()));
    let order = [
        Refusal::Open,
        Refusal::Halted,
        Refusal::Detaching,
        Refusal::NotClosedOut,
        Refusal::Unsettled,
        Refusal::NoView,
        Refusal::SurfaceRetry,
    ];
    let values = order.map(Refusal::as_u32);
    assert_eq!(values, [1, 2, 3, 4, 5, 6, 7]);
}

/// Locking a device may produce a brief activation between two resignations, followed almost at
/// once by the background entry. None may open an epoch.
#[test]
fn a_brief_spurious_activation_never_opens() {
    for interval_ms in [25, 50] {
        for spurious_ms in [5, 12, 16, 20] {
            let mut settle = Settle::new(interval_ms * MILLISECOND);
            assert_eq!(settle.settled(Phase::Active, ms(1)), None, "never active");
            settle.activated(ms(10));
            assert_eq!(settle.settled(Phase::Active, ms(10)), Some(ms(10)));
            settle.left_active();
            settle.activated(ms(100));
            for t in 100..100 + spurious_ms {
                assert_eq!(settle.settled(Phase::Active, ms(t)), None);
            }
            // Resigned, then backgrounded: never settled while not active.
            settle.left_active();
            for t in 100 + spurious_ms..1_000 {
                assert_eq!(settle.settled(Phase::Inactive, ms(t)), None);
                assert_eq!(settle.settled(Phase::Background, ms(t)), None);
            }
            // A real activation, later, settles after the interval.
            settle.activated(ms(2_000));
            let settled = ms(2_000 + interval_ms);
            assert_eq!(
                settle.settled(Phase::Active, ms(2_000 + interval_ms - 1)),
                None
            );
            assert_eq!(settle.settled(Phase::Active, settled), Some(settled));
        }
    }
    assert_eq!(Settle::default().interval(), DEFAULT_SETTLE_NS);
}

#[test]
fn a_lost_surface_is_recreated_at_most_twice_per_activation_with_backoff() {
    let mut retries = SurfaceRetries::default();
    assert!(retries.allowed(ms(0)));
    retries.lost(ms(1_000));
    assert!(!retries.allowed(ms(1_099)));
    assert!(retries.allowed(ms(1_100)));
    retries.lost(ms(1_100));
    assert!(!retries.allowed(ms(1_299)));
    assert!(retries.allowed(ms(1_300)));
    retries.lost(ms(1_300));
    assert_eq!(retries.losses(), 3);
    assert!(!retries.allowed(ms(1_000_000)), "until the next activation");
    retries.activated();
    assert!(retries.allowed(ms(1_000_001)));
    assert_eq!(retries.losses(), 0);
}

// Diagnostics.

#[test]
fn the_last_closed_epoch_is_described() {
    let mut rig = rig();
    rig.at(2);
    assert!(rig.frame());
    rig.at(5);
    rig.close(CloseReason::Resign, 5);
    rig.at(6);
    assert!(rig.acknowledge());
    rig.close(CloseReason::Background, 8);
    rig.at(10);
    rig.fake.finish_all(ms(10));
    rig.close_out();
    let diagnostics = rig.diagnostics();
    let last = diagnostics.last_closed.expect("closed");
    assert_eq!(
        last,
        EpochDiagnostics {
            epoch: 1,
            generation: Some(1),
            reason: CloseReason::Resign,
            closed_at: ms(5),
            background_at: Some(ms(8)),
            acknowledged_at: ms(6),
            closed_out_at: Some(ms(10)),
            in_flight_at_close: 3,
            committed: 3,
            committed_after_close: 0,
            scheduled: 3,
            finished: 3,
            errored: 0,
            last_commit: ms(2),
            last_scheduled: ms(10),
            last_finished: ms(10),
            all_finished_at: Some(ms(10)),
        }
    );
    assert_eq!(last.close_to_last_commit_ns(), Some(0));
    assert_eq!(last.close_to_all_finished_ns(), Some(5 * MILLISECOND));
    assert!(last.scheduled_after_background());
    assert!(last.finished_after_background());
    assert_eq!(diagnostics.ledger.commits_after_close, 0);
    assert_eq!(diagnostics.closed_out, 1);
    assert_eq!(diagnostics.acknowledged, 1);
}

#[test]
fn work_finished_before_the_background_entry_is_not_after_it() {
    let mut rig = rig();
    rig.at(2);
    assert!(rig.frame());
    rig.close(CloseReason::Resign, 3);
    rig.at(4);
    assert!(rig.acknowledge());
    rig.fake.finish_all(ms(4));
    rig.at(5);
    rig.close_out();
    rig.close(CloseReason::Background, 9);
    rig.close_out();
    let last = rig.diagnostics().last_closed.unwrap();
    assert_eq!(
        last.background_at,
        Some(ms(9)),
        "a later entry still recorded"
    );
    assert!(!last.scheduled_after_background());
    assert!(!last.finished_after_background());
    assert_eq!(last.close_to_all_finished_ns(), Some(MILLISECOND));
}

#[test]
fn an_epoch_without_work_finishes_at_its_close() {
    let mut rig = rig();
    rig.close(CloseReason::Detach, 2);
    rig.at(3);
    assert!(rig.acknowledge());
    rig.close_out();
    let last = rig.diagnostics().last_closed.unwrap();
    assert_eq!(last.close_to_last_commit_ns(), None);
    assert_eq!(last.close_to_all_finished_ns(), Some(0));
    assert_eq!(last.reason, CloseReason::Detach);
}
