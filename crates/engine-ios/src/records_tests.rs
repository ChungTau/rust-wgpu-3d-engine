use super::*;
use crate::time::{MILLISECOND, ManualClock};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// Milliseconds after the start of a test.
fn at(ms: f64) -> Nanos {
    Nanos(1_000 * MILLISECOND + (ms * MILLISECOND as f64).round() as u64)
}

#[derive(Clone)]
struct Native {
    status: Rc<Cell<u64>>,
    label: Rc<RefCell<&'static str>>,
}

impl Buffer for Native {
    fn status(&self) -> u64 {
        self.status.get()
    }

    fn has_label(&self, label: &str) -> bool {
        *self.label.borrow() == label
    }
}

/// The test's wgpu and driver. Every buffer it made, by index.
struct Rig {
    clock: Arc<ManualClock>,
    records: Records<Native>,
    counters: Vec<Arc<Counters>>,
    made: Vec<(Native, Arc<Outcome>)>,
}

impl Rig {
    fn new() -> Self {
        let clock = Arc::new(ManualClock::new(at(0.0)));
        Self {
            records: Records::new(clock.clone()),
            clock,
            counters: Vec::new(),
            made: Vec::new(),
        }
    }

    /// With a device, whose own staged writes are buffer 0.
    fn open() -> Self {
        let mut rig = Self::new();
        rig.open_device(SectionKind::Open, 1, 1);
        rig
    }

    /// Moves the records' clock.
    fn set(&self, ms: f64) {
        self.clock.set(at(ms));
    }

    fn open_device(&mut self, kind: SectionKind, epoch: u64, generation: u64) -> usize {
        self.records.section_begin(kind, epoch, generation);
        let counters = Arc::new(Counters::default());
        self.counters.push(Arc::clone(&counters));
        self.records.add_device(counters);
        let writes = self.create(PENDING_WRITES_LABEL);
        let swept = self.records.section_end(Present::NotApplicable);
        assert_eq!((swept.committed, swept.presents_seen), (0, 0));
        writes
    }

    fn create(&mut self, label: &'static str) -> usize {
        let device = self.counters.len();
        let native = Native {
            status: Rc::new(Cell::new(NOT_ENQUEUED)),
            label: Rc::new(RefCell::new(label)),
        };
        let outcome = Outcome::new(&self.counters[device - 1]);
        self.made.push((native.clone(), Arc::clone(&outcome)));
        self.records
            .created(DeviceId(device as u64), native, outcome);
        self.made.len() - 1
    }

    fn commit(&self, index: usize) {
        self.made[index].0.status.set(COMMITTED);
    }

    /// What is let go was dropped by wgpu, and is not committed.
    fn commit_all(&self) {
        let left = |(native, outcome): &&(Native, Arc<Outcome>)| {
            native.status.get() < COMMITTED && !outcome.has(LET_GO)
        };
        for (native, _) in self.made.iter().filter(left) {
            native.status.set(COMMITTED);
        }
    }

    fn scheduled(&self, index: usize, ms: f64, status: u64) {
        let (native, outcome) = &self.made[index];
        native.status.set(status);
        let t = at(ms);
        outcome.scheduled(&move || t, || status);
    }

    fn schedule(&self, index: usize, ms: f64) {
        self.scheduled(index, ms, SCHEDULED);
    }

    fn completed(&self, index: usize, ms: f64, status: u64) {
        self.completed_with(index, ms, status, None);
    }

    /// As `completed`, with the GPU start and end in seconds that the driver reports.
    fn completed_with(&self, index: usize, ms: f64, status: u64, gpu: Option<(f64, f64)>) {
        let (native, outcome) = &self.made[index];
        native.status.set(status);
        let error = (status == ERROR).then_some(7);
        let t = at(ms);
        outcome.completed(&move || t, || status, || error, || gpu);
    }

    fn complete(&self, index: usize, ms: f64) {
        self.completed(index, ms, COMPLETED);
    }

    /// The completed handler panics: it reads nothing.
    fn panic(&self, index: usize) {
        self.made[index].1.completed_panicked();
    }

    fn finish_one(&self, index: usize, ms: f64) {
        self.schedule(index, ms);
        self.complete(index, ms);
    }

    fn finish_but(&self, left: usize, ms: f64) {
        let others = (0..self.made.len()).filter(|index| *index != left);
        others.for_each(|index| self.finish_one(index, ms));
    }

    /// Everything committed is scheduled and completed, unless it already is.
    fn finish(&self, ms: f64) {
        for (index, (native, outcome)) in self.made.iter().enumerate() {
            if native.status.get() >= COMMITTED {
                if outcome.scheduled_ran().is_none() {
                    self.schedule(index, ms);
                }
                if outcome.completed_ran().is_none() {
                    self.complete(index, ms);
                }
            }
        }
    }

    fn encode(&mut self, frame: u64, epoch: u64, generation: u64) {
        self.records.frame_begin(frame, epoch, generation);
        for _ in 0..3 {
            self.create("");
        }
    }

    /// Submits and presents what is encoded: the committed buffers.
    fn section(&mut self, epoch: u64, generation: u64, presents: usize) -> Swept {
        self.records
            .section_begin(SectionKind::Frame, epoch, generation);
        self.create("(wgpu internal) Signal");
        for _ in 0..presents {
            self.create(PRESENT_LABEL);
        }
        self.commit_all();
        self.records.section_end(Present::Ok)
    }

    fn frame(&mut self, frame: u64, epoch: u64, generation: u64) -> Swept {
        self.encode(frame, epoch, generation);
        self.section(epoch, generation, 1)
    }

    fn upload(&mut self, epoch: u64, generation: u64) -> Swept {
        self.records
            .section_begin(SectionKind::Upload, epoch, generation);
        self.create(PENDING_WRITES_LABEL);
        self.create("");
        self.commit_all();
        self.records.section_end(Present::NotApplicable)
    }

    fn listed(&self) -> usize {
        self.records.listed()
    }

    fn snapshot(&mut self, ms: f64, epoch: u64) -> Snapshot {
        self.set(ms);
        self.records.snapshot(epoch)
    }

    fn held(&self, index: usize) -> bool {
        Rc::strong_count(&self.made[index].0.status) == 2
    }
}

/// Epoch 1 with one committed buffer of an upload, closed at 10 ms.
fn closed() -> Rig {
    let mut rig = Rig::new();
    rig.counters.push(Arc::default());
    rig.records.add_device(Arc::clone(&rig.counters[0]));
    rig.records.section_begin(SectionKind::Upload, 1, 1);
    rig.create("");
    rig.commit(0);
    let swept = rig.records.section_end(Present::NotApplicable);
    assert_eq!(swept.committed, 1);
    assert_eq!(rig.snapshot(10.0, 1).unfinished, 1);
    rig
}

use MissingReason as M;

// Sections, identities and what is kept.

#[test]
fn the_first_frame_commits_what_opened_the_device_and_is_the_only_one_to() {
    let mut rig = Rig::open();
    let first = rig.frame(1, 1, 1);
    assert_eq!((first.committed, first.presents_seen), (6, 1));
    let second = rig.frame(2, 1, 1);
    assert_eq!((second.committed, second.presents_seen), (5, 1));
    assert_ne!(first.section, second.section);
    let of_first = |r: &&Record<Native>| r.committed_in(first.section);
    let records: Vec<_> = rig.records.list.iter().filter(of_first).collect();
    assert_eq!(records.len(), 6);
    let place = records[0].origin;
    assert_eq!(
        (place.frame, place.section.unwrap().1),
        (None, SectionKind::Open)
    );
    for record in records {
        let commit = record.commit.unwrap();
        assert_eq!(commit.place.frame, Some(1));
        assert_eq!(
            commit.place.section,
            Some((first.section, SectionKind::Frame))
        );
        assert_eq!((commit.place.epoch, commit.place.generation), (1, 1));
        assert_eq!(record.device, DeviceId(1));
    }
}

#[test]
fn a_buffer_is_kept_until_its_commit_is_seen_and_not_after() {
    let mut rig = Rig::open();
    for _ in 0..300 {
        rig.records.frame_begin(1, 1, 1);
        rig.records.drop_frame(1);
    }
    assert!(rig.held(0), "never aged out");
    rig.frame(2, 1, 1);
    assert!((0..rig.made.len()).all(|index| !rig.held(index)));
    // The handlers run after it was let go.
    rig.finish(1.0);
    rig.set(2.0);
    assert_eq!(rig.records.finished(1), Finished::Completed);
    assert_eq!(rig.listed(), 0);
    assert_eq!(rig.records.missing(), None);
}

#[test]
fn the_label_is_the_one_at_the_commit() {
    let mut rig = Rig::open();
    rig.encode(1, 1, 1);
    rig.records.section_begin(SectionKind::Frame, 1, 1);
    let transition = rig.create(PRESENT_LABEL);
    *rig.made[transition].0.label.borrow_mut() = "(wgpu internal) Signal";
    rig.create(PRESENT_LABEL);
    rig.commit_all();
    assert_eq!(rig.records.section_end(Present::Ok).presents_seen, 1);
    assert_eq!(rig.records.finished(1), Finished::Waiting);
}

#[test]
fn three_hundred_refused_frames_do_not_fill_the_list() {
    let mut rig = Rig::open();
    for frame in 1..=300 {
        rig.encode(frame, 1, 1);
        assert!(!rig.records.nearly_full());
        rig.records.drop_frame(frame);
        assert_eq!(rig.listed(), 1, "device creation's own");
    }
    assert_eq!(rig.frame(301, 1, 1).committed, 6);
    rig.finish(1.0);
    assert_eq!(rig.records.finished(1), Finished::Completed);
    assert_eq!(rig.snapshot(2.0, 1).created_total, 1 + 300 * 3 + 5);
    assert_eq!(rig.records.diagnostics().frames_dropped, 300);
}

#[test]
fn the_list_is_nearly_full_before_it_is_full_and_gives_none_up() {
    let mut rig = Rig::open();
    let mut frames = 0;
    while !rig.records.nearly_full() {
        frames += 1;
        rig.frame(frames, 1, 1);
    }
    assert!(rig.listed() + ROOM > CAPACITY && rig.listed() <= CAPACITY);
    let before = rig.listed();
    for _ in 0..100 {
        frames += 1;
        rig.frame(frames, 1, 1);
    }
    assert_eq!(rig.listed(), before + 500, "nothing given up");
    rig.finish(1.0);
    rig.set(2.0);
    rig.records.frame_begin(frames + 1, 1, 1);
    assert_eq!(rig.listed(), 0);
    assert!(!rig.records.nearly_full());
}

#[test]
fn the_list_is_nearly_full_at_225() {
    let mut rig = Rig::new();
    rig.counters.push(Arc::default());
    rig.records.add_device(Arc::clone(&rig.counters[0]));
    for listed in 1..=256 {
        rig.create("");
        assert_eq!(rig.records.nearly_full(), listed >= 225, "{listed}");
    }
}

#[test]
fn nothing_after_a_section_belongs_to_its_frame() {
    let mut rig = Rig::open();
    rig.frame(1, 1, 1);
    let after = rig.create("");
    let origin = rig.records.list.last().unwrap().origin;
    assert_eq!((origin.frame, origin.section), (None, None));
    rig.records.drop_frame(1);
    assert!(rig.held(after), "kept");
    // Nor what a later upload leaves uncommitted.
    rig.records.section_begin(SectionKind::Upload, 1, 1);
    rig.create("");
    rig.records.section_end(Present::NotApplicable);
    let origin = rig.records.list.last().unwrap().origin;
    assert_eq!(origin.frame, None);
}

#[test]
fn a_dropped_frame_lets_go_of_its_own_and_nothing_else() {
    let mut rig = Rig::open();
    rig.encode(1, 1, 1);
    rig.records.drop_frame(1);
    let held = |rig: &Rig| -> Vec<bool> { (0..rig.made.len()).map(|i| rig.held(i)).collect() };
    assert_eq!(held(&rig), [true, false, false, false], "not the open one");
    rig.encode(2, 1, 1);
    rig.records.drop_frame(1);
    assert_eq!(held(&rig)[4..], [true; 3], "another frame's");
}

#[test]
fn a_section_that_ends_with_an_error_or_a_loss_lets_go_of_its_own() {
    for present in [Present::Error, Present::Lost] {
        let mut rig = Rig::open();
        rig.encode(1, 1, 1);
        rig.records.section_begin(SectionKind::Frame, 1, 1);
        rig.create("");
        rig.commit(1);
        let swept = rig.records.section_end(present);
        assert_eq!((swept.committed, rig.listed()), (1, 2), "and the open one");
        rig.finish_one(1, 1.0);
        rig.set(2.0);
        assert_eq!(rig.records.completed(swept.section, at(2.0)), Some(at(1.0)));
        assert_eq!(rig.records.finished(1), Finished::Completed);

        rig.records.section_begin(SectionKind::Rebuild, 2, 2);
        rig.create(PENDING_WRITES_LABEL);
        rig.records.section_end(present);
        assert_eq!(rig.listed(), 1, "a failed creation's too");
    }
    // One that ends well keeps them.
    let mut rig = Rig::open();
    rig.encode(1, 1, 1);
    rig.records.section_begin(SectionKind::Frame, 1, 1);
    rig.records.section_end(Present::NotApplicable);
    assert_eq!(rig.listed(), 4);
}

// The closed window and commits outside sections, for diagnostics.

#[test]
fn what_is_created_or_committed_after_a_snapshot_is_counted() {
    let mut rig = Rig::open();
    rig.frame(1, 1, 1);
    assert_eq!(rig.snapshot(1.0, 1).uncommitted, 0);
    assert_eq!(rig.records.diagnostics().created_after_close, 0);
    rig.create("");
    assert_eq!(rig.records.diagnostics().created_after_close, 1);

    let mut rig = Rig::open();
    assert_eq!(rig.snapshot(1.0, 1).uncommitted, 1);
    rig.commit(0);
    let diagnostics = rig.records.diagnostics();
    assert_eq!(diagnostics.commits_after_close, 1);
    assert_eq!(diagnostics.commits_outside_sections, 1);
    assert_eq!(diagnostics.tally(1).unwrap().committed_after_close, 1);
    rig.records.frame_begin(1, 2, 1);
    assert_eq!(rig.records.diagnostics().commits_after_close, 1, "for good");
}

#[test]
fn only_a_newer_epoch_ends_the_closed_window() {
    // Encoding in the next epoch is nothing to count.
    let mut rig = Rig::open();
    rig.snapshot(1.0, 1);
    rig.frame(7, 2, 1);
    let diagnostics = rig.records.diagnostics();
    assert_eq!(
        (
            diagnostics.commits_after_close,
            diagnostics.created_after_close
        ),
        (0, 0)
    );

    // A frame begun in the closed epoch, encoded, and refused.
    let mut rig = Rig::open();
    rig.snapshot(1.0, 1);
    rig.encode(7, 1, 1);
    rig.records.drop_frame(7);
    assert_eq!(rig.records.diagnostics().created_after_close, 3);

    // A section of the closed epoch that commits what was there before.
    let mut rig = Rig::open();
    rig.snapshot(1.0, 1);
    rig.records.section_begin(SectionKind::Upload, 1, 1);
    rig.commit(0);
    rig.records.section_end(Present::NotApplicable);
    let diagnostics = rig.records.diagnostics();
    assert_eq!(diagnostics.commits_after_close, 1);
    assert_eq!(diagnostics.commits_outside_sections, 0);

    // An upload first in the next epoch, and an acquire without a drawable.
    let mut rig = Rig::open();
    rig.snapshot(1.0, 1);
    assert_eq!(rig.upload(2, 1).committed, 3);
    rig.records.frame_begin(1, 2, 1);
    rig.records.drop_frame(1);
    let diagnostics = rig.records.diagnostics();
    assert_eq!(
        (
            diagnostics.commits_after_close,
            diagnostics.created_after_close
        ),
        (0, 0)
    );
}

#[test]
fn a_commit_outside_a_section_is_counted_also_while_open() {
    type Call = fn(&mut Rig);
    let calls: [Call; 5] = [
        |rig| rig.records.frame_begin(1, 1, 1),
        |rig| rig.records.drop_frame(1),
        |rig| {
            rig.snapshot(1.0, 1);
        },
        |rig| {
            rig.records.finished(1);
        },
        |rig| {
            rig.records.completed(SectionId(1), at(1.0));
        },
    ];
    for call in calls {
        let mut rig = Rig::open();
        rig.commit(0);
        call(&mut rig);
        assert_eq!(rig.records.totals.commits_outside_sections, 1);
        let commit = rig.records.list[0].commit.unwrap();
        assert_eq!(commit.place.section, None, "not of the next section");
    }
    // The beginning of a section looks at nothing.
    let mut rig = Rig::open();
    rig.commit(0);
    rig.records.section_begin(SectionKind::Upload, 1, 1);
    assert_eq!(rig.records.list[0].commit, None);
    // Of a parked device, in a section of the current one.
    let mut rig = Rig::open();
    rig.open_device(SectionKind::Rebuild, 2, 2);
    rig.records.section_begin(SectionKind::Upload, 2, 2);
    rig.commit(0);
    rig.commit(1);
    rig.records.section_end(Present::NotApplicable);
    assert_eq!(rig.records.diagnostics().commits_outside_sections, 1);
}

// Letting go.

type Run = fn(&Rig, usize, u64);
/// Each handler, which reads a status.
const HANDLERS: [Run; 2] = [
    |rig, index, status| rig.scheduled(index, 1.0, status),
    |rig, index, status| rig.completed(index, 1.0, status),
];
/// Each handler, panicking.
const PANICS: [Run; 2] = [
    |rig, index, _| rig.made[index].1.scheduled_panicked(),
    |rig, index, _| rig.made[index].1.completed_panicked(),
];

#[test]
fn a_handler_on_a_buffer_let_go_uncommitted_is_a_missing_record_unless_it_was_released() {
    let [scheduled, completed] = HANDLERS;
    // And whether all of it is explained by a release.
    let mut runs: Vec<(Vec<(Run, u64)>, bool)> = vec![
        (
            vec![(scheduled, NOT_ENQUEUED), (completed, NOT_ENQUEUED)],
            true,
        ),
        (
            vec![(scheduled, NOT_ENQUEUED), (completed, COMPLETED)],
            false,
        ),
        (
            vec![(completed, NOT_ENQUEUED), (scheduled, SCHEDULED)],
            false,
        ),
        (vec![(scheduled, NOT_ENQUEUED), (PANICS[1], 0)], false),
        (vec![(PANICS[0], 0), (completed, NOT_ENQUEUED)], false),
    ];
    for run in HANDLERS {
        runs.extend((NOT_ENQUEUED..=ERROR).map(|status| (vec![(run, status)], status == 0)));
    }
    runs.extend(PANICS.map(|panic| (vec![(panic, 0)], false)));
    for (run, released) in runs {
        for before in [false, true] {
            let mut rig = Rig::open();
            rig.encode(1, 1, 1);
            let run = |rig: &Rig| run.iter().for_each(|(run, status)| run(rig, 1, *status));
            if before {
                run(&rig);
                // Nothing was seen by a look.
                rig.made[1].0.status.set(NOT_ENQUEUED);
            }
            rig.records.drop_frame(1);
            if !before {
                assert_eq!(rig.records.missing(), None);
                run(&rig);
            }
            // Before, it was held, and cannot have been released.
            let missing = before || !released;
            assert_eq!(
                rig.records.missing(),
                missing.then_some(M::HandlerAfterLetGo)
            );
            assert_eq!(rig.listed(), 1, "device creation's own");
        }
    }
}

/// Let go at 1.0, committed by a defect at 2.0, its handler reads Scheduled at 2.5.
#[test]
fn a_commit_of_what_was_let_go_is_a_missing_record() {
    for parked in [false, true] {
        let mut rig = Rig::open();
        rig.frame(1, 1, 1);
        rig.finish(0.5);
        rig.encode(2, 1, 1);
        let left = rig.made.len() - 1;
        rig.set(1.0);
        rig.records.drop_frame(2);
        if parked {
            rig.open_device(SectionKind::Rebuild, 2, 2);
        }
        assert_eq!(rig.records.finished(1), Finished::Completed);
        rig.commit(left);
        rig.scheduled(left, 2.5, SCHEDULED);
        rig.set(2.6);
        let missing = Finished::Missing(M::HandlerAfterLetGo);
        assert_eq!(rig.records.finished(1), missing);
        assert_eq!(rig.records.finished(2), missing);
        assert!(!rig.snapshot(3.0, 2).complete);
        // For good, also when it finished.
        rig.complete(left, 5.0);
        assert_eq!(rig.records.finished(1), missing);
        // Each handler that shows it counts.
        assert_eq!(rig.records.diagnostics().handlers_after_let_go, 2);
    }
}

/// The record holds the buffer until it sees a commit, so it was not released: a commit that
/// nobody saw, or something unknown.
#[test]
fn a_held_record_stays_and_is_missing_whatever_a_handler_read() {
    for run in HANDLERS {
        for status in NOT_ENQUEUED..=ERROR {
            let mut rig = Rig::open();
            rig.frame(1, 1, 1);
            rig.finish(1.0);
            rig.records.section_begin(SectionKind::Upload, 1, 1);
            let left = rig.create("");
            rig.records.section_end(Present::NotApplicable);
            run(&rig, left, status);
            // What the render thread's own reads see lags behind.
            rig.made[left].0.status.set(NOT_ENQUEUED);
            rig.set(2.0);
            let missing = Finished::Missing(M::Uncommitted);
            assert_eq!(rig.records.finished(1), missing);
            let snapshot = rig.snapshot(3.0, 1);
            assert_eq!((snapshot.uncommitted, snapshot.complete), (1, false));
            assert_eq!(rig.listed(), 1, "it stays");
            assert_eq!(rig.records.finished(1), missing);
        }
    }
}

#[test]
fn a_handler_and_letting_go_are_in_one_order_whoever_is_first() {
    const ROUNDS: u64 = 2_000;
    let counters = Arc::new(Counters::default());
    let outcomes: Vec<_> = (0..ROUNDS).map(|_| Outcome::new(&counters)).collect();
    let turns = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
    let reach = |turn: &AtomicU64, round: u64| {
        while turn.load(Ordering::Acquire) < round {
            std::thread::yield_now();
        }
    };
    let (handlers, shared) = (outcomes.clone(), Arc::clone(&turns));
    let handler = std::thread::spawn(move || {
        for (round, outcome) in (1..).zip(&handlers) {
            reach(&shared[0], round);
            outcome.scheduled(&|| Nanos(1), || SCHEDULED);
            shared[1].store(round, Ordering::Release);
        }
    });
    for (round, outcome) in (1..).zip(&outcomes) {
        turns[0].store(round, Ordering::Release);
        // Sooner and later than the handler.
        for _ in 0..round % 100 {
            std::hint::spin_loop();
        }
        outcome.let_go();
        reach(&turns[1], round);
    }
    handler.join().unwrap();
    // Each exactly once.
    assert_eq!(counters.handlers_after_let_go(), ROUNDS);
}

// Errors.

#[test]
fn a_native_error_finishes_as_errored_however_it_is_seen() {
    let mut rig = closed();
    rig.completed(0, 5.0, ERROR);
    assert_eq!(rig.records.finished(1), Finished::Errored);

    // By the error object alone, and by the status alone.
    let mut rig = closed();
    rig.made[0]
        .1
        .completed(&|| at(11.0), || COMPLETED, || Some(3), || None);
    assert_eq!(rig.records.finished(1), Finished::Errored);
    let mut rig = closed();
    rig.made[0]
        .1
        .completed(&|| at(11.0), || ERROR, || None, || None);
    assert_eq!(rig.records.finished(1), Finished::Errored);

    // A status the render thread reads is no evidence: only the handler ends it.
    let mut rig = Rig::open();
    rig.records.section_begin(SectionKind::Upload, 1, 1);
    rig.made[0].0.status.set(ERROR);
    rig.records.section_end(Present::NotApplicable);
    assert_eq!(rig.records.finished(1), Finished::Waiting);
    rig.completed(0, 1.0, ERROR);
    assert_eq!(rig.records.finished(1), Finished::Errored);

    // Settled long before it is asked about.
    let mut rig = Rig::open();
    rig.upload(1, 1);
    rig.completed(1, 1.0, ERROR);
    rig.finish(1.0);
    rig.set(2.0);
    assert_eq!(rig.records.finished(1), Finished::Errored);
    assert_eq!(rig.listed(), 0);
    let diagnostics = rig.records.diagnostics();
    assert_eq!((diagnostics.completed, diagnostics.errored), (2, 1));
    assert_eq!(
        rig.records.finished(2),
        Finished::Completed,
        "not another's"
    );
}

// The ends of sections.

#[test]
fn a_section_is_completed_by_the_latest_stamp_of_its_own_buffers() {
    let mut rig = Rig::open();
    let first = rig.frame(1, 1, 1).section;
    let second = rig.frame(2, 1, 1).section;
    for index in 0..5 {
        rig.finish_one(index, 9.0 - index as f64);
    }
    assert_eq!(rig.records.completed(first, at(50.0)), None);
    rig.completed(5, 8.0, ERROR);
    assert_eq!(rig.records.completed(first, at(50.0)), Some(at(9.0)));
    assert_eq!(rig.records.completed(second, at(50.0)), None, "in flight");
    rig.finish(40.0);
    assert_eq!(rig.records.completed(second, at(50.0)), Some(at(40.0)));
}

#[test]
fn a_stamp_after_now_is_neither_given_nor_forgotten() {
    // Asked at 4.9 by a thread that was then suspended; completed at 60 000.8.
    let mut rig = Rig::open();
    let section = rig.upload(1, 1).section;
    rig.finish_one(0, 1.0);
    rig.finish_one(1, 1.0);
    rig.complete(2, 60_000.8);
    for _ in 0..3 {
        assert_eq!(rig.records.completed(section, at(4.9)), None);
    }
    assert_eq!(rig.listed(), 0, "settled, and the end kept");
    let end = Some(at(60_000.8));
    assert_eq!(rig.records.completed(section, at(60_000.8)), end);
    assert_eq!(
        rig.records.completed(section, at(60_000.9)),
        None,
        "given once"
    );
}

#[test]
fn a_section_that_committed_nothing_has_no_end() {
    let mut rig = Rig::open();
    rig.records.section_begin(SectionKind::Upload, 1, 1);
    let swept = rig.records.section_end(Present::NotApplicable);
    assert_eq!(swept.committed, 0);
    assert_eq!(rig.records.completed(swept.section, at(50.0)), None);
    assert_eq!(rig.records.completed(SectionId(9), at(50.0)), None);
}

// The closed set.

#[test]
fn the_closed_set_is_what_was_in_flight_at_the_snapshot() {
    let mut rig = Rig::open();
    rig.upload(1, 1);
    rig.finish_one(0, 1.0);
    rig.finish_one(1, 1.0);
    assert_eq!(rig.snapshot(10.0, 1).unfinished, 1);
    assert!(!rig.records.resolved(1));
    // Committed after the snapshot: not of this set.
    rig.upload(2, 1);
    rig.finish_one(2, 12.0);
    assert!(rig.records.resolved(1));
    assert!(!rig.records.resolved(2), "never snapshot");
    let set = rig.records.diagnostics().closed_set;
    assert_eq!(
        (set.epoch, set.at, set.members, set.finished),
        (1, at(10.0), 1, 1)
    );
    assert_eq!(
        (set.last_scheduled, set.last_finished),
        (at(12.0), at(12.0))
    );
}

#[test]
fn an_older_unfinished_buffer_belongs_to_the_next_set_too() {
    let mut rig = Rig::open();
    rig.upload(1, 1);
    rig.snapshot(10.0, 1);
    rig.complete(1, 11.0);
    assert_eq!(rig.snapshot(12.0, 2).unfinished, 2);
    assert!(!rig.records.resolved(2));
    assert!(!rig.records.resolved(1), "not the last snapshot's");
    rig.finish_one(0, 13.0);
    assert!(!rig.records.resolved(2));
    rig.finish_one(2, 15.0);
    assert!(rig.records.resolved(2));
}

#[test]
fn a_set_is_not_resolved_until_the_buffers_of_a_parked_device_finished() {
    let mut rig = Rig::open();
    rig.upload(1, 1);
    rig.open_device(SectionKind::Rebuild, 2, 2);
    let snapshot = rig.snapshot(10.0, 2);
    assert_eq!(snapshot.device, Some(DeviceId(2)));
    assert_eq!((snapshot.uncommitted, snapshot.unfinished), (1, 3));
    assert_eq!(snapshot.created_total, 4);
    assert!(!rig.records.resolved(2));
    rig.finish(12.0);
    assert!(rig.records.resolved(2));
}

#[test]
fn a_buffer_whose_completed_handler_failed_never_resolves_its_set() {
    let mut rig = Rig::open();
    rig.upload(1, 1);
    rig.panic(1);
    rig.finish_but(1, 1.0);
    rig.snapshot(2.0, 1);
    rig.set(100_000.0);
    assert!(!rig.records.resolved(1));
    assert_eq!(rig.records.diagnostics().handler_failures, 1);
}

#[test]
fn a_snapshot_before_the_first_device_has_none() {
    let mut rig = Rig::new();
    let snapshot = rig.snapshot(1.0, 1);
    assert_eq!((snapshot.device, snapshot.created_total), (None, 0));
    assert!(snapshot.complete);
    assert!(rig.records.resolved(1));
    assert_eq!(rig.records.finished(1), Finished::Completed);
}

// The release proof.

#[test]
fn a_generation_is_finished_when_each_of_its_buffers_is() {
    let mut rig = Rig::open();
    assert_eq!(
        rig.records.finished(1),
        Finished::Completed,
        "committed none"
    );
    rig.frame(1, 1, 1);
    for index in 0..5 {
        rig.finish_one(index, 1.0);
        assert_eq!(rig.records.finished(1), Finished::Waiting);
    }
    rig.schedule(5, 2.0);
    assert_eq!(rig.records.finished(1), Finished::Waiting, "not scheduled");
    rig.made[5].0.status.set(COMPLETED);
    assert_eq!(rig.records.finished(1), Finished::Waiting, "nor the status");
    rig.complete(5, 3.0);
    assert_eq!(rig.records.finished(1), Finished::Completed);
    // The next generation's are not this one's.
    rig.frame(2, 2, 2);
    assert_eq!(rig.records.finished(1), Finished::Completed);
    assert_eq!(rig.records.finished(2), Finished::Waiting);
    rig.completed(10, 4.0, ERROR);
    rig.finish(4.0);
    assert_eq!(rig.records.finished(2), Finished::Errored);
    assert_eq!(rig.records.finished(1), Finished::Completed);
}

type Raise = fn(&Counters);
const RAISES: [(MissingReason, Raise); 2] = [
    (M::Unseen, Counters::note_unseen),
    (M::Forwarded, Counters::note_forwarded),
];

#[test]
fn a_counter_that_rises_on_any_device_taints_every_generation() {
    for (reason, raise) in RAISES {
        let mut rig = Rig::open();
        rig.frame(1, 1, 1);
        assert!(rig.snapshot(1.0, 1).complete);
        raise(&rig.counters[0]);
        // Not while known buffers are in flight.
        assert_eq!(rig.records.finished(1), Finished::Waiting);
        rig.finish(2.0);
        rig.set(3.0);
        assert_eq!(rig.records.finished(1), Finished::Missing(reason));
        assert_eq!(rig.records.finished(2), Finished::Missing(reason));
        assert!(!rig.snapshot(4.0, 2).complete);
        // Also one that runs on another device only.
        rig.open_device(SectionKind::Rebuild, 3, 3);
        assert_eq!(rig.records.finished(3), Finished::Missing(reason));
        assert!(!rig.snapshot(5.0, 3).complete);

        // On the parked device, and on the one after it.
        for raised in [0, 1] {
            let mut rig = Rig::open();
            rig.frame(1, 1, 1);
            rig.open_device(SectionKind::Rebuild, 2, 2);
            rig.frame(2, 2, 2);
            rig.finish(1.0);
            rig.set(2.0);
            let finished = |rig: &mut Rig| [1, 2].map(|g| rig.records.finished(g));
            assert_eq!(finished(&mut rig), [Finished::Completed; 2]);
            let snapshot = rig.snapshot(3.0, 1);
            assert_eq!((snapshot.unseen, snapshot.forwarded), (0, 0));
            raise(&rig.counters[raised]);
            raise(&rig.counters[raised]);
            assert_eq!(finished(&mut rig), [Finished::Missing(reason); 2]);
            raise(&rig.counters[1 - raised]);
            let snapshot = rig.snapshot(4.0, 2);
            let counted = if reason == M::Unseen { (3, 0) } else { (0, 3) };
            assert_eq!((snapshot.unseen, snapshot.forwarded), counted);
        }
    }
}

#[test]
fn a_handler_that_failed_taints_the_device_of_its_buffer() {
    let mut rig = Rig::open();
    rig.frame(1, 1, 1);
    rig.panic(2);
    rig.open_device(SectionKind::Rebuild, 2, 2);
    rig.frame(2, 2, 2);
    rig.finish_but(2, 2.0);
    rig.set(3.0);
    assert_eq!(rig.records.finished(1), Finished::Missing(M::Handler));
    let tainted = |rig: &Rig, index: usize| rig.records.devices[index].missing();
    assert_eq!(
        (tainted(&rig, 0), tainted(&rig, 1)),
        (Some(M::Handler), None)
    );
    assert_eq!(rig.records.finished(2), Finished::Missing(M::Handler));
}

/// What a counter's rise publishes, as another thread makes it.
#[test]
fn what_happened_before_a_counter_rose_is_seen_with_it() {
    for (_, raise) in RAISES {
        let mut rig = Rig::open();
        let counters = Arc::clone(&rig.counters[0]);
        let data = AtomicU64::new(0);
        std::thread::scope(|scope| {
            let data = &data;
            scope.spawn(move || {
                data.store(7, Ordering::Relaxed);
                raise(&counters);
            });
            while rig.snapshot(1.0, 1).complete {
                std::hint::spin_loop();
            }
            assert_eq!(data.load(Ordering::Relaxed), 7);
        });
    }
    // A handler on a buffer that was let go.
    let mut rig = Rig::open();
    rig.encode(1, 1, 1);
    rig.records.drop_frame(1);
    let outcome = Arc::clone(&rig.made[1].1);
    let data = AtomicU64::new(0);
    std::thread::scope(|scope| {
        let data = &data;
        scope.spawn(move || {
            data.store(7, Ordering::Relaxed);
            outcome.scheduled(&|| Nanos(1), || SCHEDULED);
        });
        while rig.records.missing().is_none() {
            std::hint::spin_loop();
        }
        assert_eq!(data.load(Ordering::Relaxed), 7);
    });
}

#[test]
fn a_missing_record_is_told_once_the_known_buffers_finished() {
    let mut rig = Rig::open();
    rig.frame(1, 1, 1);
    rig.snapshot(1.0, 1);
    rig.counters[0].note_unseen();
    for index in 0..rig.made.len() {
        rig.schedule(index, 2.0);
    }
    assert_eq!(rig.records.finished(1), Finished::Waiting);
    rig.finish(250.0);
    rig.set(250.5);
    assert_eq!(rig.records.finished(1), Finished::Missing(M::Unseen));
}

#[test]
fn a_frame_with_no_or_two_present_buffers_taints() {
    for presents in [0, 2] {
        let mut rig = Rig::open();
        rig.frame(1, 1, 1);
        rig.encode(2, 1, 1);
        assert_eq!(rig.section(1, 1, presents).presents_seen, presents as u64);
        rig.finish(1.0);
        rig.set(2.0);
        assert_eq!(rig.records.finished(1), Finished::Missing(M::Presents));
        rig.frame(3, 2, 1);
        rig.finish(3.0);
        rig.set(4.0);
        assert_eq!(rig.records.finished(1), Finished::Missing(M::Presents));
    }
    // Seen committed by an earlier look does not count for this section.
    let mut rig = Rig::open();
    rig.encode(1, 1, 1);
    let present = rig.create(PRESENT_LABEL);
    rig.commit(present);
    rig.records.drop_frame(1);
    rig.encode(2, 1, 1);
    assert_eq!(rig.section(1, 1, 0).presents_seen, 0);
}

#[test]
fn a_present_that_failed_or_was_lost_and_other_sections_need_no_present_buffer() {
    for present in [Present::Error, Present::Lost] {
        let mut rig = Rig::open();
        rig.encode(1, 1, 1);
        rig.records.section_begin(SectionKind::Frame, 1, 1);
        rig.commit_all();
        rig.records.section_end(present);
        rig.finish(1.0);
        rig.set(2.0);
        assert_eq!(rig.records.finished(1), Finished::Completed);
    }
    let mut rig = Rig::open();
    assert_eq!(rig.upload(1, 1).presents_seen, 0);
    rig.finish(1.0);
    assert_eq!(rig.records.finished(1), Finished::Completed);
}

#[test]
fn a_handler_panic_is_judged_at_the_proof() {
    // The scheduled one's: its completed handler is waited for, and nothing is missing.
    let mut rig = Rig::open();
    rig.frame(1, 1, 1);
    rig.made[2].1.scheduled_panicked();
    rig.finish_but(2, 1.0);
    assert_eq!(rig.records.finished(1), Finished::Waiting);
    rig.complete(2, 2.5);
    assert_eq!(rig.records.finished(1), Finished::Completed);
    assert_eq!(rig.listed(), 0);

    // The completed one's: nothing else is waited for, and then it is missing for good.
    let mut rig = Rig::open();
    rig.frame(1, 1, 1);
    rig.panic(2);
    rig.finish_but(2, 1.0);
    rig.schedule(2, 1.0);
    assert_eq!(rig.records.finished(1), Finished::Missing(M::Handler));
    assert!(!rig.snapshot(5.0, 2).complete);

    // A completed handler that read neither Completed nor Error recorded no end either.
    for status in NOT_ENQUEUED..COMPLETED {
        let mut rig = Rig::open();
        let section = rig.upload(1, 1).section;
        rig.completed(2, 1.0, status);
        rig.made[2].0.status.set(COMMITTED);
        rig.schedule(2, 1.0);
        rig.finish_but(2, 1.0);
        assert_eq!(rig.records.completed(section, at(3.0)), None);
        assert_eq!(rig.records.finished(1), Finished::Missing(M::Handler));
    }
}

/// What admission and close-out ask: known at once, before anything else finished, and for good.
#[test]
fn the_ledger_is_incomplete_as_soon_as_a_committed_buffers_completed_handler_failed() {
    let live = |rig: &Rig| Ledger::missing(&rig.records);
    // The completed one's panic, in an open epoch.
    let mut rig = Rig::open();
    rig.frame(1, 1, 1);
    assert_eq!(live(&rig), None);
    rig.panic(2);
    assert_eq!(live(&rig), Some(M::Handler));
    assert_eq!(rig.records.missing(), None, "the proof waits for the rest");
    assert_eq!(rig.records.finished(1), Finished::Waiting);
    rig.finish_but(2, 1.0);
    rig.set(2.0);
    assert_eq!(rig.records.finished(1), Finished::Missing(M::Handler));
    assert_eq!(live(&rig), Some(M::Handler), "it stays");
    // A completed handler that read neither Completed nor Error.
    for status in NOT_ENQUEUED..COMPLETED {
        let mut rig = Rig::open();
        rig.upload(1, 1);
        rig.completed(2, 1.0, status);
        rig.made[2].0.status.set(COMMITTED);
        assert_eq!(live(&rig), Some(M::Handler), "status {status}");
    }
    // The scheduled one's panic is not: its completed handler is still waited for.
    let mut rig = Rig::open();
    rig.frame(1, 1, 1);
    rig.made[2].1.scheduled_panicked();
    assert_eq!(live(&rig), None);
    rig.finish(1.0);
    rig.set(2.0);
    assert_eq!(rig.records.finished(1), Finished::Completed);
    assert_eq!(live(&rig), None);
}

#[test]
fn the_ledger_is_incomplete_whenever_a_device_is() {
    for (reason, raise) in RAISES {
        let mut rig = Rig::open();
        rig.frame(1, 1, 1);
        rig.open_device(SectionKind::Rebuild, 2, 2);
        assert_eq!(Ledger::missing(&rig.records), None);
        // On the parked device too.
        raise(&rig.counters[0]);
        assert_eq!(Ledger::missing(&rig.records), Some(reason));
        assert!(!rig.snapshot(1.0, 1).complete);
    }
}

#[test]
fn a_record_of_the_generation_that_is_not_committed_taints() {
    let mut rig = Rig::open();
    rig.frame(1, 1, 1);
    rig.records.section_begin(SectionKind::Upload, 1, 1);
    let left = rig.create(PENDING_WRITES_LABEL);
    rig.records.section_end(Present::NotApplicable);
    assert_eq!(
        rig.records.finished(1),
        Finished::Waiting,
        "the others first"
    );
    rig.finish(1.0);
    rig.set(2.0);
    assert_eq!(rig.records.finished(1), Finished::Missing(M::Uncommitted));
    assert!(!rig.snapshot(3.0, 1).complete);
    // For good, also if it is committed and finishes.
    rig.records.section_begin(SectionKind::Upload, 2, 1);
    rig.commit(left);
    rig.records.section_end(Present::NotApplicable);
    rig.finish(4.0);
    assert_eq!(rig.records.finished(1), Finished::Missing(M::Uncommitted));

    // Let go with its frame, it is none.
    let mut rig = Rig::open();
    rig.frame(1, 1, 1);
    rig.encode(2, 1, 1);
    rig.records.drop_frame(2);
    rig.finish(1.0);
    rig.set(2.0);
    assert_eq!(rig.records.finished(1), Finished::Completed);
    // Another generation's is not this one's.
    rig.records.section_begin(SectionKind::Upload, 2, 2);
    rig.create("");
    rig.records.section_end(Present::NotApplicable);
    assert_eq!(rig.records.finished(1), Finished::Completed);
}

#[test]
fn only_device_creations_own_writes_are_exempt() {
    for kind in [SectionKind::Open, SectionKind::Rebuild] {
        let mut rig = Rig::new();
        let writes = rig.open_device(kind, 1, 1);
        assert_eq!(rig.records.finished(1), Finished::Completed);
        *rig.made[writes].0.label.borrow_mut() = "another";
        assert_eq!(rig.records.finished(1), Finished::Missing(M::Uncommitted));
    }
    // Committed, it is of the generation that committed it.
    let mut rig = Rig::open();
    assert_eq!(rig.records.finished(1), Finished::Completed);
    rig.frame(1, 2, 2);
    assert_eq!(rig.records.finished(1), Finished::Completed);
    assert_eq!(rig.records.finished(2), Finished::Waiting);
}

#[test]
fn device_creations_writes_are_followed_if_the_first_upload_fails() {
    for present in [Present::Error, Present::Lost] {
        // Its staged write is in the buffer that is there already, and no submit follows.
        let mut rig = Rig::open();
        rig.records.section_begin(SectionKind::Upload, 1, 1);
        rig.create("");
        assert_eq!(rig.records.section_end(present).committed, 0);
        assert_eq!(rig.listed(), 1, "followed");
        assert_eq!(rig.records.finished(1), Finished::Completed);
        assert_eq!(rig.snapshot(1.0, 1).uncommitted, 1);
        rig.commit(0);
        assert_eq!(rig.records.diagnostics().commits_after_close, 1);
    }
}

#[test]
fn a_rebuild_keeps_its_own_writes_and_touches_none_of_the_parked_device() {
    let mut rig = Rig::open();
    rig.encode(1, 1, 1);
    rig.records.section_begin(SectionKind::Frame, 1, 1);
    assert_eq!(rig.records.section_end(Present::Lost).committed, 0);
    rig.snapshot(1.0, 1);
    assert_eq!(rig.records.finished(1), Finished::Completed);
    let writes = rig.open_device(SectionKind::Rebuild, 2, 2);
    assert_eq!(rig.listed(), 2, "the parked device's and its own");
    // The first frame of the new device.
    rig.records.section_begin(SectionKind::Frame, 2, 2);
    let present = rig.create(PRESENT_LABEL);
    rig.commit(writes);
    rig.commit(present);
    assert_eq!(rig.records.section_end(Present::Ok).committed, 2);
    rig.finish(2.0);
    rig.set(3.0);
    assert_eq!(rig.records.finished(2), Finished::Completed);
    let diagnostics = rig.records.diagnostics();
    assert_eq!(diagnostics.commits_outside_sections, 0);
    assert_eq!(diagnostics.devices, 2);
    assert_eq!(rig.snapshot(4.0, 2).uncommitted, 1, "still followed");
}

// Handlers.

#[test]
fn a_record_of_a_handler_is_seen_whole_or_not_at_all() {
    for round in 1..200u64 {
        let outcome = Outcome::new(&Arc::default());
        let data = Arc::new(AtomicU64::new(0));
        let (handlers, written) = (Arc::clone(&outcome), Arc::clone(&data));
        let handler = std::thread::spawn(move || {
            let status = || {
                written.store(round, Ordering::Relaxed);
                COMPLETED
            };
            let error = || Some(round as i64);
            handlers.completed(&|| Nanos(round), status, error, || None);
        });
        let ran = loop {
            match outcome.completed_ran() {
                Some(ran) => break ran,
                None => std::hint::spin_loop(),
            }
        };
        assert_eq!(
            ran,
            Ran {
                at: Nanos(round),
                status: COMPLETED
            }
        );
        assert_eq!(outcome.error(), Some(round as i64));
        assert_eq!(data.load(Ordering::Relaxed), round);
        handler.join().unwrap();
    }
}

#[test]
fn a_handler_that_panics_records_nothing() {
    let outcome = Outcome::new(&Arc::default());
    let run = std::panic::AssertUnwindSafe(|| {
        outcome.scheduled(&|| Nanos(1), || std::panic::resume_unwind(Box::new(())));
    });
    assert!(std::panic::catch_unwind(run).is_err());
    assert_eq!(outcome.scheduled_ran(), None);
    assert!(!outcome.failed());
    outcome.scheduled_panicked();
    assert!(
        !outcome.failed(),
        "the completed handler is still waited for"
    );
    outcome.completed_panicked();
    assert!(outcome.failed());
}

#[test]
fn a_handler_time_of_zero_is_still_a_time() {
    let outcome = Outcome::new(&Arc::default());
    outcome.scheduled(&|| Nanos::UNSET, || SCHEDULED);
    assert_eq!(
        outcome.scheduled_ran(),
        Some(Ran {
            at: Nanos(1),
            status: SCHEDULED
        })
    );
}

// Tallies.

#[test]
fn each_epoch_is_tallied_by_where_its_buffers_were_committed() {
    let mut rig = Rig::open();
    rig.set(1.0);
    rig.frame(1, 1, 1);
    rig.set(1.5);
    rig.records.section_begin(SectionKind::Upload, 1, 1);
    rig.create("");
    rig.commit_all();
    rig.records.section_end(Present::NotApplicable);
    rig.finish_but(6, 2.0);
    // The upload's buffer completes with an error; its scheduled handler has not run yet.
    rig.made[6]
        .1
        .completed(&|| at(2.5), || ERROR, || Some(1), || None);
    rig.set(3.0);
    let tally = rig.records.diagnostics().tally(1).unwrap();
    assert_eq!(
        tally,
        EpochTally {
            epoch: 1,
            committed: 7,
            committed_after_close: 0,
            scheduled: 6,
            finished: 7,
            errored: 1,
            last_commit: at(1.5),
            last_scheduled: at(2.0),
            last_finished: at(2.5),
        }
    );
    // A scheduled stamp after the completion is not waited for: the record settled already.
    rig.made[6].1.scheduled(&|| at(2.6), || SCHEDULED);
    let diagnostics = rig.records.diagnostics();
    let tally = diagnostics.tally(1).unwrap();
    assert_eq!((tally.scheduled, tally.last_scheduled), (6, at(2.0)));
    assert_eq!((diagnostics.committed, diagnostics.errored), (7, 1));

    // Only the most recent epochs are kept.
    for epoch in 2..=6 {
        rig.frame(epoch, epoch, 1);
    }
    let diagnostics = rig.records.diagnostics();
    assert_eq!(diagnostics.tally(1), None);
    assert_eq!(diagnostics.tally(6).unwrap().committed, 5);
}

#[test]
fn a_dropped_frame_keeps_pending_writes_created_during_encode() {
    let mut rig = Rig::open();
    rig.frame(1, 1, 1);
    rig.finish(1.0);
    rig.set(2.0);
    assert_eq!(rig.records.finished(1), Finished::Completed);
    assert_eq!(rig.listed(), 0);

    // Frame 2 encodes, activates PendingWrites via buffer tail init, and is then dropped.
    rig.records.frame_begin(2, 1, 1);
    let pending = rig.create(PENDING_WRITES_LABEL);
    let frame_cb = rig.create("");
    rig.records.drop_frame(2);
    assert!(!rig.held(frame_cb), "frame's own command buffer is let go");
    assert!(rig.held(pending), "queue PendingWrites stays tracked");
    assert_eq!(rig.listed(), 1);
    assert_eq!(rig.records.finished(1), Finished::Completed);
    assert_eq!(rig.records.missing(), None);

    // The next admitted Frame section commits PendingWrites cleanly.
    rig.records.section_begin(SectionKind::Frame, 1, 1);
    let present = rig.create(PRESENT_LABEL);
    rig.commit(pending);
    rig.commit(present);
    let swept = rig.records.section_end(Present::Ok);
    assert_eq!((swept.committed, swept.presents_seen), (2, 1));
    rig.finish(3.0);
    rig.set(4.0);
    assert_eq!(rig.records.finished(1), Finished::Completed);
    assert_eq!(rig.listed(), 0);
    let diagnostics = rig.records.diagnostics();
    assert_eq!(diagnostics.handlers_after_let_go, 0);
    assert_eq!(diagnostics.commits_outside_sections, 0);
    assert_eq!(diagnostics.commits_after_close, 0);
    assert_eq!(diagnostics.missing, None);

    // If PendingWrites stayed tracked after drop_frame and were committed outside a section after
    // a snapshot, it would still be caught.
    let mut rig = Rig::open();
    rig.frame(1, 1, 1);
    rig.finish(1.0);
    rig.records.frame_begin(2, 1, 1);
    let pending = rig.create(PENDING_WRITES_LABEL);
    let frame_cb = rig.create("");
    rig.records.drop_frame(2);
    assert!(!rig.held(frame_cb));
    assert!(rig.held(pending));
    assert_eq!(rig.snapshot(2.0, 1).uncommitted, 1);
    rig.commit(pending);
    let diagnostics = rig.records.diagnostics();
    assert_eq!(diagnostics.commits_after_close, 1);
    assert_eq!(diagnostics.commits_outside_sections, 1);
}

#[test]
fn pending_writes_created_outside_sections_is_exempt_until_relabeled() {
    let mut rig = Rig::open();
    rig.frame(1, 1, 1);
    rig.finish(1.0);
    rig.set(2.0);
    assert_eq!(rig.records.finished(1), Finished::Completed);

    // Simulates device_ready() creating a vertex/index buffer after frame 1.
    let pending = rig.create(PENDING_WRITES_LABEL);
    assert_eq!(rig.listed(), 1);
    assert_eq!(rig.records.finished(1), Finished::Completed);

    *rig.made[pending].0.label.borrow_mut() = "another";
    assert_eq!(rig.records.finished(1), Finished::Missing(M::Uncommitted));
}

// Frame GPU times.

/// A presented frame of two new buffers: its commands (index returned first) and its present.
/// The first frame of a device also commits the device's staged writes, buffer 0.
fn two_buffer_frame(rig: &mut Rig, frame: u64) -> (usize, usize) {
    rig.records.frame_begin(frame, 1, 1);
    let commands = rig.create("");
    rig.records.section_begin(SectionKind::Frame, 1, 1);
    let present = rig.create(PRESENT_LABEL);
    rig.commit_all();
    let swept = rig.records.section_end(Present::Ok);
    assert_eq!(swept.presents_seen, 1);
    (commands, present)
}

/// The frame GPU times taken after the records settle.
fn frame_gpu(rig: &mut Rig) -> Vec<u64> {
    rig.records.diagnostics();
    std::iter::from_fn(|| rig.records.frame_gpu_ns()).collect()
}

#[test]
fn a_frame_sums_the_gpu_times_of_its_buffers_once_all_finished() {
    let mut rig = Rig::open();
    // Every buffer finished at once and the driver reported no time: nothing to tell.
    rig.frame(1, 1, 1);
    rig.finish(1.0);
    assert_eq!(frame_gpu(&mut rig), [0u64; 0]);
    let (commands, present) = two_buffer_frame(&mut rig, 2);
    rig.schedule(commands, 2.0);
    rig.completed_with(commands, 5.0, COMPLETED, Some((10.0, 10.002)));
    // Not before the last one finished.
    assert_eq!(frame_gpu(&mut rig), [0u64; 0]);
    rig.schedule(present, 5.0);
    rig.completed_with(present, 6.0, COMPLETED, Some((10.002, 10.0025)));
    assert_eq!(frame_gpu(&mut rig), [2_500_000]);
    // Returned once.
    assert_eq!(frame_gpu(&mut rig), [0u64; 0]);
}

#[test]
fn without_times_from_the_driver_a_frame_spans_its_handlers() {
    let mut rig = Rig::open();
    rig.set(1.0);
    let (commands, present) = two_buffer_frame(&mut rig, 1);
    // Metal's 0 for what it does not know; an end before the start counts as none either.
    rig.schedule(commands, 2.0);
    rig.completed_with(commands, 4.0, COMPLETED, Some((0.0, 0.0)));
    rig.schedule(0, 2.5);
    rig.completed_with(0, 4.5, COMPLETED, Some((3.0, 2.0)));
    rig.schedule(present, 3.0);
    rig.completed_with(present, 7.0, COMPLETED, None);
    // From the first scheduled handler, at 2 ms, to the last completed one, at 7 ms.
    assert_eq!(frame_gpu(&mut rig), [5 * MILLISECOND]);
}

#[test]
fn an_errored_buffer_reports_no_gpu_time_of_its_own() {
    let mut rig = Rig::open();
    rig.set(1.0);
    let (commands, present) = two_buffer_frame(&mut rig, 1);
    rig.finish_one(0, 1.5);
    rig.schedule(commands, 2.0);
    rig.completed_with(commands, 3.0, ERROR, Some((1.0, 2.0)));
    rig.schedule(present, 3.0);
    rig.completed_with(present, 4.0, COMPLETED, Some((5.0, 5.001)));
    assert_eq!(frame_gpu(&mut rig), [MILLISECOND]);
}

#[test]
fn only_presented_frames_are_timed() {
    // An upload section.
    let mut rig = Rig::open();
    rig.set(1.0);
    rig.upload(1, 1);
    rig.finish(2.0);
    assert_eq!(frame_gpu(&mut rig), [0u64; 0]);
    // A frame section that ended with an error.
    rig.records.frame_begin(1, 1, 1);
    rig.create("");
    rig.records.section_begin(SectionKind::Frame, 1, 1);
    rig.commit_all();
    rig.records.section_end(Present::Error);
    rig.finish(3.0);
    assert_eq!(frame_gpu(&mut rig), [0u64; 0]);
    // A dropped frame.
    rig.records.frame_begin(2, 1, 1);
    rig.create("");
    rig.records.drop_frame(2);
    rig.finish(4.0);
    assert_eq!(frame_gpu(&mut rig), [0u64; 0]);
}

#[test]
fn a_frame_that_never_finishes_holds_up_no_other() {
    let mut rig = Rig::open();
    rig.set(1.0);
    rig.frame(1, 1, 1);
    rig.finish(1.5);
    frame_gpu(&mut rig);
    let (stuck, _) = two_buffer_frame(&mut rig, 2);
    rig.finish_but(stuck, 2.0);
    let (commands, present) = two_buffer_frame(&mut rig, 3);
    rig.completed_with(commands, 3.0, COMPLETED, Some((1.0, 1.001)));
    rig.completed_with(present, 3.0, COMPLETED, Some((1.0, 1.001)));
    assert_eq!(frame_gpu(&mut rig), [2 * MILLISECOND]);
    // And at most `FRAMES_TIMED` wait.
    for frame in 4..4 + FRAMES_TIMED as u64 {
        rig.frame(frame, 1, 1);
    }
    assert_eq!(rig.records.timing.len(), FRAMES_TIMED);
    assert_eq!(rig.records.timing[0].section.0, 4 + 1);
}
