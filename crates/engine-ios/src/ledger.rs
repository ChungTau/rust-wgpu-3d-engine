//! The seam between the render thread and the command-buffer observer.
//!
//! The render thread tells the [`Ledger`] where it is (which frame, which admitted section of
//! which epoch and generation) and asks it what the GPU has done. The real implementation wraps
//! the native command queue so that it sees every command buffer and attaches completion
//! handlers to it; it delegates the bookkeeping to [`Records`](crate::records::Records), which
//! implements this trait. Tests use `fake::Fake`, built with the `test-support` feature.
//!
//! Every call is made on the render thread. Opening a device through the observer is not part
//! of this trait, because this part of the crate has no GPU dependency; the observer offers it
//! on its own type.
use crate::time::Nanos;

/// A device the ledger knows, numbered from 1 in the order they were opened.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceId(pub u64);

/// One admitted section, numbered from 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SectionId(pub u64);

/// What an admitted section does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SectionKind {
    /// One submit of the frame's command buffers (usually one) and its paired present.
    Frame,
    /// Staged writes and one command buffer.
    Upload,
    /// Opening the first device.
    Open,
    /// Opening a device after the previous one was lost.
    Rebuild,
}

impl SectionKind {
    /// A short lowercase name, for logs.
    pub fn name(self) -> &'static str {
        match self {
            Self::Frame => "frame",
            Self::Upload => "upload",
            Self::Open => "open",
            Self::Rebuild => "rebuild",
        }
    }
}

/// How a section ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Present {
    /// A frame presented, and the device reported nothing.
    Ok,
    /// The device reported an error, or a device could not be opened. What the section left
    /// uncommitted is let go: nothing can commit it any more.
    Error,
    /// The device is marked lost. As for `Error`.
    Lost,
    /// No present took place and the device reported nothing.
    NotApplicable,
}

impl Present {
    /// A short lowercase name, for logs.
    pub fn name(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Error => "error",
            Self::Lost => "lost",
            Self::NotApplicable => "none",
        }
    }
}

/// What the sweep at the end of a section saw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Swept {
    /// The section.
    pub section: SectionId,
    /// How many buffers were first seen committed by it.
    pub committed: u64,
    /// How many of those were hidden present buffers.
    pub presents_seen: u64,
}

/// What the ledger knew when the render thread acknowledged a closed epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Snapshot {
    /// The current device; `None` before the first.
    pub device: Option<DeviceId>,
    /// Buffers created and not yet seen committed.
    pub uncommitted: u64,
    /// Buffers committed and not yet finished, on any device: the closed set.
    pub unfinished: u64,
    /// Buffers created so far.
    pub created_total: u64,
    /// Buffers handed out without a record, on every device so far.
    pub unseen: u64,
    /// Selectors passed on to a real queue, on every device so far.
    pub forwarded: u64,
    /// Whether no record is missing on any device, as far as is known now.
    pub complete: bool,
}

/// Why a record is missing: a command buffer may exist without a record, or a record will never
/// learn the end of its buffer. Once a reason exists it stays, and no surface is released again.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MissingReason {
    /// A buffer was handed out without a record (for example, made on another thread).
    Unseen,
    /// A queue selector the observer does not implement was passed on to the real queue.
    Forwarded,
    /// A buffer let go as uncommitted ran a handler that shows it was committed after all, or
    /// may have been.
    HandlerAfterLetGo,
    /// A completed handler panicked, or read neither Completed nor Error.
    Handler,
    /// A frame that presented without error did not commit exactly one new present buffer.
    Presents,
    /// A buffer created in the generation's sections was never committed, and not let go.
    Uncommitted,
}

impl MissingReason {
    /// A short lowercase name, for logs.
    pub fn name(self) -> &'static str {
        match self {
            Self::Unseen => "unseen",
            Self::Forwarded => "forwarded",
            Self::HandlerAfterLetGo => "handler_after_let_go",
            Self::Handler => "handler",
            Self::Presents => "presents",
            Self::Uncommitted => "uncommitted",
        }
    }
}

/// Whether every command buffer a generation committed has finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Finished {
    /// A known buffer of the generation may still finish.
    Waiting,
    /// Every one completed, and no record is missing.
    Completed,
    /// Every one finished, at least one with a native error, and no record is missing.
    Errored,
    /// Nothing known of the generation runs any more, but a record is missing: the end of some
    /// buffer can never be proven.
    Missing(MissingReason),
}

/// How many epochs' tallies the ledger keeps.
pub const RECENT_EPOCHS: usize = 4;

/// Diagnostics of the buffers first seen committed in one epoch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EpochTally {
    /// The epoch; 0 for an unused slot (or commits seen before any epoch).
    pub epoch: u64,
    /// Buffers first seen committed in this epoch.
    pub committed: u64,
    /// Of those, the ones first seen after the epoch's closing snapshot. Must be 0.
    pub committed_after_close: u64,
    /// Of those that finished, the ones whose scheduled handler had run with a valid status.
    pub scheduled: u64,
    /// Of those, the ones that finished (completed handler ran, with or without error).
    pub finished: u64,
    /// Of those that finished, the ones with a native error.
    pub errored: u64,
    /// When the last of them was first seen committed: an upper bound of the commit.
    pub last_commit: Nanos,
    /// The latest scheduled-handler time among those that finished.
    pub last_scheduled: Nanos,
    /// The latest completed-handler time among those that finished.
    pub last_finished: Nanos,
}

/// The buffers that were committed and unfinished when the last closed epoch was acknowledged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClosedSet {
    /// The epoch of the last snapshot; 0 before the first.
    pub epoch: u64,
    /// When the snapshot was taken.
    pub at: Nanos,
    /// How many buffers were in flight then.
    pub members: u64,
    /// How many of them have finished since.
    pub finished: u64,
    /// The latest scheduled-handler time among those that finished.
    pub last_scheduled: Nanos,
    /// The latest completed-handler time among those that finished.
    pub last_finished: Nanos,
}

/// Plain counters and times of the ledger, for verification on devices. No judgement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LedgerDiagnostics {
    /// Devices opened so far.
    pub devices: u64,
    /// Buffers created.
    pub created: u64,
    /// Buffers seen committed.
    pub committed: u64,
    /// Finished buffers whose scheduled handler had run with a valid status.
    pub scheduled: u64,
    /// Buffers finished without error.
    pub completed: u64,
    /// Buffers finished with a native error.
    pub errored: u64,
    /// Commits first seen after a closing snapshot and before a newer epoch began. Must be 0.
    pub commits_after_close: u64,
    /// Commits first seen while no section ran, or on a device other than the current one.
    pub commits_outside_sections: u64,
    /// Buffers created after a closing snapshot and before a newer epoch began.
    pub created_after_close: u64,
    /// Frames begun and dropped instead of submitted.
    pub frames_dropped: u64,
    /// Buffers handed out without a record.
    pub unseen: u64,
    /// Selectors passed on to a real queue.
    pub forwarded: u64,
    /// Handlers that showed a buffer let go as uncommitted was committed after all.
    pub handlers_after_let_go: u64,
    /// Committed buffers whose completed handler failed.
    pub handler_failures: u64,
    /// Records kept now.
    pub listed: u64,
    /// Why a record is missing, if one is.
    pub missing: Option<MissingReason>,
    /// The last closed epoch's set.
    pub closed_set: ClosedSet,
    /// The tallies of the most recent epochs, in no particular order.
    pub recent_epochs: [EpochTally; RECENT_EPOCHS],
}

impl LedgerDiagnostics {
    /// The tally of `epoch`, if it is still kept.
    pub fn tally(&self, epoch: u64) -> Option<EpochTally> {
        self.recent_epochs
            .iter()
            .find(|tally| tally.epoch == epoch)
            .copied()
    }
}

/// What the render thread asks of the command-buffer observer. Called on the render thread only.
pub trait Ledger {
    /// A frame begins. Later records belong to it until its Frame section ends or it is dropped.
    /// This and [`Ledger::section_begin`] end the closed window only with an epoch newer than the
    /// last snapshot's.
    fn frame_begin(&mut self, frame: u64, epoch: u64, generation: u64);

    /// An admitted section begins. No other section runs between a `frame_begin` and its Frame
    /// section or `drop_frame`, and every `frame_begin` ends in exactly one of the two, unless
    /// the render thread is poisoned. Looks at nothing: the admission and the calls it admits
    /// follow at once.
    fn section_begin(&mut self, kind: SectionKind, epoch: u64, generation: u64);

    /// The section's calls are done. Sweeps for what it committed.
    fn section_end(&mut self, present: Present) -> Swept;

    /// The latest completed-handler time of the buffers the section committed, once every one
    /// has finished and none is after `now`. Returned once; `None` if it committed nothing.
    fn completed(&mut self, section: SectionId, now: Nanos) -> Option<Nanos>;

    /// The frame was not submitted. Lets go of its records; never touches those of an Open or
    /// Rebuild section.
    fn drop_frame(&mut self, frame: u64);

    /// A frame's section ended without a submit because upload preflight refused it.
    /// The section has been swept and the frame's backend references have been dropped.
    fn drop_refused_frame(&mut self, _frame: u64) {}

    /// Whether admission must be refused for lack of room.
    fn nearly_full(&self) -> bool;

    /// The closing snapshot of `epoch`, taken when the render thread acknowledges its close.
    fn snapshot(&mut self, epoch: u64) -> Snapshot;

    /// Whether `epoch` is the last snapshot's and every buffer of its closed set has finished.
    fn resolved(&mut self, epoch: u64) -> bool;

    /// `Waiting` while a known buffer of the generation may still finish, also if a record is
    /// missing. One whose completed handler failed never will: it makes the answer `Missing`.
    fn finished(&mut self, generation: u64) -> Finished;

    /// Why the ledger is incomplete for good, as far as is known now, if it is: a buffer may exist
    /// without a record, or a committed buffer's end can never be learned. Once `Some`, it stays
    /// `Some`. The barrier then admits nothing and closes out no epoch: without a complete
    /// ledger there is no proof that the GPU finished anything (see [`MissingReason`]).
    ///
    /// Looks at nothing new: a buffer whose commit was not yet seen counts from the next look.
    /// Every implementation must answer: there is deliberately no default, which would claim a
    /// complete ledger.
    fn missing(&self) -> Option<MissingReason>;

    /// Counters and times, for diagnostics only.
    fn diagnostics(&mut self) -> LedgerDiagnostics;

    /// The GPU time, in nanoseconds, of the next presented frame (a Frame section that ended
    /// with [`Present::Ok`] and committed something) whose command buffers have all finished,
    /// oldest first; each is returned once. The time is the sum of what the driver reported for
    /// each buffer, or, if it reported none, the span from the earliest scheduled handler to the
    /// latest completed one. For frame-time statistics only; a ledger that does not time frames
    /// returns `None`.
    fn frame_gpu_ns(&mut self) -> Option<u64> {
        None
    }
}

#[cfg(any(test, feature = "test-support"))]
pub mod fake {
    //! A simulated observer: real [`Records`] over simulated command buffers, which wgpu "makes"
    //! as the render thread's calls run. The test says what the GPU driver does with each buffer
    //! and when, and may say that a record is missing.

    use super::*;
    use crate::gate::Gate;
    use crate::records::{
        status, Buffer as NativeBuffer, Counters, Outcome, Records, PENDING_WRITES_LABEL,
        PRESENT_LABEL,
    };
    use crate::time::ManualClock;
    use std::cell::{Cell, RefCell, RefMut};
    use std::rc::Rc;
    use std::sync::Arc;

    /// What the test says the driver does with one simulated command buffer.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct FakeBuffer {
        /// Committed by wgpu.
        pub committed: bool,
        /// wgpu's own hidden present buffer.
        pub present: bool,
        /// When its scheduled handler runs.
        pub scheduled: Option<Nanos>,
        /// When its completed handler runs.
        pub completed: Option<Nanos>,
        /// The completed handler reads an error.
        pub error: bool,
        /// The completed handler panics.
        pub panicked: bool,
        /// Its handlers read NotEnqueued although nothing released it.
        pub unexplained: bool,
        /// Let go with its frame or section.
        pub dropped: bool,
        /// The GPU start and end that its completed handler reads, as host times (the driver
        /// reports them in seconds).
        pub gpu: Option<(Nanos, Nanos)>,
        /// 0 outside a frame.
        frame: u64,
        /// From 1.
        device: usize,
    }

    /// The records hold one reference until a commit is seen, and wgpu holds one.
    #[derive(Clone)]
    struct Native(Rc<CommandBuffer>);

    struct CommandBuffer {
        status: Cell<u64>,
        label: Cell<&'static str>,
        outcome: Arc<Outcome>,
        clock: Arc<ManualClock>,
    }

    impl Drop for CommandBuffer {
        /// As a driver may: the last release runs both handlers of a buffer never committed.
        fn drop(&mut self) {
            let status = self.status.get();
            if status == status::NOT_ENQUEUED {
                self.outcome.scheduled(&*self.clock, || status);
                self.outcome
                    .completed(&*self.clock, || status, || None, || None);
            }
        }
    }

    impl NativeBuffer for Native {
        fn status(&self) -> u64 {
            self.0.status.get()
        }

        fn has_label(&self, label: &str) -> bool {
            self.0.label.get() == label
        }
    }

    struct Made {
        /// wgpu's reference, until it drops it.
        native: Option<Native>,
        outcome: Arc<Outcome>,
        scheduled: bool,
        completed: bool,
        unexplained: bool,
    }

    impl Made {
        /// Runs the handlers that the test asked for since.
        fn follow(&mut self, buffer: &FakeBuffer) {
            let Some(Native(native)) = &self.native else {
                return;
            };
            if buffer.present {
                native.label.set(PRESENT_LABEL);
            }
            if buffer.committed && native.status.get() < status::COMMITTED {
                native.status.set(status::COMMITTED);
            }
            if let (Some(at), false) = (buffer.scheduled, self.scheduled) {
                self.scheduled = true;
                native.status.set(status::SCHEDULED);
                self.outcome.scheduled(&move || at, || status::SCHEDULED);
            }
            if buffer.unexplained && !self.unexplained {
                self.unexplained = true;
                let read = || status::NOT_ENQUEUED;
                let at = native.clock.as_ref();
                self.outcome.scheduled(at, read);
                self.outcome.completed(at, read, || None, || None);
            }
            if buffer.panicked {
                self.outcome.completed_panicked();
            } else if let (Some(at), false) = (buffer.completed, self.completed) {
                self.completed = true;
                let read = if buffer.error {
                    status::ERROR
                } else {
                    status::COMPLETED
                };
                native.status.set(read);
                let error = || buffer.error.then_some(7);
                let seconds = |at: Nanos| at.get() as f64 / 1e9;
                let gpu = || {
                    buffer
                        .gpu
                        .map(|(start, end)| (seconds(start), seconds(end)))
                };
                self.outcome.completed(&move || at, || read, error, gpu);
            }
        }
    }

    struct Metal {
        clock: Arc<ManualClock>,
        records: Records<Native>,
        devices: Vec<Arc<Counters>>,
        made: Vec<Made>,
    }

    impl Default for Metal {
        fn default() -> Self {
            let clock = Arc::new(ManualClock::default());
            Self {
                records: Records::new(clock.clone()),
                clock,
                devices: Vec::new(),
                made: Vec::new(),
            }
        }
    }

    /// The simulated observer. Implements [`Ledger`], also through `Rc<RefCell<Fake>>` so that a
    /// test and the code under test can share it.
    #[derive(Default)]
    pub struct Fake {
        /// The time of the test, which the records read.
        pub now: Nanos,
        /// Every buffer made so far, by index.
        pub buffers: Vec<FakeBuffer>,
        /// What the test says is missing, on top of what the records find.
        pub missing: Option<MissingReason>,
        /// wgpu keeps what is let go, as it should not, and may commit it.
        pub keeps: bool,
        /// How many frames were begun.
        pub begun: u64,
        /// How many frames were dropped.
        pub dropped: u64,
        /// What the render thread called, in order.
        pub calls: Vec<&'static str>,
        /// A gate that must be inside a section whenever the ledger is.
        pub gate: Option<Arc<Gate>>,
        /// Every section so far, with how it ended.
        pub ended: Vec<(SectionKind, Present)>,
        /// The frame in progress.
        pub frame: Option<u64>,
        /// The section in progress.
        pub section: Option<SectionKind>,
        /// How many buffers there were when the section began.
        first: usize,
        metal: RefCell<Metal>,
    }

    impl std::fmt::Debug for Fake {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("Fake")
                .field("now", &self.now)
                .field("buffers", &self.buffers)
                .field("frame", &self.frame)
                .field("section", &self.section)
                .finish_non_exhaustive()
        }
    }

    impl Fake {
        /// The records, once the handlers the test asked for have run, at the test's time.
        fn records(&self) -> RefMut<'_, Records<Native>> {
            let mut metal = self.metal.borrow_mut();
            let Metal { made, clock, .. } = &mut *metal;
            for (buffer, made) in self.buffers.iter().zip(made.iter_mut()) {
                made.follow(buffer);
            }
            clock.set(self.now);
            RefMut::map(metal, |metal| &mut metal.records)
        }

        /// What the records find missing, without the test's own `missing`.
        pub fn missing_record(&self) -> Option<MissingReason> {
            self.records().missing()
        }

        /// A selector is passed on to the real queue of a device, the first being 0.
        pub fn forward(&self, device: usize) {
            self.metal.borrow().devices[device].note_forwarded();
        }

        /// A buffer is handed out without a record on a device, the first being 0.
        pub fn unseen(&self, device: usize) {
            self.metal.borrow().devices[device].note_unseen();
        }

        fn check_gate(&self) {
            let in_section = |gate: &Arc<Gate>| gate.word().in_section();
            assert!(self.gate.as_ref().is_none_or(in_section), "not admitted");
        }

        /// wgpu makes a buffer. Opening a device makes the first one of the device: its staged
        /// writes. Returns the buffer's index.
        pub fn create(&mut self) -> usize {
            let opens = matches!(self.section, Some(SectionKind::Open | SectionKind::Rebuild));
            drop(self.records());
            let metal = self.metal.get_mut();
            if opens || metal.devices.is_empty() {
                let counters = Arc::new(Counters::default());
                metal.devices.push(Arc::clone(&counters));
                metal.records.add_device(counters);
            }
            let label = if opens { PENDING_WRITES_LABEL } else { "" };
            let device = metal.devices.len();
            let outcome = Outcome::new(&metal.devices[device - 1]);
            let native = Native(Rc::new(CommandBuffer {
                status: Cell::new(status::NOT_ENQUEUED),
                label: Cell::new(label),
                outcome: Arc::clone(&outcome),
                clock: Arc::clone(&metal.clock),
            }));
            metal.made.push(Made {
                native: Some(native.clone()),
                outcome: Arc::clone(&outcome),
                scheduled: false,
                completed: false,
                unexplained: false,
            });
            metal
                .records
                .created(DeviceId(device as u64), native, outcome);
            self.buffers.push(FakeBuffer {
                frame: self.frame.unwrap_or(0),
                device,
                ..FakeBuffer::default()
            });
            self.buffers.len() - 1
        }

        /// wgpu commits every buffer of the current device that it still has. Only inside a
        /// section.
        pub fn commit_all(&mut self) {
            assert!(self.section.is_some(), "a commit outside a section");
            let device = self.metal.get_mut().devices.len();
            let left = self.buffers.iter_mut();
            let left = left.filter(|b| !b.dropped && b.device == device);
            left.for_each(|buffer| buffer.committed = true);
        }

        /// wgpu drops what nothing can commit any more.
        fn release(&mut self) {
            if self.keeps {
                return;
            }
            let made = self.buffers.iter().zip(&mut self.metal.get_mut().made);
            let dropped = made.filter(|(buffer, _)| buffer.dropped);
            dropped.for_each(|(_, made)| made.native = None);
        }

        /// The scheduled handler of buffer `index` runs at `at`.
        pub fn schedule(&mut self, index: usize, at: Nanos) {
            self.buffers[index].scheduled = Some(at);
        }

        /// The completed handler of buffer `index` runs at `at`.
        pub fn complete(&mut self, index: usize, at: Nanos) {
            self.buffers[index].completed = Some(at);
        }

        /// Every committed buffer is scheduled and completed at `at`, unless it already is.
        pub fn finish_all(&mut self, at: Nanos) {
            for buffer in self.buffers.iter_mut().filter(|b| b.committed) {
                buffer.scheduled.get_or_insert(at);
                buffer.completed.get_or_insert(at);
            }
        }
    }

    impl Ledger for Fake {
        fn frame_begin(&mut self, frame: u64, epoch: u64, generation: u64) {
            assert_eq!((self.frame, self.section), (None, None));
            self.calls.push("frame_begin");
            self.begun += 1;
            self.frame = Some(frame);
            self.records().frame_begin(frame, epoch, generation);
        }

        fn section_begin(&mut self, kind: SectionKind, epoch: u64, generation: u64) {
            assert_eq!(self.section, None);
            assert_eq!(self.frame.is_some(), kind == SectionKind::Frame);
            self.check_gate();
            self.calls.push("section_begin");
            self.first = self.buffers.len();
            self.section = Some(kind);
            self.records().section_begin(kind, epoch, generation);
        }

        fn section_end(&mut self, present: Present) -> Swept {
            let kind = self.section.take().expect("no section");
            self.check_gate();
            self.calls.push("section_end");
            let frame = self.frame.take().unwrap_or(u64::MAX);
            self.ended.push((kind, present));
            let swept = self.records().section_end(present);
            if matches!(present, Present::Error | Present::Lost) {
                let first = self.first;
                let buffers = self.buffers.iter_mut().enumerate();
                let mine = buffers.filter(|(i, b)| b.frame == frame || *i >= first);
                mine.for_each(|(_, b)| b.dropped |= !b.committed);
                // The frame's resources go after the records let go.
                self.release();
            }
            swept
        }

        fn completed(&mut self, section: SectionId, now: Nanos) -> Option<Nanos> {
            self.records().completed(section, now)
        }

        fn drop_frame(&mut self, frame: u64) {
            assert_eq!(self.section, None);
            assert_eq!(self.frame.take(), Some(frame));
            self.calls.push("frame_dropped");
            self.dropped += 1;
            for buffer in self.buffers.iter_mut().filter(|b| !b.committed) {
                buffer.dropped |= buffer.frame == frame;
            }
            // wgpu drops its references first; the records' is the last.
            self.release();
            self.records().drop_frame(frame);
        }

        fn drop_refused_frame(&mut self, frame: u64) {
            assert_eq!((self.frame, self.section), (None, None));
            self.dropped += 1;
            for buffer in self.buffers.iter_mut().filter(|b| !b.committed) {
                buffer.dropped |= buffer.frame == frame;
            }
            self.release();
            self.records().drop_refused_frame(frame);
        }

        fn nearly_full(&self) -> bool {
            self.records().nearly_full()
        }

        fn snapshot(&mut self, epoch: u64) -> Snapshot {
            assert_eq!((self.frame, self.section), (None, None));
            self.calls.push("snapshot");
            let snapshot = self.records().snapshot(epoch);
            Snapshot {
                complete: snapshot.complete && self.missing.is_none(),
                ..snapshot
            }
        }

        fn resolved(&mut self, epoch: u64) -> bool {
            self.records().resolved(epoch)
        }

        fn finished(&mut self, generation: u64) -> Finished {
            let finished = self.records().finished(generation);
            match (finished, self.missing) {
                (Finished::Waiting, _) | (_, None) => finished,
                (_, Some(reason)) => Finished::Missing(reason),
            }
        }

        fn missing(&self) -> Option<MissingReason> {
            Ledger::missing(&*self.records()).or(self.missing)
        }

        fn diagnostics(&mut self) -> LedgerDiagnostics {
            let mut diagnostics = self.records().diagnostics();
            diagnostics.missing = diagnostics.missing.or(self.missing);
            diagnostics
        }

        fn frame_gpu_ns(&mut self) -> Option<u64> {
            self.records().frame_gpu_ns()
        }
    }

    impl Ledger for Rc<RefCell<Fake>> {
        fn frame_begin(&mut self, frame: u64, epoch: u64, generation: u64) {
            self.borrow_mut().frame_begin(frame, epoch, generation);
        }
        fn section_begin(&mut self, kind: SectionKind, epoch: u64, generation: u64) {
            self.borrow_mut().section_begin(kind, epoch, generation);
        }
        fn section_end(&mut self, present: Present) -> Swept {
            self.borrow_mut().section_end(present)
        }
        fn completed(&mut self, section: SectionId, now: Nanos) -> Option<Nanos> {
            self.borrow_mut().completed(section, now)
        }
        fn drop_frame(&mut self, frame: u64) {
            self.borrow_mut().drop_frame(frame);
        }
        fn drop_refused_frame(&mut self, frame: u64) {
            self.borrow_mut().drop_refused_frame(frame);
        }
        fn nearly_full(&self) -> bool {
            self.borrow().nearly_full()
        }
        fn snapshot(&mut self, epoch: u64) -> Snapshot {
            self.borrow_mut().snapshot(epoch)
        }
        fn resolved(&mut self, epoch: u64) -> bool {
            self.borrow_mut().resolved(epoch)
        }
        fn finished(&mut self, generation: u64) -> Finished {
            self.borrow_mut().finished(generation)
        }
        fn missing(&self) -> Option<MissingReason> {
            self.borrow().missing()
        }
        fn diagnostics(&mut self) -> LedgerDiagnostics {
            self.borrow_mut().diagnostics()
        }
        fn frame_gpu_ns(&mut self) -> Option<u64> {
            self.borrow_mut().frame_gpu_ns()
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn a_simulated_frame_commits_and_finishes() {
            let mut fake = Fake::default();
            fake.frame_begin(1, 1, 1);
            let encoded = fake.create();
            fake.section_begin(SectionKind::Frame, 1, 1);
            let present = fake.create();
            fake.buffers[present].present = true;
            fake.commit_all();
            let swept = fake.section_end(Present::Ok);
            assert_eq!((swept.committed, swept.presents_seen), (2, 1));
            assert_eq!(fake.finished(1), Finished::Waiting);
            fake.complete(encoded, Nanos(5));
            fake.complete(present, Nanos(6));
            fake.now = Nanos(7);
            assert_eq!(fake.completed(swept.section, Nanos(7)), Some(Nanos(6)));
            assert_eq!(fake.finished(1), Finished::Completed);
            assert_eq!(fake.calls, ["frame_begin", "section_begin", "section_end"]);
        }

        #[test]
        fn a_dropped_frame_runs_the_handlers_of_its_buffers_and_is_no_missing_record() {
            let mut fake = Fake::default();
            fake.frame_begin(1, 1, 1);
            fake.create();
            fake.drop_frame(1);
            assert!(fake.buffers[0].dropped);
            assert_eq!(fake.missing_record(), None);
            assert_eq!(fake.finished(1), Finished::Completed);
            // Unless wgpu kept and committed it.
            let mut fake = Fake {
                keeps: true,
                ..Fake::default()
            };
            fake.frame_begin(1, 1, 1);
            let kept = fake.create();
            fake.drop_frame(1);
            fake.buffers[kept].committed = true;
            fake.schedule(kept, Nanos(3));
            assert_eq!(
                fake.missing_record(),
                Some(MissingReason::HandlerAfterLetGo)
            );
        }

        #[test]
        fn the_test_may_say_that_a_record_is_missing() {
            let mut fake = Rc::new(RefCell::new(Fake::default()));
            fake.borrow_mut().missing = Some(MissingReason::Unseen);
            assert_eq!(fake.finished(1), Finished::Missing(MissingReason::Unseen));
            assert!(!fake.snapshot(1).complete);
            assert_eq!(fake.diagnostics().missing, Some(MissingReason::Unseen));
            assert_eq!(fake.missing(), Some(MissingReason::Unseen));
        }

        #[test]
        fn what_the_records_find_missing_is_missing_through_the_trait() {
            let fake = Rc::new(RefCell::new(Fake::default()));
            fake.borrow_mut().create();
            assert_eq!(fake.missing(), None);
            fake.borrow().forward(0);
            assert_eq!(fake.missing(), Some(MissingReason::Forwarded));
            // The records' own reason comes first.
            fake.borrow_mut().missing = Some(MissingReason::Presents);
            assert_eq!(fake.missing(), Some(MissingReason::Forwarded));
        }
    }
}
