//! Bookkeeping of every native command buffer, and what follows from it. No Metal here, and the
//! clock is injected: the records are generic over the buffer handle ([`Buffer`]), so they are
//! tested with plain values.
//!
//! The observer (the wrapped command queue) makes a record of every command buffer the GPU driver
//! hands to wgpu, on the render thread, and attaches two handlers to it. A handler runs on a
//! thread of the driver's choosing; it writes only to the [`Outcome`] of its own buffer, with
//! atomics, and never waits. Everything else here belongs to the render thread.
//!
//! The records answer one question that releasing a surface depends on: has every command buffer
//! that a generation committed finished on the GPU ([`Records::finished`])? They answer it
//! conservatively. Whenever a buffer may exist without a record, or a record may never learn the
//! end of its buffer, the answer is [`Finished::Missing`], for good, and the caller keeps the
//! surface and its layer alive for the rest of the process instead of freeing memory the GPU may
//! still use. A timeout is never permission to free.
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::Arc;

use crate::ledger::{
    ClosedSet, DeviceId, EpochTally, Finished, Ledger, LedgerDiagnostics, MissingReason, Present,
    SectionId, SectionKind, Snapshot, Swept, RECENT_EPOCHS,
};
use crate::time::{AtomicNanos, Clock, Nanos};

/// The raw values of a native command buffer's status (`MTLCommandBufferStatus`). Anything else
/// read from a buffer is garbage, and treated as such.
pub mod status {
    /// Created, not yet enqueued.
    pub const NOT_ENQUEUED: u64 = 0;
    /// Enqueued, not yet committed.
    pub const ENQUEUED: u64 = 1;
    /// Committed to its queue.
    pub const COMMITTED: u64 = 2;
    /// Scheduled on the GPU.
    pub const SCHEDULED: u64 = 3;
    /// Completed without error.
    pub const COMPLETED: u64 = 4;
    /// Completed with an error. Terminal: the GPU is done with it.
    pub const ERROR: u64 = 5;
}
use status::{COMMITTED, COMPLETED, ERROR, NOT_ENQUEUED, SCHEDULED};

/// The label wgpu-hal gives the hidden command buffer that each surface present commits. Pinned
/// to the wgpu version in use: re-check at every wgpu upgrade.
pub const PRESENT_LABEL: &str = "(wgpu internal) Present";
/// The label wgpu-hal gives the command buffer that carries staged writes, which device creation
/// (and in wgpu 31+, `Device::create_buffer` tail zero-initialisation) activates and the next
/// submit commits. Pinned like [`PRESENT_LABEL`].
pub const PENDING_WRITES_LABEL: &str = "(wgpu internal) PendingWrites";
/// The most records kept at once. No record is ever given up before its buffer finished or was
/// let go: admission is refused instead (see [`Records::nearly_full`]).
pub const CAPACITY: usize = 256;
/// Room kept free for one more section: more than a frame, an upload or the opening of a device
/// makes. A frame of the scene painter makes 8 on Metal with wgpu 31, and 16 with native Metal
/// work in every frame stage (both measured by the Metal lifecycle test, which checks this bound).
pub const ROOM: usize = 32;

const NO_ERROR: i64 = i64::MIN;

const BEGAN: u64 = 1;
const LET_GO: u64 = 2;
const SCHEDULED_PANICKED: u64 = 4;
const COMPLETED_PANICKED: u64 = 8;

/// What one handler saw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ran {
    /// Read after the handler's own status read: an upper bound of the moment it describes.
    pub at: Nanos,
    /// The status it read.
    pub status: u64,
}

impl Ran {
    /// Whether it read a terminal status.
    fn ended(&self) -> bool {
        self.status == COMPLETED || self.status == ERROR
    }

    /// Of a scheduled handler: whether it is a valid observation of scheduling.
    fn is_scheduled(&self) -> bool {
        self.status == SCHEDULED || self.status == COMPLETED
    }
}

/// Written once, by its handler. The time is stored last: a reader that sees it sees the rest.
#[derive(Default)]
struct Handler {
    at: AtomicNanos,
    status: AtomicU64,
}

impl Handler {
    fn store(&self, ran: Ran) {
        self.status.store(ran.status, Ordering::Relaxed);
        self.at.store(ran.at.stamp());
    }

    fn ran(&self) -> Option<Ran> {
        let at = self.at.load()?;
        Some(Ran {
            at,
            status: self.status.load(Ordering::Relaxed),
        })
    }
}

/// Counters of one device, for good. Raised by the observer on any thread.
#[derive(Debug, Default)]
pub struct Counters {
    unseen: AtomicU64,
    forwarded: AtomicU64,
    let_go: AtomicU64,
}

impl Counters {
    /// A command buffer was handed out without a record: made on another thread than the render
    /// thread, or otherwise outside the observer's sight.
    pub fn note_unseen(&self) {
        self.unseen.fetch_add(1, Ordering::AcqRel);
    }

    /// A selector the observer does not implement was passed on to the real queue. Not proof of
    /// a missed buffer, but nothing proves it was not one, so it counts the same.
    pub fn note_forwarded(&self) {
        self.forwarded.fetch_add(1, Ordering::AcqRel);
    }

    /// How many buffers were handed out without a record.
    pub fn unseen(&self) -> u64 {
        self.unseen.load(Ordering::Acquire)
    }

    /// How many selectors were passed on.
    pub fn forwarded(&self) -> u64 {
        self.forwarded.load(Ordering::Acquire)
    }

    /// How many handlers showed that a buffer let go as uncommitted was committed after all, or
    /// may have been.
    pub fn handlers_after_let_go(&self) -> u64 {
        self.let_go.load(Ordering::Acquire)
    }
}

/// What the two handlers of one command buffer write. Shared between the record (render thread)
/// and the handler blocks (any thread).
#[derive(Debug)]
pub struct Outcome {
    counters: Arc<Counters>,
    flags: AtomicU64,
    scheduled: Handler,
    completed: Handler,
    error: AtomicI64,
    /// Nanoseconds the GPU ran the buffer, as the driver reported it; 0 for none.
    gpu_ns: AtomicU64,
}

impl std::fmt::Debug for Handler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.ran().fmt(f)
    }
}

impl Outcome {
    /// The outcome of a buffer made on the device of `counters`.
    pub fn new(counters: &Arc<Counters>) -> Arc<Self> {
        Arc::new(Self {
            counters: Arc::clone(counters),
            flags: AtomicU64::new(0),
            scheduled: Handler::default(),
            completed: Handler::default(),
            error: AtomicI64::new(NO_ERROR),
            gpu_ns: AtomicU64::new(0),
        })
    }

    /// Whether the buffer was let go before this handler. Of a handler's first run and the
    /// letting go, whichever comes second tells (see `let_go`), so each case is counted once.
    fn begin(&self) -> bool {
        self.flags.fetch_or(BEGAN, Ordering::AcqRel) & LET_GO != 0
    }

    /// What a handler read that began after the buffer was let go. Releasing the last reference to
    /// a buffer that was never committed may run its handlers, and then they read NotEnqueued:
    /// only that is explained by the release. A record holds its buffer until it lets go or sees
    /// a commit, so anything else means the buffer was committed without a record of it.
    fn tell(&self, let_go: bool, status: u64) {
        if let_go && status != NOT_ENQUEUED {
            self.counters.let_go.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// The record lets go of an uncommitted buffer. A handler that already ran on it ran while
    /// the record still held it unseen committed: that is not explained by a release either.
    fn let_go(&self) {
        if self.flags.fetch_or(LET_GO, Ordering::AcqRel) & BEGAN != 0 {
            self.counters.let_go.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Handler thread: the scheduled handler ran. `status` reads the buffer's status; the time is
    /// read after it.
    pub fn scheduled(&self, clock: &dyn Clock, status: impl FnOnce() -> u64) {
        let let_go = self.begin();
        let status = status();
        let at = clock.now();
        self.tell(let_go, status);
        self.scheduled.store(Ran { at, status });
    }

    /// Handler thread: the completed handler ran. `status` reads the buffer's status, `error` its
    /// error code if it has one, and `gpu` the host times in seconds at which the GPU started and
    /// finished running it (Metal's `GPUStartTime` and `GPUEndTime`); the time is read after the
    /// status. `gpu` is called only if the status read is Completed, and its times count only if
    /// the start is above 0 and the end after it.
    pub fn completed(
        &self,
        clock: &dyn Clock,
        status: impl FnOnce() -> u64,
        error: impl FnOnce() -> Option<i64>,
        gpu: impl FnOnce() -> Option<(f64, f64)>,
    ) {
        let let_go = self.begin();
        let status = status();
        let at = clock.now();
        self.tell(let_go, status);
        if let Some(code) = error() {
            // Before the record: a reader that sees the record sees the code.
            self.error.store(code, Ordering::Relaxed);
        }
        if status == COMPLETED {
            if let Some(ns) = gpu().and_then(gpu_duration) {
                // Likewise.
                self.gpu_ns.store(ns, Ordering::Relaxed);
            }
        }
        self.completed.store(Ran { at, status });
    }

    /// Handler thread: the scheduled handler panicked. Its completed handler is still waited for.
    pub fn scheduled_panicked(&self) {
        self.panicked(SCHEDULED_PANICKED);
    }

    /// Handler thread: the completed handler panicked. The end of the buffer is unknown for good.
    pub fn completed_panicked(&self) {
        self.panicked(COMPLETED_PANICKED);
    }

    /// What it did not read may be anything, also on a buffer that was let go.
    fn panicked(&self, flag: u64) {
        if self.flags.fetch_or(flag | BEGAN, Ordering::AcqRel) & LET_GO != 0 {
            self.counters.let_go.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// What the scheduled handler saw, if it ran.
    pub fn scheduled_ran(&self) -> Option<Ran> {
        self.scheduled.ran()
    }

    /// What the completed handler saw, if it ran.
    pub fn completed_ran(&self) -> Option<Ran> {
        self.completed.ran()
    }

    /// Nanoseconds the GPU ran the buffer, if the completed handler ran and the driver reported
    /// the times.
    pub fn gpu_ns(&self) -> Option<u64> {
        self.completed.ran()?;
        let ns = self.gpu_ns.load(Ordering::Relaxed);
        (ns > 0).then_some(ns)
    }

    /// The native error code, if the completed handler found one.
    pub fn error(&self) -> Option<i64> {
        let code = self.error.load(Ordering::Relaxed);
        (code != NO_ERROR).then_some(code)
    }

    /// The completed handler ran and read Completed or Error: the GPU is done with the buffer.
    fn finished(&self) -> Option<Ran> {
        self.completed.ran().filter(Ran::ended)
    }

    /// The completed handler panicked, or read neither Completed nor Error: the end of the buffer
    /// will never be known. One that only lost its scheduled handler is still waited for.
    fn failed(&self) -> bool {
        self.has(COMPLETED_PANICKED) || self.completed.ran().is_some_and(|ran| !ran.ended())
    }

    fn has(&self, flags: u64) -> bool {
        self.flags.load(Ordering::Acquire) & flags != 0
    }

    fn errored(&self) -> bool {
        let read_error = |handler: &Handler| handler.ran().is_some_and(|ran| ran.status == ERROR);
        // The code last: it is stored before the record that makes it visible.
        read_error(&self.scheduled) || read_error(&self.completed) || self.error().is_some()
    }
}

/// The time between a reported GPU start and end, in seconds, as nanoseconds (at least 1): none
/// unless the start is above 0 and the end after it. Metal reports 0 for a time it does not know.
fn gpu_duration((start, end): (f64, f64)) -> Option<u64> {
    let seconds = end - start;
    let known = start > 0.0 && seconds > 0.0 && seconds.is_finite();
    // A float-to-integer cast saturates.
    known.then(|| ((seconds * 1e9).round() as u64).max(1))
}

/// A native command buffer, as the render thread sees it.
pub trait Buffer {
    /// The current raw status (see [`status`]).
    fn status(&self) -> u64;
    /// Whether the buffer's label is `label` now. wgpu relabels the last buffer of a submit, so
    /// this is read when the commit is first seen.
    fn has_label(&self, label: &str) -> bool;
}

/// Where the render thread was.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Place {
    frame: Option<u64>,
    section: Option<(SectionId, SectionKind)>,
    epoch: u64,
    generation: u64,
}

/// The first look that found the status at or past Committed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Commit {
    /// The buffer belongs to the section whose end saw it; one seen outside any section has none.
    place: Place,
    /// Labelled as the hidden buffer of a present when it was seen.
    present: bool,
}

struct Record<B> {
    device: DeviceId,
    origin: Place,
    commit: Option<Commit>,
    /// Held until a commit is seen, so that its handlers cannot run from a release unseen.
    buffer: Option<B>,
    outcome: Arc<Outcome>,
    /// Unfinished at the last snapshot.
    closed_set: bool,
}

impl<B: Buffer> Record<B> {
    fn committed_in(&self, section: SectionId) -> bool {
        let seen = |commit: Commit| commit.place.section.map(|(id, _)| id) == Some(section);
        self.commit.is_some_and(seen)
    }

    fn committed_by(&self, generation: u64) -> bool {
        self.commit
            .is_some_and(|commit| commit.place.generation == generation)
    }

    fn is_pending_writes(&self) -> bool {
        self.buffer
            .as_ref()
            .is_some_and(|buffer| buffer.has_label(PENDING_WRITES_LABEL))
    }

    /// Queue-owned staged writes begun without queue-upload access: device creation
    /// (`Open` / `Rebuild`) or buffer tail zero-initialisation during `device_ready` /
    /// `encode` (wgpu 31+). They carry no surface, texture or drawable, and the next
    /// admitted submit commits them.
    fn is_exempt(&self) -> bool {
        let outside_upload = matches!(
            self.origin.section,
            None | Some((_, SectionKind::Open | SectionKind::Rebuild))
        );
        outside_upload && self.is_pending_writes()
    }

    fn errored(&self) -> bool {
        self.outcome.errored()
    }
}

struct Device {
    id: DeviceId,
    counters: Arc<Counters>,
    /// Why a record is missing, for good.
    missing: Option<MissingReason>,
}

impl Device {
    fn missing(&self) -> Option<MissingReason> {
        if self.counters.unseen() > 0 {
            Some(MissingReason::Unseen)
        } else if self.counters.forwarded() > 0 {
            Some(MissingReason::Forwarded)
        } else if self.counters.handlers_after_let_go() > 0 {
            Some(MissingReason::HandlerAfterLetGo)
        } else {
            self.missing
        }
    }

    fn taint(&mut self, reason: MissingReason) {
        self.missing.get_or_insert(reason);
    }
}

/// Running totals for diagnostics.
#[derive(Clone, Copy, Debug, Default)]
struct Totals {
    committed: u64,
    scheduled: u64,
    completed: u64,
    errored: u64,
    commits_after_close: u64,
    commits_outside_sections: u64,
    created_after_close: u64,
    frames_dropped: u64,
}

/// The most presented frames whose GPU time is followed, or kept until taken. Beyond it the
/// oldest is forgotten: a frame with a buffer that never finishes cannot hold up the others.
const FRAMES_TIMED: usize = 16;

/// The GPU time of one presented frame, gathered as its buffers finish.
#[derive(Clone, Copy, Debug)]
struct FrameGpu {
    /// The frame's section.
    section: SectionId,
    /// The sum of the GPU times that the driver reported.
    reported_ns: u64,
    /// The earliest valid scheduled-handler time of the finished buffers.
    first_scheduled: Option<Nanos>,
    /// The latest completed-handler time of the finished buffers.
    last_finished: Nanos,
}

impl FrameGpu {
    fn new(section: SectionId) -> Self {
        Self {
            section,
            reported_ns: 0,
            first_scheduled: None,
            last_finished: Nanos::UNSET,
        }
    }

    /// The reported times, or if the driver reported none, the span from the first scheduled
    /// handler to the last completed one; none if neither is known.
    fn total(&self) -> Option<u64> {
        if self.reported_ns > 0 {
            return Some(self.reported_ns);
        }
        let span = self.last_finished.since(self.first_scheduled?);
        (span > 0).then_some(span)
    }
}

/// The tally of `epoch`, if it is still kept. An older epoch whose slot a newer one took is not.
fn tally(tallies: &mut [EpochTally; RECENT_EPOCHS], epoch: u64) -> Option<&mut EpochTally> {
    let tally = &mut tallies[(epoch % RECENT_EPOCHS as u64) as usize];
    if tally.epoch < epoch {
        *tally = EpochTally {
            epoch,
            ..EpochTally::default()
        };
    }
    (tally.epoch == epoch).then_some(tally)
}

/// Every device and every command buffer of the process, on the render thread.
///
/// Implements [`Ledger`]; the observer delegates to it.
pub struct Records<B> {
    clock: Arc<dyn Clock>,
    devices: Vec<Device>,
    list: Vec<Record<B>>,
    place: Place,
    sections: u64,
    created: u64,
    /// The sections that committed, with the latest end of their finished buffers, until given.
    tokens: Vec<(SectionId, Nanos)>,
    /// Generations with a native error among their finished buffers.
    errored: Vec<u64>,
    closed: ClosedSet,
    /// After a snapshot, until an epoch newer than it begins: nothing may be created or committed.
    window_closed: bool,
    totals: Totals,
    tallies: [EpochTally; RECENT_EPOCHS],
    /// Presented frames whose buffers have not all finished.
    timing: Vec<FrameGpu>,
    /// GPU times of presented frames, in nanoseconds, oldest first, until taken.
    frame_gpu: Vec<u64>,
}

impl<B> std::fmt::Debug for Records<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Records")
            .field("devices", &self.devices.len())
            .field("listed", &self.list.len())
            .field("created", &self.created)
            .field("closed", &self.closed)
            .finish_non_exhaustive()
    }
}

impl<B: Buffer> Records<B> {
    /// No device and no buffer yet.
    pub fn new(clock: Arc<dyn Clock>) -> Self {
        Self {
            clock,
            devices: Vec::new(),
            list: Vec::new(),
            place: Place::default(),
            sections: 0,
            created: 0,
            tokens: Vec::new(),
            errored: Vec::new(),
            closed: ClosedSet::default(),
            window_closed: false,
            totals: Totals::default(),
            tallies: [EpochTally::default(); RECENT_EPOCHS],
            timing: Vec::new(),
            frame_gpu: Vec::new(),
        }
    }

    /// The next device, which is the current one from here on. Earlier devices stay: their
    /// buffers are still followed, and a missing record on any of them blocks every release.
    pub fn add_device(&mut self, counters: Arc<Counters>) -> DeviceId {
        let id = DeviceId(self.devices.len() as u64 + 1);
        self.devices.push(Device {
            id,
            counters,
            missing: None,
        });
        id
    }

    /// The driver made a buffer for wgpu. Its handlers are attached and write to `outcome`.
    pub fn created(&mut self, device: DeviceId, buffer: B, outcome: Arc<Outcome>) {
        if self.window_closed {
            self.totals.created_after_close += 1;
        }
        self.created += 1;
        self.list.push(Record {
            device,
            origin: self.place,
            commit: None,
            buffer: Some(buffer),
            outcome,
            closed_set: false,
        });
    }

    /// How many records are kept now.
    pub fn listed(&self) -> usize {
        self.list.len()
    }

    /// Whether so few records are left that admission must be refused. Frames are dropped
    /// rather than unfinished records given up.
    pub fn nearly_full(&self) -> bool {
        self.list.len() + ROOM > CAPACITY
    }

    /// Why a record is missing, on any device, the parked ones included.
    pub fn missing(&self) -> Option<MissingReason> {
        self.devices.iter().find_map(Device::missing)
    }

    /// Reads the status of every buffer not yet seen committed, and lets go of those that are.
    fn look(&mut self) {
        let Self {
            clock,
            devices,
            list,
            place,
            window_closed,
            totals,
            tallies,
            ..
        } = self;
        let outside = place.section.is_none();
        let current = devices.last().map(|device| device.id);
        let now = clock.now();
        for record in list.iter_mut() {
            let Some(buffer) = &record.buffer else {
                continue;
            };
            if buffer.status() < COMMITTED {
                continue;
            }
            record.commit = Some(Commit {
                place: *place,
                present: buffer.has_label(PRESENT_LABEL),
            });
            record.buffer = None;
            totals.committed += 1;
            if outside || Some(record.device) != current {
                totals.commits_outside_sections += 1;
            }
            if *window_closed {
                totals.commits_after_close += 1;
            }
            if let Some(tally) = tally(tallies, place.epoch) {
                tally.committed += 1;
                tally.committed_after_close += u64::from(*window_closed);
                tally.last_commit = tally.last_commit.max(now);
            }
        }
    }

    /// Takes out every committed buffer that finished. Outside sections only.
    fn settle(&mut self) {
        self.look();
        let mut list = std::mem::take(&mut self.list);
        list.retain(|record| !self.settles(record));
        self.list = list;
        self.time_frames();
    }

    /// Moves the GPU time of every timed frame whose buffers all finished to the queue.
    fn time_frames(&mut self) {
        let Self {
            list,
            timing,
            frame_gpu,
            ..
        } = self;
        let pending = |frame: &FrameGpu| list.iter().any(|r| r.committed_in(frame.section));
        for frame in timing.extract_if(.., |frame| !pending(frame)) {
            if let Some(ns) = frame.total() {
                if frame_gpu.len() == FRAMES_TIMED {
                    frame_gpu.remove(0);
                }
                frame_gpu.push(ns);
            }
        }
    }

    fn settles(&mut self, record: &Record<B>) -> bool {
        let Some(commit) = record.commit else {
            return false;
        };
        let Some(finished) = record.outcome.finished() else {
            return false;
        };
        // A scheduled stamp that comes after the completion is not waited for: it is only ever
        // used for diagnostics.
        let scheduled = record.outcome.scheduled_ran().filter(Ran::is_scheduled);
        let errored = record.errored();
        let totals = &mut self.totals;
        totals.scheduled += u64::from(scheduled.is_some());
        if errored {
            totals.errored += 1;
        } else {
            totals.completed += 1;
        }
        let count = |scheduled_at: &mut Nanos, finished_at: &mut Nanos| {
            if let Some(scheduled) = scheduled {
                *scheduled_at = (*scheduled_at).max(scheduled.at);
            }
            *finished_at = (*finished_at).max(finished.at);
        };
        if let Some(tally) = tally(&mut self.tallies, commit.place.epoch) {
            tally.scheduled += u64::from(scheduled.is_some());
            tally.finished += 1;
            tally.errored += u64::from(errored);
            count(&mut tally.last_scheduled, &mut tally.last_finished);
        }
        if record.closed_set {
            let closed = &mut self.closed;
            closed.finished += 1;
            count(&mut closed.last_scheduled, &mut closed.last_finished);
        }
        if errored && !self.errored.contains(&commit.place.generation) {
            self.errored.push(commit.place.generation);
        }
        if let Some((section, _)) = commit.place.section {
            let token = self.tokens.iter_mut().find(|(id, _)| *id == section);
            if let Some((_, ended)) = token {
                *ended = (*ended).max(finished.at);
            }
            let timed = self
                .timing
                .iter_mut()
                .find(|frame| frame.section == section);
            if let Some(frame) = timed {
                let gpu = record.outcome.gpu_ns().unwrap_or(0);
                frame.reported_ns = frame.reported_ns.saturating_add(gpu);
                if let Some(scheduled) = scheduled {
                    let first = frame.first_scheduled.get_or_insert(scheduled.at);
                    *first = (*first).min(scheduled.at);
                }
                frame.last_finished = frame.last_finished.max(finished.at);
            }
        }
        true
    }

    /// Only an epoch newer than the last snapshot's ends the closed window.
    fn begin(&mut self, epoch: u64, generation: u64) {
        self.window_closed &= epoch <= self.closed.epoch;
        self.place.epoch = epoch;
        self.place.generation = generation;
    }

    /// Of what is not committed. The record's reference may be the last; then the handlers run
    /// here, on this thread, after the outcome was told, and they touch only that.
    fn let_go(&mut self, of: impl Fn(&Record<B>) -> bool) {
        let goes = |record: &mut Record<B>| record.buffer.is_some() && of(record);
        for record in self.list.extract_if(.., goes) {
            record.outcome.let_go();
            drop(record);
        }
    }
}

impl<B: Buffer> Ledger for Records<B> {
    fn frame_begin(&mut self, frame: u64, epoch: u64, generation: u64) {
        self.settle();
        self.begin(epoch, generation);
        self.place.frame = Some(frame);
    }

    /// Counters only: nothing is looked at between the admission and the calls it admits.
    fn section_begin(&mut self, kind: SectionKind, epoch: u64, generation: u64) {
        self.begin(epoch, generation);
        self.sections += 1;
        self.place.section = Some((SectionId(self.sections), kind));
    }

    fn section_end(&mut self, present: Present) -> Swept {
        self.look();
        let section = SectionId(self.sections);
        let place = self.place;
        let newly = || self.list.iter().filter(|r| r.committed_in(section));
        let committed = newly().count() as u64;
        let presents_seen = newly()
            .filter(|r| r.commit.is_some_and(|commit| commit.present))
            .count() as u64;
        if committed > 0 {
            self.tokens.push((section, Nanos::UNSET));
        }
        // A frame that presented commits exactly one hidden present buffer. Anything else means
        // the observer missed one, or one that it saw is not what it takes it for.
        let is_frame = matches!(place.section, Some((_, SectionKind::Frame)));
        // Its GPU time is gathered as its buffers finish.
        if is_frame && present == Present::Ok && committed > 0 {
            if self.timing.len() == FRAMES_TIMED {
                self.timing.remove(0);
            }
            self.timing.push(FrameGpu::new(section));
        }
        if is_frame && present == Present::Ok && presents_seen != 1 {
            if let Some(device) = self.devices.last_mut() {
                device.taint(MissingReason::Presents);
            }
        }
        // After an error or a loss nothing can commit what the section or its frame left.
        if matches!(present, Present::Error | Present::Lost) {
            let same_frame = |of: &Place| of.frame.is_some() && of.frame == place.frame;
            self.let_go(|record| {
                record.origin.section == place.section || same_frame(&record.origin)
            });
        }
        self.place.section = None;
        self.place.frame = None;
        Swept {
            section,
            committed,
            presents_seen,
        }
    }

    fn completed(&mut self, section: SectionId, now: Nanos) -> Option<Nanos> {
        self.settle();
        let index = self.tokens.iter().position(|(id, _)| *id == section)?;
        let mut ended = self.tokens[index].1;
        for record in self.list.iter().filter(|r| r.committed_in(section)) {
            ended = ended.max(record.outcome.finished()?.at);
        }
        // A stamp later than the caller's own time waits for its next look.
        if ended > now {
            return None;
        }
        self.tokens.remove(index);
        Some(ended)
    }

    fn drop_frame(&mut self, frame: u64) {
        self.settle();
        // A dropped frame releases only its own command buffers, never wgpu::Queue's
        // `PendingWrites` buffer (which `Device::create_buffer` can activate during `encode`).
        self.let_go(|record| record.origin.frame == Some(frame) && !record.is_pending_writes());
        self.place.frame = None;
        self.totals.frames_dropped += 1;
    }

    fn drop_refused_frame(&mut self, frame: u64) {
        self.drop_frame(frame);
    }

    fn nearly_full(&self) -> bool {
        Records::nearly_full(self)
    }

    /// Filled whenever the records settle, which every other call but `section_begin`,
    /// `section_end` and `nearly_full` does.
    fn frame_gpu_ns(&mut self) -> Option<u64> {
        (!self.frame_gpu.is_empty()).then(|| self.frame_gpu.remove(0))
    }

    fn snapshot(&mut self, epoch: u64) -> Snapshot {
        self.settle();
        let at = self.clock.now();
        // The cumulative set: what this epoch committed, and what is older and unfinished, on any
        // device. Every committed record left after `settle` is unfinished.
        let mut members = 0;
        for record in self.list.iter_mut() {
            record.closed_set = record.commit.is_some();
            members += u64::from(record.closed_set);
        }
        self.window_closed = true;
        self.closed = ClosedSet {
            epoch,
            at,
            members,
            ..ClosedSet::default()
        };
        let sum = |count: fn(&Counters) -> u64| -> u64 {
            self.devices.iter().map(|d| count(&d.counters)).sum()
        };
        Snapshot {
            device: self.devices.last().map(|device| device.id),
            uncommitted: self.list.len() as u64 - members,
            unfinished: members,
            created_total: self.created,
            unseen: sum(Counters::unseen),
            forwarded: sum(Counters::forwarded),
            complete: self.missing().is_none(),
        }
    }

    fn resolved(&mut self, epoch: u64) -> bool {
        self.settle();
        epoch == self.closed.epoch && !self.list.iter().any(|record| record.closed_set)
    }

    fn finished(&mut self, generation: u64) -> Finished {
        self.settle();
        let mut lost = None;
        for record in self.list.iter().filter(|r| r.committed_by(generation)) {
            match (record.outcome.failed(), record.outcome.finished()) {
                (_, Some(_)) => {}
                (true, None) => lost = Some((record.device, MissingReason::Handler)),
                (false, None) => return Finished::Waiting,
            }
        }
        // Not before: a generation is kept for good only once nothing known of it runs.
        if let Some(reason) = self.missing() {
            return Finished::Missing(reason);
        }
        let left = |r: &&Record<B>| {
            let ours = r.origin.generation == generation;
            ours && r.commit.is_none() && !r.is_exempt()
        };
        let left = self.list.iter().find(left);
        let lost = lost.or(left.map(|record| (record.device, MissingReason::Uncommitted)));
        if let Some((id, reason)) = lost {
            let device = self.devices.iter_mut().find(|device| device.id == id);
            device.into_iter().for_each(|device| device.taint(reason));
            return Finished::Missing(reason);
        }
        let errored = |r: &Record<B>| r.committed_by(generation) && r.errored();
        if self.errored.contains(&generation) || self.list.iter().any(errored) {
            Finished::Errored
        } else {
            Finished::Completed
        }
    }

    /// What [`Records::missing`] finds on any device, or else a committed buffer whose completed
    /// handler failed: its end will never be known, whichever generation it belongs to. Both stay.
    fn missing(&self) -> Option<MissingReason> {
        let failed = |record: &Record<B>| record.commit.is_some() && record.outcome.failed();
        Records::missing(self).or_else(|| {
            self.list
                .iter()
                .any(failed)
                .then_some(MissingReason::Handler)
        })
    }

    fn diagnostics(&mut self) -> LedgerDiagnostics {
        self.settle();
        let sum = |count: fn(&Counters) -> u64| -> u64 {
            self.devices.iter().map(|d| count(&d.counters)).sum()
        };
        let Totals {
            committed,
            scheduled,
            completed,
            errored,
            commits_after_close,
            commits_outside_sections,
            created_after_close,
            frames_dropped,
        } = self.totals;
        LedgerDiagnostics {
            devices: self.devices.len() as u64,
            created: self.created,
            committed,
            scheduled,
            completed,
            errored,
            commits_after_close,
            commits_outside_sections,
            created_after_close,
            frames_dropped,
            unseen: sum(Counters::unseen),
            forwarded: sum(Counters::forwarded),
            handlers_after_let_go: sum(Counters::handlers_after_let_go),
            handler_failures: self.list.iter().filter(|r| r.outcome.failed()).count() as u64,
            listed: self.list.len() as u64,
            missing: self.missing(),
            closed_set: self.closed,
            recent_epochs: self.tallies,
        }
    }
}

#[cfg(test)]
#[path = "records_tests.rs"]
mod tests;
