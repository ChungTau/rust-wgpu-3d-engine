//! What the lifecycle barrier decides. Every time is passed in: there is no thread, GPU, lock or
//! clock here.
//!
//! [`Barrier`] belongs to the render thread: it acknowledges closed epochs, closes them out once
//! the GPU work in flight at the close has finished, counts frames in flight, decides whether a
//! detached generation's surface may be released, and keeps the halt level. [`may_open`],
//! [`View`] and [`SurfaceRetries`] belong to the UI thread, which opens new epochs.
//!
//! The two threads hand over only plain values through atomics (the gate word, and numbers such
//! as the acknowledged and closed-out epochs and the halt level, published by the render thread).
use crate::gate::{CloseReason, Closing, Gate, Phase, Section, Word};
use crate::ledger::{
    Finished, Ledger, LedgerDiagnostics, MissingReason, SectionId, SectionKind, Snapshot, Swept,
};
use crate::time::{MILLISECOND, Nanos};

/// At most this many frames are submitted and not known to be finished.
pub const MAX_FRAMES_IN_FLIGHT: usize = 2;
/// How often the render thread looks again while something is awaited: 10 ms.
pub const LOOK_AGAIN_NS: u64 = 10 * MILLISECOND;
/// How many times a lost surface is created again per activation.
pub const SURFACE_RETRIES: u32 = 2;
/// The pause before the first re-creation of a lost surface; the n-th waits n times as long.
pub const SURFACE_BACKOFF_NS: u64 = 100 * MILLISECOND;

/// Why nothing is admitted any more. Ordered: the worst wins.
///
/// The render thread checks its own level when it admits work, the UI thread the published one
/// before it opens an epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum Halt {
    /// Nothing.
    None = 0,
    /// A section's buffers are unfinished past the finish timeout. Nothing new is admitted; ends
    /// by itself when they finish.
    Quarantined = 1,
    /// No proof that the GPU work finished can be given any more: a buffer may exist without a
    /// record, or a committed buffer's end can never be learned. The surface and layer are kept
    /// to the end of the process, and no new epoch or generation starts. May come before any
    /// detach (the ledger was found incomplete while the generation was attached); a later detach
    /// then retains the generation. Known work still drains.
    Retained = 2,
    /// An unrecoverable error: a GPU error, a second device loss, a failed creation, or a panic on
    /// the UI thread.
    Failed = 3,
    /// The render thread panicked. Everything it held stays as it was, on purpose: unwinding
    /// through GPU state could free what the GPU still uses.
    Poisoned = 4,
}

impl Halt {
    /// The level with this numeric value. An unknown value reads as the worst, `Poisoned`.
    pub const fn from_u32(value: u32) -> Self {
        match value {
            0 => Self::None,
            1 => Self::Quarantined,
            2 => Self::Retained,
            3 => Self::Failed,
            _ => Self::Poisoned,
        }
    }

    /// The numeric value, stable across releases.
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// What a requested detach may do now.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Release {
    /// Not yet: the close is not acknowledged, or a known buffer may still finish.
    Wait,
    /// Every committed buffer of the generation finished and no record is missing: drop the
    /// surface; then the UI thread may release the layer.
    Drop {
        /// At least one buffer finished with a native error.
        errored: bool,
    },
    /// The end of some buffer can never be proven: keep the surface, its textures and the layer
    /// to the end of the process.
    Retain(MissingReason),
}

/// The render thread's settings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BarrierConfig {
    /// After how many nanoseconds past its end a section whose buffers have not all finished
    /// quarantines admission. `None` (the default) never quarantines. Measured outside the
    /// background only, but a section that ended before a background period counts the time
    /// spent there, so it may quarantine briefly after a return until its buffers finish.
    pub finish_timeout_ns: Option<u64>,
}

/// A section that committed something, until its buffers are known to be finished.
#[derive(Clone, Copy, Debug)]
struct Running {
    id: SectionId,
    kind: SectionKind,
    end: Nanos,
    late: bool,
}

/// The last acknowledged epoch.
#[derive(Clone, Copy, Debug)]
struct Closed {
    closing: Closing,
    generation: Option<u64>,
    acknowledged_at: Nanos,
    snapshot: Snapshot,
    out_at: Option<Nanos>,
}

#[derive(Clone, Copy, Debug)]
struct Generation {
    id: u64,
    detach: Option<Nanos>,
    ended: Option<Nanos>,
}

/// The render thread's side of the barrier.
#[derive(Debug)]
pub struct Barrier {
    config: BarrierConfig,
    acknowledged: u64,
    closed: Option<Closed>,
    /// Sections not known to be finished, oldest first.
    running: Vec<Running>,
    generation: Option<Generation>,
    device_losses: u32,
    halt: Halt,
    epochs_closed_out: u64,
    admissions_refused: u64,
    generations_dropped: u64,
    generations_dropped_with_error: u64,
    generations_retained: u64,
    retained_reason: Option<MissingReason>,
}

impl Barrier {
    /// Nothing acknowledged, no generation, not halted.
    pub fn new(config: BarrierConfig) -> Self {
        Self {
            config,
            acknowledged: 0,
            closed: None,
            running: Vec::new(),
            generation: None,
            device_losses: 0,
            halt: Halt::None,
            epochs_closed_out: 0,
            admissions_refused: 0,
            generations_dropped: 0,
            generations_dropped_with_error: 0,
            generations_retained: 0,
            retained_reason: None,
        }
    }

    /// The last closed epoch the render thread acknowledged: from then on, it commits nothing in
    /// it. Publish it to the UI thread with a release store.
    pub fn acknowledged(&self) -> u64 {
        self.acknowledged
    }

    /// The last closed epoch whose GPU work in flight at the close has all finished. The UI
    /// thread opens no new epoch before the last closed one is closed out. Publish it with a
    /// release store, after everything the render thread read about older epochs.
    pub fn closed_out(&self) -> u64 {
        match &self.closed {
            Some(closed) if closed.out_at.is_some() => closed.closing.epoch,
            Some(closed) => closed.closing.epoch - 1,
            None => 0,
        }
    }

    /// The halt level now. Quarantine lasts only while a late section is unfinished.
    pub fn halt(&self) -> Halt {
        if self.running.iter().any(|running| running.late) {
            self.halt.max(Halt::Quarantined)
        } else {
            self.halt
        }
    }

    /// Raises the halt level for good. It never goes down.
    pub fn stop(&mut self, halt: Halt) {
        self.halt = self.halt.max(halt);
    }

    /// Whether the next device to open is a rebuild after a loss.
    pub fn lost_a_device(&self) -> bool {
        self.device_losses > 0
    }

    /// The device was lost. One rebuild per process: a second loss is a failure.
    pub fn device_lost(&mut self) {
        self.device_losses += 1;
        if self.device_losses > 1 {
            self.stop(Halt::Failed);
        }
    }

    /// The generation that the UI thread's open created. There is one at a time.
    pub fn begin(&mut self, generation: u64) {
        self.generation = Some(Generation {
            id: generation,
            detach: None,
            ended: None,
        });
    }

    /// The current generation, if any.
    pub fn generation(&self) -> Option<u64> {
        self.generation.map(|generation| generation.id)
    }

    /// Admits a section in `epoch`, as the last step before a commit-capable call. Refused while
    /// halted, on a device that reported an error or a loss, when the ledger has little room
    /// (frames are dropped rather than unfinished records given up), and by the gate itself.
    /// A ledger found incomplete halts for good ([`Halt::Retained`]) first, also one whose
    /// handler failed after the last close was acknowledged.
    pub fn admit<'g>(
        &mut self,
        gate: &'g Gate,
        epoch: u64,
        device_reported: bool,
        ledger: &impl Ledger,
    ) -> Option<Section<'g>> {
        if let Some(reason) = ledger.missing() {
            self.incomplete(reason);
        }
        let refused = self.halt() != Halt::None || device_reported || ledger.nearly_full();
        let section = if refused { None } else { gate.admit(epoch) };
        if section.is_none() {
            self.admissions_refused += 1;
        }
        section
    }

    /// A section ended at `end`. One that committed nothing is not in flight.
    pub fn section_ended(&mut self, kind: SectionKind, end: Nanos, swept: Swept) {
        if swept.committed > 0 {
            self.running.push(Running {
                id: swept.section,
                kind,
                end,
                late: false,
            });
        }
    }

    /// Frames submitted and not known to be finished.
    pub fn frames_in_flight(&self) -> usize {
        let frame = |running: &&Running| running.kind == SectionKind::Frame;
        self.running.iter().filter(frame).count()
    }

    /// Whether another frame may be submitted without exceeding [`MAX_FRAMES_IN_FLIGHT`].
    pub fn has_room_for_frame(&self) -> bool {
        self.frames_in_flight() < MAX_FRAMES_IN_FLIGHT
    }

    /// The end of the oldest section not known to be finished.
    pub fn unfinished_since(&self) -> Option<Nanos> {
        self.running.first().map(|running| running.end)
    }

    /// Forgets the sections whose buffers all finished, and marks late ones. Also while open.
    /// Nothing is marked in the background: a suspended process is not timed out.
    pub fn finish(&mut self, now: Nanos, phase: Phase, ledger: &mut impl Ledger) {
        self.finish_with(now, phase, ledger, |_, _, _| {});
    }

    /// Delivers each observed completion at the single point that consumes its ledger record.
    pub(crate) fn finish_with<L: Ledger>(
        &mut self,
        now: Nanos,
        phase: Phase,
        ledger: &mut L,
        mut finished: impl FnMut(SectionId, Nanos, &L),
    ) {
        if phase == Phase::Background {
            return;
        }
        let timeout = self.config.finish_timeout_ns;
        self.running.retain_mut(|running| {
            if let Some(completed) = ledger.completed(running.id, now) {
                finished(running.id, completed, ledger);
                return false;
            }
            let over = |timeout: u64| now.since(running.end) > timeout;
            running.late |= timeout.is_some_and(over);
            true
        });
    }

    /// Acknowledges the epoch that the UI thread closed: from here on the render thread commits
    /// nothing in it. Call outside any section, with the frame in progress ended or dropped.
    ///
    /// Only once the gate is closed, no section runs (a section admitted just before the close is
    /// allowed to finish its submit and paired present first), and the UI thread has finished
    /// writing the closing record. A poisoned render thread acknowledges nothing. Returns whether
    /// this acknowledged a new epoch.
    ///
    /// A snapshot that is not complete halts for good ([`Halt::Retained`]): the epoch is still
    /// acknowledged, so that its known buffers drain, but it is never closed out.
    pub fn acknowledge(&mut self, gate: &Gate, ledger: &mut impl Ledger, now: Nanos) -> bool {
        let word = gate.word();
        let epoch = word.epoch();
        let stale = word.is_open() || word.in_section() || epoch == self.acknowledged;
        if stale || self.halt == Halt::Poisoned {
            return false;
        }
        let Some(closing) = gate.closing(epoch) else {
            return false;
        };
        let snapshot = ledger.snapshot(epoch);
        if !snapshot.complete {
            self.incomplete(ledger.missing().unwrap_or(MissingReason::Unseen));
        }
        self.acknowledged = epoch;
        self.closed = Some(Closed {
            closing,
            generation: self.generation(),
            acknowledged_at: now,
            snapshot,
            out_at: None,
        });
        true
    }

    /// Closes out the last acknowledged epoch once every buffer in flight at its close has
    /// finished, and keeps its closing record up to date (a background entry comes later).
    ///
    /// Only with a complete ledger: an epoch whose snapshot was incomplete, or closed while a
    /// record is missing now, is never closed out, and the barrier halts for good
    /// ([`Halt::Retained`]). The ledger is looked at all the same, so that known buffers drain.
    /// Called on every pass, this also halts on a record that went missing while nothing was
    /// admitted.
    pub fn close_out(&mut self, gate: &Gate, ledger: &mut impl Ledger, now: Nanos) {
        let Some(closed) = &mut self.closed else {
            if let Some(reason) = ledger.missing() {
                self.incomplete(reason);
            }
            return;
        };
        let epoch = closed.closing.epoch;
        if let Some(closing) = gate.closing(epoch) {
            closed.closing = closing;
        }
        let complete = closed.snapshot.complete;
        let open = closed.out_at.is_none();
        // First: resolving looks at the ledger, and may find a record missing.
        let resolved = open && ledger.resolved(epoch);
        let missing = match ledger.missing() {
            Some(reason) => Some(reason),
            None if !complete => Some(MissingReason::Unseen),
            None => None,
        };
        if let Some(reason) = missing {
            self.incomplete(reason);
        } else if resolved {
            if let Some(closed) = &mut self.closed {
                closed.out_at = Some(now);
            }
            self.epochs_closed_out += 1;
        }
    }

    /// The ledger is incomplete for good: no proof that the GPU work finished can be given any
    /// more. Nothing is admitted and no epoch closes out from here on. Unlike [`Barrier::retained`]
    /// this ends no generation: a later detach still asks the ledger, which then retains it.
    fn incomplete(&mut self, reason: MissingReason) {
        self.retained_reason.get_or_insert(reason);
        self.stop(Halt::Retained);
    }

    /// The UI thread requested a detach of the current generation at `request`. True if this is
    /// the first request.
    pub fn detach(&mut self, request: Nanos) -> bool {
        let Some(generation) = &mut self.generation else {
            return false;
        };
        let first = generation.detach.is_none();
        generation.detach.get_or_insert(request);
        first
    }

    /// Whether a detach of the current generation was requested (it may have ended since).
    pub fn was_asked_to_detach(&self) -> bool {
        self.generation.is_some_and(|g| g.detach.is_some())
    }

    /// Whether the current generation is to end, and has not.
    pub fn is_detaching(&self) -> bool {
        self.generation
            .is_some_and(|g| g.detach.is_some() && g.ended.is_none())
    }

    /// Whether a requested detach may drop the surface, must keep it, or waits.
    ///
    /// Only after the close is acknowledged, and then only on the ledger's word: every committed
    /// buffer of the generation finished ([`Release::Drop`]), or nothing known of it runs any more
    /// but a record is missing ([`Release::Retain`]). No time that passed permits anything. A
    /// poisoned render thread releases nothing.
    pub fn release(&self, gate: &Gate, ledger: &mut impl Ledger) -> Release {
        let word = gate.word();
        let acknowledged = !word.is_open() && word.epoch() == self.acknowledged;
        let wanted = self.is_detaching() && acknowledged && self.halt != Halt::Poisoned;
        match self.generation.filter(|_| wanted) {
            Some(generation) => match ledger.finished(generation.id) {
                Finished::Waiting => Release::Wait,
                Finished::Completed => Release::Drop { errored: false },
                Finished::Errored => Release::Drop { errored: true },
                Finished::Missing(reason) => Release::Retain(reason),
            },
            None => Release::Wait,
        }
    }

    /// The render thread dropped the generation's surface.
    pub fn dropped(&mut self, errored: bool, now: Nanos) {
        let Some(generation) = &mut self.generation else {
            return;
        };
        if generation.ended.is_some() {
            return;
        }
        generation.ended = Some(now);
        self.generations_dropped += 1;
        self.generations_dropped_with_error += u64::from(errored);
    }

    /// The render thread keeps the generation's surface, and through the UI thread its layer, to
    /// the end of the process. No new generation starts.
    pub fn retained(&mut self, reason: MissingReason, now: Nanos) {
        let Some(generation) = &mut self.generation else {
            return;
        };
        if generation.ended.is_some() {
            return;
        }
        generation.ended = Some(now);
        self.generations_retained += 1;
        self.retained_reason.get_or_insert(reason);
        self.stop(Halt::Retained);
    }

    /// Whether the render thread should look again soon ([`LOOK_AGAIN_NS`]) even if nobody wakes
    /// it: a section is unfinished (not looked at in the background), a closed epoch is not
    /// closed out, or a detach is in progress. Once retained or worse, no epoch opens again, so
    /// a close-out is not waited for: one that can never come would otherwise be looked for to
    /// the end of the process.
    pub fn is_waiting(&self, phase: Phase) -> bool {
        let unfinished = self.unfinished_since().is_some() && phase != Phase::Background;
        let closing = self.closed_out() < self.acknowledged && self.halt < Halt::Retained;
        unfinished || closing || self.is_detaching()
    }

    /// Counters and times for verification on devices. No judgement.
    pub fn diagnostics(&self, ledger: &mut impl Ledger) -> Diagnostics {
        let ledger = ledger.diagnostics();
        let last_closed = self
            .closed
            .map(|closed| epoch_diagnostics(&closed, &ledger));
        Diagnostics {
            halt: self.halt(),
            acknowledged: self.acknowledged,
            closed_out: self.closed_out(),
            epochs_closed_out: self.epochs_closed_out,
            frames_in_flight: self.frames_in_flight() as u64,
            admissions_refused: self.admissions_refused,
            device_losses: self.device_losses,
            generations_dropped: self.generations_dropped,
            generations_dropped_with_error: self.generations_dropped_with_error,
            generations_retained: self.generations_retained,
            retained_reason: self.retained_reason,
            last_closed,
            ledger,
        }
    }
}

fn epoch_diagnostics(closed: &Closed, ledger: &LedgerDiagnostics) -> EpochDiagnostics {
    let Closing {
        epoch,
        reason,
        closed_at,
        background_at,
    } = closed.closing;
    let tally = ledger.tally(epoch).unwrap_or_default();
    let set = Some(ledger.closed_set)
        .filter(|set| set.epoch == epoch)
        .unwrap_or_default();
    let last_finished = tally.last_finished.max(set.last_finished);
    let all_finished_at = closed.out_at.map(|_| {
        if last_finished.is_set() {
            last_finished
        } else {
            closed_at
        }
    });
    EpochDiagnostics {
        epoch,
        generation: closed.generation,
        reason,
        closed_at,
        background_at,
        acknowledged_at: closed.acknowledged_at,
        closed_out_at: closed.out_at,
        in_flight_at_close: closed.snapshot.unfinished,
        committed: tally.committed,
        committed_after_close: tally.committed_after_close,
        scheduled: tally.scheduled,
        finished: tally.finished,
        errored: tally.errored,
        last_commit: tally.last_commit,
        last_scheduled: tally.last_scheduled.max(set.last_scheduled),
        last_finished,
        all_finished_at,
    }
}

/// Diagnostics of the last closed epoch. Plain data; the times are on the render thread's clock,
/// which must be the one the UI thread closes with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EpochDiagnostics {
    /// The epoch.
    pub epoch: u64,
    /// The generation that was current when it was acknowledged.
    pub generation: Option<u64>,
    /// Why it was closed.
    pub reason: CloseReason,
    /// When admission ended (read just after the gate word was cleared).
    pub closed_at: Nanos,
    /// The first background entry after the close, while the record was readable.
    pub background_at: Option<Nanos>,
    /// When the render thread acknowledged it.
    pub acknowledged_at: Nanos,
    /// When the render thread found every buffer in flight at the close finished.
    pub closed_out_at: Option<Nanos>,
    /// Buffers committed and unfinished at the acknowledgement, on any device.
    pub in_flight_at_close: u64,
    /// Buffers first seen committed in this epoch.
    pub committed: u64,
    /// Of those, the ones first seen after the acknowledgement. Must be 0.
    pub committed_after_close: u64,
    /// Of those that finished, the ones observed scheduled.
    pub scheduled: u64,
    /// Of those, the ones that finished.
    pub finished: u64,
    /// Of those that finished, the ones with a native error.
    pub errored: u64,
    /// When the last of this epoch's buffers was first seen committed.
    pub last_commit: Nanos,
    /// The latest scheduled-handler time among this epoch's buffers and those in flight at the
    /// close.
    pub last_scheduled: Nanos,
    /// The latest completed-handler time among the same buffers.
    pub last_finished: Nanos,
    /// Once closed out: when the last of them finished (the close itself if none ran).
    pub all_finished_at: Option<Nanos>,
}

impl EpochDiagnostics {
    /// From the close to the last commit seen in the epoch; 0 if that was before the close.
    /// `None` if the epoch committed nothing.
    pub fn close_to_last_commit_ns(&self) -> Option<u64> {
        self.last_commit
            .known()
            .map(|commit| commit.since(self.closed_at))
    }

    /// From the close to the end of the last buffer that was in flight, once closed out.
    pub fn close_to_all_finished_ns(&self) -> Option<u64> {
        self.all_finished_at.map(|at| at.since(self.closed_at))
    }

    /// Whether a handler observed scheduling after the background entry. Handler times are
    /// taken after their own status read, so this errs towards `true`.
    pub fn scheduled_after_background(&self) -> bool {
        self.background_at
            .is_some_and(|entry| self.last_scheduled > entry)
    }

    /// Whether a buffer finished after the background entry.
    pub fn finished_after_background(&self) -> bool {
        self.background_at
            .is_some_and(|entry| self.last_finished > entry)
    }
}

/// Diagnostics of the render thread's side, with the ledger's. Plain data, no judgement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Diagnostics {
    /// The halt level now.
    pub halt: Halt,
    /// The last acknowledged epoch.
    pub acknowledged: u64,
    /// The last closed-out epoch.
    pub closed_out: u64,
    /// How many epochs were closed out.
    pub epochs_closed_out: u64,
    /// Frames in flight now.
    pub frames_in_flight: u64,
    /// Admissions refused, by the barrier or by the gate. Each drops a frame or defers work.
    pub admissions_refused: u64,
    /// Device losses so far.
    pub device_losses: u32,
    /// Generations whose surface was dropped.
    pub generations_dropped: u64,
    /// Of those, the ones with a native error.
    pub generations_dropped_with_error: u64,
    /// Generations kept to the end of the process.
    pub generations_retained: u64,
    /// Why the barrier halted at [`Halt::Retained`]: the first missing record it found, whether
    /// at an admission, an acknowledgement, a close-out or the release of a detached generation.
    /// Set also before any generation is retained.
    pub retained_reason: Option<MissingReason>,
    /// The last closed epoch.
    pub last_closed: Option<EpochDiagnostics>,
    /// The ledger's counters.
    pub ledger: LedgerDiagnostics,
}

/// The view that is waiting for, or attached to, a generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct View {
    /// The view is in a window.
    pub in_window: bool,
    /// The view is hidden.
    pub hidden: bool,
    /// Drawable size in pixels.
    pub size: (u32, u32),
}

impl View {
    /// Whether anything of it can be seen. Otherwise nothing is acquired for it.
    pub fn shows(&self) -> bool {
        self.in_window && !self.hidden && self.size.0 > 0 && self.size.1 > 0
    }
}

/// What the UI thread knows when it considers opening an epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpenConditions {
    /// Now.
    pub now: Nanos,
    /// The gate word now.
    pub word: Word,
    /// The view, if one waits or is attached.
    pub view: Option<View>,
    /// Whether the app has been active for the settle interval and still is.
    pub settled: bool,
    /// Whether a generation is detaching.
    pub detaching: bool,
    /// The closed-out epoch the render thread published.
    pub closed_out: u64,
    /// The halt level the render thread published, or a worse one of the UI thread's own.
    pub halt: Halt,
}

/// Why the UI thread does not open an epoch. The first that applies is reported.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Refusal {
    /// The gate is open already, or (to a tick that does not own it) a generation of another
    /// layer or painter is attached: one surface per process.
    Open = 1,
    /// The render thread or the UI thread is halted.
    Halted = 2,
    /// A generation is detaching; a new one waits until it is dropped or retained.
    Detaching = 3,
    /// The last closed epoch's GPU work has not all finished.
    NotClosedOut = 4,
    /// The app has not been active for the settle interval.
    Unsettled = 5,
    /// No view, or one that shows nothing.
    NoView = 6,
    /// A lost surface waits for its backoff, or was lost too often in this activation.
    SurfaceRetry = 7,
}

impl Refusal {
    /// The numeric value, stable across releases.
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Whether the UI thread may open a new epoch now.
pub fn may_open(conditions: &OpenConditions, retries: &SurfaceRetries) -> Result<(), Refusal> {
    let c = conditions;
    let shows = c.view.is_some_and(|view| view.shows());
    let refusals = [
        (c.word.is_open(), Refusal::Open),
        (c.halt != Halt::None, Refusal::Halted),
        (c.detaching, Refusal::Detaching),
        (c.closed_out != c.word.epoch(), Refusal::NotClosedOut),
        (!c.settled, Refusal::Unsettled),
        (!shows, Refusal::NoView),
        (!retries.allowed(c.now), Refusal::SurfaceRetry),
    ];
    match refusals.into_iter().find(|(refused, _)| *refused) {
        Some((_, refusal)) => Err(refusal),
        None => Ok(()),
    }
}

/// A lost surface is detached and attached again at most [`SURFACE_RETRIES`] times per
/// activation, waiting [`SURFACE_BACKOFF_NS`] before the first and twice that before the second.
/// UI thread only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SurfaceRetries {
    losses: u32,
    not_before: Nanos,
}

impl SurfaceRetries {
    /// The surface was lost at `now`.
    pub fn lost(&mut self, now: Nanos) {
        self.losses += 1;
        self.not_before = now.saturating_add(SURFACE_BACKOFF_NS * u64::from(self.losses));
    }

    /// The app became active again: every retry is available again.
    pub fn activated(&mut self) {
        *self = Self::default();
    }

    /// Whether a new epoch may recreate the surface now.
    pub fn allowed(&self, now: Nanos) -> bool {
        self.losses <= SURFACE_RETRIES && now >= self.not_before
    }

    /// Losses in this activation.
    pub fn losses(&self) -> u32 {
        self.losses
    }
}

#[cfg(test)]
#[path = "barrier_tests.rs"]
mod tests;
