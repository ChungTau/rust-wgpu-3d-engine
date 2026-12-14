//! The admission gate, the app phase and the activation debounce.
//!
//! One atomic word decides every admission of GPU work. Only the UI thread opens it, closes it and
//! raises its epoch; only the render thread enters and leaves a section. There is no lock, and
//! neither thread ever waits for the other.
//!
//! The word holds three things:
//!
//! * `OPEN` (bit 0): new sections may be admitted.
//! * `IN_SECTION` (bit 1): the render thread is inside an admitted section, between the admission
//!   and the end of the commit-capable calls it admitted.
//! * the epoch (bits 2..): how many times the gate was opened. Epoch 0 was never open.
//!
//! Because the admission is a compare-exchange on the same word that the close clears, every
//! admission is ordered either before the close, which then sees `IN_SECTION`, or after it, and is
//! refused. Work begun in one epoch can never be admitted in a later one: the epoch is part of the
//! value the compare-exchange expects.
use std::sync::atomic::{fence, AtomicU64, Ordering};

use crate::time::{AtomicNanos, Nanos, MILLISECOND};

const OPEN: u64 = 1;
const IN_SECTION: u64 = 2;
const EPOCH: u64 = 4;

/// The admission word at one moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Word(u64);

impl Word {
    /// How many times the gate was opened; 0 if never.
    pub const fn epoch(self) -> u64 {
        self.0 / EPOCH
    }

    /// Whether sections may be admitted.
    pub const fn is_open(self) -> bool {
        self.0 & OPEN != 0
    }

    /// Whether the render thread is inside an admitted section.
    pub const fn in_section(self) -> bool {
        self.0 & IN_SECTION != 0
    }

    /// Whether work begun in `epoch` may still go on. Advisory only: [`Gate::admit`] alone
    /// decides, because the word may change right after it was read.
    pub const fn admits(self, epoch: u64) -> bool {
        self.is_open() && self.epoch() == epoch
    }
}

/// Why the UI thread closed admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum CloseReason {
    /// The app is about to stop being active (for example: an incoming call, the app switcher, a
    /// system overlay, or the first step of locking the device).
    Resign = 1,
    /// The app entered the background. The process may be suspended right after the handler
    /// returns, and GPU work submitted from then on may get the process terminated or its work
    /// errored by the system.
    Background = 2,
    /// The view is leaving its window, or the surface is being torn down, in any app phase.
    Detach = 3,
}

impl CloseReason {
    /// The reason with this numeric value, if any.
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            1 => Some(Self::Resign),
            2 => Some(Self::Background),
            3 => Some(Self::Detach),
            _ => None,
        }
    }

    /// The numeric value, stable across releases.
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// What the UI thread recorded about the close of one epoch, as the render thread reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Closing {
    /// The epoch that was closed.
    pub epoch: u64,
    /// The close that ended it. Later closes of the same epoch do not change it.
    pub reason: CloseReason,
    /// Read just after the word was cleared: an upper bound of the moment admission ended.
    pub closed_at: Nanos,
    /// The first background entry after that close, if one happened while this was readable.
    pub background_at: Option<Nanos>,
}

/// The closing record of the last closed epoch.
///
/// There is one record, written only by the UI thread and read by the render thread with a
/// sequence check (`ready`). This is race-free for one writer and one reader because of the
/// open/close protocol:
///
/// 1. The record of epoch `e` is written only by the close of `e`, after the word was cleared.
/// 2. Epoch `e + 1` is opened only once the render thread closed out `e` (see
///    [`may_open`](crate::barrier::may_open)), and the render thread reads the record of `e` to
///    acknowledge `e` before it can close it out. So the close of `e + 1`, the only write that
///    replaces the record, comes after the last read that the protocol needs.
/// 3. Any read is still checked: `ready` is cleared before the record is rewritten and set to the
///    new epoch after it, and the reader checks it before and after reading, so a reader that is
///    late gets nothing rather than a mixture of two closes (see the tests).
///
/// The only cost against keeping one record per epoch parity is diagnostic: once a later epoch
/// has closed, the background entry of the earlier one can no longer be read. Nothing decides by
/// it.
struct Record {
    /// The epoch described, stored last; 0 while being written.
    ready: AtomicU64,
    reason: AtomicU64,
    closed_at: AtomicNanos,
    background_at: AtomicNanos,
}

impl Record {
    const fn new() -> Self {
        Self {
            ready: AtomicU64::new(0),
            reason: AtomicU64::new(0),
            closed_at: AtomicNanos::new(),
            background_at: AtomicNanos::new(),
        }
    }

    /// UI thread. Followed by `make_ready`.
    fn fill(&self, reason: CloseReason, closed_at: Nanos) {
        self.ready.store(0, Ordering::Relaxed);
        // A reader that sees any of what follows sees `ready == 0` when it looks again.
        fence(Ordering::Release);
        self.reason
            .store(u64::from(reason.as_u32()), Ordering::Relaxed);
        self.closed_at.store(closed_at);
        self.background_at.store(Nanos::UNSET);
    }

    fn make_ready(&self, epoch: u64) {
        self.ready.store(epoch, Ordering::Release);
    }

    /// Render thread. `None` while being written, and once a later epoch's close began.
    fn read(&self, epoch: u64) -> Option<Closing> {
        if epoch == 0 || self.ready.load(Ordering::Acquire) != epoch {
            return None;
        }
        let reason = CloseReason::from_u32(self.reason.load(Ordering::Relaxed) as u32);
        let closed_at = self.closed_at.load();
        let background_at = self.background_at.load();
        // Pairs with the release fence in `fill`: if any load above saw a value of a later write,
        // `ready` reads 0 or a later epoch below.
        fence(Ordering::Acquire);
        if self.ready.load(Ordering::Relaxed) != epoch {
            return None;
        }
        Some(Closing {
            epoch,
            reason: reason?,
            closed_at: closed_at?,
            background_at,
        })
    }
}

/// The admission gate: one atomic word and the record of the last close.
pub struct Gate {
    word: AtomicU64,
    record: Record,
}

impl Default for Gate {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for Gate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gate").field("word", &self.word()).finish()
    }
}

impl Gate {
    /// Closed, never opened.
    pub const fn new() -> Self {
        Self {
            word: AtomicU64::new(0),
            record: Record::new(),
        }
    }

    /// The word now. Any thread.
    pub fn word(&self) -> Word {
        Word(self.word.load(Ordering::Acquire))
    }

    /// UI thread, as the very first effect of every event that must stop GPU submission. Returns
    /// the word as it was just before.
    ///
    /// The first operation is one `fetch_and` that clears `OPEN`, and nothing before it can panic:
    /// from the moment it returns no new section is admitted, whatever happens later in this call
    /// or in the caller. Only then is `now` read and the closing record written; if that panics,
    /// the gate stays closed and the record stays unready, so the render thread never acknowledges
    /// the epoch and it is never opened again.
    ///
    /// Closing an epoch that is already closed changes nothing but the first background entry.
    pub fn close(&self, reason: CloseReason, now: impl FnOnce() -> Nanos) -> Word {
        let before = self.clear();
        let epoch = before.epoch();
        let was_open = before.is_open();
        // Only the record of this epoch takes a background entry: one of an earlier epoch would
        // say the wrong thing, and an unready one (a close that panicked) is never read.
        let entry = reason == CloseReason::Background
            && epoch > 0
            && (was_open || self.record.ready.load(Ordering::Relaxed) == epoch);
        if !was_open && !entry {
            return before;
        }
        let at = now().stamp();
        if was_open {
            self.record.fill(reason, at);
        }
        if entry {
            self.record.background_at.store_first(at);
        }
        if was_open {
            self.record.make_ready(epoch);
        }
        before
    }

    fn clear(&self) -> Word {
        // AcqRel: the acquire half orders everything the render thread did in a section that
        // ended before this; the release half publishes the close to its next `admit`.
        Word(self.word.fetch_and(!OPEN, Ordering::AcqRel))
    }

    /// UI thread, once every condition of [`may_open`](crate::barrier::may_open) holds. Returns
    /// the new epoch, or `None` if the gate is open already.
    pub fn open(&self) -> Option<u64> {
        // Only this thread sets OPEN, so it cannot be set between the check and the add. The add
        // cannot carry into the epoch bits: OPEN is clear, and IN_SECTION is not touched.
        if self.word().is_open() {
            return None;
        }
        let before = Word(self.word.fetch_add(EPOCH | OPEN, Ordering::AcqRel));
        Some(before.epoch() + 1)
    }

    /// Render thread, as the last step before a call that may commit GPU work.
    ///
    /// Succeeds only if the gate is open in `epoch` and no section runs, and then marks the
    /// section in the same atomic step. Ordered before the close of the epoch, which then sees
    /// the section, or after it, and refused. The section ends when the returned guard is
    /// dropped, also during a panic.
    pub fn admit(&self, epoch: u64) -> Option<Section<'_>> {
        let open = epoch.checked_mul(EPOCH)? | OPEN;
        let entered = open | IN_SECTION;
        self.word
            .compare_exchange(open, entered, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| Section { gate: self, epoch })
    }

    fn leave(&self) {
        // Release: everything the section did is ordered before a close that sees it ended.
        self.word.fetch_and(!IN_SECTION, Ordering::AcqRel);
    }

    /// Render thread. The record of the close of `epoch`: `None` until the UI thread has finished
    /// writing it, and once it has begun writing that of a later epoch.
    pub fn closing(&self, epoch: u64) -> Option<Closing> {
        self.record.read(epoch)
    }
}

/// An admitted section: the witness that commit-capable calls may be made now.
///
/// While it exists the word has `IN_SECTION` set; dropping it clears that, also during a panic.
#[derive(Debug)]
#[must_use = "a section ends as soon as it is dropped"]
pub struct Section<'a> {
    gate: &'a Gate,
    epoch: u64,
}

impl Section<'_> {
    /// The epoch the section was admitted in.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
}

impl Drop for Section<'_> {
    fn drop(&mut self) {
        self.gate.leave();
    }
}

/// The application's lifecycle phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Phase {
    /// In the foreground but not receiving events, or launching.
    Inactive = 1,
    /// In the background; the process may be suspended at any moment.
    Background = 2,
    /// In the foreground and receiving events.
    Active = 3,
}

impl Phase {
    /// The phase with this numeric value, if any.
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            1 => Some(Self::Inactive),
            2 => Some(Self::Background),
            3 => Some(Self::Active),
            _ => None,
        }
    }

    /// The numeric value, stable across releases.
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// A phase and the number of phase changes that led to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stamp(u64);

impl Stamp {
    fn new(changes: u64, phase: Phase) -> Self {
        Self(changes << 2 | u64::from(phase.as_u32()))
    }

    fn changes(self) -> u64 {
        self.0 >> 2
    }

    fn phase(self) -> Phase {
        Phase::from_u32((self.0 & 3) as u32).unwrap_or(Phase::Inactive)
    }
}

/// The phase as the render thread reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhaseReading {
    /// [`Phase::Background`] while a change is being written.
    pub phase: Phase,
    /// When the phase began; `None` before the first change and while one is being written.
    pub since: Option<Nanos>,
}

/// The app phase, written by the UI thread and read by the render thread.
///
/// A change is written seqlock-style: the number of changes begun first, then the time, then the
/// stamp (phase and number of changes finished). A reader that finds the two numbers unequal
/// reads [`Phase::Background`], the most restrictive phase: it never acts on an `Active` that is
/// being replaced, and the UI thread wakes the render thread again after the change.
#[derive(Debug)]
pub struct AppPhase {
    begun: AtomicU64,
    since: AtomicNanos,
    stamp: AtomicU64,
}

impl Default for AppPhase {
    fn default() -> Self {
        Self::new()
    }
}

impl AppPhase {
    /// Inactive, as an app is at launch.
    pub const fn new() -> Self {
        Self {
            begun: AtomicU64::new(0),
            since: AtomicNanos::new(),
            stamp: AtomicU64::new(Phase::Inactive as u64),
        }
    }

    /// UI thread only. Records a change to `phase` at `now`; false if it is the phase already.
    pub fn set(&self, phase: Phase, now: Nanos) -> bool {
        let old = self.stamp();
        if old.phase() == phase {
            return false;
        }
        let changes = old.changes() + 1;
        // One writer, so no read-modify-write is needed. The release store of the time publishes
        // `begun`: a reader that sees the new time also sees that a change has begun.
        self.begun.store(changes, Ordering::Relaxed);
        self.since.store(now.stamp());
        self.stamp
            .store(Stamp::new(changes, phase).0, Ordering::Release);
        true
    }

    /// Any thread. The phase, or the background while a change is being written.
    pub fn read(&self) -> PhaseReading {
        let stamp = self.stamp();
        let since = self.since.load();
        let stable = self.begun.load(Ordering::Acquire) == stamp.changes();
        if stable {
            PhaseReading {
                phase: stamp.phase(),
                since,
            }
        } else {
            PhaseReading {
                phase: Phase::Background,
                since: None,
            }
        }
    }

    /// For the one thread that writes it: the phase it last set.
    pub fn phase(&self) -> Phase {
        self.stamp().phase()
    }

    fn stamp(&self) -> Stamp {
        Stamp(self.stamp.load(Ordering::Acquire))
    }
}

/// The default activation debounce: 50 ms.
pub const DEFAULT_SETTLE_NS: u64 = 50 * MILLISECOND;

/// How long the app has been active without interruption. UI thread only.
///
/// A new epoch may open only once the app has been continuously active for the settle interval.
/// Locking a device can produce a spurious activation of up to about 20 ms between two
/// resignations, followed almost at once by the background entry. Work admitted in that window
/// would still be in flight when the app is backgrounded, so the interval must be comfortably
/// longer than that; 50 ms is the default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settle {
    since: Option<Nanos>,
    interval: u64,
}

impl Default for Settle {
    fn default() -> Self {
        Self::new(DEFAULT_SETTLE_NS)
    }
}

impl Settle {
    /// A debounce of `interval_ns` nanoseconds. Not settled until the first activation.
    pub const fn new(interval_ns: u64) -> Self {
        Self {
            since: None,
            interval: interval_ns,
        }
    }

    /// The interval in nanoseconds.
    pub const fn interval(&self) -> u64 {
        self.interval
    }

    /// Changes the interval and keeps the activation: the new interval is measured from the same
    /// moment the app became active, so a debounce configured after an activation still ends.
    pub fn set_interval(&mut self, interval_ns: u64) {
        self.interval = interval_ns;
    }

    /// The app became active, which it was not. Call on every transition into
    /// [`Phase::Active`]; this restarts the interval.
    pub fn activated(&mut self, now: Nanos) {
        self.since = Some(now);
    }

    /// When the app had been active for the interval, if it has been and still is.
    pub fn settled(&self, phase: Phase, now: Nanos) -> Option<Nanos> {
        let at = self.since?.saturating_add(self.interval);
        (phase == Phase::Active && now >= at).then_some(at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    fn at(ms: u64) -> Nanos {
        Nanos(ms)
    }

    /// Closes as an event at `t` does; the time is read one unit later.
    fn close(gate: &Gate, reason: CloseReason, t: u64) -> Word {
        gate.close(reason, || at(t + 1))
    }

    #[test]
    fn a_close_before_admit_refuses_it_and_one_after_it_sees_the_section() {
        let gate = Gate::new();
        assert!(gate.admit(0).is_none(), "nothing is open yet");
        assert_eq!(gate.open(), Some(1));
        assert!(gate.admit(0).is_none() && gate.admit(2).is_none());

        let section = gate.admit(1).unwrap();
        assert_eq!(section.epoch(), 1);
        assert!(gate.admit(1).is_none(), "one section at a time");
        let before = close(&gate, CloseReason::Resign, 10);
        assert!(before.in_section() && before.is_open());
        assert!(gate.word().in_section() && !gate.word().is_open());
        drop(section);
        assert!(!gate.word().in_section());
        assert!(gate.admit(1).is_none());

        assert_eq!(gate.open(), Some(2));
        assert!(gate.admit(1).is_none(), "a stale epoch");
        assert!(gate.word().admits(2) && !gate.word().admits(1));
        assert!(gate.admit(2).is_some());
    }

    #[test]
    fn opening_an_open_gate_changes_nothing() {
        let gate = Gate::new();
        assert_eq!(gate.open(), Some(1));
        let section = gate.admit(1).unwrap();
        let word = gate.word();
        assert_eq!(gate.open(), None);
        assert_eq!(gate.word(), word);
        drop(section);
    }

    #[test]
    fn an_epoch_too_large_for_the_word_is_never_admitted() {
        let gate = Gate::new();
        gate.open();
        assert!(gate.admit(u64::MAX).is_none());
        assert!(gate.admit(u64::MAX / 4 + 1).is_none());
    }

    #[test]
    fn a_panic_after_the_clear_leaves_the_gate_closed_and_unready() {
        let gate = Gate::new();
        gate.open();
        let closed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            gate.close(CloseReason::Resign, || panic!("injected"))
        }));
        assert!(closed.is_err());
        assert!(!gate.word().is_open());
        assert!(gate.admit(1).is_none());
        assert_eq!(gate.closing(1), None, "not to be acknowledged");
        close(&gate, CloseReason::Background, 20);
        assert_eq!(gate.closing(1), None);
    }

    #[test]
    fn the_word_is_cleared_first_and_the_record_is_ready_last() {
        let gate = Gate::new();
        for epoch in 1..=3 {
            gate.open();
            gate.close(CloseReason::Background, || {
                assert!(!gate.word().is_open());
                assert_eq!(gate.closing(epoch), None);
                at(10 * epoch)
            });
            let closing = gate.closing(epoch).unwrap();
            assert_eq!(closing.closed_at, at(10 * epoch));
            assert_eq!(closing.background_at, Some(at(10 * epoch)));
        }
    }

    #[test]
    fn a_panic_in_a_section_ends_it() {
        let gate = Gate::new();
        gate.open();
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _section = gate.admit(1);
            panic!("injected");
        }));
        assert!(ran.is_err());
        assert!(!gate.word().in_section());
        assert!(gate.admit(1).is_some(), "still open, and free");
    }

    #[test]
    fn the_record_keeps_the_first_close_and_the_first_background_entry() {
        let gate = Gate::new();
        // Before the first open there is nothing to record.
        close(&gate, CloseReason::Background, 1);
        gate.open();
        assert_eq!(gate.closing(1), None, "still open");
        close(&gate, CloseReason::Resign, 10);
        let mut expected = Closing {
            epoch: 1,
            reason: CloseReason::Resign,
            closed_at: at(11),
            background_at: None,
        };
        assert_eq!(gate.closing(1), Some(expected));

        close(&gate, CloseReason::Resign, 20);
        close(&gate, CloseReason::Detach, 21);
        assert_eq!(gate.closing(1), Some(expected), "a later close");

        close(&gate, CloseReason::Background, 30);
        expected.background_at = Some(at(31));
        assert_eq!(gate.closing(1), Some(expected));

        // To the foreground and home again, still closed.
        close(&gate, CloseReason::Background, 40);
        assert_eq!(gate.closing(1), Some(expected), "a later cycle");

        // The next close starts clean; the record of the one before is gone.
        assert_eq!(gate.open(), Some(2));
        assert_eq!(
            gate.closing(1),
            Some(expected),
            "readable until the next close"
        );
        close(&gate, CloseReason::Background, 50);
        let second = gate.closing(2).unwrap();
        assert_eq!(second.reason, CloseReason::Background);
        assert_eq!(
            (second.closed_at, second.background_at),
            (at(51), Some(at(51)))
        );
        assert_eq!(gate.closing(1), None, "replaced, and not mistaken");
    }

    #[test]
    fn reasons_and_phases_round_trip_and_unknown_values_are_rejected() {
        for id in [0, 4, u32::MAX] {
            assert_eq!(Phase::from_u32(id), None);
            assert_eq!(CloseReason::from_u32(id), None);
        }
        for phase in [Phase::Inactive, Phase::Background, Phase::Active] {
            assert_eq!(Phase::from_u32(phase.as_u32()), Some(phase));
        }
        for reason in [
            CloseReason::Resign,
            CloseReason::Background,
            CloseReason::Detach,
        ] {
            assert_eq!(CloseReason::from_u32(reason.as_u32()), Some(reason));
        }
    }

    #[test]
    fn a_repeated_phase_changes_nothing() {
        let app = AppPhase::new();
        assert_eq!(app.read().phase, Phase::Inactive);
        assert!(app.set(Phase::Background, at(1)));
        let before = app.read();
        assert!(!app.set(Phase::Background, at(9)));
        assert_eq!(app.read(), before);
        assert_eq!(before.since, Some(at(1)));
        assert_eq!(app.phase(), Phase::Background);
    }

    #[test]
    fn a_change_being_written_reads_as_the_background() {
        let app = AppPhase::new();
        app.set(Phase::Active, at(1));
        assert_eq!(app.read().phase, Phase::Active);
        app.begun.store(2, Ordering::Relaxed);
        assert_eq!(
            app.read(),
            PhaseReading {
                phase: Phase::Background,
                since: None
            }
        );
    }

    #[test]
    fn a_phase_is_read_with_its_own_time() {
        let app = AppPhase::new();
        const CHANGES: u64 = 20_000;
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for n in 1..=CHANGES {
                    let phase = if n % 2 == 1 {
                        Phase::Active
                    } else {
                        Phase::Inactive
                    };
                    app.set(phase, at(n));
                }
            });
            loop {
                let reading = app.read();
                if let Some(since) = reading.since {
                    // Odd times are activations, even ones resignations.
                    let active = since.get() % 2 == 1;
                    assert_eq!(reading.phase == Phase::Active, active, "{reading:?}");
                    if since.get() == CHANGES {
                        break;
                    }
                }
            }
        });
    }

    #[test]
    fn settling_starts_again_at_every_activation() {
        let mut settle = Settle::new(50);
        assert_eq!(
            settle.settled(Phase::Active, at(1000)),
            None,
            "never active"
        );
        settle.activated(at(100));
        for phase in [Phase::Inactive, Phase::Background] {
            assert_eq!(settle.settled(phase, at(1000)), None, "not active");
        }
        assert_eq!(settle.settled(Phase::Active, at(149)), None);
        assert_eq!(settle.settled(Phase::Active, at(150)), Some(at(150)));
        settle.activated(at(160));
        assert_eq!(settle.settled(Phase::Active, at(209)), None);
        assert_eq!(settle.settled(Phase::Active, at(210)), Some(at(210)));
        assert_eq!(Settle::default().interval(), DEFAULT_SETTLE_NS);
        let mut immediate = Settle::new(0);
        immediate.activated(at(5));
        assert_eq!(immediate.settled(Phase::Active, at(5)), Some(at(5)));
    }

    #[test]
    fn a_new_interval_is_measured_from_the_same_activation() {
        let mut settle = Settle::new(50);
        settle.activated(at(100));
        settle.set_interval(200);
        assert_eq!(settle.interval(), 200);
        assert_eq!(settle.settled(Phase::Active, at(299)), None);
        assert_eq!(settle.settled(Phase::Active, at(300)), Some(at(300)));
        let mut before = Settle::new(50);
        before.set_interval(10);
        assert_eq!(
            before.settled(Phase::Active, at(1000)),
            None,
            "never active"
        );
    }

    fn give_up() -> Instant {
        Instant::now() + Duration::from_secs(60)
    }

    fn spin(until: Instant) {
        assert!(Instant::now() < until, "stuck");
        std::hint::spin_loop();
    }

    #[test]
    fn the_record_is_rewritten_only_after_its_last_reader() {
        const EPOCHS: u64 = 2_000;
        let until = give_up();
        let gate = Gate::new();
        let closed_out = AtomicU64::new(0);
        std::thread::scope(|scope| {
            let render = scope.spawn(|| {
                for epoch in 1..=EPOCHS {
                    let closing = loop {
                        if let Some(closing) = gate.closing(epoch) {
                            break closing;
                        }
                        spin(until);
                    };
                    assert_eq!(closing.reason, CloseReason::Resign);
                    assert_eq!(closing.closed_at, at(10 * epoch + 1));
                    let entry = closing.background_at.map(Nanos::get);
                    assert!(entry.is_none_or(|entry| entry == 10 * epoch + 3));
                    closed_out.store(epoch, Ordering::Release);
                }
            });
            for epoch in 1..=EPOCHS {
                while closed_out.load(Ordering::Acquire) != epoch - 1 && !render.is_finished() {
                    spin(until);
                }
                assert_eq!(gate.open(), Some(epoch));
                close(&gate, CloseReason::Resign, 10 * epoch);
                close(&gate, CloseReason::Background, 10 * epoch + 2);
            }
        });
    }

    /// What the protocol does not let happen: a reader that comes too late gets nothing, not a
    /// mixture of two closes.
    #[test]
    fn a_record_that_is_written_again_is_not_read_in_part() {
        const EPOCHS: u64 = 100_001;
        let gate = Gate::new();
        let latest = AtomicU64::new(0);
        let reason = |epoch: u64| {
            if epoch % 4 == 1 {
                CloseReason::Resign
            } else {
                CloseReason::Detach
            }
        };
        std::thread::scope(|scope| {
            let writer = scope.spawn(|| {
                for epoch in (1..=EPOCHS).step_by(2) {
                    gate.record.fill(reason(epoch), at(epoch));
                    gate.record.background_at.store_first(at(epoch + 1));
                    gate.record.make_ready(epoch);
                    latest.store(epoch, Ordering::Release);
                }
            });
            let mut seen = 0;
            while !writer.is_finished() || seen == 0 {
                let epoch = latest.load(Ordering::Acquire);
                if let Some(closing) = gate.closing(epoch) {
                    assert_eq!(closing.reason, reason(epoch));
                    assert_eq!(closing.closed_at, at(epoch));
                    assert_eq!(closing.background_at, Some(at(epoch + 1)));
                    seen += 1;
                }
            }
        });
    }

    #[test]
    fn what_was_written_before_the_record_was_ready_is_seen_with_it() {
        let gate = Gate::new();
        let data = AtomicU64::new(0);
        gate.open();
        gate.clear();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                data.store(7, Ordering::Relaxed);
                gate.record.fill(CloseReason::Resign, at(2));
                gate.record.make_ready(1);
            });
            while gate.closing(1).is_none() {
                std::hint::spin_loop();
            }
            assert_eq!(data.load(Ordering::Relaxed), 7);
        });
    }

    /// Ends the other thread, also when a test fails.
    struct Finish<'a>(&'a AtomicBool);

    impl Drop for Finish<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }

    #[test]
    fn no_section_runs_after_a_close_has_seen_none() {
        const EPOCHS: u64 = 3_000;
        let until = give_up();
        let gate = Gate::new();
        // Relaxed, and not the word: only `admit` may order the render thread after the UI thread.
        let current = AtomicU64::new(0);
        let commits = AtomicU64::new(0);
        let finished = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                while !finished.load(Ordering::Relaxed) {
                    if let Some(section) = gate.admit(current.load(Ordering::Relaxed)) {
                        commits.fetch_add(1, Ordering::Relaxed);
                        drop(section);
                    }
                }
            });
            let _finish = Finish(&finished);
            for epoch in 1..=EPOCHS {
                let before = commits.load(Ordering::Relaxed);
                assert_eq!(gate.open(), Some(epoch));
                current.store(epoch, Ordering::Relaxed);
                if epoch % 2 == 0 {
                    while commits.load(Ordering::Relaxed) == before {
                        spin(until);
                    }
                }
                close(&gate, CloseReason::Resign, epoch);
                while gate.word().in_section() {
                    spin(until);
                }
                let closed = commits.load(Ordering::Acquire);
                for _ in 0..epoch % 64 {
                    std::hint::spin_loop();
                }
                assert_eq!(
                    commits.load(Ordering::Relaxed),
                    closed,
                    "a commit after the close"
                );
                assert_eq!(gate.closing(epoch).unwrap().closed_at, at(epoch + 1));
            }
        });
    }
}

/// Both threads' programs against the real gate, one atomic step at a time, in every order.
#[cfg(test)]
mod model {
    use super::*;

    const EPOCHS: u64 = 3;
    const SECTIONS: u32 = 2;

    fn at(t: u64) -> Nanos {
        Nanos(t)
    }

    /// The UI thread opens and closes; the render thread runs sections, acknowledges and closes
    /// out. `Act` and `Own` are each thread's next step.
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Act {
        Open,
        Clear,
        Fill,
        Background,
        Ready,
        Done,
    }

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Own {
        Look,
        Admit,
        Commit,
        Leave,
        Acknowledge,
        CloseOut,
    }

    struct World {
        gate: Gate,
        act: Act,
        own: Own,
        /// The UI thread's own view of its last close: whether it saw a section.
        saw_section: Option<(u64, bool)>,
        /// The render thread's epoch, and how many sections it may still try.
        epoch: u64,
        sections: u32,
        commits: Vec<u64>,
        commits_at_clear: usize,
        acknowledged: u64,
        closed_out: u64,
    }

    impl World {
        fn new() -> Self {
            Self {
                gate: Gate::new(),
                act: Act::Open,
                own: Own::Look,
                saw_section: None,
                epoch: 0,
                sections: SECTIONS,
                commits: Vec::new(),
                commits_at_clear: 0,
                acknowledged: 0,
                closed_out: 0,
            }
        }

        /// Runs the thread's next step; false, with nothing changed, if it cannot run now.
        fn step(&mut self, thread: usize) -> bool {
            if thread == 0 {
                self.act()
            } else {
                self.own()
            }
        }

        fn act(&mut self) -> bool {
            let epoch = self.gate.word().epoch();
            self.act = match self.act {
                Act::Open if self.closed_out < epoch => return false,
                Act::Open => {
                    assert_eq!(self.gate.open(), Some(epoch + 1));
                    Act::Clear
                }
                Act::Clear => {
                    let before = self.gate.clear();
                    self.saw_section = Some((epoch, before.in_section()));
                    self.commits_at_clear = self.commits.len();
                    Act::Fill
                }
                Act::Fill => {
                    self.gate.record.fill(CloseReason::Resign, at(10 * epoch));
                    Act::Background
                }
                Act::Background => {
                    self.gate.record.background_at.store_first(at(90 + epoch));
                    Act::Ready
                }
                Act::Ready => {
                    self.gate.record.make_ready(epoch);
                    if epoch == EPOCHS {
                        Act::Done
                    } else {
                        Act::Open
                    }
                }
                Act::Done => return false,
            };
            true
        }

        fn check(&self, epoch: u64) {
            let closing = self.gate.closing(epoch).expect("overwritten");
            assert_eq!(closing.epoch, epoch);
            assert_eq!(closing.closed_at, at(10 * epoch));
            assert_eq!(closing.background_at, Some(at(90 + epoch)));
        }

        fn own(&mut self) -> bool {
            self.own = match self.own {
                Own::Look => {
                    let word = self.gate.word();
                    if word.is_open() && self.sections > 0 {
                        self.epoch = word.epoch();
                        self.sections -= 1;
                        Own::Admit
                    } else if !word.is_open() && word.epoch() > self.acknowledged {
                        self.epoch = word.epoch();
                        Own::Acknowledge
                    } else {
                        return false;
                    }
                }
                Own::Admit => match self.gate.admit(self.epoch) {
                    Some(section) => {
                        std::mem::forget(section);
                        Own::Commit
                    }
                    None => Own::Look,
                },
                Own::Commit => {
                    assert!(self.gate.word().in_section());
                    assert!(
                        self.epoch > self.acknowledged,
                        "commit after the acknowledgement"
                    );
                    if let Some((closed, saw)) = self.saw_section {
                        let already = self.commits.len() - self.commits_at_clear;
                        let late = closed == self.epoch;
                        assert!(!late || (saw && already == 0), "admitted after the close");
                    }
                    self.commits.push(self.epoch);
                    Own::Leave
                }
                Own::Leave => {
                    self.gate.leave();
                    Own::Look
                }
                Own::Acknowledge => {
                    if self.gate.closing(self.epoch).is_none() {
                        return false;
                    }
                    let word = self.gate.word();
                    assert!(!word.is_open() && !word.in_section());
                    assert_eq!(word.epoch(), self.epoch);
                    self.check(self.epoch);
                    self.acknowledged = self.epoch;
                    Own::CloseOut
                }
                Own::CloseOut => {
                    // The record is still the one of this epoch: nothing rewrites it before this.
                    self.check(self.epoch);
                    self.closed_out = self.acknowledged;
                    Own::Look
                }
            };
            true
        }
    }

    #[test]
    fn every_order_of_the_two_threads_keeps_the_rules() {
        let mut script: Vec<usize> = Vec::new();
        let mut runs = 0u32;
        loop {
            let mut world = World::new();
            let mut taken = 0;
            let mut ended = false;
            while !ended {
                let pick = script.get(taken).copied().unwrap_or(0);
                if world.step(pick) {
                    if taken == script.len() {
                        script.push(pick);
                    }
                    taken += 1;
                } else if pick == 0 && world.step(1) {
                    // Only the render thread can run here, so there is nothing else to try.
                    script.truncate(taken);
                    script.push(1);
                    taken += 1;
                } else if pick == 0 {
                    ended = true;
                    assert_eq!(world.closed_out, EPOCHS, "stuck: {script:?}");
                    runs += 1;
                } else {
                    // The render thread was to run instead of the UI thread, and cannot.
                    ended = true;
                }
            }
            script.truncate(taken);
            // Next: the last point where the UI thread ran, with the render thread instead.
            while script.pop_if(|pick| *pick == 1).is_some() {}
            match script.last_mut() {
                Some(pick) => *pick = 1,
                None => break,
            }
        }
        assert!(runs > 1000, "{runs}");
    }
}
