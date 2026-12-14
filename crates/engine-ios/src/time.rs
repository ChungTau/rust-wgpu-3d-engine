//! Monotonic timestamps and the clock seam.
//!
//! Every decision in this crate takes its time as an argument or reads it from a [`Clock`], so
//! tests inject time and nothing here depends on a platform clock. The real Apple clocks are
//! provided elsewhere; [`MonotonicClock`] is a portable fallback built on [`std::time::Instant`].
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

/// One millisecond in nanoseconds.
pub const MILLISECOND: u64 = 1_000_000;

/// A moment on one monotonic clock, in nanoseconds.
///
/// `Nanos(0)` is [`Nanos::UNSET`]: the moment never happened or is not known. A clock therefore
/// never returns 0, and code that stores a moment where 0 means "unset" stores [`Nanos::stamp`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Nanos(pub u64);

impl Nanos {
    /// No moment.
    pub const UNSET: Self = Self(0);

    /// `ms` milliseconds after the clock's origin.
    pub const fn from_millis(ms: u64) -> Self {
        Self(ms.saturating_mul(MILLISECOND))
    }

    /// The raw nanosecond value.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Whether this is a moment and not [`Nanos::UNSET`].
    pub const fn is_set(self) -> bool {
        self.0 != 0
    }

    /// `Some(self)` unless unset.
    pub const fn known(self) -> Option<Self> {
        if self.is_set() {
            Some(self)
        } else {
            None
        }
    }

    /// The same moment, made distinguishable from [`Nanos::UNSET`] (0 becomes 1).
    pub const fn stamp(self) -> Self {
        if self.0 == 0 {
            Self(1)
        } else {
            self
        }
    }

    /// `ns` nanoseconds later, saturating.
    pub const fn saturating_add(self, ns: u64) -> Self {
        Self(self.0.saturating_add(ns))
    }

    /// Nanoseconds from `earlier` to `self`; 0 if `earlier` is not earlier.
    pub const fn since(self, earlier: Self) -> u64 {
        self.0.saturating_sub(earlier.0)
    }
}

/// A source of monotonic time. Shared by the render thread and command-buffer handler threads,
/// so it must be `Send + Sync`. It never returns [`Nanos::UNSET`].
pub trait Clock: Send + Sync {
    /// The current moment.
    fn now(&self) -> Nanos;
}

impl<F: Fn() -> Nanos + Send + Sync> Clock for F {
    fn now(&self) -> Nanos {
        self()
    }
}

/// A clock that only moves when told to: the time of a test.
#[derive(Debug)]
pub struct ManualClock(AtomicU64);

impl ManualClock {
    /// A clock that reads `start` until it is moved.
    pub const fn new(start: Nanos) -> Self {
        Self(AtomicU64::new(start.0))
    }

    /// Moves the clock to `now`, also backwards.
    pub fn set(&self, now: Nanos) {
        self.0.store(now.0, Ordering::Release);
    }

    /// Moves the clock `ns` nanoseconds forward.
    pub fn advance(&self, ns: u64) {
        self.0.fetch_add(ns, Ordering::AcqRel);
    }
}

impl Default for ManualClock {
    fn default() -> Self {
        Self::new(Nanos(1))
    }
}

impl Clock for ManualClock {
    fn now(&self) -> Nanos {
        Nanos(self.0.load(Ordering::Acquire))
    }
}

/// A portable monotonic clock: nanoseconds since its first use in the process, plus one.
#[derive(Clone, Copy, Debug, Default)]
pub struct MonotonicClock;

impl Clock for MonotonicClock {
    fn now(&self) -> Nanos {
        static ORIGIN: OnceLock<Instant> = OnceLock::new();
        let origin = *ORIGIN.get_or_init(Instant::now);
        let elapsed = u64::try_from(origin.elapsed().as_nanos()).unwrap_or(u64::MAX);
        Nanos(elapsed.saturating_add(1))
    }
}

/// A moment with one writer, readable from any thread.
///
/// A store is a release and a load an acquire: a reader that sees the moment also sees whatever
/// the writer did before storing it. 0 reads as `None`.
#[derive(Debug, Default)]
pub struct AtomicNanos(AtomicU64);

impl AtomicNanos {
    /// Unset.
    pub const fn new() -> Self {
        Self(AtomicU64::new(0))
    }

    /// Stores `at`; [`Nanos::UNSET`] clears it.
    pub fn store(&self, at: Nanos) {
        self.0.store(at.0, Ordering::Release);
    }

    /// Stores `at` unless a moment is stored already. For the one writer only: the check and the
    /// store are two steps.
    pub fn store_first(&self, at: Nanos) {
        if self.load().is_none() {
            self.store(at);
        }
    }

    /// The stored moment, if any.
    pub fn load(&self) -> Option<Nanos> {
        Nanos(self.0.load(Ordering::Acquire)).known()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_is_zero_and_a_stamp_never_is() {
        assert!(!Nanos::UNSET.is_set());
        assert_eq!(Nanos::UNSET.known(), None);
        assert_eq!(Nanos(0).stamp(), Nanos(1));
        assert_eq!(Nanos(7).stamp(), Nanos(7));
        assert_eq!(Nanos::from_millis(3), Nanos(3 * MILLISECOND));
    }

    #[test]
    fn intervals_saturate() {
        assert_eq!(Nanos(10).since(Nanos(4)), 6);
        assert_eq!(Nanos(4).since(Nanos(10)), 0);
        assert_eq!(Nanos(u64::MAX).saturating_add(1), Nanos(u64::MAX));
    }

    #[test]
    fn a_manual_clock_moves_only_when_told() {
        let clock = ManualClock::new(Nanos(5));
        assert_eq!(clock.now(), Nanos(5));
        clock.advance(3);
        assert_eq!(clock.now(), Nanos(8));
        clock.set(Nanos(2));
        assert_eq!(clock.now(), Nanos(2));
        let closure = || Nanos(9);
        assert_eq!(Clock::now(&closure), Nanos(9));
    }

    #[test]
    fn the_monotonic_clock_is_set_and_does_not_go_back() {
        let first = MonotonicClock.now();
        let second = MonotonicClock.now();
        assert!(first.is_set() && second >= first);
    }

    #[test]
    fn an_atomic_moment_keeps_the_first_when_asked() {
        let at = AtomicNanos::new();
        assert_eq!(at.load(), None);
        at.store_first(Nanos(3));
        at.store_first(Nanos(4));
        assert_eq!(at.load(), Some(Nanos(3)));
        at.store(Nanos::UNSET);
        assert_eq!(at.load(), None);
    }

    #[test]
    fn what_was_written_before_a_moment_was_stored_is_seen_with_it() {
        let data = AtomicU64::new(0);
        let at = AtomicNanos::new();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                data.store(7, Ordering::Relaxed);
                at.store(Nanos(1));
            });
            while at.load().is_none() {
                std::hint::spin_loop();
            }
            assert_eq!(data.load(Ordering::Relaxed), 7);
        });
    }
}
