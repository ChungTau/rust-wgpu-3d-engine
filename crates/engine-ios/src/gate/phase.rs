//! The application's lifecycle phase: [`Phase`], and [`AppPhase`], which the UI thread writes
//! and the render thread reads without a lock.
use std::sync::atomic::{AtomicU64, Ordering};

use crate::time::{AtomicNanos, Nanos};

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gate::CloseReason;

    fn at(ms: u64) -> Nanos {
        Nanos(ms)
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
}
