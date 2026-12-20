//! The activation debounce: [`Settle`], and its default interval.
use super::Phase;
use crate::time::{MILLISECOND, Nanos};

/// The default activation debounce: 50 ms.
pub const DEFAULT_SETTLE_NS: u64 = 50 * MILLISECOND;

/// How long the app has been active without interruption. UI thread only.
///
/// After the app first leaves the active phase, a new epoch may open only once the app has been
/// continuously active for the settle interval.
/// Locking a device can produce a spurious activation of up to about 20 ms between two
/// resignations, followed almost at once by the background entry. Work admitted in that window
/// would still be in flight when the app is backgrounded, so the interval must be comfortably
/// longer than that; 50 ms is the default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settle {
    since: Option<Nanos>,
    interval: u64,
    resigned: bool,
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
            resigned: false,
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

    /// The app left the active phase. Future activations must wait the full interval.
    pub fn left_active(&mut self) {
        self.resigned = true;
    }

    /// When the app became eligible to open an epoch, if it is active and the wait has passed.
    /// On the first activation there is no wait.
    pub fn settled(&self, phase: Phase, now: Nanos) -> Option<Nanos> {
        let interval = if self.resigned { self.interval } else { 0 };
        let at = self.since?.saturating_add(interval);
        (phase == Phase::Active && now >= at).then_some(at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(ms: u64) -> Nanos {
        Nanos(ms)
    }

    #[test]
    fn first_activation_is_immediate_and_later_activations_wait() {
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
        assert_eq!(settle.settled(Phase::Active, at(99)), None);
        assert_eq!(settle.settled(Phase::Active, at(100)), Some(at(100)));
        settle.left_active();
        settle.activated(at(160));
        assert_eq!(settle.settled(Phase::Active, at(209)), None);
        assert_eq!(settle.settled(Phase::Active, at(210)), Some(at(210)));
        assert_eq!(Settle::default().interval(), DEFAULT_SETTLE_NS);
        let mut immediate = Settle::new(0);
        immediate.activated(at(1));
        immediate.left_active();
        immediate.activated(at(5));
        assert_eq!(immediate.settled(Phase::Active, at(5)), Some(at(5)));
    }

    #[test]
    fn a_new_interval_is_measured_from_the_same_activation() {
        let mut settle = Settle::new(50);
        settle.activated(at(10));
        settle.left_active();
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
}
