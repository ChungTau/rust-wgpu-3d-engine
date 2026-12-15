//! What to do with each result of acquiring a drawable. Independent of the GPU, so tests cover
//! every status.
//!
//! [`Acquired`] mirrors the seven variants of wgpu's surface-acquisition result. The conversion
//! from wgpu's own type lives with the wgpu-dependent code and has no wildcard arm, so a variant
//! added by a wgpu upgrade fails to compile there instead of being handled by accident.

/// An adapter-owned copy of the result of acquiring the next surface texture; `F` is the frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Acquired<F> {
    /// A frame, and the surface is fine.
    Success(F),
    /// A frame, but the surface should be reconfigured.
    Suboptimal(F),
    /// No drawable became available in time.
    Timeout,
    /// The surface is not visible.
    Occluded,
    /// The surface changed (for example, its size) and must be reconfigured.
    Outdated,
    /// The surface is gone and must be created again.
    Lost,
    /// The acquisition failed validation. wgpu also reports a lost device this way.
    Validation,
}

/// What the surface needs before the next draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SurfaceState {
    /// Configure before acquiring again.
    Unconfigured,
    /// Ready to acquire.
    Configured,
    /// Create the surface again (detach, then attach the same layer). Reconfiguring cannot help.
    Lost,
    /// A failure, unless the device is marked lost: some wgpu versions report a lost device as a
    /// failed acquisition, while their error sink drops device-loss errors instead of raising
    /// them. Reconfiguring cannot help either way.
    Invalid,
}

impl<F> Acquired<F> {
    /// A short lowercase name of the status, for logs.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Success(_) => "success",
            Self::Suboptimal(_) => "suboptimal",
            Self::Timeout => "timeout",
            Self::Occluded => "occluded",
            Self::Outdated => "outdated",
            Self::Lost => "lost",
            Self::Validation => "validation",
        }
    }

    /// Whether this is an attempt that simply produced no drawable, and may be retried with the
    /// surface as it is (see [`NoDrawablePolicy`]).
    pub fn is_missing_drawable(&self) -> bool {
        matches!(self, Self::Timeout | Self::Occluded)
    }

    /// The same status, with what `keep` makes of the frame.
    pub fn map<T>(self, keep: impl FnOnce(F) -> T) -> Acquired<T> {
        match self {
            Self::Success(frame) => Acquired::Success(keep(frame)),
            Self::Suboptimal(frame) => Acquired::Suboptimal(keep(frame)),
            Self::Timeout => Acquired::Timeout,
            Self::Occluded => Acquired::Occluded,
            Self::Outdated => Acquired::Outdated,
            Self::Lost => Acquired::Lost,
            Self::Validation => Acquired::Validation,
        }
    }

    /// The frame to present, if any, and the surface state after this attempt.
    ///
    /// Reconfiguration is left to the next draw, when the returned frame no longer exists: a
    /// surface is never reconfigured while one of its textures is alive. Timeout and occlusion
    /// skip the frame without a reconfigure; only outdated and suboptimal ask for one. Loss and
    /// validation latch the surface unusable instead of reconfiguring on every draw.
    pub fn resolve(self) -> (Option<F>, SurfaceState) {
        match self {
            Self::Success(frame) => (Some(frame), SurfaceState::Configured),
            Self::Suboptimal(frame) => (Some(frame), SurfaceState::Unconfigured),
            Self::Timeout | Self::Occluded => (None, SurfaceState::Configured),
            Self::Outdated => (None, SurfaceState::Unconfigured),
            Self::Lost => (None, SurfaceState::Lost),
            Self::Validation => (None, SurfaceState::Invalid),
        }
    }
}

/// What to do after an attempt that produced no drawable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NoDrawable {
    /// Try again, no sooner than this many nanoseconds from now.
    RetryAfter(u64),
    /// Admission is closed: what the layer does now is unknown, so do nothing more in this epoch.
    NextEpoch,
    /// Open and out of fast retries: a fault. Report it, and try again no sooner than
    /// [`NoDrawablePolicy::SLOW_BACKOFF_NS`] from now; every later failure while open is a
    /// `RetryAfter` of that pause.
    Report,
}

/// Counts attempts without a drawable in a row. Never asks for a reconfigure or a rebuild.
///
/// While submission is open: [`RETRIES`](Self::RETRIES) retries
/// [`BACKOFF_NS`](Self::BACKOFF_NS) apart, then one [`Report`](NoDrawable::Report), then a retry
/// every [`SLOW_BACKOFF_NS`](Self::SLOW_BACKOFF_NS) for as long as it stays open, until a
/// drawable is acquired. A failure while closed waits for the next epoch. Either starts the count
/// again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NoDrawablePolicy {
    streak: u32,
    reported: bool,
}

impl NoDrawablePolicy {
    /// How many times a missing drawable is retried before it is reported.
    pub const RETRIES: u32 = 3;
    /// The pause before each retry: 100 ms.
    pub const BACKOFF_NS: u64 = 100_000_000;
    /// The pause before each retry after the report: 1 s.
    pub const SLOW_BACKOFF_NS: u64 = 1_000_000_000;

    /// An attempt produced no drawable; `open` is whether the epoch still admits work.
    pub fn failed(&mut self, open: bool) -> NoDrawable {
        if !open {
            *self = Self::default();
            return NoDrawable::NextEpoch;
        }
        if self.reported {
            return NoDrawable::RetryAfter(Self::SLOW_BACKOFF_NS);
        }
        if self.streak == Self::RETRIES {
            self.streak = 0;
            self.reported = true;
            return NoDrawable::Report;
        }
        self.streak += 1;
        NoDrawable::RetryAfter(Self::BACKOFF_NS)
    }

    /// An attempt produced a drawable.
    pub fn acquired(&mut self) {
        *self = Self::default();
    }

    /// Whether the missing drawable was reported and is now retried slowly: true from the
    /// report until a drawable is acquired or the policy is reset.
    pub fn is_reported(&self) -> bool {
        self.reported
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_drawable_is_retried_fast_reported_once_then_retried_slowly_while_open() {
        let mut policy = NoDrawablePolicy::default();
        for _ in 0..NoDrawablePolicy::RETRIES {
            assert_eq!(
                policy.failed(true),
                NoDrawable::RetryAfter(NoDrawablePolicy::BACKOFF_NS)
            );
        }
        assert!(!policy.is_reported());
        assert_eq!(policy.failed(true), NoDrawable::Report);
        assert!(policy.is_reported());
        for _ in 0..10 {
            assert_eq!(
                policy.failed(true),
                NoDrawable::RetryAfter(NoDrawablePolicy::SLOW_BACKOFF_NS)
            );
        }
        // A drawable starts the count again, report included.
        policy.acquired();
        for _ in 0..NoDrawablePolicy::RETRIES {
            assert_eq!(
                policy.failed(true),
                NoDrawable::RetryAfter(NoDrawablePolicy::BACKOFF_NS)
            );
        }
        assert_eq!(policy.failed(true), NoDrawable::Report);
    }

    #[test]
    fn a_success_or_a_failure_while_closed_starts_the_count_again() {
        let mut policy = NoDrawablePolicy::default();
        policy.failed(true);
        policy.failed(true);
        policy.acquired();
        for _ in 0..NoDrawablePolicy::RETRIES {
            assert!(matches!(policy.failed(true), NoDrawable::RetryAfter(_)));
        }
        assert_eq!(policy.failed(false), NoDrawable::NextEpoch);
        assert!(matches!(policy.failed(true), NoDrawable::RetryAfter(_)));
        // After the report too.
        policy.acquired();
        for _ in 0..NoDrawablePolicy::RETRIES {
            policy.failed(true);
        }
        assert_eq!(policy.failed(true), NoDrawable::Report);
        assert_eq!(policy.failed(false), NoDrawable::NextEpoch);
        assert_eq!(
            policy.failed(true),
            NoDrawable::RetryAfter(NoDrawablePolicy::BACKOFF_NS)
        );
    }

    #[test]
    fn the_policy_is_three_retries_a_hundred_milliseconds_apart_then_one_a_second() {
        assert_eq!(NoDrawablePolicy::RETRIES, 3);
        assert_eq!(NoDrawablePolicy::BACKOFF_NS, 100 * crate::time::MILLISECOND);
        assert_eq!(
            NoDrawablePolicy::SLOW_BACKOFF_NS,
            1_000 * crate::time::MILLISECOND
        );
    }

    #[test]
    fn every_status_resolves_to_its_action() {
        use SurfaceState::{Configured, Invalid, Lost, Unconfigured};
        for (status, expected, missing) in [
            (Acquired::Success(7), (Some(7), Configured), false),
            (Acquired::Suboptimal(7), (Some(7), Unconfigured), false),
            (Acquired::Timeout, (None, Configured), true),
            (Acquired::Occluded, (None, Configured), true),
            (Acquired::Outdated, (None, Unconfigured), false),
            (Acquired::Lost, (None, Lost), false),
            (Acquired::Validation, (None, Invalid), false),
        ] {
            let name = status.name();
            assert_eq!(status.is_missing_drawable(), missing, "{name}");
            assert_eq!(status.map(|frame| frame).resolve(), expected, "{name}");
        }
    }

    #[test]
    fn every_status_has_its_own_name_and_keeps_its_frame_through_map() {
        let statuses = [
            Acquired::Success(1),
            Acquired::Suboptimal(2),
            Acquired::Timeout,
            Acquired::Occluded,
            Acquired::Outdated,
            Acquired::Lost,
            Acquired::Validation,
        ];
        let mut names: Vec<_> = statuses.iter().map(Acquired::name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 7);
        assert_eq!(
            Acquired::Suboptimal(2).map(|n| n * 10),
            Acquired::Suboptimal(20)
        );
    }
}
