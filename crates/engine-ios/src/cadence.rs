//! Optional display-link cadence. Requests contain no drawable or GPU objects.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::painter::RenderMode;
use crate::time::{MILLISECOND, Nanos};

const SAMPLE_AGE_NS: u64 = 250 * MILLISECOND;
const MIN_PERIOD_NS: u64 = 2 * MILLISECOND;
const MAX_PERIOD_NS: u64 = 250 * MILLISECOND;
const MAX_SIGNAL_GAP_NS: u64 = 1_000 * MILLISECOND;
/// Consecutive cool observations needed to restore an adaptive profile.
pub const CADENCE_COOL_RECOVERY_NS: u64 = 5_000 * MILLISECOND;

/// Requested host pacing. This controls timing and lead only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CadenceProfile {
    /// 60 Hz, with the existing two-frame maximum lead.
    #[default]
    Quality60,
    /// 60 Hz, with at most one ordinary cadence frame ahead of completion.
    Balanced60,
    /// 30 Hz, with at most one ordinary cadence frame ahead of completion.
    Saver30,
    /// Let the painter and explicit host requests decide when to draw.
    OnDemand,
}

impl CadenceProfile {
    /// Target rate to request from the display link. The host cannot force
    /// the platform to deliver this rate. Faster input ticks are decimated;
    /// slower input remains slower. On demand has no ordinary tick target.
    pub const fn target_fps(self) -> Option<u32> {
        match self {
            Self::Quality60 | Self::Balanced60 => Some(60),
            Self::Saver30 => Some(30),
            Self::OnDemand => None,
        }
    }

    pub(crate) const fn lead(self) -> u32 {
        match self {
            Self::Quality60 => crate::barrier::MAX_FRAMES_IN_FLIGHT as u32,
            Self::Balanced60 | Self::Saver30 => 1,
            Self::OnDemand => 0,
        }
    }

    pub(crate) const fn render_mode(self) -> RenderMode {
        match self {
            Self::OnDemand => RenderMode::OnDemand,
            _ => RenderMode::Continuous,
        }
    }
}

/// How environment signals affect a view's requested profile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CadenceAdaptation {
    /// Keep the requested profile, including during power or thermal interference.
    #[default]
    Fixed,
    /// Allow a temporary reduction from 60 Hz to 30 Hz.
    Adaptive,
}

/// The view's requested pacing policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CadencePolicy {
    /// Requested schedule and ordinary lead.
    pub profile: CadenceProfile,
    /// Whether the host may temporarily lower the effective tick target.
    pub adaptation: CadenceAdaptation,
}

/// The host application's latest thermal observation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CadenceThermal {
    /// No thermal reading was supplied.
    #[default]
    Unknown,
    /// Nominal.
    Nominal,
    /// Fair.
    Fair,
    /// Serious.
    Serious,
    /// Critical.
    Critical,
}

impl CadenceThermal {
    const fn serious(self) -> bool {
        matches!(self, Self::Serious | Self::Critical)
    }

    const fn cool(self) -> bool {
        matches!(self, Self::Nominal | Self::Fair)
    }
}

/// Environment sample supplied by the owning view.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CadencePower {
    /// The operating system is currently in low power mode.
    pub low_power: bool,
    /// The most recent thermal reading.
    pub thermal: CadenceThermal,
}

impl CadencePower {
    /// Whether the sample indicates potential interference with a fixed run.
    pub const fn interfered(self) -> bool {
        self.low_power || self.thermal.serious()
    }
}

/// An app clock sample paired with a host-uptime reading.
///
/// Take the host sample with `engine_ios::now()` on Apple near the sample of
/// the display-link clock. Subtract that app-clock sample from the link's
/// timestamp and target, and convert each signed difference to nanoseconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayLinkTiming {
    /// Paired reading from the host's monotonic uptime clock.
    pub host_sample: Nanos,
    /// Link timestamp minus the paired app-clock sample, in nanoseconds.
    pub timestamp_offset_ns: i64,
    /// Link target minus the paired app-clock sample, in nanoseconds.
    pub target_offset_ns: i64,
    /// Link period in nanoseconds.
    pub period_ns: u64,
}

impl DisplayLinkTiming {
    fn deadline(self, now: Nanos) -> Option<Nanos> {
        if !self.host_sample.is_set()
            || self.host_sample > now
            || now.since(self.host_sample) > SAMPLE_AGE_NS
            || !(MIN_PERIOD_NS..=MAX_PERIOD_NS).contains(&self.period_ns)
            || self.timestamp_offset_ns.unsigned_abs() > SAMPLE_AGE_NS
            || self.target_offset_ns.unsigned_abs() > SAMPLE_AGE_NS
        {
            return None;
        }
        let timestamp = Nanos(
            self.host_sample
                .0
                .checked_add_signed(self.timestamp_offset_ns)?,
        );
        let target = Nanos(
            self.host_sample
                .0
                .checked_add_signed(self.target_offset_ns)?,
        );
        let span = target.since(timestamp);
        if !timestamp.is_set()
            || timestamp > now
            || !(self.period_ns / 2..=self.period_ns * 4).contains(&span)
        {
            return None;
        }
        target.known()
    }
}

/// Optional cadence settings and timing accompanying an owner tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CadenceTick {
    /// Requested policy for this view.
    pub policy: CadencePolicy,
    /// Explicit power and thermal observations.
    pub power: CadencePower,
    /// The link timestamp and target in the host clock domain.
    pub timing: DisplayLinkTiming,
}

/// Why the effective profile was selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CadenceReason {
    /// The requested profile applies.
    Requested,
    /// An adaptive 60 Hz profile was reduced during low power mode.
    LowPower,
    /// An adaptive 60 Hz profile was reduced due to serious or critical heat.
    Thermal,
    /// The host is waiting for continuous cool observations.
    Cooling,
}

/// Current opted-in profile for the owning surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EffectiveCadence {
    /// What the owner asked for.
    pub requested: CadencePolicy,
    /// Schedule currently applied to ordinary ticks.
    pub profile: CadenceProfile,
    /// Why this schedule applies.
    pub reason: CadenceReason,
    /// Most recent power and thermal input, also available for fixed profiles.
    pub power: CadencePower,
}

/// Process counters. Admission, native submit, observed completion and the
/// present call describe different steps and can occur at different times.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CadenceCounts {
    /// Timed ticks received from a live owner, before clock validation or decimation.
    pub timed_ticks: u64,
    /// Mandatory requests published to the host's one-bit mailbox.
    /// Includes frame requests generated by legacy continuous ticks.
    pub mandatory_requests: u64,
    /// Replaceable timed frames published for the current or prior owners.
    pub cadence_requests: u64,
    /// Requests whose target passed before acquisition, encoding or admission.
    pub late: u64,
    /// Duplicate or unclaimed timed requests coalesced by the publisher.
    pub coalesced: u64,
    /// Already-selected timed requests discarded after a newer publication.
    pub superseded: u64,
    /// Timed ticks omitted to fit the effective profile's target rate.
    pub rate_limited: u64,
    /// Owner ticks with invalid or stale clock input.
    pub invalid_timing: u64,
    /// Timed requests blocked by the ordinary or global in-flight limit,
    /// counted once per request.
    pub lead_blocked: u64,
    /// Frame sections admitted by the gate.
    pub admitted: u64,
    /// Native frame submit calls that returned positive submission evidence.
    pub submitted: u64,
    /// Command buffers observed committed in admitted frame sections.
    pub observed_frame_commits: u64,
    /// Submitted frame sections whose observed work all finished.
    pub completed: u64,
    /// Calls through the present API, irrespective of later device errors.
    pub present_calls: u64,
    /// Actual onscreen presentation, unavailable from this observer.
    pub actual_presentation: Option<u64>,
}

/// Owner's active profile and the host's counters at the time of reading.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CadenceStatus {
    /// Surface generation (zero before attachment).
    pub handle: u64,
    /// The current owner's cadence, when it has opted in.
    pub effective: Option<EffectiveCadence>,
    /// Process-lifetime observations. Concurrent counts can advance independently.
    pub counts: CadenceCounts,
}

#[derive(Clone, Copy)]
pub(crate) enum Count {
    TimedTick,
    Mandatory,
    Cadence,
    Late,
    Coalesced,
    Superseded,
    RateLimited,
    InvalidTiming,
    LeadBlocked,
    Admitted,
    Submitted,
    ObservedFrameCommit,
    Completed,
    PresentCall,
}

/// One complete coalescible deadline, published only by the UI thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cue {
    pub(crate) sequence: u64,
    pub(crate) epoch: u64,
    pub(crate) generation: u64,
    pub(crate) target: Nanos,
    pub(crate) lead: usize,
}

#[derive(Debug, Default)]
pub(crate) struct CadenceMail {
    // Odd while the only writer updates the record. The reader tries once,
    // never spinning or pinning a slot the UI thread needs to overwrite.
    sequence: AtomicU64,
    epoch: AtomicU64,
    generation: AtomicU64,
    target: AtomicU64,
    lead: AtomicU32,
    claimed: AtomicU64,
    mode: AtomicU32,
    counters: [AtomicU64; Count::PresentCall as usize + 1],
}

impl CadenceMail {
    pub(crate) fn count(&self, event: Count) {
        self.add(event, 1);
    }

    pub(crate) fn add(&self, event: Count, n: u64) {
        self.counters[event as usize].fetch_add(n, Ordering::Relaxed);
    }

    pub(crate) fn counts(&self) -> CadenceCounts {
        let get = |event: Count| self.counters[event as usize].load(Ordering::Relaxed);
        CadenceCounts {
            timed_ticks: get(Count::TimedTick),
            mandatory_requests: get(Count::Mandatory),
            cadence_requests: get(Count::Cadence),
            late: get(Count::Late),
            coalesced: get(Count::Coalesced),
            superseded: get(Count::Superseded),
            rate_limited: get(Count::RateLimited),
            invalid_timing: get(Count::InvalidTiming),
            lead_blocked: get(Count::LeadBlocked),
            admitted: get(Count::Admitted),
            submitted: get(Count::Submitted),
            observed_frame_commits: get(Count::ObservedFrameCommit),
            completed: get(Count::Completed),
            present_calls: get(Count::PresentCall),
            actual_presentation: None,
        }
    }

    pub(crate) fn mode(&self) -> Option<RenderMode> {
        // RenderMode's existing numeric values need not reserve zero.
        match self.mode.load(Ordering::Acquire) {
            1 => Some(RenderMode::Continuous),
            2 => Some(RenderMode::OnDemand),
            _ => None,
        }
    }

    pub(crate) fn set_mode(&self, mode: Option<RenderMode>) {
        let value = match mode {
            None => 0,
            Some(RenderMode::Continuous) => 1,
            Some(RenderMode::OnDemand) => 2,
        };
        self.mode.store(value, Ordering::Release);
    }

    fn peek(&self) -> Option<Cue> {
        let sequence = self.sequence.load(Ordering::SeqCst);
        if sequence == 0 || !sequence.is_multiple_of(2) {
            return None;
        }
        let epoch = self.epoch.load(Ordering::SeqCst);
        let generation = self.generation.load(Ordering::SeqCst);
        let target = Nanos(self.target.load(Ordering::SeqCst));
        let lead = self.lead.load(Ordering::SeqCst) as usize;
        (target.is_set() && sequence == self.sequence.load(Ordering::SeqCst)).then_some(Cue {
            sequence,
            epoch,
            generation,
            target,
            lead,
        })
    }

    pub(crate) fn pending(&self, epoch: u64, generation: u64) -> Option<Cue> {
        self.peek().filter(|cue| {
            cue.epoch == epoch
                && cue.generation == generation
                && cue.sequence > self.claimed.load(Ordering::SeqCst)
        })
    }

    pub(crate) fn claim(&self, cue: Cue) -> bool {
        self.claimed.fetch_max(cue.sequence, Ordering::SeqCst) < cue.sequence
    }

    pub(crate) fn is_current(&self, cue: Cue) -> bool {
        self.sequence.load(Ordering::SeqCst) == cue.sequence
    }

    fn write(&self, epoch: u64, generation: u64, target: Nanos, lead: u32) -> bool {
        let previous = self.sequence.load(Ordering::SeqCst);
        let Some(next) = previous.checked_add(2) else {
            // Never alias an old cue when the sequence can no longer advance.
            self.sequence.store(u64::MAX, Ordering::SeqCst);
            return false;
        };
        self.sequence.store(previous + 1, Ordering::SeqCst);
        self.epoch.store(epoch, Ordering::SeqCst);
        self.generation.store(generation, Ordering::SeqCst);
        self.target.store(target.0, Ordering::SeqCst);
        self.lead.store(lead, Ordering::SeqCst);
        self.sequence.store(next, Ordering::SeqCst);
        true
    }

    pub(crate) fn invalidate(&self) {
        if self.target.load(Ordering::Relaxed) != 0 {
            self.write(0, 0, Nanos::UNSET, 0);
        }
    }

    pub(crate) fn publish(&self, epoch: u64, generation: u64, target: Nanos, lead: u32) {
        if let Some(previous) = self.peek()
            && self.claim(previous)
        {
            self.count(Count::Coalesced);
        }
        if self.write(epoch, generation, target, lead) {
            self.count(Count::Cadence);
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct CadenceUi {
    pub(crate) effective: Option<EffectiveCadence>,
    epoch: u64,
    generation: u64,
    last_target: Nanos,
    next_target: Nanos,
    last_signal: Nanos,
    cool_since: Nanos,
}

impl CadenceUi {
    pub(crate) fn reset_timing(&mut self, mail: &CadenceMail) {
        self.last_target = Nanos::UNSET;
        self.next_target = Nanos::UNSET;
        self.last_signal = Nanos::UNSET;
        self.cool_since = Nanos::UNSET;
        mail.invalidate();
    }

    pub(crate) fn disable(&mut self, mail: &CadenceMail) {
        if self.effective.take().is_some() {
            self.reset_timing(mail);
            mail.set_mode(None);
        }
    }

    pub(crate) fn tick(
        &mut self,
        mail: &CadenceMail,
        timing: CadenceTick,
        now: Nanos,
        epoch: u64,
        generation: u64,
    ) -> Option<Nanos> {
        mail.count(Count::TimedTick);
        if (self.epoch, self.generation) != (epoch, generation)
            || self.last_signal.is_set()
                && (now < self.last_signal || now.since(self.last_signal) > MAX_SIGNAL_GAP_NS)
        {
            self.reset_timing(mail);
            (self.epoch, self.generation) = (epoch, generation);
        }
        let requested_changed = self
            .effective
            .is_none_or(|old| old.requested != timing.policy);
        if requested_changed {
            self.reset_timing(mail);
            self.effective = None;
        }
        let previous = self.effective;
        let applied = self.resolve(timing.policy, timing.power, now);
        if previous.is_none_or(|old| old.profile != applied.profile) {
            self.last_target = Nanos::UNSET;
            self.next_target = Nanos::UNSET;
            mail.invalidate();
        }
        self.last_signal = now;
        self.effective = Some(applied);
        mail.set_mode(Some(applied.profile.render_mode()));

        let fps = applied.profile.target_fps()?;
        let Some(target) = timing.timing.deadline(now) else {
            mail.count(Count::InvalidTiming);
            return None;
        };
        if target <= now {
            mail.count(Count::Late);
            return None;
        }
        if target <= self.last_target {
            mail.count(Count::Coalesced);
            return None;
        }
        self.last_target = target;
        let period = 1_000_000_000 / u64::from(fps);
        let next = self.next_target.known().unwrap_or(target);
        let threshold = target.saturating_add((timing.timing.period_ns / 4).min(period / 8));
        if threshold >= next {
            let steps = threshold.since(next) / period + 1;
            self.next_target = next.saturating_add(steps.saturating_mul(period));
            mail.publish(epoch, generation, target, applied.profile.lead());
        } else {
            mail.count(Count::RateLimited);
        }
        Some(now.saturating_add(crate::host::tick_grace(period.max(timing.timing.period_ns))))
    }

    fn resolve(
        &mut self,
        requested: CadencePolicy,
        power: CadencePower,
        now: Nanos,
    ) -> EffectiveCadence {
        let reduction = if requested.adaptation != CadenceAdaptation::Adaptive
            || requested.profile.target_fps() != Some(60)
        {
            None
        } else if power.low_power {
            self.cool_since = Nanos::UNSET;
            Some(CadenceReason::LowPower)
        } else if power.thermal.serious() {
            self.cool_since = Nanos::UNSET;
            Some(CadenceReason::Thermal)
        } else if self
            .effective
            .is_some_and(|old| old.profile == CadenceProfile::Saver30)
        {
            if !power.thermal.cool() {
                self.cool_since = Nanos::UNSET;
                Some(CadenceReason::Cooling)
            } else {
                self.cool_since = self.cool_since.known().unwrap_or(now);
                (now.since(self.cool_since) < CADENCE_COOL_RECOVERY_NS)
                    .then_some(CadenceReason::Cooling)
            }
        } else {
            None
        };
        let profile = reduction.map_or(requested.profile, |_| CadenceProfile::Saver30);
        EffectiveCadence {
            requested,
            profile,
            reason: reduction.unwrap_or(CadenceReason::Requested),
            power,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(now: Nanos, period_ns: u64) -> DisplayLinkTiming {
        DisplayLinkTiming {
            host_sample: now,
            timestamp_offset_ns: -1_000_000,
            target_offset_ns: period_ns as i64 - 1_000_000,
            period_ns,
        }
    }

    #[test]
    fn validates_signed_offsets_and_rejects_future_stale_and_overflowing_samples() {
        let now = Nanos::from_millis(1_000);
        let period = 16_666_667;
        let timing = sample(now, period);
        assert_eq!(
            timing.deadline(now),
            Some(now.saturating_add(period - 1_000_000))
        );
        for invalid in [
            DisplayLinkTiming {
                host_sample: now.saturating_add(1),
                ..timing
            },
            DisplayLinkTiming {
                host_sample: Nanos::from_millis(700),
                ..timing
            },
            DisplayLinkTiming {
                timestamp_offset_ns: 1,
                ..timing
            },
            DisplayLinkTiming {
                target_offset_ns: -1,
                ..timing
            },
            DisplayLinkTiming {
                target_offset_ns: i64::MIN,
                ..timing
            },
            DisplayLinkTiming {
                period_ns: 0,
                ..timing
            },
            DisplayLinkTiming {
                period_ns: u64::MAX,
                ..timing
            },
        ] {
            assert_eq!(invalid.deadline(now), None, "{invalid:?}");
        }
        assert_eq!(
            sample(Nanos(u64::MAX - 10), period).deadline(Nanos(u64::MAX)),
            None
        );
        assert_eq!(sample(Nanos(5), period).deadline(Nanos(5)), None);
    }

    #[test]
    fn mailbox_snapshots_stay_coherent_during_replacement() {
        let mail = CadenceMail::default();
        let finished = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for epoch in 1..=10_000 {
                    mail.publish(epoch, epoch * 2, Nanos(epoch * 3), (epoch % 2) as u32 + 1);
                }
                finished.store(true, Ordering::Release);
            });
            loop {
                if let Some(cue) = mail.peek() {
                    assert_eq!(cue.generation, cue.epoch * 2);
                    assert_eq!(cue.target, Nanos(cue.epoch * 3));
                    assert_eq!(cue.lead, (cue.epoch % 2) as usize + 1);
                }
                if finished.load(Ordering::Acquire) {
                    break;
                }
            }
        });
        let latest = mail.pending(10_000, 20_000).unwrap();
        assert!(mail.claim(latest));
        assert!(!mail.claim(latest));
        assert!(mail.pending(10_000, 20_000).is_none());
        assert_eq!(mail.counts().coalesced, 9_999);
    }
}
