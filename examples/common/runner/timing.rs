use std::time::{Duration, Instant};

/// The next wake requested by the runner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Wake {
    Wait,
    Deadline(Instant),
    Redraw,
}

/// Owns the runner's deadlines and monotonic scene clock. A stopped interval
/// preserves the last scene time without carrying its wall time into updates.
#[derive(Default)]
pub(super) struct FrameTiming {
    next_tick: Option<Instant>,
    retry_at: Option<Instant>,
    redraw_due: bool,
    last_tick: Option<Instant>,
    scene_time: Duration,
}

impl FrameTiming {
    pub(super) fn stop(&mut self) {
        self.next_tick = None;
        self.retry_at = None;
        self.redraw_due = false;
        self.last_tick = None;
    }

    pub(super) fn wake(&mut self) {
        self.next_tick = None;
        self.retry_at = None;
        self.redraw_due = true;
    }

    pub(super) fn retry_at(&mut self, deadline: Instant) {
        self.retry_at = Some(deadline);
    }

    pub(super) fn deadline_reached(&mut self, allowed: bool, deadline: Instant) {
        if !allowed {
            self.stop();
        } else if self.next_tick == Some(deadline) || self.retry_at == Some(deadline) {
            self.wake();
        }
    }

    pub(super) fn begin_tick(&mut self, allowed: bool, now: Instant) -> Option<Duration> {
        if !allowed {
            self.stop();
            return None;
        }
        if self.retry_at.is_some_and(|deadline| now < deadline) {
            return None;
        }
        self.next_tick = None;
        self.retry_at = None;
        self.redraw_due = false;
        if let Some(previous) = self.last_tick.replace(now) {
            self.scene_time += now.saturating_duration_since(previous);
        }
        Some(self.scene_time)
    }

    pub(super) fn next_wake(
        &mut self,
        allowed: bool,
        needs_redraw: bool,
        tick_period: Option<Duration>,
        now: Instant,
    ) -> Wake {
        if !allowed {
            self.stop();
            return Wake::Wait;
        }
        if let Some(deadline) = self.retry_at {
            if now < deadline {
                return Wake::Deadline(deadline);
            }
            self.wake();
        }
        if needs_redraw || self.redraw_due || self.next_tick.is_some_and(|deadline| now >= deadline)
        {
            self.next_tick = None;
            self.redraw_due = false;
            return Wake::Redraw;
        }
        if let Some(period) = tick_period {
            return Wake::Deadline(*self.next_tick.get_or_insert(now + period));
        }
        self.stop();
        Wake::Wait
    }
}

pub(super) fn can_tick(resumed: bool, occluded: bool, (w, h): (u32, u32), paused: bool) -> bool {
    resumed && !occluded && w > 0 && h > 0 && !paused
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn due_timer_is_cancelled_before_redraw_when_visibility_changes() {
        let start = Instant::now();
        let period = Duration::from_secs(1);
        let due = start + period;
        let mut timing = FrameTiming::default();

        assert_eq!(
            timing.next_wake(true, false, Some(period), start),
            Wake::Deadline(due)
        );
        timing.deadline_reached(true, due);
        // A native visibility event can arrive between NewEvents and AboutToWait.
        assert_eq!(
            timing.next_wake(false, false, Some(period), due),
            Wake::Wait
        );
        assert_eq!(timing.begin_tick(false, due), None);

        let restored = due + period;
        assert_eq!(
            timing.next_wake(true, false, Some(period), restored),
            Wake::Deadline(restored + period)
        );
        timing.deadline_reached(true, due);
        assert_eq!(
            timing.next_wake(true, false, Some(period), restored),
            Wake::Deadline(restored + period)
        );
        timing.deadline_reached(true, restored + period);
        assert_eq!(
            timing.next_wake(true, false, Some(period), restored + period),
            Wake::Redraw
        );
    }

    #[test]
    fn retry_waits_even_with_pending_work_and_native_redraws() {
        let start = Instant::now();
        let period = Duration::from_millis(16);
        let due = start + period;
        let mut timing = FrameTiming::default();

        assert_eq!(timing.begin_tick(true, start), Some(Duration::ZERO));
        timing.retry_at(due);
        for millisecond in 1..16 {
            let now = start + Duration::from_millis(millisecond);
            assert_eq!(timing.next_wake(true, true, None, now), Wake::Deadline(due));
            assert_eq!(timing.begin_tick(true, now), None);
        }
        assert_eq!(timing.next_wake(true, true, None, due), Wake::Redraw);
        assert_eq!(timing.begin_tick(true, due), Some(period));

        let second_due = due + period;
        timing.retry_at(second_due);
        timing.stop();
        timing.deadline_reached(false, second_due);
        assert_eq!(timing.next_wake(false, true, None, second_due), Wake::Wait);
        timing.wake();
        assert_eq!(
            timing.next_wake(true, false, None, second_due),
            Wake::Redraw
        );
        assert_eq!(timing.begin_tick(true, second_due), Some(period));
        assert_eq!(timing.next_wake(true, false, None, second_due), Wake::Wait);
    }
}
