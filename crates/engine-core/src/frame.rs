//! Render scheduling as pure, deterministic logic.
//!
//! [`FrameScheduler`] decides, once per display tick, whether a frame should
//! be rendered. It contains no clock: callers pass the current time as a
//! [`Duration`] since any fixed epoch (for example a display-link timestamp
//! converted to a `Duration`), which keeps it deterministic and testable.
//!
//! The key property is that in [`RenderMode::OnDemand`] a static scene with
//! no pending requests yields [`FrameDecision::SkipIdle`] forever, so the
//! engine stops submitting GPU work entirely until something changes.
//!
//! ```
//! use std::time::Duration;
//! use engine_core::{FrameDecision, FrameScheduler, RenderMode};
//!
//! let mut scheduler = FrameScheduler::new(RenderMode::OnDemand);
//! let tick = |i: u64| Duration::from_millis(16 * i);
//!
//! // The first frame is always drawn.
//! assert_eq!(scheduler.should_render(tick(0)), FrameDecision::Render);
//! scheduler.frame_rendered(tick(0));
//!
//! // Nothing changed: stay idle.
//! assert_eq!(scheduler.should_render(tick(1)), FrameDecision::SkipIdle);
//!
//! // The camera moved: draw exactly one more frame.
//! scheduler.request_frame();
//! assert_eq!(scheduler.should_render(tick(2)), FrameDecision::Render);
//! scheduler.frame_rendered(tick(2));
//! assert_eq!(scheduler.should_render(tick(3)), FrameDecision::SkipIdle);
//! ```

use std::time::Duration;

/// Upper bound of the early-arrival tolerance used by frame pacing.
///
/// Display ticks jitter; without a tolerance a tick arriving a fraction of a
/// millisecond before the pacing interval elapses would be skipped, halving
/// the frame rate. A frame is allowed when
/// `elapsed + tolerance >= interval`, where the tolerance is a quarter of the
/// interval, capped at this value.
pub const MAX_PACING_TOLERANCE: Duration = Duration::from_millis(2);

/// When frames are rendered.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum RenderMode {
    /// Render on every tick (animations, video-like content).
    Continuous,
    /// Render only when a frame has been requested (the power-saving
    /// default for static or interaction-driven content).
    #[default]
    OnDemand,
}

/// Optional frame-rate limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum FramePacing {
    /// Render on every eligible tick.
    #[default]
    Unlimited,
    /// Render at most this many frames per second. `MaxFps(0)` behaves like
    /// [`FramePacing::Unlimited`].
    MaxFps(u32),
}

impl FramePacing {
    /// The minimum time between two frames, if limited.
    pub fn min_interval(self) -> Option<Duration> {
        match self {
            FramePacing::MaxFps(fps) if fps > 0 => Some(Duration::from_secs(1) / fps),
            _ => None,
        }
    }
}

/// The outcome of [`FrameScheduler::should_render`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FrameDecision {
    /// Render a frame now, then call [`FrameScheduler::frame_rendered`].
    Render,
    /// On-demand mode with nothing to draw.
    SkipIdle,
    /// The scheduler is paused (e.g. the app is in the background).
    SkipPaused,
    /// Too soon after the previous frame for the configured pacing.
    SkipPaced,
}

impl FrameDecision {
    /// Returns `true` for [`FrameDecision::Render`].
    #[inline]
    pub fn should_render(self) -> bool {
        self == FrameDecision::Render
    }
}

/// Counters describing what the scheduler decided so far.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct FrameStats {
    /// Frames reported through [`FrameScheduler::frame_rendered`].
    pub frames_rendered: u64,
    /// Ticks skipped because nothing needed drawing.
    pub frames_skipped_idle: u64,
    /// Ticks skipped because the scheduler was paused.
    pub frames_skipped_paused: u64,
    /// Ticks skipped because of frame pacing.
    pub frames_skipped_paced: u64,
    /// Approved frames that the caller could not draw, reported through
    /// [`FrameScheduler::frame_skipped`].
    pub frames_dropped: u64,
}

/// Decides when to render; see the [module docs](self).
///
/// Per display tick, call [`FrameScheduler::should_render`] exactly once.
/// If it returns [`FrameDecision::Render`], draw and then call
/// [`FrameScheduler::frame_rendered`] — or [`FrameScheduler::frame_skipped`]
/// if drawing was not possible (e.g. no drawable surface), which keeps any
/// pending request for the next tick.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameScheduler {
    mode: RenderMode,
    pacing: FramePacing,
    paused: bool,
    pending: u32,
    last_frame: Option<Duration>,
    stats: FrameStats,
}

impl Default for FrameScheduler {
    /// An on-demand scheduler.
    fn default() -> Self {
        Self::new(RenderMode::default())
    }
}

impl FrameScheduler {
    /// Creates a scheduler with one pending frame request (so the first
    /// frame is always drawn), no pacing, not paused.
    pub fn new(mode: RenderMode) -> Self {
        Self {
            mode,
            pacing: FramePacing::Unlimited,
            paused: false,
            pending: 1,
            last_frame: None,
            stats: FrameStats::default(),
        }
    }

    /// The current render mode.
    #[inline]
    pub fn mode(&self) -> RenderMode {
        self.mode
    }

    /// Changes the render mode. Pending requests are kept; switching does
    /// not request a frame by itself.
    #[inline]
    pub fn set_mode(&mut self, mode: RenderMode) {
        self.mode = mode;
    }

    /// The current pacing.
    #[inline]
    pub fn pacing(&self) -> FramePacing {
        self.pacing
    }

    /// Changes the frame pacing.
    #[inline]
    pub fn set_pacing(&mut self, pacing: FramePacing) {
        self.pacing = pacing;
    }

    /// Requests one more frame (marks the scene dirty). Multiple requests
    /// before the next frame collapse into one.
    #[inline]
    pub fn request_frame(&mut self) {
        self.request_frames(1);
    }

    /// Requests that at least `n` more frames are rendered (e.g. to let an
    /// interaction or transition settle). Does not add to a larger pending
    /// request.
    #[inline]
    pub fn request_frames(&mut self, n: u32) {
        self.pending = self.pending.max(n);
    }

    /// Number of frames still requested.
    #[inline]
    pub fn pending_frames(&self) -> u32 {
        self.pending
    }

    /// Pauses rendering: every tick yields [`FrameDecision::SkipPaused`].
    /// Requests made while paused are remembered and served after
    /// [`FrameScheduler::resume`].
    #[inline]
    pub fn pause(&mut self) {
        self.paused = true;
    }

    /// Resumes rendering. Does not request a frame by itself; request one if
    /// the presentation surface may have been lost while paused.
    #[inline]
    pub fn resume(&mut self) {
        self.paused = false;
    }

    /// Returns `true` while paused.
    #[inline]
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    /// Returns `true` if a frame would be rendered when pacing allows: not
    /// paused, and either continuous mode or a pending request.
    #[inline]
    pub fn needs_frame(&self) -> bool {
        !self.paused && (self.mode == RenderMode::Continuous || self.pending > 0)
    }

    /// Decides whether to render at time `now` (monotonic, since any fixed
    /// epoch) and records skipped ticks in the [stats](FrameScheduler::stats).
    ///
    /// Precedence: paused, then idle (on-demand without requests), then
    /// pacing.
    pub fn should_render(&mut self, now: Duration) -> FrameDecision {
        let decision = self.decide(now);
        match decision {
            FrameDecision::Render => {}
            FrameDecision::SkipIdle => self.stats.frames_skipped_idle += 1,
            FrameDecision::SkipPaused => self.stats.frames_skipped_paused += 1,
            FrameDecision::SkipPaced => self.stats.frames_skipped_paced += 1,
        }
        decision
    }

    fn decide(&self, now: Duration) -> FrameDecision {
        if self.paused {
            return FrameDecision::SkipPaused;
        }
        if self.mode == RenderMode::OnDemand && self.pending == 0 {
            return FrameDecision::SkipIdle;
        }
        if let (Some(interval), Some(last)) = (self.pacing.min_interval(), self.last_frame) {
            // A clock that went backwards counts as "no time elapsed".
            let elapsed = now.saturating_sub(last);
            let tolerance = (interval / 4).min(MAX_PACING_TOLERANCE);
            if elapsed + tolerance < interval {
                return FrameDecision::SkipPaced;
            }
        }
        FrameDecision::Render
    }

    /// Reports that a frame was rendered at `now`: consumes one pending
    /// request and records the time for pacing.
    pub fn frame_rendered(&mut self, now: Duration) {
        self.pending = self.pending.saturating_sub(1);
        self.last_frame = Some(now);
        self.stats.frames_rendered += 1;
    }

    /// Reports that an approved frame could not be drawn. Pending requests
    /// are kept so the frame is retried on the next tick, and the pacing
    /// clock is not advanced.
    pub fn frame_skipped(&mut self) {
        self.stats.frames_dropped += 1;
    }

    /// The counters accumulated so far.
    #[inline]
    pub fn stats(&self) -> FrameStats {
        self.stats
    }

    /// Resets all counters to zero.
    #[inline]
    pub fn reset_stats(&mut self) {
        self.stats = FrameStats::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tick `i` of a display running at `hz`.
    fn tick(i: u64, hz: u64) -> Duration {
        Duration::from_nanos(i * 1_000_000_000 / hz)
    }

    /// Runs `ticks` ticks, rendering whenever allowed; returns the decisions.
    fn run(s: &mut FrameScheduler, from: u64, ticks: u64, hz: u64) -> Vec<FrameDecision> {
        (from..from + ticks)
            .map(|i| {
                let now = tick(i, hz);
                let d = s.should_render(now);
                if d.should_render() {
                    s.frame_rendered(now);
                }
                d
            })
            .collect()
    }

    #[test]
    fn new_on_demand_draws_first_frame_then_idles_forever() {
        let mut s = FrameScheduler::new(RenderMode::OnDemand);
        assert!(s.needs_frame());
        assert_eq!(s.pending_frames(), 1);
        let decisions = run(&mut s, 0, 1000, 60);
        assert_eq!(decisions[0], FrameDecision::Render);
        assert!(decisions[1..].iter().all(|&d| d == FrameDecision::SkipIdle));
        assert!(!s.needs_frame());
        let stats = s.stats();
        assert_eq!(stats.frames_rendered, 1);
        assert_eq!(stats.frames_skipped_idle, 999);
        assert_eq!(stats.frames_skipped_paused, 0);
        assert_eq!(stats.frames_skipped_paced, 0);
    }

    #[test]
    fn requests_collapse_and_request_frames_renders_n() {
        let mut s = FrameScheduler::new(RenderMode::OnDemand);
        run(&mut s, 0, 1, 60);
        s.request_frame();
        s.request_frame();
        s.request_frame();
        assert_eq!(s.pending_frames(), 1);
        let d = run(&mut s, 1, 3, 60);
        assert_eq!(
            d,
            vec![
                FrameDecision::Render,
                FrameDecision::SkipIdle,
                FrameDecision::SkipIdle
            ]
        );

        s.request_frames(4);
        s.request_frame(); // does not reduce or add to the larger request
        assert_eq!(s.pending_frames(), 4);
        let d = run(&mut s, 4, 6, 60);
        assert_eq!(d.iter().filter(|d| d.should_render()).count(), 4);
        assert_eq!(&d[4..], &[FrameDecision::SkipIdle, FrameDecision::SkipIdle]);
    }

    #[test]
    fn continuous_renders_every_tick() {
        let mut s = FrameScheduler::new(RenderMode::Continuous);
        let d = run(&mut s, 0, 120, 60);
        assert!(d.iter().all(|d| d.should_render()));
        assert_eq!(s.stats().frames_rendered, 120);
        assert_eq!(s.pending_frames(), 0);
        assert!(s.needs_frame());
    }

    #[test]
    fn pause_remembers_requests() {
        let mut s = FrameScheduler::new(RenderMode::OnDemand);
        run(&mut s, 0, 1, 60);
        s.pause();
        assert!(s.is_paused());
        s.request_frames(2);
        assert!(!s.needs_frame());
        let d = run(&mut s, 1, 10, 60);
        assert!(d.iter().all(|&d| d == FrameDecision::SkipPaused));
        assert_eq!(s.pending_frames(), 2);
        s.resume();
        assert!(!s.is_paused());
        let d = run(&mut s, 11, 3, 60);
        assert_eq!(
            d,
            vec![
                FrameDecision::Render,
                FrameDecision::Render,
                FrameDecision::SkipIdle
            ]
        );
        assert_eq!(s.stats().frames_skipped_paused, 10);
    }

    #[test]
    fn pause_applies_to_continuous_mode() {
        let mut s = FrameScheduler::new(RenderMode::Continuous);
        s.pause();
        assert_eq!(s.should_render(tick(0, 60)), FrameDecision::SkipPaused);
        s.resume();
        assert_eq!(s.should_render(tick(1, 60)), FrameDecision::Render);
    }

    #[test]
    fn pacing_30fps_on_60hz_renders_every_other_tick() {
        let mut s = FrameScheduler::new(RenderMode::Continuous);
        s.set_pacing(FramePacing::MaxFps(30));
        assert_eq!(s.pacing(), FramePacing::MaxFps(30));
        let d = run(&mut s, 0, 60, 60);
        for (i, decision) in d.iter().enumerate() {
            let expected = if i % 2 == 0 {
                FrameDecision::Render
            } else {
                FrameDecision::SkipPaced
            };
            assert_eq!(*decision, expected, "tick {i}");
        }
        let stats = s.stats();
        assert_eq!(stats.frames_rendered, 30);
        assert_eq!(stats.frames_skipped_paced, 30);
    }

    #[test]
    fn pacing_tolerates_early_jittery_ticks() {
        let mut s = FrameScheduler::new(RenderMode::Continuous);
        s.set_pacing(FramePacing::MaxFps(30));
        let mut rendered = 0;
        for i in 0..60u64 {
            // Render-eligible ticks alternate between 0.6 ms late and 0.6 ms
            // early, so every other interval is 1.2 ms shorter than 1/30 s.
            let jitter: i64 = match i % 4 {
                0 => 600_000,
                2 => -600_000,
                _ => 0,
            };
            let base = tick(i + 1, 60).as_nanos() as i64;
            let now = Duration::from_nanos((base + jitter) as u64);
            if s.should_render(now).should_render() {
                s.frame_rendered(now);
                rendered += 1;
            }
        }
        assert_eq!(rendered, 30);
    }

    #[test]
    fn pacing_keeps_on_demand_requests() {
        let mut s = FrameScheduler::new(RenderMode::OnDemand);
        s.set_pacing(FramePacing::MaxFps(10));
        run(&mut s, 0, 1, 60);
        s.request_frame();
        // 100 ms interval: the next 5 ticks (up to ~83 ms) are paced.
        let d = run(&mut s, 1, 6, 60);
        assert_eq!(&d[..5], &[FrameDecision::SkipPaced; 5]);
        assert_eq!(d[5], FrameDecision::Render);
        assert_eq!(s.pending_frames(), 0);
    }

    #[test]
    fn unlimited_and_zero_fps_do_not_pace() {
        assert_eq!(FramePacing::Unlimited.min_interval(), None);
        assert_eq!(FramePacing::MaxFps(0).min_interval(), None);
        assert_eq!(
            FramePacing::MaxFps(50).min_interval(),
            Some(Duration::from_millis(20))
        );
        let mut s = FrameScheduler::new(RenderMode::Continuous);
        s.set_pacing(FramePacing::MaxFps(0));
        assert!(run(&mut s, 0, 10, 240).iter().all(|d| d.should_render()));
    }

    #[test]
    fn mode_switching() {
        let mut s = FrameScheduler::new(RenderMode::OnDemand);
        run(&mut s, 0, 3, 60);
        s.set_mode(RenderMode::Continuous);
        assert_eq!(s.mode(), RenderMode::Continuous);
        let d = run(&mut s, 3, 5, 60);
        assert!(d.iter().all(|d| d.should_render()));
        s.set_mode(RenderMode::OnDemand);
        let d = run(&mut s, 8, 5, 60);
        assert!(d.iter().all(|&d| d == FrameDecision::SkipIdle));
        // A request made in continuous mode is still served after switching.
        s.set_mode(RenderMode::Continuous);
        s.request_frames(3);
        run(&mut s, 13, 1, 60);
        s.set_mode(RenderMode::OnDemand);
        let d = run(&mut s, 14, 3, 60);
        assert_eq!(
            d,
            vec![
                FrameDecision::Render,
                FrameDecision::Render,
                FrameDecision::SkipIdle
            ]
        );
    }

    #[test]
    fn frame_skipped_keeps_request_and_counts_drop() {
        let mut s = FrameScheduler::new(RenderMode::OnDemand);
        assert_eq!(s.should_render(tick(0, 60)), FrameDecision::Render);
        s.frame_skipped();
        assert_eq!(s.pending_frames(), 1);
        assert_eq!(s.stats().frames_dropped, 1);
        assert_eq!(s.should_render(tick(1, 60)), FrameDecision::Render);
        s.frame_rendered(tick(1, 60));
        assert_eq!(s.should_render(tick(2, 60)), FrameDecision::SkipIdle);
        s.reset_stats();
        assert_eq!(s.stats(), FrameStats::default());
    }

    #[test]
    fn backwards_clock_is_paced_not_panicking() {
        let mut s = FrameScheduler::new(RenderMode::Continuous);
        s.set_pacing(FramePacing::MaxFps(60));
        s.frame_rendered(Duration::from_secs(10));
        assert_eq!(
            s.should_render(Duration::from_secs(5)),
            FrameDecision::SkipPaced
        );
        assert_eq!(
            s.should_render(Duration::from_secs(11)),
            FrameDecision::Render
        );
    }

    #[test]
    fn default_is_on_demand() {
        let s = FrameScheduler::default();
        assert_eq!(s.mode(), RenderMode::OnDemand);
        assert_eq!(s.pacing(), FramePacing::Unlimited);
        assert!(!s.is_paused());
    }
}
