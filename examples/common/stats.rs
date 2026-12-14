//! Run statistics printed to stdout: the one-line `--frames` summary and
//! the once-per-second stats line.

use std::time::{Duration, Instant};

use engine_render::{Engine, RenderStats};

/// Counters of presented frames.
#[derive(Clone, Debug, Default)]
pub struct RunStats {
    frames: u64,
    first: Option<Instant>,
    last: Option<Instant>,
    cpu_total: Duration,
    last_frame: RenderStats,
}

impl RunStats {
    /// Records a rendered frame whose `Engine::render_frame` call took
    /// `cpu` (acquire + encode + submit + present).
    pub fn record(&mut self, cpu: Duration, stats: RenderStats) {
        let now = Instant::now();
        self.first.get_or_insert(now);
        self.last = Some(now);
        self.frames += 1;
        self.cpu_total += cpu;
        self.last_frame = stats;
    }

    /// Frames recorded so far.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Statistics of the most recent frame.
    pub fn last_frame(&self) -> RenderStats {
        self.last_frame
    }

    /// Average wall-clock time between presented frames.
    pub fn average_interval(&self) -> Option<Duration> {
        match (self.first, self.last) {
            (Some(first), Some(last)) if self.frames > 1 => {
                Some((last - first) / (self.frames - 1) as u32)
            }
            _ => None,
        }
    }

    /// Average CPU time of `render_frame` for rendered frames.
    pub fn average_cpu(&self) -> Option<Duration> {
        (self.frames > 0).then(|| self.cpu_total / self.frames as u32)
    }

    /// The one-line summary printed by `--frames N`.
    pub fn summary_line(&self, name: &str, engine: &Engine) -> String {
        let info = engine.context().adapter_info();
        let (w, h) = engine.size();
        let ms = |d: Option<Duration>| {
            d.map_or_else(
                || "n/a".to_owned(),
                |d| format!("{:.2}ms", d.as_secs_f64() * 1e3),
            )
        };
        format!(
            "[{name}] adapter=\"{}\" backend={:?} frames={} avg_frame={} avg_render_call={} \
             draw_calls={} triangles={} submissions={} size={w}x{h} samples={}",
            info.name,
            info.backend,
            self.frames,
            ms(self.average_interval()),
            ms(self.average_cpu()),
            self.last_frame.draw_calls,
            self.last_frame.triangles,
            engine.submissions(),
            self.last_frame.sample_count,
        )
    }
}

/// Prints engine statistics at most once per second.
#[derive(Clone, Debug)]
pub struct StatsOverlay {
    started: Instant,
    last_print: Instant,
    last_submissions: u64,
    last_scheduler: engine_core::FrameStats,
}

impl StatsOverlay {
    /// Starts counting now.
    pub fn new(engine: &Engine) -> Self {
        let now = Instant::now();
        Self {
            started: now,
            last_print: now,
            last_submissions: engine.submissions(),
            last_scheduler: engine.scheduler().stats(),
        }
    }

    /// Prints a line if a second has passed since the previous one.
    pub fn tick(&mut self, name: &str, engine: &Engine) {
        if self.last_print.elapsed() >= Duration::from_secs(1) {
            println!("{}", self.line(name, engine));
        }
    }

    /// Formats the stats line and starts a new interval.
    pub fn line(&mut self, name: &str, engine: &Engine) -> String {
        let scheduler = engine.scheduler();
        let stats = scheduler.stats();
        let prev = self.last_scheduler;
        let submissions = engine.submissions();
        let line = format!(
            "[{name}] t={:>5.1}s mode={:?}{} submissions={} (+{}) rendered=+{} \
             idle_ticks=+{} paused_ticks=+{} dropped=+{}",
            self.started.elapsed().as_secs_f32(),
            scheduler.mode(),
            if scheduler.is_paused() {
                " (paused)"
            } else {
                ""
            },
            submissions,
            submissions - self.last_submissions,
            stats.frames_rendered - prev.frames_rendered,
            stats.frames_skipped_idle - prev.frames_skipped_idle,
            stats.frames_skipped_paused - prev.frames_skipped_paused,
            stats.frames_dropped - prev.frames_dropped,
        );
        self.last_print = Instant::now();
        self.last_submissions = submissions;
        self.last_scheduler = stats;
        line
    }
}
