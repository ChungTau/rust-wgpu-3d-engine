//! Headless use of an [`Example`]: `--screenshot`, regression tests and the
//! scripted on-demand idle check.

use std::path::Path;
use std::process::ExitCode;
use std::time::Duration;

use engine_core::{ImageData, RenderMode};
use engine_render::{Engine, EngineConfig, FrameOutcome, GpuConfig, SkipReason};

use crate::args::Options;
use crate::png_io::write_png;
use crate::runner::{Example, ExampleError, Setup};

/// An example built on a headless engine.
pub struct HeadlessExample<E> {
    /// The engine (renders into an internal offscreen target).
    pub engine: Engine,
    /// The example state.
    pub example: E,
}

impl<E: Example> HeadlessExample<E> {
    /// Creates a headless engine of `width`×`height` in the example's
    /// render mode and builds the example on it (hooks installed, orbit
    /// camera applied).
    pub fn new(options: &Options, width: u32, height: u32) -> Result<Self, ExampleError> {
        let config = EngineConfig {
            mode: E::info().mode,
            headless_size: (width, height),
            ..EngineConfig::default()
        };
        let engine = Engine::new_headless(&GpuConfig::default(), config)?;
        Self::with_engine(engine, options)
    }

    /// Builds the example on an existing engine.
    pub fn with_engine(mut engine: Engine, options: &Options) -> Result<Self, ExampleError> {
        let (width, height) = engine.size();
        let setup = Setup {
            options,
            width,
            height,
        };
        let mut example = E::build(engine.scene_mut(), &setup)?;
        if let Some(hooks) = example.hooks() {
            engine.set_hooks(hooks);
        }
        if let Some(orbit) = example.orbit() {
            let mut camera = *engine.scene().camera();
            orbit.apply(&mut camera);
            engine.scene_mut().set_camera(camera);
        }
        Ok(Self { engine, example })
    }

    /// Advances the example to `time` seconds ([`Example::update`] and the
    /// engine's scene time, which shaders see) and renders an image of the
    /// engine's size.
    pub fn render_at(&mut self, time: f32) -> Result<ImageData, ExampleError> {
        self.example.update(&mut self.engine, time);
        self.engine.set_time(f64::from(time));
        self.render()
    }

    /// Renders an image of the engine's size at the engine's current scene
    /// time.
    pub fn render(&mut self) -> Result<ImageData, ExampleError> {
        let (width, height) = self.engine.size();
        let image = self.engine.render_to_image(width, height)?;
        let errors = self.engine.take_errors();
        if let Some(error) = errors.first() {
            return Err(format!("{} render error(s), first: {error}", errors.len()).into());
        }
        Ok(image)
    }

    /// Runs the scripted idle check with synthetic 16 ms ticks.
    pub fn idle_check(&mut self, idle_ticks: u32) -> Result<IdleReport, String> {
        let mut check = IdleCheck::new(idle_ticks);
        for tick in 0..(4 * idle_ticks + 1000) {
            let now = Duration::from_millis(16 * u64::from(tick));
            check.before_tick(&mut self.example, &mut self.engine);
            let outcome = self
                .engine
                .render_frame(now)
                .map_err(|e| format!("render_frame failed: {e}"))?;
            match check.after_tick(&self.engine, &outcome) {
                IdleStep::Continue => {}
                IdleStep::Passed(report) => return Ok(report),
                IdleStep::Failed(message) => return Err(message),
            }
        }
        Err("idle check did not finish".to_owned())
    }
}

/// Renders example `E` to `path` (the `--screenshot` flag).
pub fn screenshot<E: Example>(options: &Options, path: &Path) -> ExitCode {
    let info = E::info();
    let size = options.size.map_or(info.size, |s| (s.width, s.height));
    let time = options.time.unwrap_or(info.screenshot_time);
    let result = HeadlessExample::<E>::new(options, size.0, size.1).and_then(|mut h| {
        let image = h.render_at(time)?;
        write_png(path, &image)?;
        Ok(h.engine.context().adapter_info())
    });
    match result {
        Ok(adapter) => {
            println!(
                "[{}] wrote {} ({}x{}, t={time}s) on {} ({:?})",
                info.name,
                path.display(),
                size.0,
                size.1,
                adapter.name,
                adapter.backend
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("[{}] screenshot failed: {e}", info.name);
            ExitCode::FAILURE
        }
    }
}

/// Result of a passed [`IdleCheck`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdleReport {
    /// Idle ticks checked before and after the mutation (each).
    pub idle_ticks: u32,
    /// Submissions after the first frame settled.
    pub baseline: u64,
    /// Submissions after the mutation.
    pub after_mutation: u64,
    /// Submissions at the end.
    pub final_submissions: u64,
}

impl IdleReport {
    /// One-line description.
    pub fn line(&self) -> String {
        format!(
            "idle-check PASSED: {} idle ticks -> +{} submissions; 1 mutation -> +{} submission; \
             {} more idle ticks -> +{} (total {})",
            self.idle_ticks,
            0,
            self.after_mutation - self.baseline,
            self.idle_ticks,
            self.final_submissions - self.after_mutation,
            self.final_submissions
        )
    }
}

/// What the caller should do after a tick of an [`IdleCheck`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IdleStep {
    /// Keep ticking.
    Continue,
    /// The check passed.
    Passed(IdleReport),
    /// The check failed.
    Failed(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Waiting for the first rendered frame.
    First,
    /// Waiting for the first idle tick (resizes etc. may still request
    /// frames right after start-up).
    Settle,
    /// Counting idle ticks before the mutation.
    Idle { left: u32 },
    /// Mutation applied, waiting for its frame.
    Mutated,
    /// Counting idle ticks after the mutation.
    After { left: u32 },
}

/// The scripted on-demand check: after the first frame, `idle_ticks`
/// ticks without changes must submit nothing; one mutation
/// ([`Example::mutate`]) must cause exactly one submission; `idle_ticks`
/// further ticks must again submit nothing.
#[derive(Clone, Debug)]
pub struct IdleCheck {
    idle_ticks: u32,
    phase: Phase,
    baseline: u64,
    after_mutation: u64,
    mutate_pending: bool,
    waited: u32,
}

/// Ticks allowed for the first frame / settling / the mutation frame.
const MAX_WAIT_TICKS: u32 = 600;

impl IdleCheck {
    /// A check with `idle_ticks` (≥ 1) idle ticks per phase.
    pub fn new(idle_ticks: u32) -> Self {
        Self {
            idle_ticks: idle_ticks.max(1),
            phase: Phase::First,
            baseline: 0,
            after_mutation: 0,
            mutate_pending: false,
            waited: 0,
        }
    }

    /// Call before `Engine::render_frame`: applies the mutation when due.
    pub fn before_tick<E: Example>(&mut self, example: &mut E, engine: &mut Engine) {
        if self.mutate_pending {
            self.mutate_pending = false;
            example.mutate(engine);
        }
    }

    fn wait(&mut self, what: &str) -> IdleStep {
        self.waited += 1;
        if self.waited > MAX_WAIT_TICKS {
            IdleStep::Failed(format!("gave up waiting for {what}"))
        } else {
            IdleStep::Continue
        }
    }

    /// Call after `Engine::render_frame` with its outcome.
    pub fn after_tick(&mut self, engine: &Engine, outcome: &FrameOutcome) -> IdleStep {
        if engine.scheduler().mode() != RenderMode::OnDemand {
            return IdleStep::Failed("the idle check needs RenderMode::OnDemand".to_owned());
        }
        let submissions = engine.submissions();
        let idle = *outcome == FrameOutcome::Skipped(SkipReason::Idle);
        match self.phase {
            Phase::First => {
                if matches!(outcome, FrameOutcome::Rendered(_)) {
                    self.phase = Phase::Settle;
                    self.waited = 0;
                    return IdleStep::Continue;
                }
                self.wait("the first frame")
            }
            Phase::Settle => {
                if idle {
                    self.baseline = submissions;
                    self.phase = self.idle_phase(self.idle_ticks - 1);
                    self.waited = 0;
                    return IdleStep::Continue;
                }
                self.wait("the scene to settle")
            }
            Phase::Idle { left } => {
                if !idle || submissions != self.baseline {
                    return IdleStep::Failed(format!(
                        "idle tick {} of {}: outcome {outcome:?}, submissions {submissions} \
                         (expected {})",
                        self.idle_ticks - left,
                        self.idle_ticks,
                        self.baseline
                    ));
                }
                self.phase = self.idle_phase(left - 1);
                IdleStep::Continue
            }
            Phase::Mutated => match outcome {
                FrameOutcome::Rendered(_) => {
                    if submissions != self.baseline + 1 {
                        return IdleStep::Failed(format!(
                            "one mutation caused {} submissions",
                            submissions - self.baseline
                        ));
                    }
                    self.after_mutation = submissions;
                    self.phase = Phase::After {
                        left: self.idle_ticks,
                    };
                    IdleStep::Continue
                }
                FrameOutcome::Skipped(SkipReason::Idle) => {
                    IdleStep::Failed("the mutation did not request a frame".to_owned())
                }
                FrameOutcome::Skipped(_) => self.wait("the mutation's frame"),
            },
            Phase::After { left } => {
                if !idle || submissions != self.after_mutation {
                    return IdleStep::Failed(format!(
                        "idle tick after the mutation: outcome {outcome:?}, submissions \
                         {submissions} (expected {})",
                        self.after_mutation
                    ));
                }
                if left > 1 {
                    self.phase = Phase::After { left: left - 1 };
                    return IdleStep::Continue;
                }
                IdleStep::Passed(IdleReport {
                    idle_ticks: self.idle_ticks,
                    baseline: self.baseline,
                    after_mutation: self.after_mutation,
                    final_submissions: submissions,
                })
            }
        }
    }

    /// The idle phase with `left` ticks to go, or the mutation if none.
    fn idle_phase(&mut self, left: u32) -> Phase {
        if left == 0 {
            self.mutate_pending = true;
            self.waited = 0;
            Phase::Mutated
        } else {
            Phase::Idle { left }
        }
    }
}
