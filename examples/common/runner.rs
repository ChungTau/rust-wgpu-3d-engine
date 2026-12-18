//! The [`Example`] trait and the shared winit runner.

mod timing;

use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use engine_core::glam::Vec2;
use engine_core::{OrbitController, RenderMode, Viewport};
use engine_render::{
    Engine, EngineConfig, FrameHooks, FrameOutcome, GpuConfig, RenderError, Scene, SkipReason,
};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalSize};
use winit::event::{ElementState, MouseButton, MouseScrollDelta, StartCause, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key as WinitKey, NamedKey};
use winit::window::{Window, WindowId};

use crate::args::Options;
use crate::headless::{self, IdleCheck, IdleStep};
use crate::input::{OrbitInput, PointerButton};
use crate::stats::{RunStats, StatsOverlay};

use self::timing::{can_tick, FrameTiming, Wake};

/// Error type of example setup code.
pub type ExampleError = Box<dyn std::error::Error>;

/// A key press, reduced to what the examples use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Key {
    /// A printable key, lower-cased (`'1'`, `'f'`, …).
    Char(char),
    /// The space bar.
    Space,
    /// Any other key.
    Other,
}

/// Static description of an example.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExampleInfo {
    /// Binary name, used as the prefix of printed lines.
    pub name: &'static str,
    /// Window title.
    pub title: &'static str,
    /// One-line description of the controls (printed at start-up).
    pub controls: &'static str,
    /// Initial render mode.
    pub mode: RenderMode,
    /// Default window size (logical pixels) and screenshot size (pixels).
    pub size: (u32, u32),
    /// If set, the visible, unpaused runner ticks at this rate even when no
    /// frame is needed (so idle ticks show up in the scheduler statistics).
    pub tick_hz: Option<u32>,
    /// Print the stats line once per second without `--stats`.
    pub stats_overlay: bool,
    /// Scene time used for `--screenshot` when `--time` is not given.
    pub screenshot_time: f32,
}

impl ExampleInfo {
    /// An on-demand example with default settings.
    pub const fn new(name: &'static str, title: &'static str) -> Self {
        Self {
            name,
            title,
            controls: "",
            mode: RenderMode::OnDemand,
            size: (960, 640),
            tick_hz: None,
            stats_overlay: false,
            screenshot_time: 0.0,
        }
    }
}

/// What [`Example::build`] knows about its target.
#[derive(Clone, Copy, Debug)]
pub struct Setup<'a> {
    /// Command-line options.
    pub options: &'a Options,
    /// Target width in pixels.
    pub width: u32,
    /// Target height in pixels.
    pub height: u32,
}

impl Setup<'_> {
    /// Width / height.
    pub fn aspect(&self) -> f32 {
        self.width.max(1) as f32 / self.height.max(1) as f32
    }
}

/// An example scene plus its reactions to time and input.
///
/// [`Example::build`] only touches the [`Scene`], so the same function
/// serves the window, `--screenshot` and the regression tests.
pub trait Example: Sized + 'static {
    /// Static description.
    fn info() -> ExampleInfo;

    /// Builds the scene and returns the example state.
    fn build(scene: &mut Scene, setup: &Setup<'_>) -> Result<Self, ExampleError>;

    /// Frame hooks to install (called once, after `build`). The hooks stay
    /// installed for the engine's lifetime, device loss included: hooks
    /// that own GPU resources re-create them when
    /// `FrameContext::gpu.generation()` changes. Reach them again with
    /// `Engine::hooks_mut`.
    fn hooks(&mut self) -> Option<Box<dyn FrameHooks>> {
        None
    }

    /// The orbit controller driven by the mouse, if any. The runner writes
    /// it into the scene camera whenever input changes it.
    fn orbit(&mut self) -> Option<&mut OrbitController> {
        None
    }

    /// Called on every tick before `Engine::render_frame`, with the scene
    /// clock in seconds. The desktop clock stops while the runner sleeps.
    /// On-demand examples must not mutate the scene unless it changed.
    fn update(&mut self, _engine: &mut Engine, _time: f32) {}

    /// A key press. Return `true` if it was handled.
    fn key(&mut self, _key: Key, _engine: &mut Engine) -> bool {
        false
    }

    /// One scene change, used by `--idle-check`. The default marks the
    /// scene changed without changing anything.
    fn mutate(&mut self, engine: &mut Engine) {
        engine.scene_mut().mark_changed();
    }
}

fn print_usage(info: &ExampleInfo) {
    println!("{} — {}", info.name, info.title);
    if !info.controls.is_empty() {
        println!("Controls: {}", info.controls);
    }
    println!("\nUsage: {} [OPTIONS]\n\n{}", info.name, Options::USAGE);
}

/// Parses the command line and runs example `E`: headless with
/// `--screenshot`, otherwise in a window.
pub fn run<E: Example>() -> ExitCode {
    let info = E::info();
    let options = match Options::from_env() {
        Ok(options) => options,
        Err(e) => {
            eprintln!("{}: {e}\n", info.name);
            print_usage(&info);
            return ExitCode::from(2);
        }
    };
    if options.help {
        print_usage(&info);
        return ExitCode::SUCCESS;
    }
    if let Some(path) = options.screenshot.clone() {
        return headless::screenshot::<E>(&options, &path);
    }
    let event_loop = match EventLoop::new() {
        Ok(event_loop) => event_loop,
        Err(e) => {
            eprintln!(
                "[{}] cannot create a window event loop: {e}\n\
                 (use --screenshot PATH to render without a window)",
                info.name
            );
            return ExitCode::FAILURE;
        }
    };
    let mut app = App::<E>::new(info, options);
    if let Err(e) = event_loop.run_app(&mut app) {
        eprintln!("[{}] event loop error: {e}", info.name);
        return ExitCode::FAILURE;
    }
    match app.failure {
        Some(message) => {
            eprintln!("[{}] FAILED: {message}", info.name);
            ExitCode::FAILURE
        }
        None => ExitCode::SUCCESS,
    }
}

/// How long a script may go without progress before giving up.
const STALL_TIMEOUT: Duration = Duration::from_secs(15);
/// Delay between retries when a visible surface cannot produce a frame.
const FRAME_RETRY_INTERVAL: Duration = Duration::from_millis(16);

struct Running<E> {
    window: Arc<Window>,
    engine: Engine,
    example: E,
    occluded: bool,
    overlay: Option<StatsOverlay>,
}

struct App<E> {
    info: ExampleInfo,
    options: Options,
    running: Option<Running<E>>,
    input: OrbitInput,
    resumed: bool,
    stats: RunStats,
    idle_check: Option<IdleCheck>,
    timing: FrameTiming,
    last_progress: Instant,
    failure: Option<String>,
    done: bool,
}

impl<E: Example> App<E> {
    fn new(info: ExampleInfo, options: Options) -> Self {
        let idle_check = options
            .idle_check
            .then(|| IdleCheck::new(options.frames.unwrap_or(120).clamp(1, 100_000) as u32));
        Self {
            info,
            options,
            running: None,
            input: OrbitInput::new(),
            resumed: false,
            stats: RunStats::default(),
            idle_check,
            timing: FrameTiming::default(),
            last_progress: Instant::now(),
            failure: None,
            done: false,
        }
    }

    fn fail(&mut self, event_loop: &ActiveEventLoop, message: String) {
        self.failure = Some(message);
        self.done = true;
        event_loop.exit();
    }

    fn create(&mut self, event_loop: &ActiveEventLoop) -> Result<Running<E>, ExampleError> {
        let (w, h) = self
            .options
            .size
            .map_or(self.info.size, |s| (s.width, s.height));
        let attributes = Window::default_attributes()
            .with_title(self.info.title)
            .with_inner_size(LogicalSize::new(w, h));
        let window = Arc::new(event_loop.create_window(attributes)?);
        let size = window.inner_size();
        let config = EngineConfig {
            mode: self.info.mode,
            ..EngineConfig::default()
        };
        let mut engine = Engine::with_surface(
            Arc::clone(&window),
            (size.width, size.height),
            &GpuConfig::default(),
            config,
        )?;
        let setup = Setup {
            options: &self.options,
            width: size.width.max(1),
            height: size.height.max(1),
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
        let info = engine.context().adapter_info();
        println!(
            "[{}] {} ({:?}, {:?}), surface {}x{} {:?}, {}x MSAA",
            self.info.name,
            info.name,
            info.backend,
            info.device_type,
            size.width,
            size.height,
            engine.surface().map(|s| s.format()),
            engine.sample_count(),
        );
        if !self.info.controls.is_empty() && self.options.frames.is_none() {
            println!("[{}] controls: {}", self.info.name, self.info.controls);
        }
        let overlay =
            (self.options.stats || self.info.stats_overlay).then(|| StatsOverlay::new(&engine));
        Ok(Running {
            window,
            engine,
            example,
            occluded: false,
            overlay,
        })
    }

    /// Whether frames must be produced regardless of the render mode.
    fn scripted(&self) -> bool {
        self.options.frames.is_some() || self.idle_check.is_some()
    }

    fn frame_allowed(&self) -> bool {
        !self.done
            && self.running.as_ref().is_some_and(|run| {
                can_tick(
                    self.resumed,
                    run.occluded,
                    run.engine.size(),
                    run.engine.scheduler().is_paused(),
                )
            })
    }

    fn activity_changed(&mut self, event_loop: &ActiveEventLoop, redraw: bool) {
        if !self.frame_allowed() {
            self.timing.stop();
            event_loop.set_control_flow(ControlFlow::Wait);
        } else if redraw {
            self.timing.wake();
        }
    }

    fn tick(&mut self, event_loop: &ActiveEventLoop) {
        let allowed = self.frame_allowed();
        let Some(now) = self.timing.begin_tick(allowed, Instant::now()) else {
            return;
        };
        let scripted_frames = self.options.frames.is_some() && self.idle_check.is_none();
        let Some(run) = self.running.as_mut() else {
            return;
        };
        run.example.update(&mut run.engine, now.as_secs_f32());
        if let Some(check) = self.idle_check.as_mut() {
            check.before_tick(&mut run.example, &mut run.engine);
        } else if scripted_frames {
            run.engine.request_frame();
        }
        let started = Instant::now();
        let result = run.engine.render_frame(now);
        let cpu = started.elapsed();
        let outcome = match result {
            Ok(outcome) => outcome,
            Err(RenderError::DeviceLost) => {
                eprintln!("[{}] device lost, recreating it", self.info.name);
                // The installed hooks stay: they re-create their GPU
                // resources when they see the new device generation.
                match run.engine.recover_device() {
                    Ok(()) => self.timing.retry_at(Instant::now() + FRAME_RETRY_INTERVAL),
                    Err(e) => self.fail(event_loop, format!("device recovery failed: {e}")),
                }
                return;
            }
            Err(RenderError::SurfaceLost) => {
                eprintln!("[{}] surface lost, recreating it", self.info.name);
                let surface = run.engine.context().create_surface(Arc::clone(&run.window));
                let replaced = surface
                    .map_err(RenderError::from)
                    .and_then(|s| run.engine.replace_surface(s));
                match replaced {
                    Ok(()) => self.timing.retry_at(Instant::now() + FRAME_RETRY_INTERVAL),
                    Err(e) => self.fail(event_loop, format!("surface recreation failed: {e}")),
                }
                return;
            }
            Err(e) => {
                eprintln!("[{}] frame error: {e}", self.info.name);
                self.timing.retry_at(Instant::now() + FRAME_RETRY_INTERVAL);
                return;
            }
        };
        for error in run.engine.take_errors() {
            eprintln!("[{}] {error}", self.info.name);
        }
        match outcome {
            FrameOutcome::Rendered(stats) => {
                self.stats.record(cpu, stats);
                self.last_progress = Instant::now();
            }
            FrameOutcome::Skipped(SkipReason::SurfaceUnavailable) => {
                self.timing.retry_at(Instant::now() + FRAME_RETRY_INTERVAL);
            }
            FrameOutcome::Skipped(SkipReason::Paced) => {
                if let Some(interval) = run.engine.scheduler().pacing().min_interval() {
                    self.timing.retry_at(started + interval);
                }
            }
            FrameOutcome::Skipped(_) => {}
        }
        if let Some(overlay) = run.overlay.as_mut() {
            overlay.tick(self.info.name, &run.engine);
        }
        if let Some(check) = self.idle_check.as_mut() {
            match check.after_tick(&run.engine, &outcome) {
                IdleStep::Continue => self.last_progress = Instant::now(),
                IdleStep::Passed(report) => {
                    println!("[{}] {}", self.info.name, report.line());
                    println!("{}", self.stats.summary_line(self.info.name, &run.engine));
                    self.done = true;
                    event_loop.exit();
                }
                IdleStep::Failed(message) => self.fail(event_loop, message),
            }
            return;
        }
        if let Some(frames) = self.options.frames {
            if self.stats.frames() >= frames {
                println!("{}", self.stats.summary_line(self.info.name, &run.engine));
                self.done = true;
                event_loop.exit();
            }
        }
    }

    fn resize(&mut self, event_loop: &ActiveEventLoop, size: PhysicalSize<u32>) {
        if self.resumed {
            if let Some(run) = self.running.as_mut() {
                if let Err(e) = run.engine.resize(size.width, size.height) {
                    eprintln!("[{}] resize failed: {e}", self.info.name);
                }
            }
        }
        self.activity_changed(event_loop, true);
    }

    fn script_deadline(&self, now: Instant) -> Result<Option<Instant>, String> {
        if !self.scripted() {
            return Ok(None);
        }
        let deadline = self.last_progress + STALL_TIMEOUT;
        if now < deadline {
            return Ok(Some(deadline));
        }
        let timeout = STALL_TIMEOUT.as_secs();
        Err(match (self.options.frames, self.idle_check.is_some()) {
            (Some(frames), false) => format!(
                "no frame presented for {timeout}s ({} of {frames} frames)",
                self.stats.frames()
            ),
            _ => format!("idle check made no progress for {timeout}s"),
        })
    }

    fn apply_camera(
        run: &mut Running<E>,
        update: impl FnOnce(&mut OrbitController, &mut engine_core::Camera) -> bool,
    ) {
        let mut camera = *run.engine.scene().camera();
        let Some(orbit) = run.example.orbit() else {
            return;
        };
        if update(orbit, &mut camera) {
            orbit.apply(&mut camera);
            run.engine.scene_mut().set_camera(camera);
        }
    }
}

fn map_key(key: &WinitKey) -> Key {
    match key.as_ref() {
        WinitKey::Named(NamedKey::Space) => Key::Space,
        WinitKey::Character(s) => {
            let mut chars = s.chars();
            match (chars.next(), chars.next()) {
                (Some(c), None) => Key::Char(c.to_ascii_lowercase()),
                _ => Key::Other,
            }
        }
        _ => Key::Other,
    }
}

impl<E: Example> ApplicationHandler for App<E> {
    fn new_events(&mut self, _event_loop: &ActiveEventLoop, cause: StartCause) {
        if let StartCause::ResumeTimeReached {
            requested_resume, ..
        } = cause
        {
            let allowed = self.frame_allowed();
            self.timing.deadline_reached(allowed, requested_resume);
        }
    }

    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.resumed {
            return;
        }
        self.resumed = true;
        if let Some(run) = self.running.as_ref() {
            self.resize(event_loop, run.window.inner_size());
            return;
        }
        match self.create(event_loop) {
            Ok(running) => {
                self.last_progress = Instant::now();
                self.running = Some(running);
                self.activity_changed(event_loop, true);
            }
            Err(e) => self.fail(event_loop, format!("start-up failed: {e}")),
        }
    }

    fn suspended(&mut self, event_loop: &ActiveEventLoop) {
        self.resumed = false;
        self.input.reset();
        self.activity_changed(event_loop, false);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested | WindowEvent::Destroyed => {
                self.done = true;
                event_loop.exit();
            }
            WindowEvent::Resized(size) => self.resize(event_loop, size),
            WindowEvent::ScaleFactorChanged { .. } => {
                if let Some(run) = self.running.as_ref() {
                    self.resize(event_loop, run.window.inner_size());
                }
            }
            WindowEvent::Occluded(occluded) => {
                if let Some(run) = self.running.as_mut() {
                    if run.occluded != occluded {
                        run.occluded = occluded;
                        if !occluded {
                            // The surface may be stale after being hidden.
                            run.engine.request_frame();
                        }
                        self.activity_changed(event_loop, !occluded);
                    }
                }
            }
            WindowEvent::RedrawRequested => self.tick(event_loop),
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state != ElementState::Pressed {
                    return;
                }
                if event.logical_key == WinitKey::Named(NamedKey::Escape) {
                    self.done = true;
                    event_loop.exit();
                    return;
                }
                let handled = self.running.as_mut().is_some_and(|run| {
                    run.example
                        .key(map_key(&event.logical_key), &mut run.engine)
                });
                self.activity_changed(event_loop, handled);
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                self.input.set_shift(modifiers.state().shift_key());
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let button = match button {
                    MouseButton::Left => PointerButton::Left,
                    MouseButton::Right => PointerButton::Right,
                    MouseButton::Middle => PointerButton::Middle,
                    _ => return,
                };
                self.input.button(button, state == ElementState::Pressed);
            }
            WindowEvent::CursorLeft { .. } => self.input.reset(),
            WindowEvent::CursorMoved { position, .. } => {
                let Some(run) = self.running.as_mut() else {
                    return;
                };
                let (w, h) = run.engine.size();
                let viewport = Viewport::from_size(w as f32, h as f32);
                let position = Vec2::new(position.x as f32, position.y as f32);
                let input = &mut self.input;
                Self::apply_camera(run, |orbit, camera| {
                    input.cursor_moved(position, orbit, camera, &viewport)
                });
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let Some(run) = self.running.as_mut() else {
                    return;
                };
                let input = &mut self.input;
                Self::apply_camera(run, |orbit, camera| match delta {
                    MouseScrollDelta::LineDelta(_, y) => input.scroll_lines(y, orbit, camera),
                    MouseScrollDelta::PixelDelta(p) => {
                        input.scroll_pixels(p.y as f32, orbit, camera)
                    }
                });
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.done {
            event_loop.exit();
            return;
        }
        let now = Instant::now();
        let Some(run) = self.running.as_ref() else {
            event_loop.set_control_flow(ControlFlow::Wait);
            return;
        };
        let watchdog = match self.script_deadline(now) {
            Ok(deadline) => deadline,
            Err(message) => {
                self.fail(event_loop, message);
                return;
            }
        };
        let needs_redraw = watchdog.is_some() || run.engine.needs_frame();
        let tick_period = self
            .info
            .tick_hz
            .or_else(|| run.overlay.as_ref().map(|_| 1))
            .map(|hz| Duration::from_secs(1) / hz.max(1));
        let allowed = self.frame_allowed();
        let deadline = match self
            .timing
            .next_wake(allowed, needs_redraw, tick_period, now)
        {
            Wake::Wait => None,
            Wake::Deadline(deadline) => Some(deadline),
            Wake::Redraw => {
                run.window.request_redraw();
                None
            }
        };
        let control_flow = deadline
            .into_iter()
            .chain(watchdog)
            .min()
            .map_or(ControlFlow::Wait, ControlFlow::WaitUntil);
        event_loop.set_control_flow(control_flow);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_mapped_case_insensitively() {
        assert_eq!(map_key(&WinitKey::Character("F".into())), Key::Char('f'));
        assert_eq!(map_key(&WinitKey::Character("1".into())), Key::Char('1'));
        assert_eq!(map_key(&WinitKey::Named(NamedKey::Space)), Key::Space);
        assert_eq!(map_key(&WinitKey::Named(NamedKey::Tab)), Key::Other);
        assert_eq!(map_key(&WinitKey::Character("ab".into())), Key::Other);
    }

    #[test]
    fn scripts_drive_visible_ticks_and_have_a_single_stall_deadline() {
        struct EmptyExample;

        impl Example for EmptyExample {
            fn info() -> ExampleInfo {
                ExampleInfo::new("empty", "Empty")
            }

            fn build(_scene: &mut Scene, _setup: &Setup<'_>) -> Result<Self, ExampleError> {
                Ok(Self)
            }
        }

        let mut regular = App::<EmptyExample>::new(EmptyExample::info(), Options::default());
        let start = regular.last_progress;
        let timeout = start + STALL_TIMEOUT;
        assert_eq!(regular.script_deadline(timeout), Ok(None));
        assert_eq!(
            regular.timing.next_wake(true, false, None, timeout),
            Wake::Wait
        );

        for (idle_check, expected_error) in [
            (false, "no frame presented for 15s (0 of 12 frames)"),
            (true, "idle check made no progress for 15s"),
        ] {
            let mut script = App::<EmptyExample>::new(
                EmptyExample::info(),
                Options {
                    frames: Some(12),
                    idle_check,
                    ..Options::default()
                },
            );
            script.last_progress = start;
            let watchdog = script.script_deadline(start).unwrap();
            assert_eq!(watchdog, Some(timeout));
            assert_eq!(
                script
                    .timing
                    .next_wake(true, watchdog.is_some(), None, start),
                Wake::Redraw
            );
            assert_eq!(
                script
                    .timing
                    .next_wake(false, watchdog.is_some(), None, start),
                Wake::Wait
            );
            script.timing.deadline_reached(false, timeout);
            assert_eq!(
                script.script_deadline(timeout),
                Err(expected_error.to_owned())
            );

            // A successful step resets the watchdog for the next wait.
            let progress = timeout - Duration::from_secs(1);
            script.last_progress = progress;
            assert_eq!(
                script.script_deadline(timeout),
                Ok(Some(progress + STALL_TIMEOUT))
            );
        }
    }

    #[test]
    fn blocked_epochs_keep_pending_work_until_the_first_wake() {
        use engine_render::GpuError;

        let visible_size = (16, 16);
        let config = EngineConfig {
            headless_size: visible_size,
            ..EngineConfig::default()
        };
        let mut engine = match Engine::new_headless(&GpuConfig::default(), config) {
            Ok(engine) => engine,
            Err(error @ RenderError::Gpu(GpuError::NoAdapter(_) | GpuError::RequestDevice(_)))
                if std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") =>
            {
                eprintln!("SKIPPED (no GPU adapter): {error}");
                return;
            }
            Err(error) => panic!("headless engine: {error}"),
        };

        let mut timing = FrameTiming::default();
        let mut now = Instant::now();
        let period = Duration::from_millis(16);
        assert_eq!(
            timing.next_wake(true, engine.needs_frame(), Some(period), now),
            Wake::Redraw
        );
        let mut scene_time = timing.begin_tick(true, now).unwrap();
        assert!(matches!(
            engine.render_frame(scene_time).unwrap(),
            FrameOutcome::Rendered(_)
        ));

        for (resumed, occluded, size, paused) in [
            (false, false, visible_size, false),
            (true, true, visible_size, false),
            (true, false, (0, 16), false),
            (true, false, (16, 0), false),
            (true, false, visible_size, true),
        ] {
            // Exercise both an armed periodic timer and dirty input held during the block.
            let expired = now + period;
            assert_eq!(
                timing.next_wake(true, engine.needs_frame(), Some(period), now),
                Wake::Deadline(expired)
            );
            if paused {
                engine.pause();
            }
            engine.scene_mut().mark_changed();
            let allowed = can_tick(resumed, occluded, size, engine.scheduler().is_paused());
            timing.deadline_reached(allowed, expired);
            let submissions = engine.submissions();
            let scheduler_stats = engine.scheduler().stats();
            for _ in 0..120 {
                now += period;
                assert_eq!(
                    timing.next_wake(allowed, true, Some(period), now),
                    Wake::Wait
                );
                assert_eq!(timing.begin_tick(allowed, now), None);
            }
            assert_eq!(engine.submissions(), submissions);
            assert_eq!(engine.scheduler().stats(), scheduler_stats);

            if paused {
                engine.resume();
            }
            let allowed = can_tick(true, false, visible_size, engine.scheduler().is_paused());
            timing.wake();
            assert_eq!(
                timing.next_wake(allowed, engine.needs_frame(), Some(period), now),
                Wake::Redraw
            );
            let first = timing
                .begin_tick(allowed, now)
                .expect("first redraw at the wake instant");
            assert_eq!(first, scene_time);
            assert!(matches!(
                engine.render_frame(first).unwrap(),
                FrameOutcome::Rendered(_)
            ));
            assert_eq!(engine.submissions(), submissions + 1);

            // Once ticking, the clock advances again.
            now += period;
            assert_eq!(
                timing.next_wake(true, false, Some(period), now),
                Wake::Deadline(now + period)
            );
            now += period;
            timing.deadline_reached(true, now);
            assert_eq!(
                timing.next_wake(true, false, Some(period), now),
                Wake::Redraw
            );
            scene_time = timing.begin_tick(true, now).unwrap();
            assert_eq!(scene_time, first + 2 * period);
            assert_eq!(
                engine.render_frame(scene_time).unwrap(),
                FrameOutcome::Skipped(SkipReason::Idle)
            );
            assert_eq!(engine.submissions(), submissions + 1);
        }

        // A settled visible on-demand scene sleeps until input dirties it.
        assert_eq!(
            timing.next_wake(true, engine.needs_frame(), None, now),
            Wake::Wait
        );
        let submissions = engine.submissions();
        engine.scene_mut().mark_changed();
        now += Duration::from_secs(30);
        assert_eq!(
            timing.next_wake(true, engine.needs_frame(), None, now),
            Wake::Redraw
        );
        let input_frame = timing.begin_tick(true, now).expect("input redraw");
        assert_eq!(input_frame, scene_time);
        assert!(matches!(
            engine.render_frame(input_frame).unwrap(),
            FrameOutcome::Rendered(_)
        ));
        assert_eq!(engine.submissions(), submissions + 1);
        assert_eq!(
            timing.next_wake(true, engine.needs_frame(), None, now),
            Wake::Wait
        );
    }

    #[test]
    fn info_defaults_are_on_demand() {
        let info = ExampleInfo::new("x", "y");
        assert_eq!(info.mode, RenderMode::OnDemand);
        assert_eq!(info.tick_hz, None);
        let setup = Setup {
            options: &Options::default(),
            width: 200,
            height: 100,
        };
        assert_eq!(setup.aspect(), 2.0);
    }
}
