//! The [`Example`] trait and the shared winit runner.

use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use engine_core::glam::Vec2;
use engine_core::{OrbitController, RenderMode, Viewport};
use engine_render::{
    Engine, EngineConfig, FrameHooks, FrameOutcome, GpuConfig, RenderError, Scene,
};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, StartCause, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key as WinitKey, NamedKey};
use winit::window::{Window, WindowId};

use crate::args::Options;
use crate::headless::{self, IdleCheck, IdleStep};
use crate::input::{OrbitInput, PointerButton};
use crate::stats::{RunStats, StatsOverlay};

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
    /// If set, the runner ticks the engine at this rate even when no frame
    /// is needed (so idle ticks show up in the scheduler statistics).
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

    /// Called on every tick before `Engine::render_frame`, with the time
    /// since start in seconds. On-demand examples must not mutate the scene
    /// here unless something really changed.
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

/// How long `--frames` may go without presenting before giving up.
const STALL_TIMEOUT: Duration = Duration::from_secs(15);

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
    start: Instant,
    stats: RunStats,
    idle_check: Option<IdleCheck>,
    next_tick: Option<Instant>,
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
            start: Instant::now(),
            stats: RunStats::default(),
            idle_check,
            next_tick: None,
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
        window.request_redraw();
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

    fn tick(&mut self, event_loop: &ActiveEventLoop) {
        let scripted_frames = self.options.frames.is_some() && self.idle_check.is_none();
        let Some(run) = self.running.as_mut() else {
            return;
        };
        let now = self.start.elapsed();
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
                if let Err(e) = run.engine.recover_device() {
                    self.fail(event_loop, format!("device recovery failed: {e}"));
                }
                return;
            }
            Err(RenderError::SurfaceLost) => {
                eprintln!("[{}] surface lost, recreating it", self.info.name);
                let surface = run.engine.context().create_surface(Arc::clone(&run.window));
                let replaced = surface
                    .map_err(RenderError::from)
                    .and_then(|s| run.engine.replace_surface(s));
                if let Err(e) = replaced {
                    self.fail(event_loop, format!("surface recreation failed: {e}"));
                }
                return;
            }
            Err(e) => {
                eprintln!("[{}] frame error: {e}", self.info.name);
                return;
            }
        };
        for error in run.engine.take_errors() {
            eprintln!("[{}] {error}", self.info.name);
        }
        if let FrameOutcome::Rendered(stats) = outcome {
            self.stats.record(cpu, stats);
            self.last_progress = Instant::now();
        }
        if let Some(overlay) = run.overlay.as_mut() {
            overlay.tick(self.info.name, &run.engine);
        }
        if let Some(check) = self.idle_check.as_mut() {
            match check.after_tick(&run.engine, &outcome) {
                IdleStep::Continue => {}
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
            } else if self.last_progress.elapsed() > STALL_TIMEOUT {
                let message = format!(
                    "no frame presented for {}s ({} of {frames} frames)",
                    STALL_TIMEOUT.as_secs(),
                    self.stats.frames()
                );
                self.fail(event_loop, message);
            }
        }
    }

    fn resize(&mut self) {
        if let Some(run) = self.running.as_mut() {
            let size = run.window.inner_size();
            if let Err(e) = run.engine.resize(size.width, size.height) {
                eprintln!("[{}] resize failed: {e}", self.info.name);
            }
            run.window.request_redraw();
        }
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
        if let StartCause::ResumeTimeReached { .. } = cause {
            self.next_tick = None;
            if let Some(run) = &self.running {
                run.window.request_redraw();
            }
        }
    }

    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.running.is_some() {
            return;
        }
        match self.create(event_loop) {
            Ok(running) => {
                self.start = Instant::now();
                self.last_progress = Instant::now();
                self.running = Some(running);
            }
            Err(e) => self.fail(event_loop, format!("start-up failed: {e}")),
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested | WindowEvent::Destroyed => {
                self.done = true;
                event_loop.exit();
            }
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => self.resize(),
            WindowEvent::Occluded(occluded) => {
                if let Some(run) = self.running.as_mut() {
                    run.occluded = occluded;
                    if !occluded {
                        // The surface may be stale after being hidden.
                        run.engine.request_frame();
                        run.window.request_redraw();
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
                if let Some(run) = self.running.as_mut() {
                    if run
                        .example
                        .key(map_key(&event.logical_key), &mut run.engine)
                    {
                        run.window.request_redraw();
                    }
                }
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
        let scripted = self.scripted();
        let Some(run) = self.running.as_ref() else {
            return;
        };
        let (w, h) = run.engine.size();
        let visible = w > 0 && h > 0 && !run.occluded;
        if scripted || (visible && run.engine.needs_frame()) {
            run.window.request_redraw();
            event_loop.set_control_flow(ControlFlow::Wait);
            return;
        }
        let hz = self
            .info
            .tick_hz
            .or_else(|| run.overlay.as_ref().map(|_| 1));
        match hz {
            Some(hz) => {
                let period = Duration::from_secs(1) / hz.max(1);
                let next = *self
                    .next_tick
                    .get_or_insert_with(|| Instant::now() + period);
                event_loop.set_control_flow(ControlFlow::WaitUntil(next));
            }
            None => event_loop.set_control_flow(ControlFlow::Wait),
        }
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
