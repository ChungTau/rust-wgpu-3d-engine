//! [`Engine`]: the batteries-included owner of a device, renderer, scene,
//! upload queue and frame scheduler.

use std::time::Duration;

use engine_core::{FrameDecision, FramePacing, FrameScheduler, ImageData, RenderMode};

use crate::context::{GpuConfig, GpuContext};
use crate::error::RenderError;
use crate::hooks::{FrameHooks, NoHooks};
use crate::offscreen::OffscreenTarget;
use crate::renderer::{FrameStats, RenderSettings, Renderer};
use crate::scene::Scene;
use crate::surface::{AcquireOutcome, RenderSurface, SurfaceConfig};
use crate::target::FrameTarget;
use crate::upload::UploadQueue;

/// Engine configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineConfig {
    /// Renderer settings (the sample count is clamped to what the adapter
    /// supports for the target formats).
    pub render: RenderSettings,
    /// Continuous or on-demand rendering.
    pub mode: RenderMode,
    /// Frame rate cap.
    pub pacing: FramePacing,
    /// Size of the internal offscreen target of a headless engine.
    pub headless_size: (u32, u32),
    /// Format of offscreen targets created by the engine.
    pub headless_format: wgpu::TextureFormat,
    /// Surface options (surface engines only).
    pub surface: SurfaceConfig,
}

impl Default for EngineConfig {
    /// Default render settings, on-demand, unpaced, 640×480 `Rgba8UnormSrgb`
    /// headless target.
    fn default() -> Self {
        Self {
            render: RenderSettings::default(),
            mode: RenderMode::OnDemand,
            pacing: FramePacing::Unlimited,
            headless_size: (640, 480),
            headless_format: wgpu::TextureFormat::Rgba8UnormSrgb,
            surface: SurfaceConfig::default(),
        }
    }
}

/// Why [`Engine::render_frame`] did not render.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SkipReason {
    /// On-demand mode and nothing changed.
    Idle,
    /// Rendering is paused.
    Paused,
    /// Too soon for the frame-rate cap.
    Paced,
    /// The surface has no texture to offer right now (timeout, occluded,
    /// outdated); the frame request is kept.
    SurfaceUnavailable,
    /// The target has zero size.
    ZeroSize,
}

/// The result of [`Engine::render_frame`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameOutcome {
    /// A frame was submitted (and presented, with a surface).
    Rendered(FrameStats),
    /// Nothing was submitted.
    Skipped(SkipReason),
}

/// Owns a [`GpuContext`], [`Renderer`], [`Scene`], [`UploadQueue`] and
/// [`FrameScheduler`], plus a [`RenderSurface`] or an internal offscreen
/// target.
///
/// Scene changes (anything that bumps [`Scene::revision`]) request a frame
/// automatically, so in [`RenderMode::OnDemand`] an unchanged scene costs
/// nothing: [`Engine::render_frame`] returns
/// `Skipped(SkipReason::Idle)` without touching the GPU.
pub struct Engine {
    context: GpuContext,
    renderer: Renderer,
    scene: Scene,
    uploads: UploadQueue,
    scheduler: FrameScheduler,
    surface: Option<RenderSurface>,
    headless: Option<OffscreenTarget>,
    hooks: Box<dyn FrameHooks>,
    config: EngineConfig,
    submissions: u64,
    rendered_revision: Option<u64>,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("config", &self.config)
            .field("submissions", &self.submissions)
            .field("renderer", &self.renderer)
            .finish_non_exhaustive()
    }
}

impl Engine {
    /// Creates an engine that renders into an internal offscreen target of
    /// `config.headless_size`.
    pub fn new_headless(gpu: &GpuConfig, config: EngineConfig) -> Result<Self, RenderError> {
        let context = GpuContext::new_headless(gpu)?;
        Self::from_context(context, None, config.headless_size, config)
    }

    /// Creates an engine presenting to a window (any type implementing the
    /// raw-window-handle traits) of `size` pixels.
    pub fn with_surface(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        size: (u32, u32),
        gpu: &GpuConfig,
        config: EngineConfig,
    ) -> Result<Self, RenderError> {
        let (context, surface) = GpuContext::with_surface_target(target, gpu)?;
        Self::from_context(context, Some(surface), size, config)
    }

    /// Creates an engine from an existing context and, optionally, a
    /// surface created on its instance (e.g. with
    /// [`GpuContext::with_unsafe_surface_target`]). Without a surface,
    /// `size` is the size of the internal offscreen target.
    pub fn from_context(
        context: GpuContext,
        surface: Option<wgpu::Surface<'static>>,
        size: (u32, u32),
        config: EngineConfig,
    ) -> Result<Self, RenderError> {
        let surface = surface
            .map(|s| RenderSurface::new(s, &context, size.0, size.1, &config.surface))
            .transpose()?;
        let headless = match surface {
            Some(_) => None,
            None => Some(OffscreenTarget::new(
                context.device(),
                size.0,
                size.1,
                config.headless_format,
            )?),
        };
        let mut scheduler = FrameScheduler::new(config.mode);
        scheduler.set_pacing(config.pacing);
        let renderer = Renderer::new(context.device(), config.render);
        let mut engine = Self {
            context,
            renderer,
            scene: Scene::new(),
            uploads: UploadQueue::new(),
            scheduler,
            surface,
            headless,
            hooks: Box::new(NoHooks),
            config,
            submissions: 0,
            rendered_revision: None,
        };
        engine.apply_sample_count();
        Ok(engine)
    }

    /// Clamps the requested sample count to what the adapter supports for
    /// the current colour and depth formats.
    fn apply_sample_count(&mut self) {
        let color = self.color_format();
        let mut settings = self.config.render;
        let mut formats = vec![color];
        formats.extend(settings.depth_format);
        settings.sample_count = self
            .context
            .clamp_sample_count(settings.sample_count, &formats);
        self.renderer.set_settings(settings);
    }

    fn color_format(&self) -> wgpu::TextureFormat {
        match &self.surface {
            Some(s) => s.format(),
            None => self.config.headless_format,
        }
    }

    /// The scene.
    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    /// The scene, for modification. Changes request a frame.
    pub fn scene_mut(&mut self) -> &mut Scene {
        &mut self.scene
    }

    /// The renderer.
    pub fn renderer(&self) -> &Renderer {
        &self.renderer
    }

    /// The renderer, for modification.
    pub fn renderer_mut(&mut self) -> &mut Renderer {
        &mut self.renderer
    }

    /// The GPU context.
    pub fn context(&self) -> &GpuContext {
        &self.context
    }

    /// The device.
    pub fn device(&self) -> &wgpu::Device {
        self.context.device()
    }

    /// The queue.
    pub fn queue(&self) -> &wgpu::Queue {
        self.context.queue()
    }

    /// The frame scheduler.
    pub fn scheduler(&self) -> &FrameScheduler {
        &self.scheduler
    }

    /// Whether the next [`Engine::render_frame`] would render (pacing
    /// aside): not paused, and continuous mode, a pending frame request or
    /// a scene changed since the last rendered frame. Event-driven hosts
    /// use this to decide whether to schedule a redraw at all.
    pub fn needs_frame(&self) -> bool {
        let scene_changed = self.rendered_revision != Some(self.scene.revision());
        !self.scheduler.is_paused() && (self.scheduler.needs_frame() || scene_changed)
    }

    /// The surface, if presenting to a window.
    pub fn surface(&self) -> Option<&RenderSurface> {
        self.surface.as_ref()
    }

    /// The internal offscreen target of a headless engine.
    pub fn headless_target(&self) -> Option<&OffscreenTarget> {
        self.headless.as_ref()
    }

    /// Number of command buffer submissions made so far (frames, offscreen
    /// renders and readbacks' copies excluded).
    pub fn submissions(&self) -> u64 {
        self.submissions
    }

    /// The current output size.
    pub fn size(&self) -> (u32, u32) {
        match (&self.surface, &self.headless) {
            (Some(s), _) => s.size(),
            (None, Some(h)) => h.size(),
            (None, None) => (0, 0),
        }
    }

    /// Resizes the surface or headless target and requests a frame.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), RenderError> {
        if let Some(surface) = &mut self.surface {
            surface.resize(self.context.device(), width, height);
        } else if let Some(target) = &mut self.headless {
            if width > 0 && height > 0 {
                target.resize(self.context.device(), width, height)?;
            }
        }
        self.scheduler.request_frame();
        Ok(())
    }

    /// Switches between continuous and on-demand rendering.
    pub fn set_render_mode(&mut self, mode: RenderMode) {
        self.config.mode = mode;
        self.scheduler.set_mode(mode);
    }

    /// Sets the frame-rate cap.
    pub fn set_pacing(&mut self, pacing: FramePacing) {
        self.config.pacing = pacing;
        self.scheduler.set_pacing(pacing);
    }

    /// Requests a frame (for changes the scene cannot see, e.g. hook
    /// state).
    pub fn request_frame(&mut self) {
        self.scheduler.request_frame();
    }

    /// Pauses rendering (e.g. when the app is backgrounded).
    pub fn pause(&mut self) {
        self.scheduler.pause();
    }

    /// Resumes rendering and requests a frame.
    pub fn resume(&mut self) {
        self.scheduler.resume();
        self.scheduler.request_frame();
    }

    /// Installs frame hooks (replacing the previous ones) and requests a
    /// frame.
    pub fn set_hooks(&mut self, hooks: Box<dyn FrameHooks>) {
        self.hooks = hooks;
        self.scheduler.request_frame();
    }

    /// Renders a frame if the scheduler allows it; `now` is a monotonic
    /// time (also exposed to shaders as the frame time).
    ///
    /// Errors: [`RenderError::DeviceLost`] (call
    /// [`Engine::recover_device`]), [`RenderError::SurfaceLost`] (call
    /// [`Engine::replace_surface`]), or an encoding error. After an error
    /// the frame request is kept.
    pub fn render_frame(&mut self, now: Duration) -> Result<FrameOutcome, RenderError> {
        if self.context.is_device_lost() {
            return Err(RenderError::DeviceLost);
        }
        if self.rendered_revision != Some(self.scene.revision()) {
            self.scheduler.request_frame();
        }
        match self.scheduler.should_render(now) {
            FrameDecision::Render => {}
            FrameDecision::SkipIdle => return Ok(FrameOutcome::Skipped(SkipReason::Idle)),
            FrameDecision::SkipPaused => return Ok(FrameOutcome::Skipped(SkipReason::Paused)),
            FrameDecision::SkipPaced => return Ok(FrameOutcome::Skipped(SkipReason::Paced)),
        }
        let (width, height) = self.size();
        if width == 0 || height == 0 {
            self.scheduler.frame_skipped();
            return Ok(FrameOutcome::Skipped(SkipReason::ZeroSize));
        }
        self.renderer.set_time(now.as_secs_f64());
        let result = self.render_scheduled_frame();
        match result {
            Ok(FrameOutcome::Rendered(_)) => {
                self.scheduler.frame_rendered(now);
                self.rendered_revision = Some(self.scene.revision());
            }
            _ => self.scheduler.frame_skipped(),
        }
        if self.context.is_device_lost() {
            return Err(RenderError::DeviceLost);
        }
        result
    }

    fn render_scheduled_frame(&mut self) -> Result<FrameOutcome, RenderError> {
        let device = self.context.device();
        let queue = self.context.queue();
        if let Some(surface) = &mut self.surface {
            let frame = match surface.acquire(device)? {
                AcquireOutcome::Frame(frame) => frame,
                AcquireOutcome::Skip(_) => {
                    return Ok(FrameOutcome::Skipped(SkipReason::SurfaceUnavailable));
                }
            };
            let (width, height) = surface.size();
            let target = FrameTarget {
                color_view: &frame.view,
                format: surface.format(),
                width,
                height,
            };
            let encoded = match self.renderer.encode(
                device,
                &mut self.scene,
                &target,
                self.hooks.as_mut(),
                &mut self.uploads,
            ) {
                Ok(encoded) => encoded,
                Err(e) => {
                    self.uploads.discard();
                    return Err(e);
                }
            };
            self.uploads.flush(queue);
            queue.submit([encoded.commands]);
            self.submissions += 1;
            queue.present(frame.texture);
            if frame.suboptimal {
                surface.reconfigure(device);
            }
            return Ok(FrameOutcome::Rendered(encoded.stats));
        }
        let Some(target) = &self.headless else {
            return Ok(FrameOutcome::Skipped(SkipReason::ZeroSize));
        };
        let stats = Self::submit_to(
            &self.context,
            &mut self.renderer,
            &mut self.scene,
            self.hooks.as_mut(),
            &mut self.uploads,
            &target.frame_target(),
        )?;
        self.submissions += 1;
        Ok(FrameOutcome::Rendered(stats))
    }

    fn submit_to(
        context: &GpuContext,
        renderer: &mut Renderer,
        scene: &mut Scene,
        hooks: &mut dyn FrameHooks,
        uploads: &mut UploadQueue,
        target: &FrameTarget<'_>,
    ) -> Result<FrameStats, RenderError> {
        let encoded = match renderer.encode(context.device(), scene, target, hooks, uploads) {
            Ok(encoded) => encoded,
            Err(e) => {
                uploads.discard();
                return Err(e);
            }
        };
        uploads.flush(context.queue());
        context.queue().submit([encoded.commands]);
        Ok(encoded.stats)
    }

    /// Renders the scene into `target` now, regardless of the scheduler.
    pub fn render_to(&mut self, target: &OffscreenTarget) -> Result<FrameStats, RenderError> {
        if self.context.is_device_lost() {
            return Err(RenderError::DeviceLost);
        }
        let stats = Self::submit_to(
            &self.context,
            &mut self.renderer,
            &mut self.scene,
            self.hooks.as_mut(),
            &mut self.uploads,
            &target.frame_target(),
        )?;
        self.submissions += 1;
        Ok(stats)
    }

    /// Renders the scene into a new `width`×`height` image (format
    /// `EngineConfig::headless_format`) and reads it back.
    pub fn render_to_image(&mut self, width: u32, height: u32) -> Result<ImageData, RenderError> {
        let target = OffscreenTarget::new(
            self.context.device(),
            width,
            height,
            self.config.headless_format,
        )?;
        self.render_to(&target)?;
        target.read_pixels(self.context.device(), self.context.queue())
    }

    /// Reads back the internal offscreen target of a headless engine (the
    /// last frame rendered by [`Engine::render_frame`]).
    pub fn read_headless_pixels(&self) -> Result<ImageData, RenderError> {
        let target = self
            .headless
            .as_ref()
            .ok_or_else(|| RenderError::Readback("engine presents to a surface".to_owned()))?;
        target.read_pixels(self.context.device(), self.context.queue())
    }

    /// Replaces the presentation surface (after
    /// [`RenderError::SurfaceLost`], or when the native view changes).
    /// Create the surface with [`GpuContext::create_surface`].
    pub fn replace_surface(&mut self, surface: wgpu::Surface<'static>) -> Result<(), RenderError> {
        let options = self.config.surface.clone();
        match &mut self.surface {
            Some(existing) => existing.replace(surface, &self.context, &options)?,
            None => {
                let size = self.size();
                self.surface = Some(RenderSurface::new(
                    surface,
                    &self.context,
                    size.0,
                    size.1,
                    &options,
                )?);
                self.headless = None;
            }
        }
        self.apply_sample_count();
        self.scheduler.request_frame();
        Ok(())
    }

    /// Rebuilds the device after loss: requests a new adapter and device
    /// from the same instance, drops every GPU object of the renderer
    /// (re-created from the scene's CPU copies on the next frame),
    /// reconfigures the surface and requests a frame. GPU objects owned by
    /// hooks must be re-created by the application.
    pub fn recover_device(&mut self) -> Result<(), RenderError> {
        self.context
            .recreate_device(self.surface.as_ref().map(RenderSurface::surface))?;
        self.renderer.invalidate_device();
        self.uploads.discard();
        if let Some(surface) = &mut self.surface {
            let (width, height) = surface.size();
            surface.resize(self.context.device(), width, height);
        }
        if let Some(target) = &self.headless {
            let (width, height) = target.size();
            self.headless = Some(OffscreenTarget::new(
                self.context.device(),
                width,
                height,
                self.config.headless_format,
            )?);
        }
        self.apply_sample_count();
        self.rendered_revision = None;
        self.scheduler.request_frame();
        Ok(())
    }

    /// Takes the renderer's recorded errors plus the device's uncaptured
    /// errors (as [`RenderError::Validation`]).
    pub fn take_errors(&mut self) -> Vec<RenderError> {
        let mut errors = self.renderer.take_errors();
        errors.extend(
            self.context
                .errors()
                .take()
                .into_iter()
                .map(RenderError::Validation),
        );
        errors
    }
}
