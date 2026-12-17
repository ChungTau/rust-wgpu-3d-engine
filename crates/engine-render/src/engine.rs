//! [`Engine`]: the batteries-included owner of a device, renderer, scene,
//! upload queue and frame scheduler.

use std::any::Any;
use std::time::{Duration, Instant};

use engine_core::{FrameDecision, FramePacing, FrameScheduler, ImageData, RenderMode};

use crate::context::{GpuConfig, GpuContext};
use crate::error::RenderError;
use crate::ext;
use crate::hooks::{FrameHooks, NoHooks};
use crate::offscreen::{OffscreenTarget, PixelReadback};
use crate::renderer::{EffectiveFeatures, RenderSettings, RenderStats, Renderer};
use crate::scene::Scene;
use crate::surface::{AcquireOutcome, RenderSurface, SurfaceConfig};
use crate::target::FrameTarget;
use crate::timing::GpuTimer;
use crate::upload::UploadQueue;

/// Engine configuration. Read it back with [`Engine::config`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineConfig {
    /// Requested renderer settings. The engine clamps the sample count to
    /// what the device supports for its target formats; the count in use
    /// is [`Engine::sample_count`], while this field keeps the request.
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
    /// Measures the GPU time of each frame's main pass, reported in
    /// [`RenderStats::gpu_main_pass_time`] a few frames late. Needs a device
    /// with [`wgpu::Features::TIMESTAMP_QUERY`]
    /// ([`GpuConfig::timestamp_queries`](crate::GpuConfig::timestamp_queries));
    /// without it nothing is measured. Costs two timestamp writes, a resolve
    /// and a 16-byte copy per frame, and a buffer mapping after each submit.
    /// Off by default.
    pub gpu_timing: bool,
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
            gpu_timing: false,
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
    Rendered(RenderStats),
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
///
/// # Scene time
///
/// The engine has a current *scene time* in seconds ([`Engine::time`]),
/// exposed to shaders as the frame time (`FrameGlobals::params.x`) and to
/// hooks as [`FrameContext::time_seconds`](crate::FrameContext). It starts
/// at 0. [`Engine::render_frame`] sets it from its `now` argument when it
/// renders (not on skipped ticks); [`Engine::set_time`] sets it
/// explicitly. Every rendering call
/// ([`Engine::render_frame`], [`Engine::render_to`],
/// [`Engine::render_to_image`]) renders at the current scene time, so a
/// headless render is reproducible: set the time, then render.
///
/// # Headless submissions
///
/// Without a surface nothing presents frames and so nothing drives wgpu's
/// reclamation of finished submissions. After every headless submission
/// the engine therefore polls the device once without blocking;
/// [`Engine::maintain`] does the same on request.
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
    rendered_revision: Option<(u64, u64)>,
    /// Scene time in seconds.
    time: f64,
    /// The target [`Engine::render_to_image`] renders into, kept for reuse.
    image_target: Option<OffscreenTarget>,
    /// With [`EngineConfig::gpu_timing`] on a device that can.
    timer: Option<GpuTimer>,
    /// Successful [`Engine::recover_device`] calls.
    device_generation: u64,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("config", &self.config)
            .field("submissions", &self.submissions)
            .field("device_generation", &self.device_generation)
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
        let timer = config
            .gpu_timing
            .then(|| GpuTimer::new(context.device(), context.queue()))
            .flatten();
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
            time: 0.0,
            image_target: None,
            timer,
            device_generation: 0,
        };
        engine.apply_sample_count();
        Ok(engine)
    }

    /// Clamps the requested sample count to what the adapter supports for
    /// the main pass's colour format (the hooks' intermediate format, the
    /// HDR format while tone mapping is on, or
    /// the output format) and depth format, and resolves it on the device,
    /// so [`Engine::sample_count`] is known before the first frame.
    fn apply_sample_count(&mut self) {
        let color = self
            .renderer
            .main_pass_format(self.hooks.intermediate_format(), self.color_format());
        let mut settings = self.config.render;
        let mut formats = vec![color];
        formats.extend(settings.depth_format);
        settings.sample_count = self
            .context
            .clamp_sample_count(settings.sample_count, &formats);
        self.renderer.set_settings(settings);
        self.renderer
            .resolve_sample_count(self.context.device(), color);
    }

    fn color_format(&self) -> wgpu::TextureFormat {
        match &self.surface {
            Some(s) => s.format(),
            None => self.config.headless_format,
        }
    }

    /// The configuration the engine was created with, as changed since by
    /// [`Engine::set_render_mode`] and [`Engine::set_pacing`]. Its
    /// `render.sample_count` is the *requested* count; see
    /// [`Engine::sample_count`] for the one in use.
    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// The render mode (continuous or on-demand).
    pub fn render_mode(&self) -> RenderMode {
        self.config.mode
    }

    /// The MSAA sample count frames are rendered with: the requested count
    /// clamped to what the device supports for the target's formats.
    /// Known from creation on, before any frame (never 0); it can change
    /// with the surface ([`Engine::replace_surface`]), the hooks'
    /// intermediate format ([`Engine::set_hooks`]) or the device
    /// ([`Engine::recover_device`]).
    pub fn sample_count(&self) -> u32 {
        self.renderer
            .sample_count()
            .unwrap_or_else(|| self.renderer.settings().sample_count.max(1))
    }

    /// What the last rendered frame ran: each optional feature's status
    /// (in effect, or why not although requested) and the MSAA sample count
    /// requested and in use; see [`Renderer::effective_features`]. `None`
    /// until a frame was rendered, and again after new settings, new hooks
    /// ([`Engine::set_hooks`], [`Engine::take_hooks`]) or a device recovery
    /// until the next frame.
    ///
    /// The requested sample count is the engine's request
    /// ([`EngineConfig::render`]), before the engine clamped it to what the
    /// device supports ([`Engine::sample_count`]), so
    /// [`EffectiveFeatures::sample_count_lowered`] tells whether the frame
    /// has fewer samples than asked for. Settings given to the renderer
    /// directly ([`Engine::renderer_mut`]) are reported as the renderer saw
    /// them.
    pub fn effective_features(&self) -> Option<EffectiveFeatures> {
        let mut features = self.renderer.effective_features()?;
        // The renderer was given the clamped request: report the engine's.
        let mut request = self.config.render;
        request.sample_count = self.renderer.settings().sample_count;
        if request == self.renderer.settings() {
            features.requested_sample_count = self.config.render.sample_count;
        }
        Some(features)
    }

    /// The current scene time in seconds (see [Scene time](Engine#scene-time)).
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Sets the scene time in seconds used by the next rendering call (see
    /// [Scene time](Engine#scene-time)). It does not request a frame: in
    /// [`RenderMode::OnDemand`] call [`Engine::request_frame`] if
    /// time-dependent shaders should show the new time. The next
    /// [`Engine::render_frame`] replaces it with its own `now`.
    pub fn set_time(&mut self, seconds: f64) {
        self.time = seconds;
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

    /// The device as a restricted [`ext::Gpu`], of the device generation
    /// the installed hooks get ([`Renderer::device_generation`]): resources
    /// made with it before a frame (for example by code that sets up hooks)
    /// are accepted by the hooks' [`ext::Recorder`] and [`ext::Staging`]
    /// until [`Engine::recover_device`].
    pub fn gpu(&self) -> ext::Gpu<'_> {
        ext::Gpu::new(self.context.device(), self.renderer.device_generation())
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
        let scene_changed = self.rendered_revision != Some(self.scene_stamp());
        !self.scheduler.is_paused() && (self.scheduler.needs_frame() || scene_changed)
    }

    /// `(scene id, revision)`: what [`Engine::render_frame`] compares to
    /// know whether the scene changed, also when it was replaced by another.
    fn scene_stamp(&self) -> (u64, u64) {
        (self.scene.id(), self.scene.revision())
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
    /// frame. They stay reachable through [`Engine::hooks`] and
    /// [`Engine::hooks_mut`].
    pub fn set_hooks(&mut self, hooks: Box<dyn FrameHooks>) {
        self.hooks = hooks;
        self.renderer.forget_effective_features();
        self.apply_sample_count();
        self.scheduler.request_frame();
    }

    /// The installed hooks, if they are a `T`.
    pub fn hooks<T: FrameHooks>(&self) -> Option<&T> {
        let hooks: &dyn Any = &*self.hooks;
        hooks.downcast_ref::<T>()
    }

    /// The installed hooks, for modification, if they are a `T`.
    ///
    /// Hook state is invisible to the scene's revision, so this requests a
    /// frame (whenever it returns `Some`): in [`RenderMode::OnDemand`] a
    /// change made through it is shown by the next [`Engine::render_frame`]
    /// without a separate [`Engine::request_frame`].
    pub fn hooks_mut<T: FrameHooks>(&mut self) -> Option<&mut T> {
        let hooks: &mut dyn Any = &mut *self.hooks;
        let hooks = hooks.downcast_mut::<T>()?;
        self.scheduler.request_frame();
        Some(hooks)
    }

    /// Removes the installed hooks and returns them, leaving [`NoHooks`]
    /// (requests a frame). The returned box can be downcast with
    /// `Box<dyn Any>` upcasting.
    pub fn take_hooks(&mut self) -> Box<dyn FrameHooks> {
        let hooks = std::mem::replace(&mut self.hooks, Box::new(NoHooks));
        self.renderer.forget_effective_features();
        self.apply_sample_count();
        self.scheduler.request_frame();
        hooks
    }

    /// Renders a frame if the scheduler allows it. `now` is a monotonic
    /// time used for pacing; when the scheduler lets the frame render it
    /// also becomes the scene time ([`Engine::time`]). A skipped tick
    /// leaves the scene time alone, which keeps idle ticks as cheap as
    /// before.
    ///
    /// Errors: [`RenderError::DeviceLost`] (call
    /// [`Engine::recover_device`]), [`RenderError::SurfaceLost`] (call
    /// [`Engine::replace_surface`]), or an encoding error. After an error
    /// the frame request is kept.
    pub fn render_frame(&mut self, now: Duration) -> Result<FrameOutcome, RenderError> {
        if self.context.is_device_lost() {
            return Err(RenderError::DeviceLost);
        }
        if self.rendered_revision != Some(self.scene_stamp()) {
            self.scheduler.request_frame();
        }
        match self.scheduler.should_render(now) {
            FrameDecision::Render => self.time = now.as_secs_f64(),
            FrameDecision::SkipIdle => return Ok(FrameOutcome::Skipped(SkipReason::Idle)),
            FrameDecision::SkipPaused => return Ok(FrameOutcome::Skipped(SkipReason::Paused)),
            FrameDecision::SkipPaced => return Ok(FrameOutcome::Skipped(SkipReason::Paced)),
        }
        let (width, height) = self.size();
        if width == 0 || height == 0 {
            self.scheduler.frame_skipped();
            return Ok(FrameOutcome::Skipped(SkipReason::ZeroSize));
        }
        let result = self.render_scheduled_frame();
        match result {
            Ok(FrameOutcome::Rendered(_)) => {
                self.scheduler.frame_rendered(now);
                self.rendered_revision = Some(self.scene_stamp());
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
            self.renderer.set_time(self.time);
            let timing = self
                .timer
                .as_mut()
                .map(|timer| timer.before_encode(device, &mut self.renderer));
            let encoded = match self.renderer.encode_frame(
                device,
                &mut self.scene,
                &target,
                self.hooks.as_mut(),
                &mut self.uploads,
            ) {
                Ok(encoded) => encoded,
                Err(e) => {
                    self.uploads.discard();
                    if let (Some(timer), Some(timing)) = (&mut self.timer, timing) {
                        timer.abandoned(timing);
                    }
                    return Err(e);
                }
            };
            let started = Instant::now();
            self.uploads.flush(queue);
            let mut timing = timing;
            let resolve = timing.as_mut().and_then(|timing| timing.resolve.take());
            queue.submit(resolve.into_iter().chain(encoded.commands));
            let mut stats = encoded.stats;
            stats.submit_time = started.elapsed();
            if let (Some(timer), Some(timing)) = (&mut self.timer, timing) {
                timer.submitted(queue, &timing);
                stats.gpu_main_pass_time = timer.latest();
            }
            self.submissions += 1;
            queue.present(frame.texture);
            if frame.suboptimal {
                surface.reconfigure(device);
            }
            return Ok(FrameOutcome::Rendered(stats));
        }
        let Some(target) = &self.headless else {
            return Ok(FrameOutcome::Skipped(SkipReason::ZeroSize));
        };
        let stats = Self::submit_headless(
            &self.context,
            &mut self.renderer,
            &mut self.scene,
            self.hooks.as_mut(),
            &mut self.uploads,
            &target.frame_target(),
            self.time,
            self.timer.as_mut(),
        )?;
        self.submissions += 1;
        Ok(FrameOutcome::Rendered(stats))
    }

    /// Encodes at scene time `time`, flushes, submits and polls once
    /// without blocking. With `timer`, the frame's main pass is timed.
    #[allow(clippy::too_many_arguments)]
    fn submit_headless(
        context: &GpuContext,
        renderer: &mut Renderer,
        scene: &mut Scene,
        hooks: &mut dyn FrameHooks,
        uploads: &mut UploadQueue,
        target: &FrameTarget<'_>,
        time: f64,
        mut timer: Option<&mut GpuTimer>,
    ) -> Result<RenderStats, RenderError> {
        renderer.set_time(time);
        let mut timing = timer
            .as_deref_mut()
            .map(|timer| timer.before_encode(context.device(), renderer));
        let encoded = match renderer.encode_frame(context.device(), scene, target, hooks, uploads) {
            Ok(encoded) => encoded,
            Err(e) => {
                uploads.discard();
                if let (Some(timer), Some(timing)) = (timer, timing) {
                    timer.abandoned(timing);
                }
                return Err(e);
            }
        };
        let started = Instant::now();
        uploads.flush(context.queue());
        let resolve = timing.as_mut().and_then(|timing| timing.resolve.take());
        context
            .queue()
            .submit(resolve.into_iter().chain(encoded.commands));
        let mut stats = encoded.stats;
        stats.submit_time = started.elapsed();
        if let (Some(timer), Some(timing)) = (timer, timing) {
            timer.submitted(context.queue(), &timing);
            stats.gpu_main_pass_time = timer.latest();
        }
        // Lets wgpu reclaim finished submissions; nothing else would
        // without a surface. A failed poll shows up as device loss.
        let _ = context.device().poll(wgpu::PollType::Poll);
        Ok(stats)
    }

    /// Renders the scene into `target` now, at the current scene time
    /// ([`Engine::time`]), regardless of the scheduler.
    pub fn render_to(&mut self, target: &OffscreenTarget) -> Result<RenderStats, RenderError> {
        if self.context.is_device_lost() {
            return Err(RenderError::DeviceLost);
        }
        let stats = Self::submit_headless(
            &self.context,
            &mut self.renderer,
            &mut self.scene,
            self.hooks.as_mut(),
            &mut self.uploads,
            &target.frame_target(),
            self.time,
            self.timer.as_mut(),
        )?;
        self.submissions += 1;
        Ok(stats)
    }

    /// Renders the scene now, at the current scene time ([`Engine::time`]),
    /// into a `width`×`height` image of format
    /// `EngineConfig::headless_format`, and reads it back (blocking).
    ///
    /// The offscreen target is kept and reused by later calls of the same
    /// size ([`Engine::image_target`]); a different size replaces it. Free
    /// it with [`Engine::release_image_target`] (also done by
    /// [`Engine::trim`] and [`Engine::recover_device`]).
    pub fn render_to_image(&mut self, width: u32, height: u32) -> Result<ImageData, RenderError> {
        self.begin_render_to_image(width, height)?
            .wait_without_deadline(self.context.device())
    }

    /// Renders at the current scene time, submits the readback copy, and
    /// returns without waiting for it. Reuses the same target as
    /// [`Engine::render_to_image`].
    pub fn begin_render_to_image(
        &mut self,
        width: u32,
        height: u32,
    ) -> Result<PixelReadback, RenderError> {
        if self.context.is_device_lost() {
            return Err(RenderError::DeviceLost);
        }
        let format = self.config.headless_format;
        let reusable = self
            .image_target
            .as_ref()
            .is_some_and(|t| t.size() == (width, height) && t.format() == format);
        if !reusable {
            // Free the old target before allocating the new one.
            self.image_target = None;
            self.image_target = Some(OffscreenTarget::new(
                self.context.device(),
                width,
                height,
                format,
            )?);
        }
        let Some(target) = &self.image_target else {
            return Err(RenderError::InvalidTarget("no image target".to_owned()));
        };
        Self::submit_headless(
            &self.context,
            &mut self.renderer,
            &mut self.scene,
            self.hooks.as_mut(),
            &mut self.uploads,
            &target.frame_target(),
            self.time,
            self.timer.as_mut(),
        )?;
        self.submissions += 1;
        target.begin_read_pixels(self.context.device(), self.context.queue())
    }

    /// Polls an image readback without waiting for the GPU.
    /// Returns `Ok(None)` while the ticket is pending.
    pub fn poll_readback(
        &self,
        readback: &mut PixelReadback,
    ) -> Result<Option<ImageData>, RenderError> {
        readback.poll(self.context.device())
    }

    /// The offscreen target kept by [`Engine::render_to_image`] and
    /// [`Engine::begin_render_to_image`], if any.
    pub fn image_target(&self) -> Option<&OffscreenTarget> {
        self.image_target.as_ref()
    }

    /// Frees the offscreen target kept by [`Engine::render_to_image`]; the
    /// next call allocates a new one.
    pub fn release_image_target(&mut self) {
        self.image_target = None;
    }

    /// Drops what is rebuilt on demand: the renderer's caches
    /// ([`Renderer::trim`]) and the [`Engine::render_to_image`] target.
    /// Call on memory pressure.
    pub fn trim(&mut self) {
        self.renderer.trim();
        self.image_target = None;
    }

    /// Polls the device once without blocking, letting wgpu finish its
    /// bookkeeping for completed submissions (freeing their resources and
    /// running their callbacks). Headless rendering calls already do this
    /// after each submission; call it when the engine sits idle with work
    /// in flight, or after submitting work of your own through
    /// [`Engine::queue`]. Returns whether no submission is still in flight.
    pub fn maintain(&self) -> Result<bool, RenderError> {
        self.context
            .device()
            .poll(wgpu::PollType::Poll)
            .map(|status| status.is_queue_empty())
            .map_err(|e| RenderError::Validation(e.to_string()))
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
    /// reconfigures the surface, requests a frame and, once it succeeded,
    /// increments [`Engine::device_generation`].
    ///
    /// The GPU objects the application made on the old device are its own
    /// to re-create: those of its hooks (their [`ext`] handles are refused
    /// from now on, [`RenderError::Extension`], rather than reaching the new
    /// device), and every
    /// [`RawBindGroup`](crate::RawBindGroup) in the scene (replace it with
    /// [`Scene::set_material`]; until then the scene keeps the old device's
    /// objects alive). A frame that draws such a material fails validation
    /// ([`RenderError::Validation`], nothing submitted); the material is
    /// then reported and skipped until it changes, and the next frames draw
    /// the rest (see [`Renderer::encode`]).
    pub fn recover_device(&mut self) -> Result<(), RenderError> {
        self.context
            .recreate_device(self.surface.as_ref().map(RenderSurface::surface))?;
        self.renderer.invalidate_device();
        self.uploads.discard();
        self.image_target = None;
        self.timer = self
            .config
            .gpu_timing
            .then(|| GpuTimer::new(self.context.device(), self.context.queue()))
            .flatten();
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
        self.device_generation += 1;
        Ok(())
    }

    /// How many times [`Engine::recover_device`] has rebuilt the device: 0
    /// for the device the engine was created with. GPU objects the
    /// application made (raw bind groups, hook resources) belong to the
    /// generation they were made in; compare it to know when to re-create
    /// them. (Hooks compare [`ext::Gpu::generation`] instead: a
    /// process-unique value that also changes with the device.)
    pub fn device_generation(&self) -> u64 {
        self.device_generation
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
