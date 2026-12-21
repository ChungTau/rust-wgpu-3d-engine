//! [`Engine`]: the batteries-included owner of a device, renderer, scene,
//! upload queue and frame scheduler.

use std::any::Any;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use engine_core::{FrameDecision, FramePacing, FrameScheduler, ImageData, RenderMode};

use crate::context::{GpuConfig, GpuContext, GpuErrors};
use crate::error::RenderError;
use crate::ext;
use crate::hooks::{FrameHooks, NoHooks};
use crate::offscreen::{OffscreenTarget, PixelReadback, ReadbackCopy};
use crate::renderer::{EffectiveFeatures, RenderSettings, RenderStats, Renderer};
use crate::scene::Scene;
use crate::streaming::session::{CompletionToken, FrameUses, Retirement, SessionError};
use crate::surface::{AcquireOutcome, RenderSurface, SurfaceConfig};
use crate::target::FrameTarget;
use crate::timing::GpuTimer;
use crate::upload::UploadQueue;
use crate::visibility::{FrameObserver, HistoryReset, VisibilityMode};
use crate::{ProfileFrameStage, RenderDiagnostics};

mod cluster;
mod mobile;
mod streaming;
#[cfg(test)]
mod visibility;
use streaming::{StreamHost, native_submission_evidence, stream_render_error};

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
    /// Too soon for the frame-rate cap, or a streamed frame slot is still in use.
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
/// reclamation of finished submissions. After headless drawing the engine
/// polls once without blocking. For an asynchronous streamed image, the
/// readback ticket, [`Engine::maintain`] or streaming service drives completion.
pub struct Engine {
    context: GpuContext,
    renderer: Renderer,
    scene: Scene,
    uploads: UploadQueue,
    resource_peak: crate::SampledMemoryPeak,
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
    stream_host: Option<Box<StreamHost>>,
    mobile_diagnostics: Option<Box<RenderDiagnostics>>,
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

    /// Creates a headless engine with the optional cooked texture features
    /// offered by the adapter.
    pub fn new_headless_with_textures(
        gpu: &GpuConfig,
        config: EngineConfig,
        wanted: wgpu::Features,
    ) -> Result<Self, RenderError> {
        let context = GpuContext::new_headless_with_textures(gpu, wanted)?;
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

    /// Creates a surface engine with the optional cooked texture features
    /// offered by the adapter.
    pub fn with_surface_and_textures(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        size: (u32, u32),
        gpu: &GpuConfig,
        config: EngineConfig,
        wanted: wgpu::Features,
    ) -> Result<Self, RenderError> {
        let (context, surface) = GpuContext::with_surface_target_and_textures(target, gpu, wanted)?;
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
            resource_peak: crate::SampledMemoryPeak::default(),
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
            stream_host: None,
            mobile_diagnostics: None,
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

    /// Sets independent render budget limits and requests a frame.
    pub fn set_resource_budget(&mut self, budget: crate::ResourceBudget) {
        self.invalidate_profile_frame();
        self.renderer.set_resource_budget(budget);
        self.request_frame();
    }

    /// Applies resource pressure on the engine's render thread.
    pub fn relieve_resource_pressure(
        &mut self,
        pressure: crate::ResourcePressure,
    ) -> crate::ResourceRelief {
        let before = self.renderer.resource_pressure();
        let result = self
            .renderer
            .relieve_resource_pressure(&mut self.uploads, pressure);
        if self.renderer.resource_pressure() != before {
            if pressure == crate::ResourcePressure::Critical {
                self.release_image_target();
            }
            self.request_frame();
        }
        result
    }

    /// Samples logical resource usage including the engine's retained offscreen
    /// targets. The peak covers explicit calls to this method on this engine.
    pub fn sample_resource_inventory(&mut self) -> crate::ResourceInventory {
        self.renderer.refresh_resource_lifetime();
        let targets = self
            .headless
            .iter()
            .chain(&self.image_target)
            .map(OffscreenTarget::texture);
        let mut inventory = self.renderer.inventory(&self.scene, &self.uploads, targets);
        self.resource_peak
            .observe(inventory.ordinary, inventory.overflowed);
        inventory.sampled_peak = self.resource_peak;
        inventory
    }

    /// Synchronizes ordinary scene resources if needed and warms a bounded
    /// batch of material pipelines. New ordinary uploads are flushed before
    /// returning. Use before timing a replay; engine feature passes are
    /// realized by normal rendering.
    pub fn prepare_pipeline_manifest(
        &mut self,
        manifest: &crate::PipelineManifest,
        config: crate::PipelineWarmup,
    ) -> Result<crate::PipelineWarmupReport, RenderError> {
        if self.context.is_device_lost() {
            return Err(RenderError::DeviceLost);
        }
        let report = self.renderer.prepare_pipeline_manifest(
            self.context.device(),
            &mut self.scene,
            &mut self.uploads,
            manifest,
            config,
        )?;
        if report.resource_upload_batch {
            self.uploads.flush(self.context.queue());
        }
        Ok(report)
    }

    /// The renderer.
    pub fn renderer(&self) -> &Renderer {
        &self.renderer
    }

    /// The renderer, for modification.
    pub fn renderer_mut(&mut self) -> &mut Renderer {
        self.invalidate_profile_frame();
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
        !self.scheduler.is_paused()
            && (self.scheduler.needs_frame() || scene_changed)
            && self.renderer.cooked_frame_available()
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

    /// Number of frames submitted, including explicit offscreen renders.
    /// A standalone pixel readback is outside this count. Streamed image
    /// rendering includes the draw and copy in one submission.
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
        } else if let Some(target) = &mut self.headless
            && width > 0
            && height > 0
        {
            target.resize(self.context.device(), width, height)?;
        }
        self.scheduler.request_frame();
        Ok(())
    }

    /// Changes local light culling and requests an on-demand frame.
    pub fn set_forward_lighting_mode(&mut self, mode: crate::ForwardLightingMode) {
        if self.renderer.forward_lighting_mode() != mode {
            self.renderer.set_forward_lighting_mode(mode);
            self.invalidate_profile_frame();
            self.scheduler.request_frame();
        }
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
        self.invalidate_profile_frame();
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
        if let Some(report) = &mut self.mobile_diagnostics {
            report.frame = None;
            report.budget_violation = None;
        }
        self.scheduler.request_frame();
        Some(hooks)
    }

    /// Removes the installed hooks and returns them, leaving [`NoHooks`]
    /// (requests a frame). The returned box can be downcast with
    /// `Box<dyn Any>` upcasting.
    pub fn take_hooks(&mut self) -> Box<dyn FrameHooks> {
        self.invalidate_profile_frame();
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
        self.service_streaming_for_render();
        if self.context.is_device_lost() {
            return Err(RenderError::DeviceLost);
        }
        if self.rendered_revision != Some(self.scene_stamp()) {
            self.scheduler.request_frame();
        }
        match self.scheduler.should_render(now) {
            FrameDecision::Render => self.time = now.as_secs_f64(),
            FrameDecision::SkipIdle => {
                self.renderer.invalidate_visibility_view(HistoryReset::Idle);
                return Ok(FrameOutcome::Skipped(SkipReason::Idle));
            }
            FrameDecision::SkipPaused => {
                self.renderer.invalidate_visibility_view(HistoryReset::Idle);
                return Ok(FrameOutcome::Skipped(SkipReason::Paused));
            }
            FrameDecision::SkipPaced => return Ok(FrameOutcome::Skipped(SkipReason::Paced)),
        }
        let (width, height) = self.size();
        if width == 0 || height == 0 {
            self.scheduler.frame_skipped();
            return Ok(FrameOutcome::Skipped(SkipReason::ZeroSize));
        }
        if !self.renderer.cooked_frame_available() {
            self.scheduler.frame_skipped();
            return Ok(FrameOutcome::Skipped(SkipReason::Paced));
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
                    self.renderer.clear_cooked_view(0);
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
            if let Some(host) = &mut self.stream_host {
                host.begin_present();
            }
            let result = Self::submit_frame(
                &self.context,
                &mut self.renderer,
                &mut self.scene,
                self.hooks.as_mut(),
                &mut self.uploads,
                &target,
                self.time,
                self.timer.as_mut(),
                self.stream_host.as_deref_mut(),
                None,
                self.mobile_diagnostics.as_deref_mut(),
            );
            if result.is_ok() {
                self.submissions += 1;
                queue.present(frame.texture);
            }
            if let Some(host) = &mut self.stream_host {
                host.finish_present(
                    result.is_ok() && !self.context.is_device_lost(),
                    &mut self.renderer,
                    &self.scene,
                );
            }
            let (stats, _) = result?;
            if frame.suboptimal {
                surface.reconfigure(device);
                self.renderer.advance_frame_surface();
            }
            return Ok(FrameOutcome::Rendered(stats));
        }
        let Some(target) = &self.headless else {
            return Ok(FrameOutcome::Skipped(SkipReason::ZeroSize));
        };
        let (stats, _) = Self::submit_frame(
            &self.context,
            &mut self.renderer,
            &mut self.scene,
            self.hooks.as_mut(),
            &mut self.uploads,
            &target.frame_target(),
            self.time,
            self.timer.as_mut(),
            self.stream_host.as_deref_mut(),
            None,
            self.mobile_diagnostics.as_deref_mut(),
        )?;
        // Headless work has no presentation to drive backend maintenance.
        let _ = poll_once(self.context.device());
        self.submissions += 1;
        Ok(FrameOutcome::Rendered(stats))
    }

    /// Encodes, admits the stream receipt, flushes, and submits a frame.
    #[allow(clippy::too_many_arguments)]
    fn submit_frame(
        context: &GpuContext,
        renderer: &mut Renderer,
        scene: &mut Scene,
        hooks: &mut dyn FrameHooks,
        uploads: &mut UploadQueue,
        target: &FrameTarget<'_>,
        time: f64,
        mut timer: Option<&mut GpuTimer>,
        mut streaming: Option<&mut StreamHost>,
        readback: Option<(FrameUses, ReadbackCopy)>,
        mut mobile: Option<&mut RenderDiagnostics>,
    ) -> Result<(RenderStats, Option<PixelReadback>), RenderError> {
        if let Some(host) = streaming.as_deref_mut() {
            host.prepare_cluster_frame(renderer);
        }
        renderer.set_time(time);
        if renderer.visibility_mode() != VisibilityMode::Disabled {
            renderer.note_engine_frame(frame_nanos());
        }
        let mut timing = timer
            .as_deref_mut()
            .map(|timer| timer.before_encode(context.device(), renderer));
        let attempted = (|| {
            let (frame, copy, mapping) = match readback {
                Some((frame, ReadbackCopy { commands, mapping })) => {
                    (Some(frame), Some(commands), Some(mapping))
                }
                None => (None, None, None),
            };
            let readback = frame
                .map(|frame| {
                    let lease = mapping
                        .as_ref()
                        .and_then(|mapping| mapping.lease())
                        .ok_or_else(|| stream_render_error(SessionError::FrameState))?;
                    Ok::<_, RenderError>((frame, lease))
                })
                .transpose()?;
            let (commands, mut stats) = renderer.encode_commands_with_readback(
                context.device(),
                scene,
                target,
                hooks,
                uploads,
                readback,
            )?;
            let resolve = timing.as_mut().and_then(|timing| timing.resolve.take());
            let (elapsed, submission) = Self::submit_encoded_frame(
                context,
                renderer,
                scene,
                uploads,
                resolve.into_iter().chain(commands),
                copy,
                streaming,
            )?;
            stats.submit_time = elapsed;
            let stage = if submission.is_some() {
                ProfileFrameStage::Submitted
            } else {
                ProfileFrameStage::Encoded
            };
            let readback = mapping
                .zip(submission)
                .map(|(mapping, index)| mapping.start(context.device(), index));
            Ok((stats, readback, stage))
        })();
        let (mut stats, readback, stage) = match attempted {
            Ok(result) => result,
            Err(error) => {
                if let Some(report) = &mut mobile {
                    report.budget_violation = renderer.resource_budget_violation();
                }
                uploads.discard();
                renderer.abandon_shadow_frame();
                renderer.invalidate_visibility_view(HistoryReset::Dropped);
                if let (Some(timer), Some(timing)) = (timer, timing) {
                    timer.abandoned(timing);
                }
                return Err(error);
            }
        };
        if let (Some(timer), Some(timing)) = (timer, timing) {
            timer.submitted(context.queue(), &timing);
            stats.gpu_main_pass_time = timer.latest();
        }
        if let Some(report) = mobile {
            report.budget_violation = None;
            report.frame = Some(renderer.profile_frame(
                context.device(),
                scene,
                [target.width, target.height],
                &stats,
                stage,
            ));
        }
        Ok((stats, readback))
    }

    fn submit_encoded_frame(
        context: &GpuContext,
        renderer: &mut Renderer,
        scene: &Scene,
        uploads: &mut UploadQueue,
        commands: impl IntoIterator<Item = wgpu::CommandBuffer>,
        copy: Option<wgpu::CommandBuffer>,
        streaming: Option<&mut StreamHost>,
    ) -> Result<(Duration, Option<wgpu::SubmissionIndex>), RenderError> {
        let mut receipt = renderer.take_stream_receipt(scene)?;
        let with_copy = copy.is_some();
        if with_copy && receipt.is_none() {
            return Err(stream_render_error(SessionError::FrameState));
        }
        if let Some(receipt) = &mut receipt {
            if streaming.is_none() {
                return Err(stream_render_error(SessionError::HostNotAttached));
            }
            if let Err(error) = receipt.mark_flushed() {
                renderer.discard_cluster_feedback(receipt.id());
                return Err(stream_render_error(error));
            }
        }
        let started = Instant::now();
        uploads.flush(context.queue());
        renderer.trim_idle_uploads(uploads);
        let submission = context.queue().submit(commands.into_iter().chain(copy));
        if submission.is_none() && (with_copy || native_submission_evidence(context)) {
            if let Some(receipt) = &receipt {
                renderer.discard_cluster_feedback(receipt.id());
            }
            // Dropping an armed receipt quarantines the writes. Nothing has been published.
            return Err(if context.is_device_lost() {
                RenderError::DeviceLost
            } else {
                RenderError::Validation("frame submission failed".to_owned())
            });
        }
        let elapsed = started.elapsed();
        if submission.is_some() && !context.is_device_lost() {
            renderer.shadow_frame_submitted();
        } else {
            renderer.abandon_shadow_frame();
        }
        if submission.is_some() {
            renderer.forward_lighting_submitted();
            if let Some(done) = renderer.resource_completion_callback() {
                let errors = context.errors().clone();
                context.queue().on_submitted_work_done(move || {
                    if !errors.is_device_lost() {
                        done();
                    }
                });
            }
        }
        if let Some(host) = streaming {
            if let Some(receipt) = receipt {
                host.submitted(context, renderer, scene, receipt);
            }
            host.geometry_submitted(renderer);
        }
        Ok((elapsed, submission))
    }

    /// Renders the scene into `target` now, at the current scene time
    /// ([`Engine::time`]), regardless of the scheduler.
    pub fn render_to(&mut self, target: &OffscreenTarget) -> Result<RenderStats, RenderError> {
        self.service_streaming_for_render();
        if self.context.is_device_lost() {
            return Err(RenderError::DeviceLost);
        }
        let (stats, _) = Self::submit_frame(
            &self.context,
            &mut self.renderer,
            &mut self.scene,
            self.hooks.as_mut(),
            &mut self.uploads,
            &target.frame_target(),
            self.time,
            self.timer.as_mut(),
            self.stream_host.as_deref_mut(),
            None,
            self.mobile_diagnostics.as_deref_mut(),
        )?;
        // Headless work has no presentation to drive backend maintenance.
        let _ = poll_once(self.context.device());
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
    ///
    /// With an attached stream, the device and global budgets must both fit
    /// the padded GPU readback buffer before rendering. The draw and copy
    /// share a native submission. The buffer stays charged until the copy
    /// retires and the mapping/ticket releases it. A refused readback
    /// returns before submission. The caller controls retrying the image.
    pub fn begin_render_to_image(
        &mut self,
        width: u32,
        height: u32,
    ) -> Result<PixelReadback, RenderError> {
        self.service_streaming_for_render();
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
        // Admit the frame and its padded copy allocation together before drawing.
        let attached = self.stream_host.is_some();
        let readback = if attached {
            let layout = target.readback_layout(self.context.device())?;
            let (frame, allocation) = self
                .renderer
                .prepare_stream_readback(layout.byte_size())
                .map_err(stream_render_error)?
                .ok_or_else(|| stream_render_error(SessionError::HostNotAttached))?;
            let copy = target.prepare_readback(self.context.device(), layout, Some(allocation))?;
            Some((frame, copy))
        } else {
            None
        };
        let (_, ticket) = Self::submit_frame(
            &self.context,
            &mut self.renderer,
            &mut self.scene,
            self.hooks.as_mut(),
            &mut self.uploads,
            &target.frame_target(),
            self.time,
            self.timer.as_mut(),
            self.stream_host.as_deref_mut(),
            readback,
            self.mobile_diagnostics.as_deref_mut(),
        )?;
        self.submissions += 1;
        if attached {
            ticket.ok_or_else(|| stream_render_error(SessionError::FrameState))
        } else {
            // Preserve the ordinary draw, nonblocking maintenance, and standalone copy.
            let _ = poll_once(self.context.device());
            target.begin_read_pixels(self.context.device(), self.context.queue())
        }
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
    /// running their callbacks). Use this for work left in flight while the
    /// engine sits idle, including an asynchronous streamed image, or after
    /// submitting work of your own through
    /// [`Engine::queue`]. Returns whether no submission is still in flight.
    pub fn maintain(&self) -> Result<bool, RenderError> {
        poll_once(self.context.device())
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
        self.renderer.advance_frame_surface();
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
        self.invalidate_profile_frame();
        self.context
            .recreate_device(self.surface.as_ref().map(RenderSurface::surface))?;
        if let Some(host) = &mut self.stream_host {
            host.cancel_cluster_feedback();
        }
        self.renderer.invalidate_device();
        self.restore_unattached_clusters()
            .map_err(stream_render_error)?;
        self.restore_visibility_mode()
            .map_err(stream_render_error)?;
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
        errors.extend(self.stream_host.as_mut().and_then(|host| host.error.take()));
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

fn map_cluster_readback(
    buffer: &wgpu::Buffer,
    bytes: u64,
    complete: impl FnOnce(Result<(), wgpu::BufferAsyncError>) + Send + 'static,
) {
    buffer
        .slice(..bytes)
        .map_async(wgpu::MapMode::Read, complete);
}

fn poll_once(device: &wgpu::Device) -> Result<wgpu::PollStatus, wgpu::PollError> {
    device.poll(wgpu::PollType::Poll)
}

fn frame_nanos() -> u64 {
    static CLOCK: OnceLock<Instant> = OnceLock::new();
    u64::try_from(CLOCK.get_or_init(Instant::now).elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Register only after a successful native submission, along its real queue.
fn observe_completion(
    queue: &wgpu::Queue,
    errors: &GpuErrors,
    retirement: &Retirement,
    token: CompletionToken,
    frame: Option<FrameObserver>,
) {
    let errors = errors.clone();
    let retirement = retirement.clone();
    queue.on_submitted_work_done(move || {
        // Native queue teardown can dispatch these callbacks even when its idle wait failed
        // with device loss. That is not completion evidence for a live allocation.
        if !errors.is_device_lost()
            && retirement.complete(token)
            && let Some(frame) = frame
        {
            frame.observe_completion(frame_nanos());
        }
    });
}

#[cfg(test)]
mod streaming_tests {
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Duration;

    use super::*;
    use crate::streaming::{
        Budget, Cost, Key, MemorySource, PackLimits, PackWriter, PageSpec, ResourceKey, SourceId,
        StreamHub, StreamLimits,
        session::{SessionLimits, StreamSession},
    };

    #[test]
    fn engine_recovery_preserves_optional_texture_feature_policy() {
        use crate::streaming::codec::optional_texture_features;

        let wanted = wgpu::Features::all();
        let mut engine = match Engine::new_headless_with_textures(
            &GpuConfig::default(),
            EngineConfig {
                headless_size: (16, 16),
                ..EngineConfig::default()
            },
            wanted,
        ) {
            Ok(engine) => engine,
            Err(RenderError::Gpu(error @ crate::error::GpuError::NoAdapter(_)))
                if std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") =>
            {
                eprintln!("SKIPPED (no GPU adapter): {error}");
                return;
            }
            Err(error) => panic!("failed to create texture test engine: {error}"),
        };
        let validate = |engine: &Engine| {
            let snapshot = engine.context().texture_capabilities();
            let offered = engine.context().adapter().features();
            assert_eq!(snapshot.wanted(), wanted);
            assert_eq!(
                engine.device().features() - wgpu::Features::CORE_FEATURES_AND_LIMITS,
                optional_texture_features(wanted, offered)
            );
            assert_eq!(snapshot.caps().device_features, engine.device().features());
            assert_eq!(
                snapshot.caps().max_texture_dimension_2d,
                engine.device().limits().max_texture_dimension_2d
            );
        };
        validate(&engine);
        engine.recover_device().unwrap();
        assert_eq!(engine.device_generation(), 1);
        validate(&engine);
    }

    #[test]
    fn native_submit_none_quarantines_the_flushed_candidate_until_destroyed() {
        let mut engine = match Engine::new_headless(
            &GpuConfig::default(),
            EngineConfig {
                headless_size: (16, 16),
                ..EngineConfig::default()
            },
        ) {
            Ok(engine) => engine,
            Err(RenderError::Gpu(error))
                if std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") =>
            {
                eprintln!("SKIPPED (no GPU adapter): {error}");
                return;
            }
            Err(error) => panic!("failed to create native test engine: {error}"),
        };
        let pack_limits = PackLimits {
            max_directory_bytes: 80,
            max_entries: 1,
            max_dependencies: 0,
            max_page_bytes: 16,
            max_decoded_bytes: 16,
            max_dependency_depth: 1,
        };
        let key = Key {
            asset: 1,
            revision: 1,
            variant: 0,
            kind: 1,
            part: 0,
        };
        let source = SourceId {
            namespace: 1,
            version: 1,
        };
        let dir =
            std::env::var_os("CARGO_TARGET_DIR").map_or_else(std::env::temp_dir, PathBuf::from);
        let path = dir.join(format!("w3d-submit-none-{}.w3d", std::process::id()));
        let mut writer = PackWriter::new(pack_limits);
        let pages = [PageSpec::whole(key, 16)];
        writer.push_blob(&[1; 16], &pages).unwrap();
        writer.finish(&path).unwrap();
        let data = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let budget = Cost {
            cpu: 1 << 20,
            staging: 64,
            gpu: 64,
            slots: 64,
        };
        let hub = StreamHub::new(
            Budget::new(budget),
            StreamLimits {
                max_page_bytes: 16,
                max_root_bytes: 16,
                ..StreamLimits::default()
            },
        )
        .unwrap();
        let thread = std::thread::current();
        let consumer = hub.subscribe(Arc::new(move || thread.unpark())).unwrap();
        let device_budget = Budget::new(budget);
        engine
            .attach_streaming(
                StreamSession::new(consumer, device_budget.clone(), SessionLimits::default())
                    .unwrap(),
            )
            .unwrap();
        hub.open(
            Arc::new(MemorySource::new(source, data.into())),
            pack_limits,
        )
        .unwrap();

        let handle = engine.scene.add_buffer(vec![0; 16]);
        let scoped = engine.scene.scoped(handle);
        engine
            .bind_stream_buffer(scoped, ResourceKey { source, key })
            .unwrap();
        let start = Instant::now();
        while engine.streaming_stats().unwrap().ready_buffers == 0 {
            engine.service_streaming(8, 16);
            assert!(start.elapsed() < Duration::from_secs(5));
            std::thread::park_timeout(Duration::from_millis(5));
        }
        let device = engine.device().clone();
        let target = engine.headless.as_ref().unwrap().frame_target();
        let (commands, _) = engine
            .renderer
            .encode_commands(
                &device,
                &mut engine.scene,
                &target,
                engine.hooks.as_mut(),
                &mut engine.uploads,
            )
            .unwrap();

        // No poll yet: wgpu will reject submit because destroy stopped admission,
        // but there is not yet a Destroyed callback proving teardown.
        device.destroy();
        assert!(
            Engine::submit_encoded_frame(
                &engine.context,
                &mut engine.renderer,
                &engine.scene,
                &mut engine.uploads,
                commands,
                None,
                engine.stream_host.as_deref_mut(),
            )
            .is_err()
        );
        let quarantined = engine.streaming_stats().unwrap();
        assert_eq!(quarantined.resident_buffers, 0);
        assert_eq!(quarantined.quarantined_frames, 1);
        assert_eq!(quarantined.device.gpu, 16);
        assert_eq!(quarantined.device.staging, 32);
        assert_eq!(engine.submissions(), 0);

        // Keep the queue live separately from Engine, so Drop cannot drive wgpu's callbacks early.
        let queue = engine.queue().clone();
        drop(engine);
        assert_eq!(device_budget.used().gpu, 16);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        assert_eq!(device_budget.used(), Cost::default());
        drop(queue);
    }
}
