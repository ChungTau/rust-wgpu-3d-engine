//! The standard painter: an `engine-render` scene, drawn through the host.
mod cooked;
mod profile;
mod streaming;

use std::sync::atomic::Ordering;

use engine_render::streaming::cluster::{ClusterMode, ClusterOptions, ClusterStats};
use engine_render::streaming::session::{SessionError, SessionLimits, SessionStats};
use engine_render::streaming::{Budget, Cost, ResourceKey, StreamHub};
use engine_render::visibility::{FramePlan, VisibilityMode, VisibilityStats};
use engine_render::{
    FrameHooks, FrameTarget, NoHooks, RenderError, RenderSettings, Renderer, ResourceRetention,
    UploadQueue,
};

use crate::BufferId;
use crate::UploadSink;
use crate::painter::{PaintError, PaintFrame, Painter, TrustedPaint};
use crate::scene_client::{SceneClient, SceneHooks, SceneInbox, ScenePainterConfig, scene_channel};
use crate::time::Nanos;
use cooked::COOKED_BYTES;
use profile::MobileProfile;
use streaming::{ServiceBudget, Streaming};

/// Run first on every thread the renderer spawns to compile pipelines: gives it the render
/// thread's QoS (user-interactive, `sys::raise_qos`). Threads do not inherit QoS from the
/// thread that spawns them on Apple platforms (they start at `QOS_CLASS_DEFAULT`), and the
/// render thread waits for them within the encode (the first frame's, typically), so a lower
/// class would make it wait for lower-priority work; their compile requests to Metal's compiler
/// service also carry the class of the thread that sends them. They live only for the frames
/// that create pipelines and end before the encode returns.
fn compile_thread_setup() {
    // A failure (an error number) leaves the thread at the default class: slower, not wrong.
    let _ = crate::sys::raise_qos();
}

/// Commands applied per call of `service`, `wants_frame` or `encode`, so that a burst delays a
/// frame by a bounded amount of work. What is left waits for the next call, and the frame after.
pub const COMMANDS_PER_CALL: usize = 4096;

/// Bytes of dropped frames kept for later, by default, at most
/// ([`ScenePainter::set_deferred_limit`] changes it). Beyond this a painter whose scene keeps its
/// CPU copies gives the writes up and the renderer realises the scene again from them. A scene
/// that releases its CPU copies after their upload
/// ([`ResourceRetention::ReleaseAfterUpload`]) has nothing to realise them from, so its writes
/// are kept whatever their size, until the next admitted frame performs them, and the excess is
/// reported once.
///
/// This stays bounded: after a dropped frame the renderer's GPU objects exist, so later frames
/// stage only changes and per-frame data, at most one encoded frame is dropped per close, and
/// the next admitted frame writes everything kept.
pub const MAX_DEFERRED_BYTES: u64 = 256 << 20;

/// Draws an `engine-render` scene through the host: the standard painter.
///
/// A [`ScenePainter`] owns a [`SceneInbox`] (the scene and the commands of its
/// [`SceneClient`]), a [`Renderer`] made with the first device, and two upload queues. Every call
/// is made on the render thread:
///
/// * [`service`](Painter::service), on every pass of the render thread whether or not the
///   painter's view is attached, and [`wants_frame`](Painter::wants_frame) and
///   [`encode`](Painter::encode) apply waiting commands, a bounded number per call, in the
///   order they were sent. With an [upload budget](Self::set_upload_budget), the painter
///   stops advancing the scene when that frame's payload allowance is used;
/// * `wants_frame` asks for a frame when commands changed the scene, render settings or hooks,
///   or one was requested ([`SceneClient::request_frame`]). With an upload budget it also
///   asks to drain deferred writes or resume a budget-limited prefix. Idempotent commands
///   can count as drawn without a frame ([`SceneClient::is_idle`]);
/// * `encode` builds the frame with [`Renderer::encode`], which records commands and stages
///   every write without touching a queue;
/// * [`upload`](Painter::upload), inside the frame's admitted section, performs the staged
///   writes through the section's [`UploadSink`] (writes only), the deferred ones first;
/// * [`frame_dropped`](Painter::frame_dropped) keeps a dropped frame's writes for the next
///   admitted frame ([`UploadQueue::defer_into`]): the renderer already counts the resources it
///   created as uploaded, so discarding the writes would leave buffers unwritten, and
///   re-creating everything would lose what was released after its upload;
/// * [`device_lost`](Painter::device_lost) forgets every GPU object (dropping commits nothing)
///   and the deferred writes of the lost device; the next device gets the scene again from its
///   CPU copies;
/// * [`device_error`](Painter::device_error) queues the device's error for the UI thread
///   ([`SceneClient::poll_error`]); the same error of `encode` in consecutive frames is queued
///   once;
/// * [`trim`](Painter::trim) also gives back the memory its upload queues keep beyond what they
///   hold ([`UploadQueue::shrink_to_fit`]); it keeps the queues, and with them the batches of
///   dropped frames.
///
/// The painter publishes which of the client's commands the last admitted frame drew, so the UI
/// thread can tell an idle scene ([`SceneClient::is_idle`]) without asking the render thread,
/// and what each encoded frame ran ([`SceneClient::effective_features`]), cleared when it applies
/// new render settings or frame hooks and when the device is lost.
///
/// Frame hooks set with [`SceneClient::set_frame_hooks`] run in every frame it encodes, on the
/// render thread; their stages ([`FrameHooks::stages`]) make the frame several command buffers,
/// all submitted by the frame's one submit. A hook that fails a stage drops its frame and is
/// removed (and the error reported), so a failing hook is not retried every frame.
#[derive(Debug)]
pub struct ScenePainter {
    inbox: SceneInbox,
    settings: RenderSettings,
    renderer: Option<Renderer>,
    /// The frame being encoded stages here.
    uploads: UploadQueue,
    /// What dropped frames staged, written before the next admitted frame's own writes.
    deferred: UploadQueue,
    /// What the frame last encoded covers, until it is admitted or dropped.
    encoded: Option<Covered>,
    /// The commands covered by the last admitted frame (or found to change nothing it drew).
    satisfied: u64,
    /// The scene's revision that the last admitted frame drew.
    drawn: u64,
    /// A frame is owed whatever the scene's revision says: a new device, new frame hooks, new
    /// render settings or a frame request.
    redraw: bool,
    /// The last error of `encode`, queued once while it repeats.
    encode_error: Option<String>,
    /// When the first frame began; the shaders' time counts from it.
    start: Option<Nanos>,
    /// The frame hooks, if any.
    hooks: Option<SceneHooks>,
    /// Bytes of dropped frames kept for later at most (see [`over_cap`] for the exception).
    deferred_limit: u64,
    /// Kept over the limit was reported since the last admitted frame.
    reported_over_limit: bool,
    /// Queued payload bytes to apply per frame, counting any deferred writes too.
    upload_budget: Option<u64>,
    applied_since_upload: u64,
    /// An upload freed the allowance while commands still waited. Tell the host once on the
    /// next service pass, including when continuous mode is waiting for a tick.
    resume_after_upload: bool,
    device_ready: bool,
    streaming: Option<Streaming>,
    cooked_rebuild_budget: Option<Cost>,
    cooked_physical_device: Option<u64>,
    cluster_options: ClusterOptions,
    cluster_generation: Option<(u64, u64)>,
    visibility_mode: VisibilityMode,
    visibility_generation: Option<(u64, u64)>,
    mobile: Option<Box<MobileProfile>>,
}

impl ScenePainter {
    /// A painter with an empty scene, and the client that edits it.
    pub fn new(config: ScenePainterConfig) -> (Self, SceneClient) {
        let (inbox, client) = scene_channel(config.retention);
        let painter = Self {
            inbox,
            settings: config.render,
            renderer: None,
            uploads: UploadQueue::new(),
            deferred: UploadQueue::new(),
            encoded: None,
            satisfied: 0,
            drawn: 0,
            redraw: true,
            encode_error: None,
            start: None,
            hooks: None,
            deferred_limit: MAX_DEFERRED_BYTES,
            reported_over_limit: false,
            upload_budget: None,
            applied_since_upload: 0,
            resume_after_upload: false,
            device_ready: false,
            streaming: None,
            cooked_rebuild_budget: None,
            cooked_physical_device: None,
            cluster_options: ClusterOptions::default(),
            cluster_generation: None,
            visibility_mode: VisibilityMode::Disabled,
            visibility_generation: None,
            mobile: None,
        };
        (painter, client)
    }

    /// The scene and its id map.
    pub fn inbox(&self) -> &SceneInbox {
        &self.inbox
    }

    /// The renderer, once a frame was encoded.
    pub fn renderer(&self) -> Option<&Renderer> {
        self.renderer.as_ref()
    }

    /// Selects an optional cluster draw strategy for cooked geometry.
    ///
    /// The choice survives device loss. This host supplies refinement demand on the CPU.
    pub fn set_cluster_options(&mut self, options: ClusterOptions) -> Result<(), SessionError> {
        if self.encoded.is_some() {
            return Err(SessionError::FrameState);
        }
        if self.cluster_options != options {
            if let Some(renderer) = &mut self.renderer {
                renderer.set_cluster_options(options, None)?;
            }
            self.cluster_options = options;
            self.cluster_generation = None;
            self.redraw = true;
            crate::streaming::note_change();
        }
        Ok(())
    }

    /// Selects the optional visibility or forward-reference path for this painter.
    pub fn set_visibility_mode(&mut self, mode: VisibilityMode) -> Result<(), SessionError> {
        if self.encoded.is_some() {
            return Err(SessionError::FrameState);
        }
        if self.visibility_mode != mode {
            if let Some(renderer) = &mut self.renderer {
                renderer.set_visibility_mode(mode, None)?;
            }
            self.visibility_mode = mode;
            self.visibility_generation = None;
            self.redraw = true;
            crate::streaming::note_change();
        }
        Ok(())
    }

    /// Visibility work from the latest accepted presentation.
    pub fn visibility_stats(&self) -> Option<VisibilityStats> {
        self.renderer.as_ref()?.visibility_stats()
    }

    /// Latest accepted view state and its native host timing observations.
    pub fn frame_plan(&self) -> Option<FramePlan> {
        self.renderer.as_ref()?.frame_plan()
    }

    /// Break temporal continuity before the next accepted view.
    pub fn reset_frame_history(&mut self) {
        if let Some(renderer) = &mut self.renderer
            && self.visibility_mode != VisibilityMode::Disabled
        {
            renderer.reset_frame_history();
            self.redraw = true;
            crate::streaming::note_change();
        }
    }

    /// Cluster statistics for the latest accepted cluster frame.
    pub fn cluster_stats(&self) -> Option<ClusterStats> {
        self.renderer.as_ref()?.cluster_stats()
    }

    /// Bytes of dropped frames kept for later at most, [`MAX_DEFERRED_BYTES`] unless set.
    pub fn set_deferred_limit(&mut self, bytes: u64) {
        self.deferred_limit = bytes;
    }

    /// Sets a target for queued payload bytes per frame. `None` (the default) disables it.
    /// A frame includes the command that reaches the target. A target of zero applies one
    /// command carrying payload per frame. Deferred writes reduce the allowance.
    pub fn set_upload_budget(&mut self, bytes: Option<u64>) {
        self.upload_budget = bytes.map(|bytes| bytes.max(1));
    }

    /// Enables opt-in storage-buffer streaming with a separate budget for the current device.
    ///
    /// Attach before opening a source to receive its notifications. Keep the hub alive while
    /// using its sources. The host registers its own render-thread wake when it services this
    /// painter. This API requires a scene that keeps CPU copies for fallback and recovery.
    pub fn attach_streaming(
        &mut self,
        hub: &StreamHub,
        device_budget: Budget,
        limits: SessionLimits,
    ) -> Result<(), SessionError> {
        if self.streaming.is_some() {
            return Err(SessionError::HostAlreadyAttached);
        }
        if self.inbox.scene().retention() != ResourceRetention::KeepCpuCopies {
            return Err(SessionError::InvalidResource);
        }
        let mut streaming = Streaming::new(hub, device_budget, limits)?;
        if self.device_ready
            && let Some(renderer) = &mut self.renderer
        {
            streaming.attach(renderer, &mut self.inbox, self.upload_budget)?;
        }
        self.streaming = Some(streaming);
        Ok(())
    }

    /// Binds a client's storage buffer to a whole-buffer streamed Bytes page.
    ///
    /// Applies the next permitted command prefix and resolves the buffer in the inbox. Before
    /// the first encode, the exact applied buffer revision is kept until the device is ready.
    /// An unapplied or removed ID is stale. Later CPU writes invalidate the stream binding.
    /// A buffer that exceeds the configured per-frame upload target cannot be bound.
    pub fn bind_stream_buffer(
        &mut self,
        id: BufferId,
        key: ResourceKey,
    ) -> Result<(), SessionError> {
        self.apply();
        self.streaming
            .as_mut()
            .ok_or(SessionError::HostNotAttached)?
            .bind(
                &self.inbox,
                self.renderer.as_mut(),
                id,
                key,
                self.upload_budget,
            )
    }

    /// Current stream budgets and residency. Available after enabling streaming.
    pub fn streaming_stats(&self) -> Option<SessionStats> {
        self.streaming.as_ref()?.stats(self.renderer.as_ref())
    }

    /// Evicts streamed GPU residency toward `target_bytes` and requests the fallback frame.
    ///
    /// Returns the logical bytes evicted. Submitted frames keep their charges until the host's
    /// Metal ledger observes completion. Rebind to request an evicted page again.
    pub fn trim_streaming(&mut self, target_bytes: u64) -> u64 {
        let removed = self
            .renderer
            .as_mut()
            .map_or(0, |renderer| renderer.trim_streaming(target_bytes));
        self.redraw |= removed != 0;
        if removed != 0 {
            crate::streaming::note_change();
        }
        removed
    }

    /// Enables streaming on the replacement device with that device's budget.
    ///
    /// After device loss the painter draws from CPU copies. Once the host supplies the new
    /// device, select its separate ledger and explicitly bind the buffers to stream again.
    /// Outstanding work on the old device keeps its original accounting.
    pub fn replace_streaming_device(&mut self, budget: Budget) -> Result<(), SessionError> {
        let streaming = self
            .streaming
            .as_mut()
            .ok_or(SessionError::HostNotAttached)?;
        if !self.device_ready {
            return Err(SessionError::WrongDevice);
        }
        let renderer = self.renderer.as_mut().ok_or(SessionError::WrongDevice)?;
        renderer.replace_streaming_device(budget.clone())?;
        streaming.budget = budget;
        streaming.active = true;
        Ok(())
    }

    /// Writes kept from dropped frames, waiting for the next admitted one.
    pub fn deferred_bytes(&self) -> u64 {
        self.deferred.pending_bytes()
    }

    fn publish(&self, stats: &engine_render::RenderStats) {
        let shared = self.inbox.shared();
        let store = |slot: &std::sync::atomic::AtomicU64, value: u64| {
            slot.store(value, Ordering::Relaxed);
        };
        store(&shared.draw_calls, u64::from(stats.draw_calls));
        store(&shared.instances, u64::from(stats.instances));
        store(&shared.triangles, stats.triangles);
        store(&shared.nodes_drawn, u64::from(stats.nodes_drawn));
        store(&shared.sample_count, u64::from(stats.sample_count));
        let passes = [
            stats.prepass_draw_calls,
            stats.ambient_occlusion_passes,
            stats.nodes_lod_reduced,
            stats.nodes_lod_culled,
            stats.occlusion_culled_draws,
            stats.occlusion_tested_instances,
            stats.local_lights,
            stats.light_tiles,
            stats.transparency_draw_calls,
        ];
        for (slot, value) in shared.passes.iter().zip(passes) {
            store(slot, u64::from(value));
        }
        shared.publish_features(
            self.renderer
                .as_ref()
                .and_then(Renderer::effective_features),
        );
        if let Some(renderer) = &self.renderer {
            let counts = renderer.resource_counts();
            let values = [
                counts.meshes,
                counts.textures,
                counts.buffers,
                counts.shaders,
                counts.materials,
                counts.pipelines,
                counts.mirror_slots,
            ];
            for (slot, value) in shared.gpu.iter().zip(values) {
                store(slot, value as u64);
            }
        }
    }

    /// Applies waiting commands, and takes the frame hooks, render settings and frame requests
    /// they set. Returns how many it applied.
    fn apply(&mut self) -> usize {
        let ao = self.inbox.scene().ambient_occlusion().copied();
        let mut applied = 0;
        loop {
            let bytes = self.upload_allowance();
            let limit = if bytes == Some(0) {
                0
            } else {
                COMMANDS_PER_CALL - applied
            };
            let (count, payload_bytes) = self.inbox.apply_until_upload_budget_change(limit, bytes);
            applied += count;
            self.applied_since_upload = self.applied_since_upload.saturating_add(payload_bytes);
            if let Some((revision, profile)) = self.inbox.take_renderer_profile() {
                self.apply_render_settings();
                self.apply_profile(revision, profile);
            } else if let Some(budget) = self.inbox.take_upload_budget() {
                if self.mobile.is_some() && budget != self.upload_budget {
                    self.invalidate_profile_frame(false);
                    self.redraw = true;
                }
                self.set_upload_budget(budget);
            } else {
                break;
            }
        }
        self.apply_render_settings();
        if let Some(hooks) = self.inbox.take_frame_hooks() {
            // The hooks replaced are dropped here, on the render thread.
            self.hooks = hooks;
            self.redraw = true;
            // Hooks with an intermediate format change what the frame runs.
            self.inbox.shared().publish_features(None);
            self.invalidate_profile_frame(false);
        }
        if self.inbox.take_frame_request() {
            self.redraw = true;
        }
        if self.inbox.scene().ambient_occlusion().copied() != ao {
            self.invalidate_profile_frame(false);
        }
        self.publish_profile(applied != 0);
        applied
    }

    fn apply_render_settings(&mut self) {
        if let Some(settings) = self.inbox.take_render_settings() {
            if settings != self.settings {
                self.redraw = true;
                self.inbox.shared().publish_features(None);
                self.invalidate_profile_frame(false);
            }
            self.settings = settings;
            if let Some(renderer) = &mut self.renderer {
                renderer.set_settings(settings);
            }
        }
    }

    fn upload_allowance(&self) -> Option<u64> {
        self.upload_budget.map(|budget| {
            budget
                .saturating_sub(self.applied_since_upload)
                .saturating_sub(self.deferred.pending_bytes())
        })
    }

    fn service_streaming(&mut self) -> bool {
        let budget = ServiceBudget {
            ceiling: self.upload_budget,
            applied: &mut self.applied_since_upload,
            deferred: self.deferred.pending_bytes(),
        };
        self.streaming.as_mut().is_some_and(|streaming| {
            streaming.service(self.renderer.as_mut(), &mut self.inbox, budget)
        })
    }

    fn reset_discarded_uploads(&mut self) {
        self.invalidate_profile_frame(true);
        self.uploads.discard();
        self.deferred.discard();
        if let Some(renderer) = &mut self.renderer {
            renderer.invalidate_device();
            if let Some(streaming) = &mut self.streaming {
                if streaming.active {
                    // A dropped batch exceeded the cap. The renderer is rebuilt on the same
                    // physical device, so its new logical generation shares the existing ledger.
                    if let Err(error) = renderer.replace_streaming_device(streaming.budget.clone())
                    {
                        streaming.invalidate(&self.inbox);
                        self.inbox
                            .report(format!("resetting streamed storage buffers: {error}"));
                    }
                }
                streaming.changed = false;
                if let Some(cooked) = &mut streaming.cooked {
                    cooked.invalidate(&self.inbox);
                }
            }
        }
        self.inbox.shared().publish_features(None);
        self.publish_deferred();
        self.encoded = None;
        self.redraw = true;
    }

    fn publish_deferred(&self) {
        let bytes = self.deferred.pending_bytes();
        let shared = self.inbox.shared();
        shared.deferred_bytes.store(bytes, Ordering::Relaxed);
        shared
            .deferred_bytes_peak
            .fetch_max(bytes, Ordering::Relaxed);
    }

    fn upload_with(
        &mut self,
        mut flush: impl FnMut(&mut UploadQueue) -> engine_render::UploadStats,
    ) {
        let budget_reached = self.upload_allowance() == Some(0);
        // Older writes first: a newer write to the same bytes wins.
        let deferred = flush(&mut self.deferred);
        let staged = flush(&mut self.uploads);
        self.trim_profile_upload_scratch();
        let bytes = deferred.bytes + staged.bytes;
        let shared = self.inbox.shared();
        shared.upload_bytes.fetch_add(bytes, Ordering::Relaxed);
        shared
            .upload_bytes_last_frame
            .store(bytes, Ordering::Relaxed);
        shared
            .upload_bytes_peak_frame
            .fetch_max(bytes, Ordering::Relaxed);
        shared
            .deferred_bytes_total
            .fetch_add(deferred.bytes, Ordering::Relaxed);
        self.publish_deferred();
        self.applied_since_upload = 0;
        self.admitted();

        if budget_reached
            && self.inbox.received() < self.inbox.shared().requested.load(Ordering::Acquire)
        {
            self.resume_after_upload = true;
            // The host parks this thread between passes. The token covers on-demand mode
            // even when all client calls had already returned before this frame.
            std::thread::current().unpark();
        }
    }

    /// The frame last encoded is admitted: what it covers is drawn.
    fn admitted(&mut self) {
        self.reported_over_limit = false;
        if let Some(Covered { covered, revision }) = self.encoded.take() {
            self.satisfied = covered;
            self.drawn = revision;
            self.redraw = false;
            if let Some(streaming) = &mut self.streaming {
                streaming.changed = false;
            }
            self.inbox
                .shared()
                .satisfied
                .store(covered, Ordering::Release);
            self.profile_admitted();
        }
    }

    /// Queues an error of `encode` for the UI thread, unless it is the one the last frame
    /// queued: a failure that repeats every frame (a hook, a raw binding) is reported once.
    fn report_encode_error(&mut self, message: String) {
        if self.encode_error.as_ref() != Some(&message) {
            self.inbox.report(message.clone());
            self.encode_error = Some(message);
        }
    }

    /// Hands the renderer's errors to the UI thread's queue.
    fn report_renderer_errors(&mut self) {
        let errors = self
            .renderer
            .as_mut()
            .map(Renderer::take_errors)
            .unwrap_or_default();
        for error in errors {
            self.inbox.report(error.to_string());
        }
    }
}

impl Painter for ScenePainter {
    fn device_ready(&mut self, _: engine_render::ext::Gpu<'_>, _: wgpu::TextureFormat) {
        // The renderer is made, or re-made after a loss, by the next encode, with the device
        // that encode is given.
        self.device_ready = true;
        self.redraw = true;
    }

    fn device_lost(&mut self) {
        self.invalidate_profile_frame(true);
        self.device_ready = false;
        self.cluster_generation = None;
        self.visibility_generation = None;
        if let Some(streaming) = &mut self.streaming {
            streaming.invalidate(&self.inbox);
        }
        if let Some(renderer) = &mut self.renderer {
            renderer.invalidate_device();
        }
        // The next device may support other features.
        self.inbox.shared().publish_features(None);
        if let Some(SceneHooks(hooks)) = &mut self.hooks {
            hooks.device_lost();
        }
        // Writes to the lost device's resources: nothing may perform them on another device.
        self.uploads.discard();
        self.deferred.discard();
        self.publish_deferred();
        self.encoded = None;
        self.redraw = true;
        self.publish_profile(false);
    }

    fn wants_frame(&mut self) -> bool {
        self.apply();
        self.service_streaming();
        if self
            .renderer
            .as_ref()
            .is_some_and(|renderer| !renderer.cooked_frame_available())
        {
            return false;
        }
        if self.redraw
            || self
                .streaming
                .as_ref()
                .is_some_and(|streaming| streaming.changed)
            || (self.upload_budget.is_some() && !self.deferred.is_empty())
        {
            return true;
        }
        let shared = self.inbox.shared();
        let requested = shared.requested.load(Ordering::Acquire);
        if requested <= self.satisfied {
            return false;
        }
        if self.inbox.scene().revision() != self.drawn {
            // A change: drawn by a frame.
            return true;
        }
        let received = self.inbox.received();
        if received < requested {
            if self.upload_allowance() == Some(0) {
                // The prefix can be idempotent, for example an unchanged list of instances.
                // An admitted frame gives the commands behind it a fresh allowance.
                return true;
            }
            // Commands not applied yet (still on their way, or more than one call applies):
            // nothing to draw until they change the scene. A later pass applies them, woken by
            // the sender's wake or soon after a backlog (`service`).
            return false;
        }
        // Everything sent was applied and left the scene as the last admitted frame drew it
        // (an equal value set again, for example): satisfied without a frame.
        self.satisfied = received;
        shared.satisfied.store(received, Ordering::Release);
        // No writes are owed for this prefix, so the next change has a fresh allowance.
        self.applied_since_upload = 0;
        self.service_streaming();
        self.streaming
            .as_ref()
            .is_some_and(|streaming| streaming.changed)
    }

    fn encode(&mut self, frame: &mut PaintFrame<'_>) -> Result<(), PaintError> {
        let target = frame.target;
        let physical_generation = frame.gpu.generation();
        let surface_generation = frame.surface_generation;
        let caps = self
            .streaming
            .as_ref()
            .and_then(|streaming| streaming.cooked.as_ref())
            .and_then(|_| frame.texture_capabilities().cloned());
        let cluster_caps = if matches!(
            self.cluster_options.mode(),
            ClusterMode::Indirect | ClusterMode::Auto
        ) && self
            .streaming
            .as_ref()
            .is_some_and(|streaming| streaming.cooked.is_some())
            && !self.renderer.as_ref().is_some_and(|renderer| {
                self.cluster_generation == Some((physical_generation, renderer.device_generation()))
            }) {
            frame.cluster_capabilities().cloned()
        } else {
            None
        };
        let visibility_caps = if self.visibility_mode == VisibilityMode::Visibility
            && self
                .streaming
                .as_ref()
                .is_some_and(|streaming| streaming.cooked.is_some())
            && !self.renderer.as_ref().is_some_and(|renderer| {
                self.visibility_generation
                    == Some((physical_generation, renderer.device_generation()))
            }) {
            frame.cluster_capabilities().cloned()
        } else {
            None
        };
        // SAFETY: the standard painter is host code of the trusted tier: it needs the device for
        // `Renderer::encode_commands`. It keeps the contract of `PaintFrame::trusted`: the renderer
        // only creates and drops resources and records command buffers, which are pushed to the
        // frame's list here; every write is staged in `self.uploads` and performed by `upload`
        // through the section's sink; nothing here submits, presents, writes the queue, polls,
        // waits or maps, and the renderer is given no queue. What it keeps past the call is what
        // the contract allows: the renderer's clone of the device (a reference count, which
        // cannot drop the host's `ManuallyDrop` device) and the resources made on it, used by
        // later calls on the render thread under the same contract, and let go of in
        // `device_lost` (`Renderer::invalidate_device`).
        let TrustedPaint {
            device,
            view,
            commands,
        } = unsafe { frame.trusted() };
        self.apply();
        let covered = self.inbox.received();
        let start = *self.start.get_or_insert(target.time);
        if self.renderer.is_none() {
            let mut renderer = Renderer::new(device, self.settings);
            renderer.set_compile_thread_setup(Some(compile_thread_setup));
            self.initialize_profile_renderer(&mut renderer);
            self.renderer = Some(renderer);
        }
        let Some(renderer) = &mut self.renderer else {
            return Err(PaintError("initializing scene renderer".into()));
        };
        if let Some(streaming) = &mut self.streaming
            && let Err(error) = streaming.attach(renderer, &mut self.inbox, self.upload_budget)
        {
            self.inbox
                .report(format!("enabling streamed storage buffers: {error}"));
        }
        if let Some(streaming) = &mut self.streaming
            && let Some(cooked) = &mut streaming.cooked
        {
            if !streaming.active
                && self
                    .cooked_physical_device
                    .is_some_and(|old| old != physical_generation)
                && let Some(cap) = self.cooked_rebuild_budget
            {
                self.cooked_physical_device = Some(physical_generation);
                let budget = Budget::new(cap);
                match renderer.replace_streaming_device(budget.clone()) {
                    Ok(()) => {
                        streaming.budget = budget;
                        streaming.active = true;
                    }
                    Err(error) => self
                        .inbox
                        .report(format!("rebuilding the cooked stream ledger: {error}")),
                }
            }
            if streaming.active {
                cooked.activate(
                    renderer,
                    &mut self.inbox,
                    device,
                    physical_generation,
                    caps,
                    self.upload_budget.unwrap_or(COOKED_BYTES),
                );
                self.cooked_physical_device = Some(physical_generation);
                let generation = (physical_generation, renderer.device_generation());
                if cooked.active
                    && self.cluster_options.mode() != ClusterMode::Direct
                    && self.cluster_generation != Some(generation)
                {
                    renderer
                        .set_cluster_options(self.cluster_options, cluster_caps)
                        .map_err(|error| PaintError(format!("enabling clusters: {error}")))?;
                    self.cluster_generation = Some(generation);
                }
                if cooked.active
                    && self.visibility_mode != VisibilityMode::Disabled
                    && self.visibility_generation != Some(generation)
                {
                    renderer
                        .set_visibility_mode(self.visibility_mode, visibility_caps)
                        .map_err(|error| PaintError(format!("enabling visibility: {error}")))?;
                    self.visibility_generation = Some(generation);
                }
            }
        }
        self.service_streaming();
        let renderer = self.renderer.as_mut().expect("renderer initialized above");
        if !renderer.cooked_frame_available() {
            return Ok(());
        }
        renderer.set_time(target.time.since(start) as f64 / 1e9);
        if self.visibility_mode != VisibilityMode::Disabled {
            renderer.note_apple_frame(surface_generation, target.time.0);
        }
        let frame = FrameTarget {
            color_view: view,
            format: target.format,
            width: target.width,
            height: target.height,
        };
        let hooks: &mut dyn FrameHooks = match &mut self.hooks {
            Some(SceneHooks(hooks)) => hooks.as_mut(),
            None => &mut NoHooks,
        };
        let encoded = renderer.encode_commands(
            device,
            self.inbox.scene_mut(),
            &frame,
            hooks,
            &mut self.uploads,
        );
        // After the encode, which may change the scene (releasing CPU copies, for example).
        let revision = self.inbox.scene().revision();
        self.inbox
            .shared()
            .frames_encoded
            .fetch_add(1, Ordering::Relaxed);
        self.report_renderer_errors();
        match encoded {
            Ok((recorded, stats)) => {
                self.observe_profile_frame(device, [target.width, target.height], Some(&stats));
                self.publish(&stats);
                self.encoded = Some(Covered { covered, revision });
                self.encode_error = None;
                commands.extend(recorded);
                Ok(())
            }
            Err(error) => {
                if matches!(error, RenderError::Hook(_)) {
                    // Dropped here, on the render thread; the frame without them follows.
                    self.hooks = None;
                    self.redraw = true;
                    // The last report is of frames with these hooks: cleared, as for new
                    // hooks. Another failed frame keeps it (settings, hooks and device are
                    // those it describes), as `Renderer::effective_features` does.
                    self.inbox.shared().publish_features(None);
                    self.invalidate_profile_frame(false);
                }
                self.observe_profile_frame(device, [target.width, target.height], None);
                self.publish_profile(false);
                let message = format!("encoding a frame: {error}");
                self.report_encode_error(message.clone());
                Err(PaintError(message))
            }
        }
    }

    fn upload(&mut self, sink: &UploadSink<'_>) {
        if let (Some(streaming), Some(renderer)) = (&self.streaming, &mut self.renderer) {
            let ready = streaming
                .preflight(renderer, self.inbox.scene())
                .map_err(|error| error.to_string())
                .and_then(|stream| {
                    stream.map_or(Ok(()), |stream| {
                        sink.admit_stream(stream).map_err(|error| error.to_string())
                    })
                });
            if let Err(error) = ready {
                sink.refuse_frame();
                self.reset_discarded_uploads();
                self.applied_since_upload = 0;
                self.report_encode_error(format!("admitting streamed frame: {error}"));
                std::thread::current().unpark();
                return;
            }
        }
        self.upload_with(|uploads| sink.flush(uploads));
    }

    fn frame_dropped(&mut self) {
        self.drop_profile_encoding();
        self.encoded = None;
        if let Some(renderer) = &mut self.renderer {
            renderer.frame_dropped();
        }
        if let Some(SceneHooks(hooks)) = &mut self.hooks {
            hooks.frame_dropped();
        }
        self.uploads.defer_into(&mut self.deferred);
        // The staged writes now count as deferred; charge those bytes once on the next pass.
        self.applied_since_upload = 0;
        self.inbox
            .shared()
            .frames_dropped
            .fetch_add(1, Ordering::Relaxed);
        let limit = self.deferred_limit;
        let retention = self.inbox.scene().retention();
        match over_cap(retention, self.deferred.pending_bytes(), limit) {
            Deferred::Keep => {}
            Deferred::KeepOverLimit => {
                if !self.reported_over_limit {
                    self.reported_over_limit = true;
                    self.inbox.report(format!(
                        "more than {limit} bytes of dropped frames are kept until GPU work is \
                         admitted: their CPU copies were released"
                    ));
                }
            }
            Deferred::Discard => {
                // The renderer starts over and its hooks get a new generation.
                self.reset_discarded_uploads();
                self.inbox.report(format!(
                    "more than {limit} bytes of dropped frames: the scene is uploaded again"
                ));
            }
        }
        self.publish_deferred();
    }

    fn trim(&mut self) {
        self.trim_streaming(self.profile_stream_trim_target());
        if let Some(renderer) = &mut self.renderer {
            renderer.trim();
        }
        // An upload queue keeps the capacity of the largest frame it staged: give back what
        // it does not hold now. The queues are kept, not replaced: dropping one would discard
        // the batches of dropped frames it carries, and the renderer would re-create everything
        // they created or updated.
        self.uploads.shrink_to_fit();
        self.deferred.shrink_to_fit();
    }

    fn service(&mut self) -> bool {
        let applied = self.apply();
        let stream_backlog = self.service_streaming();
        std::mem::take(&mut self.resume_after_upload)
            || stream_backlog
            || (applied >= COMMANDS_PER_CALL && self.upload_allowance() != Some(0))
    }

    fn device_error(&mut self, message: &str) {
        self.inbox.report(format!(
            "the GPU device reported an error and the host stopped drawing: {message}"
        ));
    }
}

/// What an encoded frame covers: the commands taken so far, and the scene's revision.
#[derive(Clone, Copy, Debug)]
struct Covered {
    covered: u64,
    revision: u64,
}

/// What a dropped frame does with the writes kept for later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Deferred {
    /// Within the limit: kept.
    Keep,
    /// Over the limit, kept all the same: the scene released its CPU copies.
    KeepOverLimit,
    /// Over the limit: given up, and the scene uploaded again.
    Discard,
}

/// Whether `pending` bytes of dropped frames are kept. A scene that releases its CPU copies after
/// their upload keeps them whatever the limit: the renderer counts those resources as uploaded
/// and has nothing to upload them from again, so giving the writes up would lose them.
fn over_cap(retention: ResourceRetention, pending: u64, limit: u64) -> Deferred {
    match retention {
        _ if pending <= limit => Deferred::Keep,
        ResourceRetention::ReleaseAfterUpload => Deferred::KeepOverLimit,
        ResourceRetention::KeepCpuCopies => Deferred::Discard,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::glam::Mat4;
    use engine_core::{Color, primitives};
    use engine_render::MeshUsage;

    use crate::MaterialSpec;

    fn painter() -> (ScenePainter, SceneClient) {
        ScenePainter::new(ScenePainterConfig::default())
    }

    /// What an encoded frame that the host admitted leaves behind, without a device: the
    /// bookkeeping of `encode` and `upload`.
    fn draw(painter: &mut ScenePainter) {
        painter.apply();
        painter.encoded = Some(Covered {
            covered: painter.inbox.received(),
            revision: painter.inbox.scene().revision(),
        });
        painter.admitted();
    }

    #[test]
    fn streaming_bind_respects_the_fifo_prefix_and_the_frame_upload_ceiling() {
        use engine_render::streaming::{Cost, Key, SourceId, StreamLimits};

        let (mut painter, mut client) = painter();
        let cap = Cost {
            cpu: 32 << 20,
            staging: 1024,
            gpu: 1024,
            slots: 128,
        };
        let hub = StreamHub::new(Budget::new(cap), StreamLimits::default()).unwrap();
        painter
            .attach_streaming(&hub, Budget::new(cap), SessionLimits::default())
            .unwrap();
        painter.set_upload_budget(Some(16));
        let first = client.create_buffer(vec![0u8; 32]).unwrap();
        let second = client.create_buffer(vec![1u8; 16]).unwrap();
        let key = ResourceKey {
            source: SourceId {
                namespace: 19,
                version: 2,
            },
            key: Key {
                asset: 1,
                revision: 1,
                variant: 0,
                kind: 1,
                part: 0,
            },
        };
        assert!(matches!(
            painter.bind_stream_buffer(second, key),
            Err(SessionError::StaleTarget)
        ));
        assert!(painter.inbox().buffer_handle(first).is_some());
        assert!(painter.inbox().buffer_handle(second).is_none());
        assert_eq!(client.stats().queued_commands, 1);
        assert!(matches!(
            painter.bind_stream_buffer(first, key),
            Err(SessionError::TooLarge)
        ));
        painter.upload_with(|_| engine_render::UploadStats::default());
        assert!(painter.bind_stream_buffer(second, key).is_ok());
        assert_eq!(client.stats().queued_commands, 0);
    }

    #[test]
    fn an_idempotent_command_needs_no_frame() {
        let (mut painter, mut client) = painter();
        assert!(painter.wants_frame(), "the first frame");
        draw(&mut painter);
        assert!(!painter.wants_frame());
        assert!(client.is_idle());
        let clear = painter.inbox().scene().clear_color();
        client.set_clear_color(clear).unwrap();
        assert!(!client.is_idle(), "sent, not yet looked at");
        assert!(!painter.wants_frame(), "the same colour draws nothing");
        assert!(client.is_idle(), "and counts as drawn");
        client.set_clear_color(Color::rgb(0.5, 0.0, 0.0)).unwrap();
        assert!(painter.wants_frame(), "a new colour draws");
        assert!(painter.wants_frame(), "until a frame is admitted");
        assert!(!client.is_idle());
        draw(&mut painter);
        assert!(!painter.wants_frame());
        assert!(client.is_idle());
    }

    #[test]
    fn commands_not_applied_yet_draw_nothing_until_they_change_something() {
        let (mut painter, mut client) = painter();
        draw(&mut painter);
        // More than one call applies, all of them leaving the scene as drawn.
        let clear = painter.inbox().scene().clear_color();
        for _ in 0..COMMANDS_PER_CALL + 1 {
            client.set_clear_color(clear).unwrap();
        }
        assert!(!painter.wants_frame(), "one left to apply, nothing changed");
        assert!(!client.is_idle());
        assert!(
            !painter.wants_frame(),
            "the rest applied: satisfied without a frame"
        );
        assert!(client.is_idle());
        // A change among commands still waiting draws at once.
        client.set_clear_color(Color::rgb(0.0, 0.0, 0.5)).unwrap();
        for _ in 0..COMMANDS_PER_CALL {
            client.set_clear_color(Color::rgb(0.0, 0.0, 0.5)).unwrap();
        }
        assert!(painter.wants_frame(), "a change applied");
        draw(&mut painter);
        assert!(!painter.wants_frame());
        assert!(client.is_idle());
    }

    #[test]
    fn an_equal_level_of_detail_needs_no_frame() {
        let (mut painter, mut client) = painter();
        let mesh = client
            .create_mesh(primitives::cube(1.0), MeshUsage::Static)
            .unwrap();
        let coarse = client
            .create_mesh(primitives::cube(0.5), MeshUsage::Static)
            .unwrap();
        let material = client
            .create_material(MaterialSpec::lit(Color::RED))
            .unwrap();
        let node = client.create_node(mesh, material, Mat4::IDENTITY).unwrap();
        let lod = || crate::LodSpec::new(vec![crate::LodLevelSpec::new(coarse, 10.0)]);
        client.set_node_lod(node, Some(lod())).unwrap();
        assert!(painter.wants_frame());
        draw(&mut painter);
        let revision = painter.inbox().scene().revision();
        client.set_node_lod(node, Some(lod())).unwrap();
        client.set_node_lod(node, Some(lod())).unwrap();
        assert!(!painter.wants_frame(), "the same policy draws nothing");
        assert_eq!(painter.inbox().scene().revision(), revision);
        assert!(client.is_idle());
        client.set_node_lod(node, None).unwrap();
        assert!(painter.wants_frame(), "a change draws");
        draw(&mut painter);
        client.set_node_lod(node, None).unwrap();
        assert!(!painter.wants_frame(), "cleared twice draws once");
    }

    #[test]
    fn an_explicit_frame_request_still_draws() {
        let (mut painter, mut client) = painter();
        draw(&mut painter);
        client.request_frame();
        assert!(painter.wants_frame());
        // A dropped frame satisfies nothing: the request stays.
        painter.encoded = None;
        assert!(painter.wants_frame());
        draw(&mut painter);
        assert!(!painter.wants_frame());
        assert!(client.is_idle());
    }

    #[test]
    fn equal_render_settings_need_no_frame_and_new_ones_do() {
        let (mut painter, mut client) = painter();
        draw(&mut painter);
        let settings = painter.settings;
        client.set_render_settings(settings).unwrap();
        assert!(!painter.wants_frame());
        let mut other = settings;
        other.sample_count = if settings.sample_count == 1 { 4 } else { 1 };
        client.set_render_settings(other).unwrap();
        assert!(painter.wants_frame());
    }

    #[test]
    fn a_change_dropped_with_its_frame_is_drawn_later() {
        let (mut painter, mut client) = painter();
        draw(&mut painter);
        client.set_clear_color(Color::rgb(0.0, 0.5, 0.0)).unwrap();
        assert!(painter.wants_frame());
        // Encoded, then dropped: not admitted.
        painter.encoded = Some(Covered {
            covered: painter.inbox.received(),
            revision: painter.inbox.scene().revision(),
        });
        painter.encoded = None;
        assert!(painter.wants_frame(), "still owed");
        assert!(!client.is_idle());
    }

    #[test]
    fn service_applies_what_waits_without_a_frame() {
        let (mut painter, mut client) = painter();
        let mesh = client
            .create_mesh(primitives::cube(1.0), MeshUsage::Static)
            .unwrap();
        let material = client
            .create_material(MaterialSpec::lit(Color::RED))
            .unwrap();
        client.create_node(mesh, material, Mat4::IDENTITY).unwrap();
        assert!(client.stats().queued_bytes > 0);
        assert!(!painter.service(), "all of it in one call");
        assert_eq!(painter.inbox().scene().node_count(), 1);
        assert_eq!(client.stats().queued_bytes, 0);
        assert!(!client.is_idle(), "applied is not drawn");
        // More than one call applies: the render thread is told to look again.
        for _ in 0..COMMANDS_PER_CALL + 1 {
            client.set_clear_color(Color::BLACK).unwrap();
        }
        assert!(painter.service());
        assert!(!painter.service());
        assert_eq!(client.stats().queued_commands, 0);
    }

    #[test]
    fn a_device_error_reaches_the_application() {
        let (mut painter, client) = painter();
        painter.device_error("Buffer is too small for @binding(0)");
        let error = client.poll_error().unwrap();
        assert!(
            error.contains("Buffer is too small for @binding(0)"),
            "{error}"
        );
        assert_eq!(client.poll_error(), None);
    }

    #[test]
    fn the_same_encode_error_is_reported_once_while_it_repeats() {
        let (mut painter, client) = painter();
        for _ in 0..3 {
            painter.report_encode_error("encoding a frame: a".to_owned());
        }
        painter.report_encode_error("encoding a frame: b".to_owned());
        painter.report_encode_error("encoding a frame: a".to_owned());
        let errors: Vec<String> = std::iter::from_fn(|| client.poll_error()).collect();
        assert_eq!(
            errors,
            [
                "encoding a frame: a",
                "encoding a frame: b",
                "encoding a frame: a"
            ]
        );
    }

    #[test]
    fn a_trim_keeps_the_upload_queues() {
        let (mut painter, _client) = painter();
        // Both queues used, both empty. Replacing the deferred queue would discard the batches
        // of dropped frames it carries (see `engine_render::upload`).
        let ScenePainter {
            uploads, deferred, ..
        } = &mut painter;
        uploads.defer_into(deferred);
        assert_eq!(painter.uploads.flush_count(), 1);
        painter.trim();
        assert_eq!(painter.uploads.flush_count(), 1, "the same queue, shrunk");
        assert!(painter.uploads.is_empty() && painter.deferred.is_empty());
    }

    #[test]
    fn the_published_features_are_cleared_by_new_settings_hooks_and_device_loss() {
        let (mut painter, mut client) = painter();
        // What a frame publishes (`publish`), without a device.
        let report = engine_render::EffectiveFeatures::unpack((1 << 63) | (4 << 28) | (4 << 36))
            .expect("a report");
        let publish =
            |painter: &ScenePainter| painter.inbox.shared().publish_features(Some(report));
        publish(&painter);
        assert_eq!(client.effective_features(), Some(report));

        // Equal settings keep it.
        client.set_render_settings(painter.settings).unwrap();
        painter.apply();
        assert_eq!(client.effective_features(), Some(report));
        // New ones clear it, once the render thread applies them.
        let mut other = painter.settings;
        other.depth_prepass = !other.depth_prepass;
        client.set_render_settings(other).unwrap();
        assert_eq!(client.effective_features(), Some(report), "not applied yet");
        painter.apply();
        assert_eq!(client.effective_features(), None);

        publish(&painter);
        client.set_frame_hooks(None);
        painter.apply();
        assert_eq!(client.effective_features(), None, "new hooks");

        publish(&painter);
        painter.device_lost();
        assert_eq!(client.effective_features(), None, "a lost device");
    }

    /// A Metal device for the tests that need one; `None` (skipped) without an adapter, unless
    /// `W3D_REQUIRE_GPU` is set.
    pub(super) fn metal() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()));
        let Ok(adapter) = adapter else {
            assert!(
                std::env::var_os("W3D_REQUIRE_GPU").is_none(),
                "W3D_REQUIRE_GPU is set but there is no Metal adapter"
            );
            return None;
        };
        Some(
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("a device"),
        )
    }

    #[test]
    fn service_stops_at_the_budget_without_an_admitted_frame() {
        let (mut painter, mut client) = painter();
        let before = client.create_buffer(vec![0; 16]).unwrap();
        client.set_upload_budget(Some(32));
        let crossing = client.create_buffer(vec![0; 20]).unwrap();
        let after = client.create_buffer(vec![0; 4]).unwrap();
        // The setting itself takes effect in order, including bytes already applied.
        assert!(!painter.service());
        assert!(painter.inbox().buffer_handle(before).is_some());
        assert!(painter.inbox().buffer_handle(crossing).is_some());
        assert!(painter.inbox().buffer_handle(after).is_none());
        assert_eq!(client.stats().queued_commands, 1);
        assert!(
            !painter.service(),
            "another pass still cannot advance the scene"
        );
        assert_eq!(client.stats().queued_commands, 1);
    }

    #[test]
    fn on_demand_uploads_budgeted_prefixes_without_further_client_calls() {
        use engine_core::ImageData;
        use engine_render::TextureOptions;

        let Some((device, queue)) = metal() else {
            return;
        };
        let (mut painter, mut client) = painter();
        const MIB: u64 = 1 << 20;
        const BUDGET: u64 = 2 * MIB;
        painter.set_upload_budget(Some(BUDGET));
        let textures: Vec<_> = (0..5)
            .map(|_| {
                client
                    .create_texture(
                        ImageData::solid(Color::WHITE, 512, 512).unwrap(),
                        TextureOptions::NEAREST,
                    )
                    .unwrap()
            })
            .collect();
        let cube = primitives::cube(1.0);
        let geometry_bytes =
            cube.vertex_data.len() as u64 + cube.indices.as_ref().unwrap().as_bytes().len() as u64;
        let mesh = client.create_mesh(cube, MeshUsage::Static).unwrap();
        let mut material = MaterialSpec::unlit(Color::RED);
        material.textures[0] = Some(textures[4]);
        let material = client.create_material(material).unwrap();
        let node = client.create_node(mesh, material, Mat4::IDENTITY).unwrap();
        let format = wgpu::TextureFormat::Bgra8Unorm;
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("budget test drawable"),
            size: wgpu::Extent3d {
                width: 8,
                height: 8,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            texture_binding_view_dimension: None,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        let generation = engine_render::ext::next_generation();

        // Drive the painter in on-demand order. Only the first pass has a client wake.
        let mut peak = 0;
        for (frame, texture_writes) in [2, 2, 1].into_iter().enumerate() {
            assert_eq!(
                painter.service(),
                frame > 0,
                "a follow-up requested by the prior upload"
            );
            assert!(painter.wants_frame());
            let mut commands = Vec::new();
            let mut target = PaintFrame::new(
                &device,
                generation,
                &view,
                format,
                (8, 8),
                1.0,
                Nanos(frame as u64 + 1),
                &mut commands,
            );
            painter.encode(&mut target).unwrap();
            assert_eq!(commands.len(), 1);

            let last = frame == 2;
            assert_eq!(painter.inbox().mesh_handle(mesh).is_some(), last);
            assert_eq!(painter.inbox().node_handle(node).is_some(), last);
            let encoded = client.stats();
            assert_eq!(encoded.nodes_drawn, u32::from(last));
            assert_eq!(encoded.gpu_textures, [2, 4, 5][frame]);
            let mut writes = 0;
            painter.upload_with(|uploads| {
                let stats = uploads.flush(&queue);
                if last && stats.texture_writes != 0 {
                    assert!(
                        stats.bytes >= MIB + geometry_bytes,
                        "mesh and texture are written in the node's frame"
                    );
                }
                writes += stats.texture_writes;
                stats
            });
            // The first frame also stages the renderer's fallback texture.
            assert!(writes >= texture_writes);
            // The section writes all staged data before submitting the draw.
            queue.submit(commands);

            let stats = client.stats();
            assert!(stats.upload_bytes_last_frame >= texture_writes as u64 * MIB);
            assert!(stats.upload_bytes_last_frame <= BUDGET + MIB);
            peak = peak.max(stats.upload_bytes_last_frame);
            assert_eq!(stats.upload_bytes_peak_frame, peak);
            assert_eq!(client.is_idle(), last);
        }
        assert!(!painter.service(), "no further pass requested");
        assert!(!painter.wants_frame(), "the scene is idle");
        assert_eq!(client.stats().frames_encoded, 3);
        assert_eq!(client.stats().queued_commands, 0);
    }

    #[test]
    fn deferred_writes_reduce_the_next_allowance_and_are_reported() {
        let Some((device, queue)) = metal() else {
            return;
        };
        let (mut painter, mut client) = painter();
        painter.set_upload_budget(Some(16));
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dropped upload"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        painter.uploads.stage_buffer(&buffer, 0, &[0; 8]).unwrap();
        painter.applied_since_upload = 8; // The payload that was staged above.
        painter.frame_dropped();
        assert_eq!(
            painter.upload_allowance(),
            Some(8),
            "deferred bytes counted once"
        );
        assert_eq!(client.stats().deferred_bytes, 8);
        assert_eq!(client.stats().deferred_bytes_peak, 8);
        assert_eq!(client.stats().deferred_bytes_total, 0);
        assert_eq!(client.stats().upload_bytes_last_frame, 0);

        let first = client.create_buffer(vec![0; 8]).unwrap();
        let next = client.create_buffer(vec![0; 8]).unwrap();
        assert!(!painter.service());
        assert!(painter.inbox().buffer_handle(first).is_some());
        assert!(painter.inbox().buffer_handle(next).is_none());
        painter.uploads.stage_buffer(&buffer, 8, &[0; 8]).unwrap();
        painter.upload_with(|uploads| uploads.flush(&queue));
        queue.submit([]);
        let stats = client.stats();
        assert_eq!(stats.upload_bytes_last_frame, 16);
        assert_eq!(stats.upload_bytes_peak_frame, 16);
        assert_eq!(stats.upload_bytes_total, 16);
        assert_eq!(stats.deferred_bytes, 0);
        assert_eq!(stats.deferred_bytes_peak, 8);
        assert_eq!(stats.deferred_bytes_total, 8);

        assert!(painter.service());
        assert!(painter.inbox().buffer_handle(next).is_some());
    }

    fn some_report() -> engine_render::EffectiveFeatures {
        engine_render::EffectiveFeatures::unpack((1 << 63) | (4 << 28) | (4 << 36))
            .expect("a report")
    }

    /// Hooks whose stage fails: the frame fails with `RenderError::Hook` and the painter drops
    /// them.
    struct FailingHooks;

    impl engine_render::FrameHooks for FailingHooks {
        fn stages(&mut self) -> engine_render::FrameStages {
            engine_render::FrameStages::NONE.with(engine_render::FrameStage::AfterMainPass)
        }

        fn encode_stage(
            &mut self,
            _: engine_render::FrameStage,
            _: &mut engine_render::FrameContext<'_>,
        ) -> Result<(), String> {
            Err("refused on purpose".to_owned())
        }
    }

    /// A report of frames with hooks that a failure drops is cleared with them, as new hooks
    /// clear it. Skipped without a Metal adapter, unless `W3D_REQUIRE_GPU` is set.
    #[test]
    fn hooks_dropped_after_their_error_clear_the_published_features() {
        let Some((device, _queue)) = metal() else {
            return;
        };
        let (mut painter, mut client) = painter();
        client.set_frame_hooks(Some(Box::new(FailingHooks)));
        painter.apply();
        // A frame with these hooks was reported.
        painter.inbox.shared().publish_features(Some(some_report()));
        let format = wgpu::TextureFormat::Bgra8Unorm;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("drawable"),
            size: wgpu::Extent3d {
                width: 8,
                height: 8,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&Default::default());
        let mut commands = Vec::new();
        let mut frame = PaintFrame::new(
            &device,
            engine_render::ext::next_generation(),
            &view,
            format,
            (8, 8),
            1.0,
            Nanos(1),
            &mut commands,
        );
        let failed = painter.encode(&mut frame);
        assert!(
            failed
                .as_ref()
                .is_err_and(|e| e.0.contains("refused on purpose")),
            "{failed:?}"
        );
        assert!(commands.is_empty(), "a failed stage leaves no commands");
        assert!(painter.hooks.is_none(), "dropped");
        assert_eq!(client.effective_features(), None);
    }

    /// Dropped frames over the limit are given up and the renderer starts over, as after a
    /// device loss: the report is cleared. Skipped without a Metal adapter, unless
    /// `W3D_REQUIRE_GPU` is set.
    #[test]
    fn discarded_dropped_frames_clear_the_published_features() {
        let Some((device, _queue)) = metal() else {
            return;
        };
        let (mut painter, client) = painter();
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staged"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        painter
            .uploads
            .stage_buffer(&buffer, 0, &[0; 16])
            .expect("staged");
        painter.set_deferred_limit(0);
        painter.inbox.shared().publish_features(Some(some_report()));
        painter.frame_dropped();
        assert!(painter.deferred.is_empty(), "discarded");
        assert_eq!(client.effective_features(), None);
        assert!(
            client
                .poll_error()
                .is_some_and(|e| e.contains("uploaded again"))
        );
    }

    #[test]
    fn over_cap_keeps_what_a_released_scene_cannot_upload_again() {
        use ResourceRetention::{KeepCpuCopies, ReleaseAfterUpload};
        assert_eq!(over_cap(KeepCpuCopies, 1024, 1024), Deferred::Keep);
        assert_eq!(over_cap(ReleaseAfterUpload, 1024, 1024), Deferred::Keep);
        assert_eq!(over_cap(KeepCpuCopies, 1025, 1024), Deferred::Discard);
        assert_eq!(
            over_cap(ReleaseAfterUpload, 1025, 1024),
            Deferred::KeepOverLimit
        );
        assert_eq!(
            over_cap(ReleaseAfterUpload, u64::MAX, 0),
            Deferred::KeepOverLimit
        );
    }
}
