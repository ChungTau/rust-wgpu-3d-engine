//! The standard painter: an `engine-render` scene, drawn through the host.
use std::sync::atomic::Ordering;

use engine_render::{
    FrameHooks, FrameTarget, NoHooks, RenderError, RenderSettings, Renderer, ResourceRetention,
    UploadQueue,
};

use crate::painter::{PaintError, PaintTarget, Painter};
use crate::scene_client::{scene_channel, SceneClient, SceneHooks, SceneInbox, ScenePainterConfig};
use crate::time::Nanos;
use crate::UploadSink;

/// Commands applied per call of `wants_frame` or `encode`, so that a burst delays a frame by a
/// bounded amount of work. What is left waits for the next call, and the frame after.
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
/// * [`wants_frame`](Painter::wants_frame) and [`encode`](Painter::encode) apply waiting
///   commands, a bounded number per call, in the order they were sent;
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
///   CPU copies.
///
/// The painter publishes which of the client's commands the last admitted frame drew, so the UI
/// thread can tell an idle scene ([`SceneClient::is_idle`]) without asking the render thread.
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
    /// The commands the frame last encoded covers, until it is admitted or dropped.
    encoded: Option<u64>,
    /// The commands covered by the last admitted frame.
    satisfied: u64,
    /// A frame is owed whatever the commands: a new device.
    redraw: bool,
    /// When the first frame began; the shaders' time counts from it.
    start: Option<Nanos>,
    /// The frame hooks, if any.
    hooks: Option<SceneHooks>,
    /// Bytes of dropped frames kept for later at most (see [`over_cap`] for the exception).
    deferred_limit: u64,
    /// Kept over the limit was reported since the last admitted frame.
    reported_over_limit: bool,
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
            redraw: true,
            start: None,
            hooks: None,
            deferred_limit: MAX_DEFERRED_BYTES,
            reported_over_limit: false,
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

    /// Bytes of dropped frames kept for later at most, [`MAX_DEFERRED_BYTES`] unless set.
    pub fn set_deferred_limit(&mut self, bytes: u64) {
        self.deferred_limit = bytes;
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

    /// Applies waiting commands, and takes the frame hooks and render settings they set.
    fn apply(&mut self) {
        self.inbox.apply(COMMANDS_PER_CALL);
        if let Some(settings) = self.inbox.take_render_settings() {
            self.settings = settings;
            if let Some(renderer) = &mut self.renderer {
                renderer.set_settings(settings);
            }
        }
        if let Some(hooks) = self.inbox.take_frame_hooks() {
            // The hooks replaced are dropped here, on the render thread.
            self.hooks = hooks;
            self.redraw = true;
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
    fn device_ready(&mut self, _: &wgpu::Device, _: wgpu::TextureFormat) {
        // The renderer is made, or re-made after a loss, by the next encode, with the device
        // that encode is given.
        self.redraw = true;
    }

    fn device_lost(&mut self) {
        if let Some(renderer) = &mut self.renderer {
            renderer.invalidate_device();
        }
        if let Some(SceneHooks(hooks)) = &mut self.hooks {
            hooks.device_lost();
        }
        // Writes to the lost device's resources: nothing may perform them on another device.
        self.uploads.discard();
        self.deferred.discard();
        self.encoded = None;
        self.redraw = true;
    }

    fn wants_frame(&mut self) -> bool {
        self.apply();
        let requested = self.inbox.shared().requested.load(Ordering::Acquire);
        self.redraw || requested > self.satisfied
    }

    fn encode(
        &mut self,
        device: &wgpu::Device,
        target: &PaintTarget<'_>,
    ) -> Result<wgpu::CommandBuffer, PaintError> {
        let mut commands = Vec::with_capacity(1);
        self.encode_all(device, target, &mut commands)?;
        match (commands.pop(), commands.is_empty()) {
            (Some(commands), true) => Ok(commands),
            _ => Err(PaintError(
                "the frame hooks record stages: the frame is several command buffers".into(),
            )),
        }
    }

    fn encode_all(
        &mut self,
        device: &wgpu::Device,
        target: &PaintTarget<'_>,
        commands: &mut Vec<wgpu::CommandBuffer>,
    ) -> Result<(), PaintError> {
        self.apply();
        let covered = self.inbox.received();
        let start = *self.start.get_or_insert(target.time);
        let settings = self.settings;
        let renderer = self
            .renderer
            .get_or_insert_with(|| Renderer::new(device, settings));
        renderer.set_time(target.time.since(start) as f64 / 1e9);
        let frame = FrameTarget {
            color_view: target.view,
            format: target.format,
            width: target.width,
            height: target.height,
        };
        let hooks: &mut dyn FrameHooks = match &mut self.hooks {
            Some(SceneHooks(hooks)) => hooks.as_mut(),
            None => &mut NoHooks,
        };
        let encoded = renderer.encode_frame(
            device,
            self.inbox.scene_mut(),
            &frame,
            hooks,
            &mut self.uploads,
        );
        self.inbox
            .shared()
            .frames_encoded
            .fetch_add(1, Ordering::Relaxed);
        self.report_renderer_errors();
        match encoded {
            Ok(frame) => {
                self.publish(&frame.stats);
                self.encoded = Some(covered);
                commands.extend(frame.commands);
                Ok(())
            }
            Err(error) => {
                if matches!(error, RenderError::Hook(_)) {
                    // Dropped here, on the render thread; the frame without them follows.
                    self.hooks = None;
                    self.redraw = true;
                }
                let message = format!("encoding a frame: {error}");
                self.inbox.report(message.clone());
                Err(PaintError(message))
            }
        }
    }

    fn upload(&mut self, sink: &UploadSink<'_>) {
        // Older writes first: a newer write to the same bytes wins.
        let deferred = sink.flush(&mut self.deferred);
        let staged = sink.flush(&mut self.uploads);
        let shared = self.inbox.shared();
        shared
            .upload_bytes
            .fetch_add(deferred.bytes + staged.bytes, Ordering::Relaxed);
        shared
            .deferred_bytes
            .fetch_add(deferred.bytes, Ordering::Relaxed);
        self.reported_over_limit = false;
        if let Some(covered) = self.encoded.take() {
            self.satisfied = covered;
            self.redraw = false;
            shared.satisfied.store(covered, Ordering::Release);
        }
    }

    fn frame_dropped(&mut self) {
        self.encoded = None;
        if let Some(renderer) = &mut self.renderer {
            renderer.frame_dropped();
        }
        if let Some(SceneHooks(hooks)) = &mut self.hooks {
            hooks.frame_dropped();
        }
        self.uploads.defer_into(&mut self.deferred);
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
                self.deferred.discard();
                if let Some(renderer) = &mut self.renderer {
                    renderer.invalidate_device();
                }
                self.inbox.report(format!(
                    "more than {limit} bytes of dropped frames: the scene is uploaded again"
                ));
            }
        }
    }

    fn trim(&mut self) {
        if let Some(renderer) = &mut self.renderer {
            renderer.trim();
        }
    }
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
