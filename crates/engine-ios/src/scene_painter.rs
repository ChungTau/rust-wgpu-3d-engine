//! The standard painter: an `engine-render` scene, drawn through the host.
use std::sync::atomic::Ordering;

use engine_render::{FrameTarget, NoHooks, RenderSettings, Renderer, UploadQueue};

use crate::painter::{PaintError, PaintTarget, Painter};
use crate::scene_client::{scene_channel, SceneClient, SceneInbox, ScenePainterConfig};
use crate::time::Nanos;
use crate::UploadSink;

/// Commands applied per call of `wants_frame` or `encode`, so that a burst delays a frame by a
/// bounded amount of work. What is left waits for the next call, and the frame after.
pub const COMMANDS_PER_CALL: usize = 4096;

/// Bytes of dropped frames kept for later at most. Beyond this the painter gives them up and the
/// renderer realises the scene again from its CPU copies (resources released after their upload
/// are then reported missing).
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
        // Writes to the lost device's resources: nothing may perform them on another device.
        self.uploads.discard();
        self.deferred.discard();
        self.encoded = None;
        self.redraw = true;
    }

    fn wants_frame(&mut self) -> bool {
        self.inbox.apply(COMMANDS_PER_CALL);
        let requested = self.inbox.shared().requested.load(Ordering::Acquire);
        self.redraw || requested > self.satisfied
    }

    fn encode(
        &mut self,
        device: &wgpu::Device,
        target: &PaintTarget<'_>,
    ) -> Result<wgpu::CommandBuffer, PaintError> {
        self.inbox.apply(COMMANDS_PER_CALL);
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
        let encoded = renderer.encode(
            device,
            self.inbox.scene_mut(),
            &frame,
            &mut NoHooks,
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
                Ok(frame.commands)
            }
            Err(error) => {
                let message = format!("encoding a frame: {error}");
                self.inbox.report(message.clone());
                Err(PaintError(message))
            }
        }
    }

    fn upload(&mut self, sink: &UploadSink<'_>) {
        // Older writes first: a newer write to the same bytes wins.
        let deferred = self.deferred.flush(sink.queue());
        let staged = self.uploads.flush(sink.queue());
        let shared = self.inbox.shared();
        shared
            .upload_bytes
            .fetch_add(deferred.bytes + staged.bytes, Ordering::Relaxed);
        shared
            .deferred_bytes
            .fetch_add(deferred.bytes, Ordering::Relaxed);
        if let Some(covered) = self.encoded.take() {
            self.satisfied = covered;
            self.redraw = false;
            shared.satisfied.store(covered, Ordering::Release);
        }
    }

    fn frame_dropped(&mut self) {
        self.encoded = None;
        self.uploads.defer_into(&mut self.deferred);
        self.inbox
            .shared()
            .frames_dropped
            .fetch_add(1, Ordering::Relaxed);
        if self.deferred.pending_bytes() > MAX_DEFERRED_BYTES {
            self.deferred.discard();
            if let Some(renderer) = &mut self.renderer {
                renderer.invalidate_device();
            }
            self.inbox.report(format!(
                "more than {MAX_DEFERRED_BYTES} bytes of dropped frames: the scene is uploaded again"
            ));
        }
    }

    fn trim(&mut self) {
        if let Some(renderer) = &mut self.renderer {
            renderer.trim();
        }
    }
}
