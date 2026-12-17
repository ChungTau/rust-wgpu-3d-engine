//! What a client and its inbox share: [`SceneStats`] as published, the atomics behind them, and
//! the bounded error queue that the render thread only ever `try_lock`s.
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use engine_render::EffectiveFeatures;

use super::command::queued;
use super::{SceneCommand, MAX_QUEUED_ERRORS};

/// Counters of a scene drawn through the host, as last published by the render thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SceneStats {
    /// Frames encoded, whether submitted or dropped.
    pub frames_encoded: u64,
    /// Encoded frames that were dropped instead of submitted.
    pub frames_dropped: u64,
    /// Commands applied to the scene.
    pub commands_applied: u64,
    /// Errors handed to the UI thread's queue.
    pub errors_queued: u64,
    /// Errors dropped because the queue was full.
    pub errors_dropped: u64,
    /// Bytes written to the GPU by admitted frames.
    pub upload_bytes_total: u64,
    /// Bytes written to the GPU by the last admitted frame, including deferred writes.
    pub upload_bytes_last_frame: u64,
    /// The most bytes written to the GPU by any one admitted frame.
    pub upload_bytes_peak_frame: u64,
    /// Bytes of dropped frames that were kept and written with a later frame.
    pub deferred_bytes_total: u64,
    /// Bytes of dropped frames kept now, waiting for an admitted frame.
    pub deferred_bytes: u64,
    /// The most bytes of dropped frames kept for a later frame at any one time.
    pub deferred_bytes_peak: u64,
    /// Draw calls of the last frame.
    pub draw_calls: u32,
    /// Instances of the last frame.
    pub instances: u32,
    /// Triangles of the last frame.
    pub triangles: u64,
    /// Nodes drawn by the last frame.
    pub nodes_drawn: u32,
    /// The MSAA sample count in use.
    pub sample_count: u32,
    /// Draw calls of the last frame's depth prepass
    /// ([`RenderStats::prepass_draw_calls`](engine_render::RenderStats::prepass_draw_calls)).
    pub prepass_draw_calls: u32,
    /// Ambient occlusion passes of the last frame (2 with ambient occlusion, otherwise 0).
    pub ambient_occlusion_passes: u32,
    /// Nodes the last frame drew with a coarser level of detail.
    pub nodes_lod_reduced: u32,
    /// Nodes the last frame hid beyond their level of detail's cull distance.
    pub nodes_lod_culled: u32,
    /// Draws whose instances the last frame's occlusion culling tested on the GPU.
    pub occlusion_culled_draws: u32,
    /// Instances of those draws.
    pub occlusion_tested_instances: u32,
    /// Local lights the last frame shaded with.
    pub local_lights: u32,
    /// Columns of the light grid the last frame culled its local lights with (64 × 64), or 0.
    pub light_tiles: u32,
    /// Draw calls of the last frame that added to the order-independent transparency sums.
    pub transparency_draw_calls: u32,
    /// Live GPU meshes.
    pub gpu_meshes: u32,
    /// Live GPU textures.
    pub gpu_textures: u32,
    /// Live GPU storage buffers.
    pub gpu_buffers: u32,
    /// Compiled shader modules.
    pub gpu_shaders: u32,
    /// Realised materials.
    pub gpu_materials: u32,
    /// Cached render pipelines.
    pub gpu_pipelines: u32,
    /// Length of the renderer's mirror tables (bounded under churn).
    pub gpu_mirror_slots: u32,
    /// Commands sent, plus frame requests.
    pub requested: u64,
    /// Of those, the ones that an admitted frame drew, or that changed nothing it drew.
    pub satisfied: u64,
    /// Commands sent and not yet applied by the render thread.
    pub queued_commands: u64,
    /// Bytes those commands take up: each command's own size and the data it owns
    /// ([`SceneCommand::payload_bytes`](super::SceneCommand::payload_bytes)). Counted against
    /// the client's queue limit ([`SceneClient::set_queue_limit`](super::SceneClient::set_queue_limit)).
    pub queued_bytes: u64,
    /// The most [`queued_bytes`](Self::queued_bytes) ever reached.
    pub peak_queued_bytes: u64,
}

/// Shared between a client and its inbox (or painter): atomics, and the error queue.
#[derive(Debug, Default)]
pub(crate) struct Shared {
    /// Commands and frame requests sent; raised before each send.
    pub(crate) requested: AtomicU64,
    /// Of those, the ones covered by the last admitted frame.
    pub(crate) satisfied: AtomicU64,
    pub(crate) frames_encoded: AtomicU64,
    pub(crate) frames_dropped: AtomicU64,
    pub(crate) commands_applied: AtomicU64,
    pub(crate) errors_queued: AtomicU64,
    pub(crate) errors_dropped: AtomicU64,
    pub(crate) upload_bytes: AtomicU64,
    pub(crate) upload_bytes_last_frame: AtomicU64,
    pub(crate) upload_bytes_peak_frame: AtomicU64,
    pub(crate) deferred_bytes_total: AtomicU64,
    pub(crate) deferred_bytes: AtomicU64,
    pub(crate) deferred_bytes_peak: AtomicU64,
    pub(crate) draw_calls: AtomicU64,
    pub(crate) instances: AtomicU64,
    pub(crate) triangles: AtomicU64,
    pub(crate) nodes_drawn: AtomicU64,
    pub(crate) sample_count: AtomicU64,
    /// The optional passes' counters of the last frame, in [`SceneStats`] order from
    /// `prepass_draw_calls` to `transparency_draw_calls`.
    pub(crate) passes: [AtomicU64; 9],
    pub(crate) gpu: [AtomicU64; 7],
    /// What the last encoded frame ran, [`EffectiveFeatures::pack`]ed; 0 while unknown (no frame
    /// yet, or new settings, frame hooks or device since). One atomic, so a reader sees one
    /// frame's whole report.
    features: AtomicU64,
    /// Commands sent and not yet applied, and the bytes they take up (raised by the client
    /// before each send, lowered by the inbox as it takes each one), and the most bytes ever.
    pub(super) queued_commands: AtomicU64,
    pub(super) queued_bytes: AtomicU64,
    pub(super) peak_queued_bytes: AtomicU64,
    pub(super) errors: Mutex<VecDeque<String>>,
}

fn load(value: &AtomicU64) -> u64 {
    value.load(Ordering::Relaxed)
}

fn load32(value: &AtomicU64) -> u32 {
    u32::try_from(load(value)).unwrap_or(u32::MAX)
}

impl Shared {
    pub(super) fn stats(&self) -> SceneStats {
        SceneStats {
            frames_encoded: load(&self.frames_encoded),
            frames_dropped: load(&self.frames_dropped),
            commands_applied: load(&self.commands_applied),
            errors_queued: load(&self.errors_queued),
            errors_dropped: load(&self.errors_dropped),
            upload_bytes_total: load(&self.upload_bytes),
            upload_bytes_last_frame: load(&self.upload_bytes_last_frame),
            upload_bytes_peak_frame: load(&self.upload_bytes_peak_frame),
            deferred_bytes_total: load(&self.deferred_bytes_total),
            deferred_bytes: load(&self.deferred_bytes),
            deferred_bytes_peak: load(&self.deferred_bytes_peak),
            draw_calls: load32(&self.draw_calls),
            instances: load32(&self.instances),
            triangles: load(&self.triangles),
            nodes_drawn: load32(&self.nodes_drawn),
            sample_count: load32(&self.sample_count),
            prepass_draw_calls: load32(&self.passes[0]),
            ambient_occlusion_passes: load32(&self.passes[1]),
            nodes_lod_reduced: load32(&self.passes[2]),
            nodes_lod_culled: load32(&self.passes[3]),
            occlusion_culled_draws: load32(&self.passes[4]),
            occlusion_tested_instances: load32(&self.passes[5]),
            local_lights: load32(&self.passes[6]),
            light_tiles: load32(&self.passes[7]),
            transparency_draw_calls: load32(&self.passes[8]),
            gpu_meshes: load32(&self.gpu[0]),
            gpu_textures: load32(&self.gpu[1]),
            gpu_buffers: load32(&self.gpu[2]),
            gpu_shaders: load32(&self.gpu[3]),
            gpu_materials: load32(&self.gpu[4]),
            gpu_pipelines: load32(&self.gpu[5]),
            gpu_mirror_slots: load32(&self.gpu[6]),
            requested: self.requested.load(Ordering::Acquire),
            satisfied: self.satisfied.load(Ordering::Acquire),
            queued_commands: load(&self.queued_commands),
            queued_bytes: self.queued_bytes.load(Ordering::Acquire),
            peak_queued_bytes: load(&self.peak_queued_bytes),
        }
    }

    /// Render thread: publishes what the frame just encoded ran, or that it is unknown
    /// (`None`).
    #[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
    pub(crate) fn publish_features(&self, features: Option<EffectiveFeatures>) {
        let bits = features.map_or(0, |features| features.pack());
        self.features.store(bits, Ordering::Release);
    }

    /// What the render thread published last ([`Shared::publish_features`]).
    pub(super) fn features(&self) -> Option<EffectiveFeatures> {
        EffectiveFeatures::unpack(self.features.load(Ordering::Acquire))
    }

    /// Client: a command of `bytes` is about to be sent (see [`Queued`]).
    fn enqueue(&self, bytes: u64) {
        self.queued_commands.fetch_add(1, Ordering::Relaxed);
        let queued = self.queued_bytes.fetch_add(bytes, Ordering::AcqRel) + bytes;
        self.peak_queued_bytes.fetch_max(queued, Ordering::Relaxed);
    }

    /// A command of `bytes` no longer waits (see [`Queued`]).
    fn dequeue(&self, bytes: u64) {
        self.queued_commands.fetch_sub(1, Ordering::Relaxed);
        self.queued_bytes.fetch_sub(bytes, Ordering::AcqRel);
    }

    /// Render thread: hands `backlog` over if the UI thread is not reading the queue just now.
    pub(super) fn hand_over(&self, backlog: &mut Vec<String>) {
        if backlog.is_empty() {
            return;
        }
        let Ok(mut queue) = self.errors.try_lock() else {
            return;
        };
        for message in backlog.drain(..) {
            if queue.len() < MAX_QUEUED_ERRORS {
                queue.push_back(message);
                self.errors_queued.fetch_add(1, Ordering::Relaxed);
            } else {
                self.errors_dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// UI thread: the oldest error. The lock is held for one pop.
    pub(super) fn pop_error(&self) -> Option<String> {
        self.errors
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .pop_front()
    }
}

/// A command on its way from the client to the inbox, counted as waiting from the moment it is
/// made until it is taken out ([`Queued::open`]) or dropped: by a send to a disconnected inbox,
/// by the inbox as it drops, or with the channel itself. The count is undone by `Drop`, so it is
/// exact on every path, including a send that races the inbox's drop.
pub(super) struct Queued {
    command: Option<SceneCommand>,
    bytes: u64,
    shared: Arc<Shared>,
}

impl Queued {
    /// Counts `command` as waiting.
    pub(super) fn new(command: SceneCommand, shared: &Arc<Shared>) -> Self {
        let bytes = command.queued_bytes();
        shared.enqueue(bytes);
        Self {
            command: Some(command),
            bytes,
            shared: Arc::clone(shared),
        }
    }

    /// The bytes of data carried by the command, excluding the command itself.
    pub(super) fn payload_bytes(&self) -> u64 {
        self.bytes - queued(0)
    }

    /// The command, no longer counted as waiting.
    pub(super) fn open(mut self) -> SceneCommand {
        // Always `Some`: only `open`, which consumes the envelope, takes it.
        self.command.take().expect("an envelope is opened once")
    }
}

impl Drop for Queued {
    fn drop(&mut self) {
        self.shared.dequeue(self.bytes);
    }
}

impl std::fmt::Debug for Queued {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Queued")
            .field("command", &self.command)
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use engine_render::{EffectiveFeatures, FeatureStatus, RenderFeatures, ResourceRetention};

    use super::super::scene_channel;

    /// A report as the render thread packs it: the depth prepass on, ambient occlusion on,
    /// order-independent transparency not in the build, 4x MSAA of 8 requested.
    fn report() -> EffectiveFeatures {
        let statuses = [1u64, 0, 0, 3, 1, 0, 0];
        let bits = statuses
            .iter()
            .enumerate()
            .fold(1 << 63, |bits, (i, s)| bits | (s << (4 * i)));
        EffectiveFeatures::unpack(bits | (4 << 28) | (8 << 36)).expect("a report")
    }

    #[test]
    fn published_features_reach_the_client_whole() {
        let (inbox, client) = scene_channel(ResourceRetention::KeepCpuCopies);
        assert_eq!(client.effective_features(), None, "nothing before a frame");
        let features = report();
        inbox.shared().publish_features(Some(features));
        let read = client.effective_features().expect("published");
        assert_eq!(read, features);
        assert_eq!(read.depth_prepass, FeatureStatus::On);
        assert_eq!(
            read.order_independent_transparency,
            FeatureStatus::UnsupportedBuild
        );
        assert_eq!(
            read.requested(),
            RenderFeatures::DEPTH_PREPASS.with(RenderFeatures::ORDER_INDEPENDENT_TRANSPARENCY)
        );
        assert!(read.sample_count_lowered());
        inbox.shared().publish_features(None);
        assert_eq!(client.effective_features(), None, "cleared");
    }
}
