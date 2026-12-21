//! What a client and its inbox share: [`SceneStats`] as published, the atomics behind them, and
//! the bounded error queue that the render thread only ever `try_lock`s.
use std::collections::VecDeque;
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::Thread;

use engine_render::EffectiveFeatures;
use engine_render::streaming::{
    SourceId,
    geometry::{GeometryInfo, GeometryStats},
    manifest::AssetKey,
    texture::{ResidentInfo, TextureStats},
};

use super::command::queued;
use super::profile::ProfileChannel;
use super::{MAX_QUEUED_ERRORS, SceneCommand};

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
    /// Logical bytes: each command's size plus the length of its payload
    /// ([`SceneCommand::payload_bytes`](super::SceneCommand::payload_bytes)). Counted against
    /// the client's queue limit ([`SceneClient::set_queue_limit`](super::SceneClient::set_queue_limit)).
    pub queued_bytes: u64,
    /// The most [`queued_bytes`](Self::queued_bytes) ever reached.
    pub peak_queued_bytes: u64,
}

/// Current and peak queue use since [`SceneClient::enable_queue_pressure`] succeeded.
///
/// The byte counters sum the inline envelope and its directly retained payload capacity,
/// including spare `Vec`/`String` capacity, shader source and reflection, and the boxed hook
/// body. Shared shader `Arc<str>` contents are counted once per referencing envelope. The
/// sum excludes channel bookkeeping, allocator overhead, and allocations reachable through a
/// custom hook. The counters are sampled separately while the render thread can drain the queue.
///
/// [`SceneClient::enable_queue_pressure`]: super::SceneClient::enable_queue_pressure
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SceneQueuePressure {
    /// Envelopes waiting, including commands without any payload.
    pub queued_envelopes: u64,
    /// The highest count of envelopes waiting.
    pub peak_queued_envelopes: u64,
    /// Sum of the bytes retained by the waiting envelopes.
    pub queued_owned_bytes: u64,
    /// The highest sum of [`queued_owned_bytes`](Self::queued_owned_bytes).
    /// Shared allocations can contribute more than once.
    pub peak_queued_owned_bytes: u64,
}

#[derive(Debug, Default)]
struct QueuePressureCounters {
    peak_queued_envelopes: AtomicU64,
    queued_owned_bytes: AtomicU64,
    peak_queued_owned_bytes: AtomicU64,
}

impl QueuePressureCounters {
    #[inline(never)]
    fn dequeue(&self, command: &SceneCommand) {
        self.queued_owned_bytes
            .fetch_sub(Queued::retained_bytes(command), Ordering::Relaxed);
    }
}

// Keep the activation check and optional counters on their own cache line. The client and
// inbox both bump the Arc reference count and the logical queue counters during a transfer.
#[repr(align(128))]
#[derive(Debug, Default)]
struct QueuePressureSlot(OnceLock<QueuePressureCounters>);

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
    pub(crate) profile: OnceLock<Box<ProfileChannel>>,
    /// Commands sent and not yet applied, and the bytes they take up (raised by the client
    /// before each send, lowered by the inbox as it takes each one), and the most bytes ever.
    pub(super) queued_commands: AtomicU64,
    pub(super) queued_bytes: AtomicU64,
    pub(super) peak_queued_bytes: AtomicU64,
    queue_pressure: QueuePressureSlot,
    cooked: OnceLock<Box<CookedChannel>>,
    pub(super) errors: Mutex<VecDeque<String>>,
}

#[derive(Debug)]
struct CookedChannel {
    snapshot: Mutex<Option<CookedSnapshot>>,
    waker: Arc<OnceLock<Thread>>,
    epoch: AtomicU64,
    retry: AtomicBool,
}

#[derive(Debug)]
struct CookedSnapshot {
    epoch: u64,
    texture_stats: TextureStats,
    textures: Vec<ResidentInfo>,
    geometry_stats: Option<GeometryStats>,
    geometry: Vec<GeometryInfo>,
}

impl CookedChannel {
    fn read<T>(&self, read: impl FnOnce(&CookedSnapshot) -> T) -> Option<T> {
        let snapshot = self.snapshot.try_lock().ok()?;
        let value = snapshot
            .as_ref()
            .filter(|snapshot| snapshot.epoch == self.epoch.load(Ordering::Acquire))
            .map(read);
        drop(snapshot);
        if self.retry.load(Ordering::Acquire)
            && let Some(thread) = self.waker.get()
        {
            thread.unpark();
        }
        value
    }
}

fn load(value: &AtomicU64) -> u64 {
    value.load(Ordering::Relaxed)
}

fn load32(value: &AtomicU64) -> u32 {
    u32::try_from(load(value)).unwrap_or(u32::MAX)
}

impl Shared {
    #[cfg(target_vendor = "apple")]
    pub(crate) fn enable_cooked_diagnostics(&self, waker: Arc<OnceLock<Thread>>) {
        self.cooked.get_or_init(|| {
            Box::new(CookedChannel {
                snapshot: Mutex::new(None),
                waker,
                epoch: AtomicU64::new(0),
                retry: AtomicBool::new(false),
            })
        });
    }

    #[cfg(target_vendor = "apple")]
    pub(crate) fn invalidate_cooked_diagnostics(&self) {
        if let Some(channel) = self.cooked.get() {
            channel.epoch.fetch_add(1, Ordering::Release);
        }
    }

    #[cfg(target_vendor = "apple")]
    pub(crate) fn publish_cooked_diagnostics(
        &self,
        texture_stats: Option<TextureStats>,
        geometry_stats: Option<GeometryStats>,
        collect_textures: Option<impl FnOnce(&mut Vec<ResidentInfo>)>,
        collect_geometry: Option<impl FnOnce(&mut Vec<GeometryInfo>)>,
    ) -> bool {
        let Some(channel) = self.cooked.get() else {
            return true;
        };
        // A reader that briefly held the lock will wake the host after releasing it.
        channel.retry.store(true, Ordering::Release);
        let Ok(mut snapshot) = channel.snapshot.try_lock() else {
            return false;
        };
        if let Some(texture_stats) = texture_stats {
            let epoch = channel.epoch.load(Ordering::Acquire);
            let current = snapshot.get_or_insert_with(|| CookedSnapshot {
                epoch,
                texture_stats: texture_stats.clone(),
                textures: Vec::new(),
                geometry_stats: None,
                geometry: Vec::new(),
            });
            if current.epoch != epoch {
                current.epoch = epoch;
                current.textures.clear();
                current.geometry.clear();
            }
            current.texture_stats = texture_stats;
            current.geometry_stats = geometry_stats;
            if let Some(collect) = collect_textures {
                current.textures.clear();
                collect(&mut current.textures);
            }
            if let Some(collect) = collect_geometry {
                current.geometry.clear();
                collect(&mut current.geometry);
            }
        } else {
            *snapshot = None;
        }
        channel.retry.store(false, Ordering::Release);
        true
    }

    pub(super) fn cooked_texture_info(
        &self,
        source: SourceId,
        key: AssetKey,
        index: u32,
    ) -> Option<ResidentInfo> {
        self.cooked
            .get()?
            .read(|snapshot| {
                let i = snapshot
                    .textures
                    .binary_search_by_key(&(source, key.asset, key.revision, index), |info| {
                        (
                            info.source,
                            info.asset.asset,
                            info.asset.revision,
                            info.logical_index,
                        )
                    })
                    .ok()?;
                snapshot.textures.get(i).cloned()
            })
            .flatten()
    }

    pub(super) fn texture_stats(&self) -> Option<TextureStats> {
        self.cooked
            .get()?
            .read(|snapshot| snapshot.texture_stats.clone())
    }

    pub(super) fn cooked_geometry_info(
        &self,
        source: SourceId,
        key: AssetKey,
        mesh: u32,
    ) -> Option<GeometryInfo> {
        self.cooked
            .get()?
            .read(|snapshot| {
                let i = snapshot
                    .geometry
                    .binary_search_by_key(&(source, key.asset, key.revision, mesh), |info| {
                        (
                            info.source,
                            info.asset.asset,
                            info.asset.revision,
                            info.mesh,
                        )
                    })
                    .ok()?;
                snapshot.geometry.get(i).cloned()
            })
            .flatten()
    }

    pub(super) fn geometry_stats(&self) -> Option<GeometryStats> {
        self.cooked
            .get()?
            .read(|snapshot| snapshot.geometry_stats.clone())
            .flatten()
    }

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

    pub(super) fn enable_queue_pressure(&self) -> bool {
        if self.queue_pressure.0.get().is_some() {
            return true;
        }
        // Pair with dequeue's final decrement. Only the UI thread can enqueue and enable.
        if self.queued_commands.load(Ordering::Acquire) != 0 {
            return false;
        }
        self.queue_pressure
            .0
            .get_or_init(QueuePressureCounters::default);
        true
    }

    pub(super) fn queue_pressure(&self) -> Option<SceneQueuePressure> {
        let pressure = self.queue_pressure.0.get()?;
        Some(SceneQueuePressure {
            queued_envelopes: load(&self.queued_commands),
            peak_queued_envelopes: load(&pressure.peak_queued_envelopes),
            queued_owned_bytes: load(&pressure.queued_owned_bytes),
            peak_queued_owned_bytes: load(&pressure.peak_queued_owned_bytes),
        })
    }

    /// Client: a command of `bytes` is about to be sent (see [`Queued`]).
    fn enqueue(&self, bytes: u64, command: &SceneCommand) {
        let count = self.queued_commands.fetch_add(1, Ordering::Relaxed);
        let queued = self.queued_bytes.fetch_add(bytes, Ordering::AcqRel) + bytes;
        self.peak_queued_bytes.fetch_max(queued, Ordering::Relaxed);
        if let Some(pressure) = self.queue_pressure.0.get() {
            let owned = Queued::retained_bytes(command);
            let total = pressure
                .queued_owned_bytes
                .fetch_add(owned, Ordering::Relaxed)
                + owned;
            pressure
                .peak_queued_owned_bytes
                .fetch_max(total, Ordering::Relaxed);
            pressure
                .peak_queued_envelopes
                .fetch_max(count + 1, Ordering::Relaxed);
        }
    }

    /// A command of `bytes` no longer waits (see [`Queued`]).
    fn dequeue(&self, bytes: u64) {
        self.queued_bytes.fetch_sub(bytes, Ordering::AcqRel);
        self.queued_commands.fetch_sub(1, Ordering::Release);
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
/// by the inbox as it drops, or with the channel itself. Dropping the envelope always releases
/// its logical counts. Pressure accounting is released before opening or dropping its command.
pub(super) struct Queued {
    command: Option<SceneCommand>,
    bytes: u64,
    shared: Arc<Shared>,
}

impl Queued {
    /// Counts `command` as waiting.
    pub(super) fn new(command: SceneCommand, shared: &Arc<Shared>) -> Self {
        let bytes = command.queued_bytes();
        shared.enqueue(bytes, &command);
        Self {
            command: Some(command),
            bytes,
            shared: Arc::clone(shared),
        }
    }

    fn retained_bytes(command: &SceneCommand) -> u64 {
        (size_of::<Self>() + command.retained_payload_bytes()) as u64
    }

    /// The bytes of data carried by the command, excluding the command itself.
    pub(super) fn payload_bytes(&self) -> u64 {
        self.bytes - queued(0)
    }

    fn release_pressure(&self, command: &SceneCommand) {
        if let Some(pressure) = self.shared.queue_pressure.0.get() {
            pressure.dequeue(command);
        }
    }

    /// The command, no longer counted as waiting.
    pub(super) fn open(mut self) -> SceneCommand {
        if let Some(command) = self.command.as_ref() {
            self.release_pressure(command);
        }
        // Always `Some`: only `open`, which consumes the envelope, takes it.
        self.command.take().expect("an envelope is opened once")
    }
}

impl Drop for Queued {
    fn drop(&mut self) {
        if let Some(command) = self.command.as_ref() {
            self.release_pressure(command);
        }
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

    #[cfg(target_vendor = "apple")]
    #[test]
    fn cooked_diagnostics_clear_on_loss_and_retry_an_in_use_snapshot() {
        use engine_render::streaming::texture::TextureStats;
        use std::sync::{Arc, OnceLock};

        let (inbox, client) = scene_channel(ResourceRetention::KeepCpuCopies);
        let shared = inbox.shared();
        shared.enable_cooked_diagnostics(Arc::new(OnceLock::new()));
        let textures = Some(TextureStats {
            max_page_bytes: 16,
            ..TextureStats::default()
        });
        let mut geometry = super::GeometryStats::default();
        geometry.index_bytes = 32;
        let geometry = Some(geometry);
        let no_textures = None::<fn(&mut Vec<super::ResidentInfo>)>;
        let no_geometry = None::<fn(&mut Vec<super::GeometryInfo>)>;
        let publish = || {
            shared.publish_cooked_diagnostics(
                textures.clone(),
                geometry.clone(),
                no_textures,
                Some(|rows: &mut Vec<super::GeometryInfo>| rows.reserve_exact(8)),
            )
        };
        assert!(publish());
        assert_eq!(client.texture_stats().unwrap().max_page_bytes, 16);
        assert_eq!(client.geometry_stats().unwrap().index_bytes, 32);
        let channel = shared.cooked.get().unwrap();
        let rows =
            |snapshot: &Option<super::CookedSnapshot>| snapshot.as_ref().unwrap().geometry.as_ptr();
        let before = rows(&channel.snapshot.try_lock().unwrap());
        let mut steady_draw = geometry.clone().unwrap();
        steady_draw.main_draw_calls += 1;
        assert!(shared.publish_cooked_diagnostics(
            textures.clone(),
            Some(steady_draw),
            no_textures,
            no_geometry,
        ));
        assert_eq!(client.geometry_stats().unwrap().main_draw_calls, 1);
        assert_eq!(before, rows(&channel.snapshot.try_lock().unwrap()));

        shared.invalidate_cooked_diagnostics();
        assert!(client.texture_stats().is_none());
        assert!(client.geometry_stats().is_none());

        let reader = channel.snapshot.try_lock().unwrap();
        assert!(!publish());
        assert!(channel.retry.load(std::sync::atomic::Ordering::Acquire));
        drop(reader);
        assert!(shared.publish_cooked_diagnostics(None, None, no_textures, no_geometry));
        assert!(!channel.retry.load(std::sync::atomic::Ordering::Acquire));
        assert!(client.texture_stats().is_none());
        assert!(client.geometry_stats().is_none());
        assert!(publish());
        assert_eq!(client.geometry_stats().unwrap().index_bytes, 32);
    }

    #[test]
    fn queue_pressure_slot_is_separate_from_logical_accounting() {
        use super::{QueuePressureSlot, Queued, Shared};
        use std::mem::{align_of, size_of};
        use std::sync::Arc;

        const LINE: usize = 128;
        let channels: Vec<_> = (0..8)
            .map(|_| scene_channel(ResourceRetention::KeepCpuCopies))
            .collect();
        for (_, client) in &channels {
            let shared = &client.shared;
            let base = Arc::as_ptr(shared) as usize;
            let requested = &shared.requested as *const _ as usize;
            let applied = &shared.commands_applied as *const _ as usize;
            let count = &shared.queued_commands as *const _ as usize;
            let bytes = &shared.queued_bytes as *const _ as usize;
            let peak = &shared.peak_queued_bytes as *const _ as usize;
            let pressure = &shared.queue_pressure as *const _ as usize;
            assert_eq!(align_of::<QueuePressureSlot>(), LINE);
            assert_eq!(pressure % LINE, 0);
            let pressure_lines = pressure..pressure + size_of::<QueuePressureSlot>();
            for ordinary in [requested, applied, count, bytes, peak] {
                assert!(!pressure_lines.contains(&ordinary));
            }
            let offsets = [requested, applied, count, bytes, peak, pressure]
                .map(|address| (address - base, address % LINE));
            eprintln!(
                "Shared {} B align {}; Queued {} B; base mod 128 {}; (offset, residue) requested/applied/count/bytes/peak/slot {offsets:?}",
                size_of::<Shared>(),
                align_of::<Shared>(),
                size_of::<Queued>(),
                base % LINE,
            );
        }
    }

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
