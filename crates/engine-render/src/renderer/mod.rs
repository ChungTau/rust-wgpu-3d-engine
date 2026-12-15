//! The renderer: realises a [`Scene`] on a device and encodes frames.

mod batches;
mod bloom;
mod draws;
mod encode;
mod ibl;
mod light_tiles;
mod lights;
mod local_shadows;
mod lod;
mod materials;
mod mirrors;
mod occlusion;
mod oit;
mod pipeline_cache;
mod samples;
mod settings;
mod shadows;
mod shared;
mod ssao;
mod stats;
mod sync;
mod timestamps;
mod tone_map;

use std::collections::HashMap;
use std::sync::Arc;

use crate::draw_list::DrawItem;
use crate::error::RenderError;
#[cfg(doc)]
use crate::hooks::FrameContext;
#[cfg(doc)]
use crate::scene::Scene;
use crate::target::Attachments;
use crate::texture::SamplerDesc;
use crate::upload::Batch;
#[cfg(doc)]
use crate::upload::UploadQueue;

pub use bloom::MAX_BLOOM_LEVELS;
pub use encode::{needs_manual_srgb, EncodedFrame, EncodedFrames};
pub(crate) use mirrors::Mirrors;
pub use settings::RenderSettings;
pub use stats::{RenderStats, ResourceCounts};
pub use tone_map::{ToneMapping, HDR_FORMAT, TONE_MAPPING_WGSL};

use pipeline_cache::Pipelines;
use samples::SampleKey;
use shared::Core;
use timestamps::Destination;

/// Maximum number of errors kept by [`Renderer::take_errors`].
const MAX_ERRORS: usize = 64;

/// The ticket of a batch of uploads a frame staged, and the renderer's
/// serial number for it (mirrors remember the serial of the batch that
/// created or last updated them).
struct PendingBatch {
    ticket: Arc<Batch>,
    serial: u64,
}

/// Realises a [`Scene`] on a device and encodes frames.
///
/// A renderer mirrors one scene at a time. Encoding another scene drops the
/// mirrors and pipelines and re-creates them from that scene's CPU copies;
/// a scene whose copies were released
/// ([`ResourceRetention::ReleaseAfterUpload`](crate::ResourceRetention::ReleaseAfterUpload))
/// cannot be re-created that way, so its resources are then reported as
/// [`RenderError::ResourceUnavailable`] and skipped.
///
/// A `Renderer` never names a `wgpu::Queue`. [`Renderer::encode`] records
/// one frame into a command buffer and stages every buffer/texture write in
/// an [`UploadQueue`]; the caller flushes the queue and submits (see
/// [`Engine`](crate::Engine) for the ordinary sequence; hosts that must
/// gate queue access, e.g. while an app is backgrounded, do the same
/// steps inside their own admission section).
///
/// # Steady-state allocation
///
/// Draw lists, the upload arena, per-material pipeline caches and every
/// other scratch vector keep their capacity across frames, GPU objects are
/// created only when the scene or the target changes, and pipelines are
/// cached. Encoding an unchanged scene therefore performs no heap
/// allocation in this crate (wgpu itself allocates while recording
/// commands). [`Renderer::scratch_growth_events`] counts frames in which
/// any of the renderer's scratch buffers had to grow, so tests can assert
/// it stays constant.
pub struct Renderer {
    settings: RenderSettings,
    device: Option<wgpu::Device>,
    core: Option<Core>,
    mirrors: Mirrors,
    pipelines: Pipelines,
    samplers: HashMap<SamplerDesc, wgpu::Sampler>,
    attachments: Attachments,
    draws: Vec<DrawItem>,
    errors: Vec<RenderError>,
    dropped_errors: u64,
    synced_revision: u64,
    synced_removal_epoch: u64,
    /// [`Scene::id`] of the scene the mirrors belong to.
    synced_scene: Option<u64>,
    next_epoch: u64,
    frame_index: u64,
    time_seconds: f32,
    /// The batch of uploads of the last encode, until it is flushed,
    /// deferred or discarded.
    pending: Option<PendingBatch>,
    /// Batches deferred into a later queue ([`UploadQueue::defer_into`]),
    /// until that queue is flushed or discarded.
    deferred: Vec<PendingBatch>,
    /// Unresolved batches of a device that was let go
    /// ([`Renderer::invalidate_device`]): only the CPU copies they keep
    /// still matter.
    orphans: Vec<Arc<Batch>>,
    /// A resolved ticket for the next batch (no allocation per frame).
    recycled: Option<Arc<Batch>>,
    /// The serial of the last batch.
    batch_serial: u64,
    /// Materials with a raw bind group that were drawn in a frame that
    /// failed validation: `(slot, generation, revision)`. They are skipped
    /// until their revision changes.
    quarantine: Vec<(u32, u32, u64)>,
    scratch_growth: u64,
    /// The sample count resolved by [`Renderer::resolve_sample_count`].
    resolved_samples: Option<(SampleKey, u32)>,
    /// Identity of the view behind [`FrameContext::scene_color`]; see
    /// [`FrameContext::scene_color_generation`].
    scene_color_generation: u64,
    /// Where the next frame writes its main-pass timestamps
    /// ([`Renderer::write_main_pass_timestamps`]).
    timestamp_destination: Option<Destination>,
    /// The built-in tone-mapping pass, created when first needed.
    tone_mapper: Option<tone_map::ToneMapper>,
    bloomer: Option<bloom::Bloomer>,
    /// Each node's level of detail this frame (and the previous level, for
    /// the hysteresis).
    lod_levels: lod::LodLevels,
    /// The ambient occlusion passes, created when first needed.
    ssao: Option<ssao::Ssao>,
    /// The occlusion culling passes, created with the first frame that
    /// culls.
    occlusion: Option<occlusion::Occlusion>,
    /// Where the next frame that culls copies its counters.
    occlusion_counts: Option<(wgpu::Buffer, u64)>,
    /// The tiled light culling pass, created with the first frame that
    /// uses it.
    light_tiles: Option<light_tiles::LightTiles>,
    /// The order-independent transparency composite pipelines.
    composite: oit::Composite,
    shadow_map: Option<shadows::ShadowMap>,
    /// The local lights' shadow map and its draws.
    local_shadow_map: Option<shadows::ShadowMap>,
    local_shadow_draws: Vec<shadows::ShadowDraw>,
    /// Per-device image-based lighting objects and the baked environment.
    ibl: Option<ibl::IblResources>,
    environment: Option<ibl::BakedEnvironment>,
    /// The texture (index, generation) of an equirectangular environment
    /// that could not be baked because it was released, once reported.
    unbakeable_environment: Option<(u32, u32)>,
    /// The `@group(3)` bind group and the (shadow map, environment) ids it
    /// was built from (0 = placeholder).
    group3: Option<([u64; 5], wgpu::BindGroup)>,
    /// Source of shadow map and environment ids.
    next_group3_id: u64,
    /// Shadow casters of the frame being encoded (reused allocation).
    shadow_draws: Vec<shadows::ShadowDraw>,
}

impl std::fmt::Debug for Renderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Renderer")
            .field("settings", &self.settings)
            .field("frame_index", &self.frame_index)
            .field("resources", &self.resource_counts())
            .finish_non_exhaustive()
    }
}

impl Renderer {
    /// Creates a renderer. GPU objects are created lazily by the first
    /// [`Renderer::encode`]; `device` is remembered so encoding with a
    /// different device later automatically drops every mirror.
    pub fn new(device: &wgpu::Device, settings: RenderSettings) -> Self {
        Self {
            settings,
            device: Some(device.clone()),
            core: None,
            mirrors: Mirrors::default(),
            pipelines: Pipelines::default(),
            samplers: HashMap::new(),
            attachments: Attachments::default(),
            draws: Vec::new(),
            errors: Vec::new(),
            dropped_errors: 0,
            synced_revision: 0,
            synced_removal_epoch: 0,
            synced_scene: None,
            next_epoch: 1,
            frame_index: 0,
            time_seconds: 0.0,
            pending: None,
            deferred: Vec::new(),
            orphans: Vec::new(),
            recycled: None,
            batch_serial: 0,
            quarantine: Vec::new(),
            scratch_growth: 0,
            resolved_samples: None,
            scene_color_generation: 0,
            timestamp_destination: None,
            tone_mapper: None,
            bloomer: None,
            lod_levels: Vec::new(),
            ssao: None,
            occlusion: None,
            occlusion_counts: None,
            light_tiles: None,
            composite: oit::Composite::default(),
            shadow_map: None,
            local_shadow_map: None,
            local_shadow_draws: Vec::new(),
            ibl: None,
            environment: None,
            unbakeable_environment: None,
            group3: None,
            next_group3_id: 0,
            shadow_draws: Vec::new(),
        }
    }

    /// The settings.
    pub fn settings(&self) -> RenderSettings {
        self.settings
    }

    /// Changes the settings (attachments and pipelines are re-created
    /// lazily as needed).
    pub fn set_settings(&mut self, settings: RenderSettings) {
        self.settings = settings;
    }

    /// Sets the time exposed to shaders (`FrameGlobals::params.x`), in
    /// seconds. Values wrap every hour to keep `f32` precision.
    pub fn set_time(&mut self, seconds: f64) {
        self.time_seconds = seconds.rem_euclid(3600.0) as f32;
    }

    /// Has the next encoded frame write its main pass's GPU start and end
    /// timestamps into `queries` (a [`wgpu::QueryType::Timestamp`] set of
    /// this renderer's device): the start into query `first`, the end into
    /// `first + 1`. With the depth prepass (or ambient occlusion, which runs
    /// it), the start is the prepass's. Resolving and reading them is the caller's, as it needs
    /// the queue: resolve them only after that frame's command buffers have
    /// completed (on Metal the end timestamp is written late), then multiply
    /// the difference by `wgpu::Queue::get_timestamp_period` for nanoseconds.
    /// [`Engine`](crate::Engine) does all of it with
    /// [`EngineConfig::gpu_timing`](crate::EngineConfig::gpu_timing).
    ///
    /// Returns `false` and records nothing if the renderer's device lacks
    /// [`wgpu::Features::TIMESTAMP_QUERY`] (see
    /// [`GpuConfig::timestamp_queries`](crate::GpuConfig::timestamp_queries)).
    /// A later call before the encode replaces the request; an encode on
    /// another device, or one that fails, drops it. A query set too small
    /// for `first + 1` is a validation error of the encoded frame.
    pub fn write_main_pass_timestamps(&mut self, queries: &wgpu::QuerySet, first: u32) -> bool {
        let supported = self
            .device
            .as_ref()
            .is_some_and(|device| device.features().contains(wgpu::Features::TIMESTAMP_QUERY));
        self.timestamp_destination = supported.then(|| Destination {
            queries: queries.clone(),
            first,
        });
        supported
    }

    /// Has the next encoded frame that culls occluded instances
    /// ([`RenderSettings::occlusion_culling`](crate::RenderSettings::occlusion_culling))
    /// copy its GPU counters into `buffer` at `offset`: four little-endian
    /// `u32`s, the instances tested, those drawn by the depth prepass
    /// before the depth pyramid was built (the ones visible in the previous
    /// frame), those it drew after it (newly visible) and those drawn by the
    /// main pass (visible). `buffer` must be of this renderer's device, have
    /// [`wgpu::BufferUsages::COPY_DST`] and room for 16 bytes; `offset`
    /// must be a multiple of 4. Reading it is the caller's, after the frame
    /// has completed. A later call before such a frame replaces the
    /// request; a new device drops it.
    pub fn write_occlusion_culling_counts(&mut self, buffer: &wgpu::Buffer, offset: u64) {
        self.occlusion_counts = Some((buffer.clone(), offset));
    }

    /// Number of frames encoded so far.
    pub fn frame_index(&self) -> u64 {
        self.frame_index
    }

    /// Layout of the frame globals bind group (`@group(0)`), available
    /// after the first encode.
    pub fn frame_globals_layout(&self) -> Option<&wgpu::BindGroupLayout> {
        self.core.as_ref().map(|c| &c.frame_layout)
    }

    /// Layout of the material bind group (`@group(1)`), available after
    /// the first encode.
    pub fn material_layout(&self) -> Option<&wgpu::BindGroupLayout> {
        self.core.as_ref().map(|c| &c.material_layout)
    }

    /// Takes the errors recorded since the last call (pipeline creation
    /// failures, unavailable resources, invalid materials, …). At most 64
    /// are kept between calls.
    pub fn take_errors(&mut self) -> Vec<RenderError> {
        std::mem::take(&mut self.errors)
    }

    /// Number of errors dropped because more than 64 were pending.
    pub fn dropped_errors(&self) -> u64 {
        self.dropped_errors
    }

    /// Number of frames in which any of the renderer's scratch buffers
    /// (draw list, upload arena, upload lists) had to grow. Stays constant
    /// in the steady state.
    pub fn scratch_growth_events(&self) -> u64 {
        self.scratch_growth
    }

    /// Live GPU object counts.
    pub fn resource_counts(&self) -> ResourceCounts {
        let live = |n: usize| n;
        ResourceCounts {
            meshes: live(self.mirrors.meshes.iter().flatten().count()),
            textures: self.mirrors.textures.iter().flatten().count(),
            buffers: self.mirrors.buffers.iter().flatten().count(),
            shaders: self.mirrors.shaders.iter().flatten().count(),
            materials: self.mirrors.materials.iter().flatten().count(),
            pipelines: self.pipelines.entries.len(),
            samplers: self.samplers.len(),
            mirror_slots: self.mirrors.slots(),
        }
    }

    /// Drops every GPU object (mirrors, pipelines, attachments, caches).
    /// Everything is re-created from the scene's CPU copies by the next
    /// [`Renderer::encode`] — with the same device or a new one (device-loss
    /// recovery). Resources whose CPU data was released are reported as
    /// [`RenderError::ResourceUnavailable`] and skipped, unless their upload
    /// is still staged in a queue that is then discarded (the discarded
    /// writes give the copy back).
    ///
    /// Only the renderer's own objects are re-created. GPU objects the
    /// application made with the old device — the bind groups of
    /// [`RawBindGroup`](crate::RawBindGroup)s in its scene's materials, and
    /// whatever its [`FrameHooks`](crate::FrameHooks) hold — are not: the
    /// scene keeps them (and so parts of the old device) alive until the
    /// application replaces them. A material whose raw bind group belongs to
    /// another device makes its frame fail validation once and is then
    /// skipped until the material changes (see [`Renderer::encode`]).
    pub fn invalidate_device(&mut self) {
        self.bloomer = None;
        self.ssao = None;
        self.occlusion = None;
        self.occlusion_counts = None;
        self.light_tiles = None;
        self.composite.clear();
        self.device = None;
        self.core = None;
        self.mirrors = Mirrors::default();
        self.pipelines = Pipelines::default();
        self.samplers.clear();
        self.attachments.clear();
        self.synced_revision = 0;
        self.synced_removal_epoch = 0;
        // The staged writes of the old device's resources are of no use,
        // except for the CPU copies a discarded batch gives back.
        let unresolved = self
            .pending
            .take()
            .into_iter()
            .chain(self.deferred.drain(..));
        self.orphans.extend(unresolved.map(|batch| batch.ticket));
        self.quarantine.clear();
        self.resolved_samples = None;
        self.timestamp_destination = None;
        self.tone_mapper = None;
        self.shadow_map = None;
        self.local_shadow_map = None;
        self.ibl = None;
        self.environment = None;
        self.group3 = None;
    }

    /// Tells the renderer that the command buffers of the last frame it
    /// encoded will not be submitted, while its staged uploads are kept
    /// (for example with [`UploadQueue::defer_into`]).
    ///
    /// Most of a frame is recorded again every frame, but the environment
    /// bake (see [`Scene::set_environment`](crate::Scene::set_environment))
    /// is recorded once, into the frame that needs it: after this call the
    /// next [`Renderer::encode`] bakes it again. Not needed when the uploads
    /// are discarded as well; the renderer notices that by itself.
    ///
    /// [`UploadQueue::defer_into`]: crate::UploadQueue::defer_into
    pub fn frame_dropped(&mut self) {
        self.environment = None;
    }

    /// Drops caches that are rebuilt on demand (pipelines, samplers not in
    /// use, transient attachments, scratch capacity). Call on memory
    /// pressure.
    pub fn trim(&mut self) {
        if let Some(bloomer) = &mut self.bloomer {
            bloomer.trim();
        }
        if let Some(ssao) = &mut self.ssao {
            ssao.trim();
        }
        if let Some(tiles) = &mut self.light_tiles {
            tiles.trim();
        }
        if let Some(occlusion) = &mut self.occlusion {
            occlusion.trim();
        }
        self.pipelines.clear_pipelines();
        self.pipelines.layouts.clear();
        self.samplers.clear();
        self.attachments.clear();
        self.tone_mapper = None;
        self.shadow_map = None;
        self.local_shadow_map = None;
        self.ibl = None;
        self.environment = None;
        self.group3 = None;
        self.draws = Vec::new();
    }

    /// The colour format the main pass renders in for a target of
    /// `output` format when the hooks request `hook_intermediate`
    /// ([`FrameHooks::intermediate_format`](crate::FrameHooks::intermediate_format)):
    /// the hooks' format, otherwise [`HDR_FORMAT`] while
    /// [`RenderSettings::tone_mapping`] is on, otherwise `output`. Pass it
    /// to [`Renderer::resolve_sample_count`].
    pub fn main_pass_format(
        &self,
        hook_intermediate: Option<wgpu::TextureFormat>,
        output: wgpu::TextureFormat,
    ) -> wgpu::TextureFormat {
        self.intermediate_format(hook_intermediate)
            .unwrap_or(output)
    }

    /// The format of the engine-owned intermediate scene colour, if any.
    fn intermediate_format(
        &self,
        hook_intermediate: Option<wgpu::TextureFormat>,
    ) -> Option<wgpu::TextureFormat> {
        hook_intermediate
            .or((self.settings.tone_mapping != ToneMapping::None).then_some(HDR_FORMAT))
    }

    fn record(&mut self, error: RenderError) {
        if self.errors.len() < MAX_ERRORS {
            self.errors.push(error);
        } else {
            self.dropped_errors += 1;
        }
    }
}
