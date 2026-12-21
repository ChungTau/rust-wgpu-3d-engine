//! The renderer: realises a [`Scene`] on a device and encodes frames.

mod baked;
mod batches;
mod bloom;
pub(crate) mod budget;
pub(crate) mod cluster;
mod draws;
mod encode;
mod features;
mod frame_encoding;
pub(crate) mod grade;
mod ibl;
mod light_grid;
mod lights;
mod local_shadows;
mod lod;
mod materials;
mod mirrors;
pub(crate) mod mobile;
mod occlusion;
mod oit;
mod pipeline_cache;
mod post_process_quality;
pub(crate) mod precache;
mod samples;
mod settings;
mod shadow_reuse;
mod shadows;
mod shared;
pub(crate) mod spatial;
pub use spatial::{CityCellError, CityCellGrid, CityCellSide, CityCellVisibility, CityCellWall};
mod ssao;
mod static_ranges;
mod stats;
mod streaming;
pub(crate) mod surface_effects;
mod sync;
mod timestamps;
mod tone_map;
mod visibility;
mod workers;

use std::collections::HashMap;
use std::sync::Arc;

use crate::draw_list::{self, DrawItem, SortScratch};
use crate::error::{RenderError, ShaderError};
use crate::ext;
#[cfg(doc)]
use crate::hooks::FrameContext;
use crate::postfx::{ComputeTask, FullscreenPass, FullscreenPassDesc};
#[cfg(doc)]
use crate::scene::Scene;
use crate::target::Attachments;
use crate::texture::SamplerDesc;
use crate::upload::Batch;
#[cfg(doc)]
use crate::upload::UploadQueue;

pub use bloom::MAX_BLOOM_LEVELS;
pub use budget::{
    BudgetLimit, BudgetViolation, InventoryGap, MaterialUniformInventory, PipelineInventory,
    RendererRetirement, ResourceBudget, ResourceInventory, ResourcePressure, ResourceRelief,
    SampledMemoryPeak, TextureAllocation, TextureOwner, UploadInventory,
};
pub use encode::{EncodedFrame, EncodedFrames, needs_manual_srgb};
pub use features::{EffectiveFeatures, FeatureStatus, RenderFeatures};
pub use frame_encoding::{
    AttachmentLoad, AttachmentOperations, FrameAttachment, FrameDiagnostics, FramePass,
    FrameResource, FrameResourceLifetime, FrameResources, FrameWork, RecordedPass,
};
pub use grade::{ColorGradeError, ColorGradeReport, ColorGradeStatus};
pub(crate) use light_grid::LIGHT_GRID_SIZE;
pub use light_grid::{ForwardLightingFallback, ForwardLightingMode, ForwardLightingReport};
pub(crate) use mirrors::Mirrors;
pub use post_process_quality::{
    BloomWork, PostProcessQuality, PostProcessReport, SsaoResolution, SsaoWork,
};
pub use precache::{
    PipelineCapture, PipelineCreationCounts, PipelineDescriptor, PipelineManifest,
    PipelinePriority, PipelineWarmup, PipelineWarmupCounts, PipelineWarmupReport,
};
pub use settings::RenderSettings;
pub use shadow_reuse::{ShadowReuseLayers, ShadowReuseReport, ShadowReuseStatus};
pub use stats::{RenderStats, ResourceCounts};
pub use streaming::StreamFrameReceipt;
pub use surface_effects::{RefractionStatus, SurfaceEffectsReport, SurfaceFallback, SurfaceStatus};
pub use tone_map::{HDR_FORMAT, TONE_MAPPING_WGSL, ToneMapping};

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
/// The draw, light selection, shadow, and upload scratch buffers retain
/// their capacity across frames. [`Renderer::scratch_growth_events`] tracks
/// changes to these capacities. wgpu allocates while recording commands,
/// and [`Renderer::encode_frame`] returns a vector of command buffers.
pub struct Renderer {
    settings: RenderSettings,
    device: Option<wgpu::Device>,
    /// The generation of the device the renderer uses or will use next
    /// ([`ext::next_generation`]): stamped on everything its hooks get.
    device_generation: u64,
    core: Option<Core>,
    streaming: Option<Box<streaming::Streaming>>,
    cluster: Option<Box<cluster::State>>,
    visibility: Option<Box<visibility::State>>,
    mirrors: Mirrors,
    pipelines: Pipelines,
    samplers: HashMap<SamplerDesc, wgpu::Sampler>,
    attachments: Attachments,
    draws: Vec<DrawItem>,
    draw_batches: Vec<draw_list::Batch>,
    unlit_table_enabled: bool,
    static_ranges: Option<Box<static_ranges::FrameRanges>>,
    light_selection: lights::Selection,
    /// The buffers sorting [`Renderer::draws`](Self) reuses.
    sort_scratch: SortScratch<DrawItem>,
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
    color_grade_report: ColorGradeReport,
    /// Whether creating the feature passes failed in the last frame that
    /// tried: they are then created one after the other until all exist
    /// (see [`Renderer::with_feature_passes`]).
    feature_passes_failed: bool,
    /// Feature-pass pipelines created so far (tests only).
    #[cfg(test)]
    feature_jobs: usize,
    post_process_quality: PostProcessQuality,
    post_process_report: PostProcessReport,
    bloomer: Option<bloom::Bloomer>,
    /// Each node's level of detail this frame (and the previous level, for
    /// the hysteresis).
    lod_levels: lod::LodLevels,
    static_index: spatial::StaticIndex,
    /// The ambient occlusion passes, created when first needed.
    ssao: Option<ssao::Ssao>,
    /// The occlusion culling passes, created with the first frame that
    /// culls.
    occlusion: Option<occlusion::Occlusion>,
    /// Where the next frame that culls copies its counters.
    occlusion_counts: Option<(wgpu::Buffer, u64)>,
    /// The light culling grid and the tiled lights.
    light_grid: light_grid::LightGrid,
    forward_lighting_mode: ForwardLightingMode,
    forward_lighting_report: Option<ForwardLightingReport>,
    /// The order-independent transparency composite pipelines.
    composite: oit::Composite,
    shadow_reuse_enabled: bool,
    shadow_reuse_report: ShadowReuseReport,
    shadow_map: Option<shadows::ShadowMap>,
    /// The local lights' shadow map and its draws.
    local_shadow_map: Option<shadows::ShadowMap>,
    local_shadow_draws: Vec<shadows::ShadowDraw>,
    local_shadow_frusta: Vec<engine_core::Frustum>,
    /// Per-device image-based lighting objects and the baked environment.
    ibl: Option<ibl::IblResources>,
    /// The texture (index, generation) of an equirectangular environment
    /// that could not be baked because it was released, once reported.
    unbakeable_environment: Option<(u32, u32)>,
    /// The `@group(3)` bind group and the (shadow map, environment) ids it
    /// was built from (0 = placeholder).
    group3: Option<([u64; 6], wgpu::BindGroup)>,
    // Release groups that reference derived textures before their leases.
    environment: Option<ibl::BakedEnvironment>,
    cooked_environment: Option<Box<ibl::CookedEnvironmentState>>,
    baked: Option<Box<baked::State>>,
    surface: Option<Box<surface_effects::State>>,
    /// Source of shadow map and environment ids.
    next_group3_id: u64,
    /// Shadow casters of the frame being encoded (reused allocation).
    shadow_draws: Vec<shadows::ShadowDraw>,
    /// What the last encoded frame ran ([`Renderer::effective_features`]),
    /// until the settings or the device change.
    effective_features: Option<EffectiveFeatures>,
    diagnostics_enabled: bool,
    pipeline_capture: Option<Box<precache::Capture>>,
    synced_recipe_scene_revision: u64,
    pipeline_measurement: Option<Arc<precache::metrics::Counters>>,
    frame_diagnostics: Option<FrameDiagnostics>,
    resource_peak: SampledMemoryPeak,
    resource_policy: budget::PolicyState,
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
            device_generation: ext::next_generation(),
            core: None,
            streaming: None,
            cluster: None,
            visibility: None,
            mirrors: Mirrors::default(),
            pipelines: Pipelines::default(),
            samplers: HashMap::new(),
            attachments: Attachments::default(),
            draws: Vec::new(),
            draw_batches: Vec::new(),
            unlit_table_enabled: true,
            static_ranges: None,
            light_selection: lights::Selection::default(),
            sort_scratch: SortScratch::new(),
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
            color_grade_report: ColorGradeReport::default(),
            feature_passes_failed: false,
            #[cfg(test)]
            feature_jobs: 0,
            post_process_quality: PostProcessQuality::default(),
            post_process_report: PostProcessReport::default(),
            bloomer: None,
            lod_levels: Vec::new(),
            static_index: spatial::StaticIndex::default(),
            ssao: None,
            occlusion: None,
            occlusion_counts: None,
            light_grid: light_grid::LightGrid::default(),
            forward_lighting_mode: ForwardLightingMode::default(),
            forward_lighting_report: None,
            composite: oit::Composite::default(),
            shadow_reuse_enabled: false,
            shadow_reuse_report: ShadowReuseReport::default(),
            shadow_map: None,
            local_shadow_map: None,
            local_shadow_draws: Vec::new(),
            local_shadow_frusta: Vec::new(),
            ibl: None,
            environment: None,
            cooked_environment: None,
            baked: None,
            surface: None,
            unbakeable_environment: None,
            group3: None,
            next_group3_id: 0,
            shadow_draws: Vec::new(),
            effective_features: None,
            diagnostics_enabled: false,
            pipeline_capture: None,
            synced_recipe_scene_revision: 0,
            pipeline_measurement: None,
            frame_diagnostics: None,
            resource_peak: SampledMemoryPeak::default(),
            resource_policy: budget::PolicyState::default(),
        }
    }

    /// Enables order-preserving frustum culling within large, ordinary static
    /// triangle-list draws. The cap reserves one draw per unchanged mesh
    /// batch in the sorted main colour list, before material-table batching.
    /// Remaining draw slots are shared by eligible meshes. If the cap is
    /// insufficient, the renderer keeps the original draws. Fullscreen and
    /// other pass draws are outside this limit.
    ///
    /// Disabled by default. Set before the first upload when the scene uses
    /// CPU resource release. Meshes already released without chunk bounds
    /// use their original draws. This control applies only to the direct main
    /// colour pass and requires ordinary node frustum culling to be enabled.
    pub fn set_static_range_draw_cap(&mut self, cap: Option<std::num::NonZeroUsize>) {
        if let Some(cap) = cap {
            if let Some(ranges) = &mut self.static_ranges {
                ranges.set_cap(cap);
            } else {
                self.static_ranges = Some(Box::new(static_ranges::FrameRanges::new(cap)));
                self.synced_revision = 0;
            }
        } else if self.static_ranges.take().is_some() {
            for mesh in self.mirrors.meshes.iter_mut().flatten() {
                mesh.static_ranges = None;
            }
        }
    }

    /// The settings.
    pub fn settings(&self) -> RenderSettings {
        self.settings
    }

    /// Enables bounded retention of one idle forward attachment set. Zero
    /// disables the pool and releases the idle set. Both active and idle
    /// logical bytes contribute to a configured renderer GPU budget.
    ///
    /// Future reactivation needs ordered Engine submission evidence. Raw
    /// renderer callers and custom hooks use the ordinary replacement path.
    pub fn set_attachment_idle_budget(&mut self, max_bytes: u64) {
        self.attachments.set_idle_cap(max_bytes);
        self.refresh_resource_lifetime();
    }

    /// Current attachment allocation sizes, reuse counters and bypass reason.
    pub fn attachment_pool_report(&self) -> crate::AttachmentPoolReport {
        self.attachments.report()
    }

    /// Changes the settings (attachments and pipelines are re-created
    /// lazily as needed). New settings clear
    /// [`Renderer::effective_features`] until the next encoded frame.
    pub fn set_settings(&mut self, settings: RenderSettings) {
        if settings != self.settings {
            self.pipelines.warm.clear();
            self.forget_effective_features();
        }
        self.settings = settings;
    }

    /// What the last encoded frame ran: for each optional feature whether it
    /// was in effect, and if not although requested, why
    /// ([`FeatureStatus`]); and the MSAA sample count requested and in use.
    ///
    /// The renderer decides the frame's passes from this same value, so it
    /// is exactly what was encoded. It is resolved at the start of each
    /// [`Renderer::encode_frame`] (or [`Renderer::encode`]) from the
    /// settings, the scene (ambient occlusion and bloom), the hooks'
    /// intermediate format and what the build and the device support, and
    /// kept once the frame is encoded; a failed encode keeps the previous
    /// value.
    ///
    /// `None` before the first encoded frame, and after
    /// [`Renderer::set_settings`] changed the settings or
    /// [`Renderer::invalidate_device`] (or an encode with another device)
    /// until a frame is encoded: never an answer for other settings or
    /// another device. A change of the scene or the hooks shows with the
    /// next frame.
    ///
    /// "In effect" does not mean the frame had work for the feature (order
    /// independent transparency is [`FeatureStatus::On`] in a frame without
    /// blended surfaces): [`RenderStats`] counts what each pass did.
    pub fn effective_features(&self) -> Option<EffectiveFeatures> {
        self.effective_features
    }

    /// Enables built-in pass diagnostics for subsequent encodes. They are off
    /// by default. Disabling clears the most recent diagnostic snapshot.
    pub fn set_frame_diagnostics_enabled(&mut self, enabled: bool) {
        self.diagnostics_enabled = enabled;
        if !enabled {
            self.frame_diagnostics = None;
        }
    }

    /// Returns the last successful diagnostic snapshot on this device.
    /// A failed encode preserves the previous snapshot.
    pub fn frame_diagnostics(&self) -> Option<&FrameDiagnostics> {
        self.frame_diagnostics.as_ref()
    }

    /// Requests local light culling. View and exhaustive modes select up to
    /// [`crate::MAX_TILED_LIGHTS`] lights and implicitly request tiled lighting.
    pub fn set_forward_lighting_mode(&mut self, mode: ForwardLightingMode) {
        if self.forward_lighting_mode != mode {
            self.forward_lighting_mode = mode;
            self.forget_effective_features();
        }
    }

    /// Returns the requested local light culling mode.
    pub fn forward_lighting_mode(&self) -> ForwardLightingMode {
        self.forward_lighting_mode
    }

    /// Returns the effective local light culling and counters of the last encoded frame.
    pub fn forward_lighting_report(&self) -> Option<ForwardLightingReport> {
        self.forward_lighting_report
    }

    /// Promotes a built GPU mask after the Engine confirms submission.
    pub(crate) fn forward_lighting_submitted(&mut self) {
        self.light_grid.submitted();
    }

    /// Clears [`Renderer::effective_features`] until the next encoded
    /// frame: for a change the renderer does not see, such as new hooks.
    pub(crate) fn forget_effective_features(&mut self) {
        self.effective_features = None;
        self.forward_lighting_report = None;
    }

    /// Sets the time exposed to shaders (`FrameGlobals::params.x`), in
    /// seconds. Values wrap every hour to keep `f32` precision.
    pub fn set_time(&mut self, seconds: f64) {
        self.time_seconds = seconds.rem_euclid(3600.0) as f32;
    }

    /// Has the next encoded frame write its main pass's GPU start and end
    /// timestamps into `queries` (a [`wgpu::QueryType::Timestamp`] set of
    /// this renderer's device): the start into query `first`, the end into
    /// `first + 1`. The start is recorded at the view-light mask build when
    /// it dispatches, or at the first draw pass (including a depth prepass).
    /// Resolving and reading them is the caller's, as it needs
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

    /// The renderer's device as a restricted [`ext::Gpu`], stamped with the
    /// generation its [`FrameHooks`](crate::FrameHooks) get: resources an
    /// owner makes with it before a frame are accepted by the hooks'
    /// [`ext::Recorder`] and [`ext::Staging`].
    ///
    /// `None` after [`Renderer::invalidate_device`] until an encode brings
    /// the new device. That encode keeps the generation, so resources an
    /// owner made in between with `ext::Gpu::new(new_device,
    /// renderer.device_generation())` stay valid for the hooks.
    pub fn gpu(&self) -> Option<ext::Gpu<'_>> {
        self.device
            .as_ref()
            .map(|device| ext::Gpu::new(device, self.device_generation))
    }

    /// The device generation of the renderer's hooks
    /// ([`ext::Gpu::generation`]): a new one with every
    /// [`Renderer::invalidate_device`] or encode with another device. Not
    /// [`Engine::device_generation`](crate::Engine::device_generation),
    /// which counts recoveries.
    pub fn device_generation(&self) -> u64 {
        self.device_generation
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

    /// Full public material bind group layout (`@group(1)`), available
    /// after the first encode. Specialized built-in pipelines may use a
    /// private layout.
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
    /// (draw list, batches and sort buffers, light selection and grid
    /// cache, shadow passes and their sort buffers, streaming pass pins,
    /// upload arena and lists)
    /// changed capacity.
    /// Stays constant in the steady state.
    pub fn scratch_growth_events(&self) -> u64 {
        self.scratch_growth
    }

    /// Capacities for shadow casters, local-light frustums, and each
    /// map's draw calls, sort buffers and optional reuse records.
    fn shadow_scratch_capacities(&self) -> [usize; 17] {
        let map = |map: &Option<shadows::ShadowMap>| {
            map.as_ref()
                .map_or((0, [0; 5], 0), shadows::ShadowMap::scratch_capacities)
        };
        let (runs, sort, reuse) = map(&self.shadow_map);
        let (local_runs, local_sort, local_reuse) = map(&self.local_shadow_map);
        [
            self.shadow_draws.capacity(),
            self.local_shadow_draws.capacity(),
            self.local_shadow_frusta.capacity(),
            runs,
            sort[0],
            sort[1],
            sort[2],
            sort[3],
            sort[4],
            local_runs,
            local_sort[0],
            local_sort[1],
            local_sort[2],
            local_sort[3],
            local_sort[4],
            reuse,
            local_reuse,
        ]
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
    ///
    /// The hooks' device generation ([`Renderer::device_generation`])
    /// changes, so [`ext`] handles made before are refused from then on.
    pub fn invalidate_device(&mut self) {
        if let Some(ranges) = &mut self.static_ranges {
            ranges.invalidate();
        }
        self.clear_surface_gpu();
        self.clear_baked_gpu();
        self.reset_resource_device();
        self.clear_cooked_environment();
        self.invalidate_stream_device();
        if let Some(cluster) = &mut self.cluster {
            cluster.invalidate_device();
        }
        if let Some(visibility) = &mut self.visibility {
            visibility.invalidate_device();
        }
        self.device_generation = ext::next_generation();
        self.forget_effective_features();
        self.frame_diagnostics = None;
        self.bloomer = None;
        self.ssao = None;
        self.post_process_report = PostProcessReport::default();
        self.occlusion = None;
        self.occlusion_counts = None;
        self.light_grid = light_grid::LightGrid::default();
        self.composite.clear();
        self.device = None;
        self.core = None;
        self.mirrors = Mirrors::default();
        self.static_index.invalidate();
        self.pipelines.reset();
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
        self.color_grade_report = ColorGradeReport::default();
        self.feature_passes_failed = false;
        self.shadow_map = None;
        self.local_shadow_map = None;
        self.shadow_reuse_report = ShadowReuseReport::default();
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
        self.abandon_shadow_frame();
        self.defer_stream_recording();
        self.discard_cooked_bake();
        if self
            .environment
            .as_ref()
            .is_none_or(|environment| !environment.is_cooked())
        {
            self.environment = None;
        }
        if let Some(core) = &mut self.core {
            core.instance_upload = None;
        }
    }

    /// Drops caches that are rebuilt on demand (pipelines, samplers not in
    /// use, transient attachments, scratch capacity). Call on memory
    /// pressure.
    pub fn trim(&mut self) {
        self.trim_stream_pass_scratch();
        self.clear_surface_gpu();
        self.clear_baked_gpu();
        self.pipelines.baked = None;
        self.pipelines.surface = None;
        self.static_index = spatial::StaticIndex::default();
        if let Some(cluster) = &mut self.cluster {
            cluster.invalidate_view();
        }
        self.clear_cooked_environment();
        if let Some(core) = &mut self.core {
            core.instance_upload = None;
            core.unlit_table = materials::unlit_table::Table::default();
        }
        self.post_process_report = PostProcessReport::default();
        if let Some(bloomer) = &mut self.bloomer {
            bloomer.trim();
        }
        if let Some(ssao) = &mut self.ssao {
            ssao.trim();
        }
        self.light_grid.trim();
        if let Some(occlusion) = &mut self.occlusion {
            occlusion.trim();
        }
        self.pipelines.clear_pipelines();
        self.pipelines.layouts.clear();
        self.samplers.clear();
        self.attachments.clear();
        self.tone_mapper = None;
        self.color_grade_report = ColorGradeReport::default();
        self.shadow_map = None;
        self.local_shadow_map = None;
        self.shadow_reuse_report = ShadowReuseReport::default();
        self.ibl = None;
        self.environment = None;
        self.group3 = None;
        self.draws = Vec::new();
        self.draw_batches = Vec::new();
        self.light_selection = lights::Selection::default();
        self.sort_scratch = SortScratch::new();
        self.shadow_draws = Vec::new();
        self.local_shadow_draws = Vec::new();
        self.local_shadow_frusta = Vec::new();
        self.refresh_resource_lifetime();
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
        record_into(&mut self.errors, &mut self.dropped_errors, error);
    }

    /// Runs `first` on this thread while the feature passes in `needs` that
    /// do not exist yet are created on other threads, then keeps them.
    ///
    /// Their bind group layouts are made first, here. Their pipelines are
    /// created on [`Renderer::set_compile_threads`] threads (as many as
    /// there are pipelines at most; the helpers are a pool the renderer
    /// keeps, see [`workers`]): the calling thread runs `first` (which
    /// builds the draws, and compiles new material pipelines with its own
    /// pool), then takes pipelines too until none is left. With one
    /// thread, or one pipeline, no other thread takes part: `first`, then
    /// the pipelines in order. A frame whose passes all exist creates
    /// nothing and wakes no thread.
    ///
    /// The two thread sets do not share a cap: on a frame that creates
    /// both kinds, up to `2 * threads - 1` threads compile at once (7 with
    /// the automatic 4). That is deliberate. The threads mostly wait for
    /// Metal's compiler service (the compile runs out of process), the
    /// material pipelines are the frame's critical path, and a shared cap
    /// that let them go first still made the first frame with every pass
    /// about 15% slower on an M5 Pro (cold, 307 → 355 ms). Only frames
    /// that create both kinds overlap, every job has ended before the
    /// encode returns, and `set_compile_threads(1)` turns both off.
    ///
    /// The passes are kept in the order tone mapping, bloom, ambient
    /// occlusion, occlusion culling, light tiles, up to the first that
    /// failed, whose error (the first in the order of its pipelines) is
    /// returned: the passes and the error that creating them one after the
    /// other after `first` gives. Each pipeline is created inside error
    /// scopes of the thread that creates it (wgpu's are per thread), so its
    /// errors are returned, never raised to the device.
    ///
    /// After a failure, later frames create the missing passes one after
    /// the other (each pass's pipelines still together), stopping at the
    /// first that fails, as the sequential constructors did: a pass that
    /// keeps failing costs its own pipelines each frame, not those of every
    /// pass after it. Once all exist, frames go back to creating them
    /// together.
    pub(super) fn with_feature_passes<R>(
        &mut self,
        device: &wgpu::Device,
        needs: FeatureNeeds,
        first: impl FnOnce(&mut Self) -> R,
    ) -> Result<R, RenderError> {
        if !self.feature_passes_failed {
            let (result, created) = self.create_feature_passes(device, needs, first);
            if created.is_err() {
                self.feature_passes_failed = true;
            }
            return created.map(|()| result);
        }
        let result = first(self);
        for step in needs.one_by_one() {
            let ((), created) = self.create_feature_passes(device, step, |_| ());
            created?;
        }
        self.feature_passes_failed = false;
        Ok(result)
    }

    /// The body of [`Renderer::with_feature_passes`]: `first`'s result, and
    /// whether every pass in `needs` exists now (else the first error).
    fn create_feature_passes<R>(
        &mut self,
        device: &wgpu::Device,
        needs: FeatureNeeds,
        first: impl FnOnce(&mut Self) -> R,
    ) -> (R, Result<(), RenderError>) {
        let mut jobs = FeatureJobs::default();
        // Bind group layouts are made here, in the order of the passes.
        let tone_map = needs
            .tone_mapping
            .filter(|_| self.tone_mapper.is_none())
            .map(|format| tone_map::ToneMapper::plan(&mut jobs, format));
        let grade = needs
            .tone_mapping
            .filter(|_| {
                needs.grade
                    && self
                        .tone_mapper
                        .as_ref()
                        .is_none_or(|mapper| !mapper.has_grade())
            })
            .map(|format| tone_map::ToneMapper::plan_grade(&mut jobs, format));
        let bloom = (needs.bloom && self.bloomer.is_none())
            .then(|| bloom::Bloomer::plan(device, &mut jobs));
        let resolution = self.post_process_quality.ambient_occlusion;
        let ssao = (needs.ambient_occlusion
            && self
                .ssao
                .as_ref()
                .is_none_or(|ssao| ssao.resolution() != resolution))
        .then(|| ssao::Ssao::plan(device, &mut jobs, resolution));
        let occlusion = (needs.occlusion_culling && self.occlusion.is_none())
            .then(|| occlusion::Occlusion::plan(device, &mut jobs));
        #[cfg(test)]
        {
            self.feature_jobs += jobs.jobs.len();
        }
        let threads = self.pipelines.threads();
        let setup = self.pipelines.compile_setup();
        // The pool is lent out while `first` has the renderer (the material
        // pipelines use the other one). A panic loses it: a new one starts
        // on next need.
        let mut pool = std::mem::take(&mut self.pipelines.feature_pool);
        let worker_device = device.clone();
        let (result, created) = workers::run_jobs(
            &mut pool,
            jobs.jobs,
            threads,
            setup,
            move |job: &FeatureJob| job.create(&worker_device),
            || first(self),
        );
        self.pipelines.feature_pool = pool;
        let created = match created {
            Ok(created) => created,
            Err(error) => return (result, Err(error.into())),
        };
        let mut created = FeatureResults(created.into_iter().map(Some).collect());
        let plans = FeaturePlans {
            tone_map,
            grade,
            bloom,
            ssao,
            occlusion,
        };
        let finished = self
            .finish_feature_passes(device, plans, &mut created)
            .map_err(RenderError::Shader);
        (result, finished)
    }

    /// Keeps the passes of `plans` in order, up to the first that failed.
    fn finish_feature_passes(
        &mut self,
        device: &wgpu::Device,
        plans: FeaturePlans,
        created: &mut FeatureResults,
    ) -> Result<(), ShaderError> {
        if let Some(plan) = plans.tone_map {
            self.tone_mapper = Some(plan.finish(device, created)?);
        }
        if let (Some(plan), Some(mapper)) = (plans.grade, &mut self.tone_mapper) {
            mapper.finish_grade(plan, created)?;
        }
        if let Some(plan) = plans.bloom {
            self.bloomer = Some(plan.finish(device, created)?);
        }
        if let Some(plan) = plans.ssao {
            let ssao = plan.finish(device, created)?;
            // SSAO texture identities are local to one set of passes.
            self.group3 = None;
            self.ssao = Some(ssao);
        }
        if let Some(plan) = plans.occlusion {
            self.occlusion = Some(plan.finish(device, created)?);
        }
        Ok(())
    }
}

/// The plans of the passes a frame creates (see
/// [`Renderer::with_feature_passes`]).
struct FeaturePlans {
    tone_map: Option<tone_map::ToneMapPlan>,
    grade: Option<tone_map::ToneMapPlan>,
    bloom: Option<bloom::BloomPlan>,
    ssao: Option<ssao::SsaoPlan>,
    occlusion: Option<occlusion::OcclusionPlan>,
}

/// The feature passes a frame runs (see [`Renderer::with_feature_passes`]).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct FeatureNeeds {
    /// Tone mapping into a target of this format.
    pub(super) tone_mapping: Option<wgpu::TextureFormat>,
    pub(super) grade: bool,
    pub(super) bloom: bool,
    pub(super) ambient_occlusion: bool,
    pub(super) occlusion_culling: bool,
}

impl FeatureNeeds {
    /// `self` split into one pass each, in the order of creation.
    fn one_by_one(self) -> [FeatureNeeds; 4] {
        let none = FeatureNeeds::default();
        [
            FeatureNeeds {
                tone_mapping: self.tone_mapping,
                grade: self.grade,
                ..none
            },
            FeatureNeeds {
                bloom: self.bloom,
                ..none
            },
            FeatureNeeds {
                ambient_occlusion: self.ambient_occlusion,
                ..none
            },
            FeatureNeeds {
                occlusion_culling: self.occlusion_culling,
                ..none
            },
        ]
    }
}

/// A [`FullscreenPass`] to create (its first format's pipeline).
pub(super) struct FeaturePass {
    pub(super) label: &'static str,
    pub(super) fragment_wgsl: String,
    pub(super) fragment_entry: Option<&'static str>,
    pub(super) format: wgpu::TextureFormat,
    pub(super) blend: Option<wgpu::BlendState>,
    /// `None` derives them from the shader.
    pub(super) layouts: Option<Vec<wgpu::BindGroupLayout>>,
}

/// A [`ComputeTask`] to create.
pub(super) struct FeatureTask {
    pub(super) label: &'static str,
    pub(super) wgsl: String,
    pub(super) entry_point: &'static str,
    pub(super) layouts: Vec<wgpu::BindGroupLayout>,
}

/// A pipeline of a feature pass, described on the encoding thread and
/// created by [`FeatureJob::create`] on any thread.
enum FeatureJob {
    Pass(FeaturePass),
    Task(FeatureTask),
}

/// What a [`FeatureJob`] created.
enum FeatureCreated {
    Pass(Result<FullscreenPass, ShaderError>),
    Task(Result<ComputeTask, ShaderError>),
}

impl FeatureJob {
    /// Creates the pipeline. Every device call it makes is inside error
    /// scopes of the calling thread ([`FullscreenPass::new`],
    /// [`ComputeTask::new`]): an error is returned, not raised.
    fn create(&self, device: &wgpu::Device) -> FeatureCreated {
        match self {
            Self::Pass(pass) => {
                let layouts: Option<Vec<&wgpu::BindGroupLayout>> =
                    pass.layouts.as_ref().map(|l| l.iter().collect());
                FeatureCreated::Pass(FullscreenPass::new(
                    device,
                    &FullscreenPassDesc {
                        label: pass.label,
                        fragment_wgsl: &pass.fragment_wgsl,
                        fragment_entry: pass.fragment_entry,
                        format: pass.format,
                        blend: pass.blend,
                        bind_group_layouts: layouts.as_deref(),
                    },
                ))
            }
            Self::Task(task) => {
                let layouts: Vec<&wgpu::BindGroupLayout> = task.layouts.iter().collect();
                FeatureCreated::Task(ComputeTask::new(
                    device,
                    task.label,
                    &task.wgsl,
                    task.entry_point,
                    Some(&layouts),
                ))
            }
        }
    }
}

/// The pipelines a frame's new feature passes need, in the order their
/// constructors would create them.
#[derive(Default)]
pub(super) struct FeatureJobs {
    jobs: Vec<FeatureJob>,
}

/// A [`FeaturePass`] in [`FeatureJobs`].
#[derive(Clone, Copy, Debug)]
pub(super) struct PassJob(usize);

/// A [`FeatureTask`] in [`FeatureJobs`].
#[derive(Clone, Copy, Debug)]
pub(super) struct TaskJob(usize);

impl FeatureJobs {
    /// Adds a fullscreen pass.
    pub(super) fn pass(&mut self, pass: FeaturePass) -> PassJob {
        self.jobs.push(FeatureJob::Pass(pass));
        PassJob(self.jobs.len() - 1)
    }

    /// Adds a compute task.
    pub(super) fn task(&mut self, task: FeatureTask) -> TaskJob {
        self.jobs.push(FeatureJob::Task(task));
        TaskJob(self.jobs.len() - 1)
    }

    /// Creates every job on the calling thread, in order.
    #[cfg(test)]
    pub(super) fn create_all(self, device: &wgpu::Device) -> FeatureResults {
        FeatureResults(
            self.jobs
                .iter()
                .map(|job| Some(job.create(device)))
                .collect(),
        )
    }
}

/// The results of [`FeatureJobs`], taken once each.
pub(super) struct FeatureResults(Vec<Option<FeatureCreated>>);

impl FeatureResults {
    fn missing(label: &str) -> ShaderError {
        ShaderError::Device {
            name: label.to_owned(),
            message: "pipeline not created".to_owned(),
        }
    }

    /// The fullscreen pass of `job`.
    pub(super) fn pass(
        &mut self,
        job: PassJob,
        label: &str,
    ) -> Result<FullscreenPass, ShaderError> {
        match self.0.get_mut(job.0).and_then(Option::take) {
            Some(FeatureCreated::Pass(pass)) => pass,
            _ => Err(Self::missing(label)),
        }
    }

    /// The compute task of `job`.
    pub(super) fn task(&mut self, job: TaskJob, label: &str) -> Result<ComputeTask, ShaderError> {
        match self.0.get_mut(job.0).and_then(Option::take) {
            Some(FeatureCreated::Task(task)) => task,
            _ => Err(Self::missing(label)),
        }
    }
}

/// [`Renderer::record`] for callers that hold other fields of the renderer.
fn record_into(errors: &mut Vec<RenderError>, dropped: &mut u64, error: RenderError) {
    if errors.len() < MAX_ERRORS {
        errors.push(error);
    } else {
        *dropped += 1;
    }
}

#[cfg(test)]
mod scratch_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// A compute shader that reads a uniform at `@group(0) @binding(0)`:
    /// valid WGSL, but a pipeline with a storage-buffer layout there fails.
    const UNIFORM_TASK_WGSL: &str = "
@group(0) @binding(0) var<uniform> v: vec4<f32>;
@compute @workgroup_size(1)
fn main() { _ = v; }
";

    const FRAGMENT_WGSL: &str = "
@fragment
fn fs_main(input: FullscreenVertex) -> @location(0) vec4<f32> {
    return fullscreen_output(vec4<f32>(input.uv, 0.0, 1.0));
}
";

    pub(super) fn context() -> Option<crate::GpuContext> {
        match crate::GpuContext::new_headless(&crate::GpuConfig::default()) {
            Ok(context) => Some(context),
            Err(error) => {
                if std::env::var("W3D_REQUIRE_GPU").is_ok_and(|v| v == "1") {
                    panic!("W3D_REQUIRE_GPU=1 but no GPU is available: {error}");
                }
                eprintln!("SKIPPED (no GPU adapter): {error}");
                None
            }
        }
    }

    fn storage_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("storage"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        })
    }

    /// A task the device rejects (named `label`).
    fn bad_task(device: &wgpu::Device, label: &'static str) -> FeatureJob {
        FeatureJob::Task(FeatureTask {
            label,
            wgsl: UNIFORM_TASK_WGSL.to_owned(),
            entry_point: "main",
            layouts: vec![storage_layout(device)],
        })
    }

    /// A fullscreen pass into `format` (rejected for an integer format).
    fn pass(label: &'static str, format: wgpu::TextureFormat) -> FeatureJob {
        FeatureJob::Pass(FeaturePass {
            label,
            fragment_wgsl: FRAGMENT_WGSL.to_owned(),
            fragment_entry: None,
            format,
            blend: None,
            layouts: None,
        })
    }

    fn good_task(label: &'static str) -> FeatureJob {
        FeatureJob::Task(FeatureTask {
            label,
            wgsl: "@compute @workgroup_size(1)\nfn main() {}".to_owned(),
            entry_point: "main",
            layouts: Vec::new(),
        })
    }

    /// What each job gave: `Ok(label)` or the error's text.
    fn outcome(created: &FeatureCreated) -> Result<String, String> {
        match created {
            FeatureCreated::Pass(Ok(pass)) => Ok(pass.label().to_owned()),
            FeatureCreated::Task(Ok(task)) => Ok(task.label().to_owned()),
            FeatureCreated::Pass(Err(e)) | FeatureCreated::Task(Err(e)) => Err(e.to_string()),
        }
    }

    /// Tone mapping into an integer target fails (it is the first pass);
    /// every other pass would succeed.
    #[test]
    fn a_pass_that_keeps_failing_costs_only_its_own_pipelines() {
        use crate::{
            AmbientOcclusion, Bloom, EngineConfig, GpuConfig, Material, Node, OffscreenTarget,
            ToneMapping,
        };
        use engine_core::prelude::*;
        let render = RenderSettings {
            tone_mapping: ToneMapping::Aces,
            occlusion_culling: true,
            tiled_lighting: true,
            ..RenderSettings::default()
        };
        let config = EngineConfig {
            render,
            mode: crate::RenderMode::OnDemand,
            headless_size: (32, 32),
            ..EngineConfig::default()
        };
        let mut engine = match crate::Engine::new_headless(&GpuConfig::default(), config) {
            Ok(engine) => engine,
            Err(error) => {
                if std::env::var("W3D_REQUIRE_GPU").is_ok_and(|v| v == "1") {
                    panic!("W3D_REQUIRE_GPU=1 but no GPU is available: {error}");
                }
                eprintln!("SKIPPED (no GPU adapter): {error}");
                return;
            }
        };
        engine.renderer_mut().set_compile_threads(4);
        let scene = engine.scene_mut();
        scene.set_camera(Camera::default().looking_at(
            Vec3::new(0.0, 1.0, 3.0),
            Vec3::ZERO,
            Vec3::Y,
        ));
        let cube = scene.add_mesh(primitives::cube(1.0)).expect("mesh");
        let lit = scene
            .add_material(Material::lit(Color::rgb(0.8, 0.5, 0.2)))
            .expect("material");
        scene.add_node(Node::new(cube, lit));
        scene.add_light(LocalLight::point(
            Vec3::new(0.0, 1.5, 1.0),
            Color::WHITE,
            3.0,
        ));
        scene.set_ambient_occlusion(Some(AmbientOcclusion::default()));
        assert!(scene.set_bloom(Some(Bloom::default())));
        let target = |engine: &crate::Engine, format| {
            OffscreenTarget::new(engine.device(), 32, 32, format).expect("target")
        };
        let bad = target(&engine, wgpu::TextureFormat::R8Uint);
        let good = target(&engine, wgpu::TextureFormat::Rgba8UnormSrgb);
        let jobs = |engine: &crate::Engine| engine.renderer().feature_jobs;
        let fail = |engine: &mut crate::Engine| match engine.render_to(&bad) {
            Err(RenderError::Shader(ShaderError::Device { name, .. })) => name,
            other => panic!("unexpected: {other:?}"),
        };

        // The first try creates every pass together.
        assert_eq!(fail(&mut engine), "engine tone mapping");
        let all = jobs(&engine);
        assert!(all > 8, "{all}");
        assert!(engine.renderer().bloomer.is_none(), "kept as sequentially");
        // Later tries stop at the failing pass, as the sequential
        // constructors did: only tone mapping's pipeline again.
        for _ in 0..3 {
            let before = jobs(&engine);
            assert_eq!(fail(&mut engine), "engine tone mapping");
            assert_eq!(jobs(&engine) - before, 1);
            assert!(engine.renderer().bloomer.is_none());
        }
        // A target tone mapping can write: every pass is created, and then
        // nothing more.
        let before = jobs(&engine);
        engine.render_to(&good).expect("render");
        assert_eq!(jobs(&engine) - before, all);
        let renderer = engine.renderer();
        assert!(renderer.bloomer.is_some() && renderer.ssao.is_some());
        assert!(!renderer.feature_passes_failed);
        let before = jobs(&engine);
        engine.render_to(&good).expect("render");
        assert_eq!(jobs(&engine), before);
        assert!(engine.take_errors().is_empty());
    }

    #[test]
    fn jobs_give_the_same_results_in_order_on_any_number_of_threads() {
        let Some(context) = context() else {
            return;
        };
        let device = context.device();
        let jobs = || -> Vec<FeatureJob> {
            (0..3)
                .flat_map(|_| {
                    [
                        pass("good pass", wgpu::TextureFormat::Rgba8Unorm),
                        bad_task(device, "bad task a"),
                        good_task("good task"),
                        pass("bad pass b", wgpu::TextureFormat::R8Uint),
                        bad_task(device, "bad task c"),
                    ]
                })
                .collect()
        };
        let run = |threads| {
            let worker_device = device.clone();
            let ((), created) = workers::run_jobs(
                &mut workers::WorkerPool::default(),
                jobs(),
                threads,
                None,
                move |job: &FeatureJob| job.create(&worker_device),
                || (),
            );
            created
                .expect("completed batch")
                .iter()
                .map(outcome)
                .collect::<Vec<_>>()
        };
        let one = run(1);
        let four = run(4);
        assert_eq!(one, four);
        let pattern: Vec<bool> = one.iter().map(Result::is_ok).collect();
        assert_eq!(
            pattern,
            [true, false, true, false, false].repeat(3),
            "{one:?}"
        );
        for (result, name) in one.iter().zip(
            [
                "good pass",
                "bad task a",
                "good task",
                "bad pass b",
                "bad task c",
            ]
            .iter()
            .cycle(),
        ) {
            match result {
                Ok(label) => assert_eq!(label, name),
                Err(text) => assert!(text.contains(name), "{text}"),
            }
        }
        // Each error was caught on the thread that made it.
        assert!(context.errors().take().is_empty());
    }

    /// Plans `make` into fresh jobs, replaces the jobs at the positions in
    /// `failing` by rejected ones, creates the jobs on four threads and
    /// finishes the plan.
    fn finish_with<T>(
        device: &wgpu::Device,
        make: impl FnOnce(&mut FeatureJobs) -> T,
        failing: Vec<(usize, FeatureJob)>,
        finish: impl FnOnce(T, &mut FeatureResults) -> Result<(), ShaderError>,
    ) -> Result<(), ShaderError> {
        let mut jobs = FeatureJobs::default();
        let plan = make(&mut jobs);
        for (index, job) in failing {
            jobs.jobs[index] = job;
        }
        let worker_device = device.clone();
        let ((), created) = workers::run_jobs(
            &mut workers::WorkerPool::default(),
            jobs.jobs,
            4,
            None,
            move |job: &FeatureJob| job.create(&worker_device),
            || (),
        );
        let mut created = FeatureResults(
            created
                .expect("completed batch")
                .into_iter()
                .map(Some)
                .collect(),
        );
        finish(plan, &mut created)
    }

    #[test]
    fn a_pass_reports_the_first_of_its_failed_pipelines() {
        let Some(context) = context() else {
            return;
        };
        let device = context.device();
        let name = |result: Result<(), ShaderError>| match result {
            Err(ShaderError::Device { name, .. }) => name,
            other => panic!("unexpected: {other:?}"),
        };
        let task = |index, label| (index, bad_task(device, label));
        let pass = |index, label| (index, pass(label, wgpu::TextureFormat::R8Uint));
        // Occlusion culling: 3 level builds, 2 half builds, 2 cull phases.
        let occlusion = |failing| {
            finish_with(
                device,
                |jobs| occlusion::Occlusion::plan(device, jobs),
                failing,
                |plan, created| plan.finish(device, created).map(drop),
            )
        };
        assert!(occlusion(vec![]).is_ok());
        assert_eq!(
            name(occlusion(vec![task(6, "second"), task(2, "level")])),
            "level"
        );
        assert_eq!(
            name(occlusion(vec![task(6, "second"), task(4, "half")])),
            "half"
        );
        assert_eq!(name(occlusion(vec![task(6, "second")])), "second");
        // Ambient occlusion: two occlusion passes, then the blur.
        let ssao = |failing| {
            finish_with(
                device,
                |jobs| ssao::Ssao::plan(device, jobs, SsaoResolution::Full),
                failing,
                |plan, created| plan.finish(device, created).map(drop),
            )
        };
        assert!(ssao(vec![]).is_ok());
        assert_eq!(name(ssao(vec![pass(2, "blur"), pass(1, "multi")])), "multi");
        assert_eq!(name(ssao(vec![pass(2, "blur")])), "blur");
        // Bloom: prefilter, downsample, upsample.
        let bloom = |failing| {
            finish_with(
                device,
                |jobs| bloom::Bloomer::plan(device, jobs),
                failing,
                |plan, created| plan.finish(device, created).map(drop),
            )
        };
        assert!(bloom(vec![]).is_ok());
        assert_eq!(name(bloom(vec![pass(2, "up"), pass(1, "down")])), "down");
        // A job of the wrong kind is reported, not a panic.
        assert_eq!(
            name(ssao(vec![task(0, "a task")])),
            "engine ambient occlusion"
        );
        assert!(context.errors().take().is_empty());
    }
}
