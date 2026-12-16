//! Counters reported by the renderer: [`RenderStats`] for one encoded frame
//! and [`ResourceCounts`] for the live GPU objects.

use std::time::Duration;

#[cfg(doc)]
use super::{EncodedFrame, Renderer};
#[cfg(doc)]
use crate::upload::UploadQueue;

/// Counters and CPU timings describing one encoded frame.
///
/// Returned by [`Renderer::encode`] (in [`EncodedFrame::stats`]) and by the
/// [`Engine`](crate::Engine) rendering calls. Not to be confused with
/// [`engine_core::FrameStats`], the frame scheduler's statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderStats {
    /// Draw calls recorded in the main pass.
    pub draw_calls: u32,
    /// Instances drawn.
    pub instances: u32,
    /// Triangles drawn (all instances).
    pub triangles: u64,
    /// Visible nodes drawn.
    pub nodes_drawn: u32,
    /// Visible nodes not drawn because their bounds are outside the
    /// camera's view ([`RenderSettings::frustum_culling`](super::RenderSettings::frustum_culling)).
    pub nodes_culled: u32,
    /// Visible nodes drawn with one of their coarser levels of detail
    /// ([`Node::lod`](crate::Node::lod)).
    pub nodes_lod_reduced: u32,
    /// Visible nodes not drawn because they are beyond their level of
    /// detail's cull distance ([`Lod::with_cull_distance`](crate::Lod::with_cull_distance)).
    pub nodes_lod_culled: u32,
    /// Visible nodes skipped because their mesh, material, shader or
    /// pipeline was unavailable, or their immediate data is larger than
    /// their shader's immediate block.
    pub nodes_skipped: u32,
    /// Local lights the frame shades with (at most
    /// [`MAX_LOCAL_LIGHTS`](crate::MAX_LOCAL_LIGHTS)).
    pub local_lights: u32,
    /// Local lights left out because more than
    /// [`MAX_LOCAL_LIGHTS`](crate::MAX_LOCAL_LIGHTS) could reach the view;
    /// the nearest are kept. Lights whose range ends outside the view
    /// (with [`RenderSettings::frustum_culling`](super::RenderSettings::frustum_culling))
    /// are not counted.
    pub local_lights_dropped: u32,
    /// Draw calls recorded in the shadow passes of all cascades (0 without
    /// shadows).
    pub shadow_draw_calls: u32,
    /// Times the environment was baked into its cube maps this frame (1
    /// after it or its texture changed, or on a new device; otherwise 0).
    pub environment_bakes: u32,
    /// Local lights whose shadows were drawn (see
    /// [`RenderSettings::local_shadow_map_size`](crate::RenderSettings::local_shadow_map_size)).
    pub local_shadow_lights: u32,
    /// Layers of the local shadow map drawn: 1 per spot light, 6 per point
    /// light.
    pub local_shadow_layers: u32,
    /// Nodes drawn into the local shadow map, each counted once.
    pub local_shadow_casters: u32,
    /// Draw calls of all local shadow layers.
    pub local_shadow_draw_calls: u32,
    /// Levels of the bloom chain rendered this frame (0 without bloom, see
    /// [`Scene::set_bloom`](crate::Scene::set_bloom); at most
    /// [`MAX_BLOOM_LEVELS`](crate::MAX_BLOOM_LEVELS)).
    pub bloom_levels: u32,
    /// Nodes drawn into the shadow map, each counted once however many
    /// cascades it is drawn into.
    pub shadow_casters: u32,
    /// Draw calls of the depth prepass (0 without it, see
    /// [`RenderSettings::depth_prepass`](crate::RenderSettings::depth_prepass)).
    pub prepass_draw_calls: u32,
    /// Screen-space ambient occlusion passes recorded (2 with
    /// [`Scene::set_ambient_occlusion`](crate::Scene::set_ambient_occlusion),
    /// otherwise 0).
    pub ambient_occlusion_passes: u32,
    /// Columns of the light grid the frame culled its local lights with
    /// (64 × 64), or 0 when it shaded every local light at every fragment.
    /// The grid is used for three or more lights when their ranges cover
    /// little of the area they span (see "Light culling" in
    /// `docs/performance.md`); it changes no pixel. The name dates from the
    /// screen-tile culling it replaced.
    pub light_tiles: u32,
    /// Draw calls that added to the order-independent transparency sums
    /// (see
    /// [`RenderSettings::order_independent_transparency`](crate::RenderSettings::order_independent_transparency)),
    /// also counted in `draw_calls`. The composite draw is counted in
    /// `draw_calls` only.
    pub transparency_draw_calls: u32,
    /// Draws whose instances occlusion culling tested on the GPU (see
    /// [`RenderSettings::occlusion_culling`](crate::RenderSettings::occlusion_culling)),
    /// each drawn indirectly with the visible instances only.
    pub occlusion_culled_draws: u32,
    /// Instances of those draws, all tested. How many were drawn is known
    /// on the GPU only (see
    /// [`Renderer::write_occlusion_culling_counts`](crate::Renderer::write_occlusion_culling_counts)).
    pub occlusion_tested_instances: u32,
    /// Pipeline changes in the main pass.
    pub pipeline_switches: u32,
    /// Immediate data writes (`set_immediates` calls). A draw that needs
    /// the same bytes as the previous one reuses them without a write.
    pub immediate_writes: u32,
    /// Pipelines created while encoding this frame.
    pub pipelines_created: u32,
    /// Bytes staged in the upload queue by this frame.
    pub upload_bytes: u64,
    /// MSAA sample count in use.
    pub sample_count: u32,
    /// CPU wall-clock time spent inside [`Renderer::encode`] for this frame:
    /// syncing changed resources (buffer and texture creation, staging their
    /// bytes), building and sorting the draw list, staging instance data and
    /// frame globals, both frame hooks and recording the main pass, up to and
    /// including `CommandEncoder::finish`. Measured with
    /// [`std::time::Instant`].
    pub encode_time: Duration,
    /// CPU wall-clock time the [`Engine`](crate::Engine) spent flushing the
    /// frame's [`UploadQueue`] (the queue writes of every staged upload) and
    /// in `Queue::submit`. It does not include waiting for the GPU, surface
    /// acquisition or presentation. Zero when the caller drives
    /// [`Renderer::encode`] directly (it flushes and submits itself).
    pub submit_time: Duration,
    /// GPU time of the main pass, from its start and end timestamps, of the
    /// most recent frame whose timestamps have been read back: usually one
    /// to three frames before this one. Set by the [`Engine`](crate::Engine)
    /// with [`EngineConfig::gpu_timing`](crate::EngineConfig::gpu_timing) on
    /// a device with [`wgpu::Features::TIMESTAMP_QUERY`], once a reading has
    /// arrived; `None` otherwise, and always from [`Renderer::encode`] (see
    /// [`Renderer::write_main_pass_timestamps`]). The main pass is the
    /// scene's draws, from the start of the depth prepass and the ambient
    /// occlusion passes when they run; frame hooks and stages are not part
    /// of it.
    pub gpu_main_pass_time: Option<Duration>,
}

/// Number of live GPU objects held by a renderer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResourceCounts {
    /// Realised meshes.
    pub meshes: usize,
    /// Realised textures.
    pub textures: usize,
    /// Realised storage buffers.
    pub buffers: usize,
    /// Compiled shader modules.
    pub shaders: usize,
    /// Realised materials.
    pub materials: usize,
    /// Cached render pipelines.
    pub pipelines: usize,
    /// Cached samplers.
    pub samplers: usize,
    /// Total length of the mirror tables (bounded by the scene's slot
    /// high-water marks; does not grow under create/destroy churn).
    pub mirror_slots: usize,
}
