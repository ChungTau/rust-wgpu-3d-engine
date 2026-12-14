//! The renderer: realises a [`Scene`] on a device and encodes frames.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use engine_core::color::linear_to_srgb;
use engine_core::Color;

use crate::draw_list::{self, DrawItem};
use crate::error::{RenderError, ShaderError};
use crate::handle::{BufferHandle, MeshHandle, ShaderHandle, TextureHandle};
use crate::hooks::{FrameContext, FrameHooks};
use crate::material::RenderState;
use crate::pipeline::{
    self, Group2Key, MeshLayoutKey, PipelineDesc, PipelineKey, TargetKey, DEFAULT_ATTRIBUTE_BYTES,
};
use crate::scene::{ResourceRetention, Scene};
use crate::scope;
use crate::shader::{ShaderInfo, MATERIAL_TEXTURE_SLOTS, MAX_PARAMS_SIZE};
use crate::target::{probe_sample_count, AttachmentKey, Attachments, FrameTarget};
use crate::texture::{texture_format, SamplerDesc};
use crate::uniforms::{FrameGlobals, FrameGlobalsInput, InstanceRecord, INSTANCE_STRIDE};
use crate::upload::{MeshPart, UploadQueue};

/// Maximum number of errors kept by [`Renderer::take_errors`].
const MAX_ERRORS: usize = 64;

/// Renderer configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderSettings {
    /// Requested MSAA sample count (1 = off). Rounded down to a power of
    /// two and lowered further if the device rejects it; the count in use
    /// is reported by [`Renderer::sample_count`] (before the first frame,
    /// once [`Renderer::resolve_sample_count`] ran),
    /// [`Engine::sample_count`](crate::Engine::sample_count) and
    /// [`RenderStats::sample_count`].
    pub sample_count: u32,
    /// Depth buffer format (`None` = no depth buffer).
    pub depth_format: Option<wgpu::TextureFormat>,
}

impl Default for RenderSettings {
    /// 4× MSAA with a `Depth32Float` depth buffer.
    fn default() -> Self {
        Self {
            sample_count: 4,
            depth_format: Some(wgpu::TextureFormat::Depth32Float),
        }
    }
}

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
    /// Visible nodes skipped because their mesh, material, shader or
    /// pipeline was unavailable.
    pub nodes_skipped: u32,
    /// Pipeline changes in the main pass.
    pub pipeline_switches: u32,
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
}

/// The result of [`Renderer::encode`]: an unsubmitted command buffer.
#[derive(Debug)]
pub struct EncodedFrame {
    /// The recorded commands. Flush the frame's [`UploadQueue`] first, then
    /// submit these.
    pub commands: wgpu::CommandBuffer,
    /// What was recorded.
    pub stats: RenderStats,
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

// ---------------------------------------------------------------------------
// GPU mirrors
// ---------------------------------------------------------------------------

struct MeshMirror {
    generation: u32,
    revision: u64,
    vertex_revision: u64,
    vertex: wgpu::Buffer,
    index: Option<(wgpu::Buffer, wgpu::IndexFormat)>,
    element_count: u32,
    mesh_layout: u32,
    triangles: u64,
}

struct TextureMirror {
    generation: u32,
    revision: u64,
    epoch: u64,
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
}

struct BufferMirror {
    generation: u32,
    revision: u64,
    write_revision: u64,
    epoch: u64,
    buffer: wgpu::Buffer,
}

struct ShaderMirror {
    generation: u32,
    module: Option<wgpu::ShaderModule>,
    info: Arc<ShaderInfo>,
}

enum Group2Bind {
    None,
    Owned(wgpu::BindGroup),
    Raw(Arc<wgpu::BindGroup>),
}

struct MaterialGpu {
    shader: ShaderHandle,
    state: RenderState,
    group1: wgpu::BindGroup,
    group2: Group2Bind,
    group2_key: Group2Key,
    /// `(mesh layout, target, pipeline index or failure)`, valid for
    /// `pipelines_epoch`.
    pipelines: Vec<(u32, TargetKey, Option<u32>)>,
    pipelines_epoch: u64,
}

struct MaterialMirror {
    generation: u32,
    revision: u64,
    deps: [u64; 8],
    params: Option<wgpu::Buffer>,
    gpu: Option<MaterialGpu>,
}

fn lookup<T>(
    table: &[Option<T>],
    index: u32,
    generation: u32,
    gen_of: impl Fn(&T) -> u32,
) -> Option<&T> {
    table
        .get(index as usize)?
        .as_ref()
        .filter(|m| gen_of(m) == generation)
}

fn slot<T>(table: &mut Vec<Option<T>>, index: u32) -> &mut Option<T> {
    let i = index as usize;
    if table.len() <= i {
        table.resize_with(i + 1, || None);
    }
    &mut table[i]
}

/// GPU mirrors of scene resources, indexed by slot.
#[derive(Default)]
pub(crate) struct Mirrors {
    meshes: Vec<Option<MeshMirror>>,
    textures: Vec<Option<TextureMirror>>,
    buffers: Vec<Option<BufferMirror>>,
    shaders: Vec<Option<ShaderMirror>>,
    materials: Vec<Option<MaterialMirror>>,
}

impl Mirrors {
    pub(crate) fn buffer(&self, h: BufferHandle) -> Option<&wgpu::Buffer> {
        lookup(&self.buffers, h.index(), h.generation(), |m| m.generation).map(|m| &m.buffer)
    }

    pub(crate) fn texture_view(&self, h: TextureHandle) -> Option<&wgpu::TextureView> {
        lookup(&self.textures, h.index(), h.generation(), |m| m.generation).map(|m| &m.view)
    }

    pub(crate) fn vertex_buffer(&self, h: MeshHandle) -> Option<&wgpu::Buffer> {
        lookup(&self.meshes, h.index(), h.generation(), |m| m.generation).map(|m| &m.vertex)
    }

    fn slots(&self) -> usize {
        self.meshes.len()
            + self.textures.len()
            + self.buffers.len()
            + self.shaders.len()
            + self.materials.len()
    }

    /// Drops mirrors whose scene resource no longer exists.
    fn retain_live(&mut self, scene: &Scene) {
        fn prune<T>(
            table: &mut Vec<Option<T>>,
            live: impl Fn(u32) -> Option<u32>,
            gen_of: impl Fn(&T) -> u32,
        ) {
            for (i, entry) in table.iter_mut().enumerate() {
                if let Some(m) = entry {
                    if live(i as u32) != Some(gen_of(m)) {
                        *entry = None;
                    }
                }
            }
            while matches!(table.last(), Some(None)) {
                table.pop();
            }
        }
        prune(
            &mut self.meshes,
            |i| scene.meshes.live_generation(i),
            |m| m.generation,
        );
        prune(
            &mut self.textures,
            |i| scene.textures.live_generation(i),
            |m| m.generation,
        );
        prune(
            &mut self.buffers,
            |i| scene.buffers.live_generation(i),
            |m| m.generation,
        );
        prune(
            &mut self.shaders,
            |i| scene.shaders.live_generation(i),
            |m| m.generation,
        );
        prune(
            &mut self.materials,
            |i| scene.materials.live_generation(i),
            |m| m.generation,
        );
    }
}

// ---------------------------------------------------------------------------
// Pipelines
// ---------------------------------------------------------------------------

struct PipelineEntry {
    pipeline: Option<wgpu::RenderPipeline>,
    needs_defaults: bool,
}

#[derive(Default)]
struct Pipelines {
    map: HashMap<PipelineKey, u32>,
    entries: Vec<PipelineEntry>,
    layouts: HashMap<Group2Key, wgpu::PipelineLayout>,
    mesh_layouts: HashMap<MeshLayoutKey, u32>,
    mesh_layout_list: Vec<MeshLayoutKey>,
    buffer_layouts: [Option<wgpu::BindGroupLayout>; 5],
    epoch: u64,
}

impl Pipelines {
    fn intern_layout(&mut self, key: MeshLayoutKey) -> u32 {
        if let Some(&id) = self.mesh_layouts.get(&key) {
            return id;
        }
        let id = self.mesh_layout_list.len() as u32;
        self.mesh_layout_list.push(key.clone());
        self.mesh_layouts.insert(key, id);
        id
    }

    fn buffer_layout(&mut self, device: &wgpu::Device, count: u8) -> &wgpu::BindGroupLayout {
        let i = usize::from(count).min(4);
        self.buffer_layouts[i].get_or_insert_with(|| pipeline::buffers_layout(device, i as u8))
    }

    /// Drops every pipeline (layouts and interned mesh layouts stay).
    fn clear_pipelines(&mut self) {
        self.map.clear();
        self.entries.clear();
        self.epoch += 1;
    }
}

// ---------------------------------------------------------------------------
// Core objects
// ---------------------------------------------------------------------------

struct Core {
    frame_layout: wgpu::BindGroupLayout,
    material_layout: wgpu::BindGroupLayout,
    frame_buffer: wgpu::Buffer,
    frame_group: wgpu::BindGroup,
    white_view: wgpu::TextureView,
    default_sampler: wgpu::Sampler,
    defaults_buffer: wgpu::Buffer,
    instances: wgpu::Buffer,
    instance_capacity: u64,
}

fn create_buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(4).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT),
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Whether the built-in shaders must apply the sRGB transfer function
/// themselves for a target of this format (8/10-bit UNORM colour formats
/// without an sRGB view).
pub fn needs_manual_srgb(format: wgpu::TextureFormat) -> bool {
    matches!(
        format,
        wgpu::TextureFormat::Rgba8Unorm
            | wgpu::TextureFormat::Bgra8Unorm
            | wgpu::TextureFormat::Rgb10a2Unorm
    )
}

fn clear_color(color: Color, encode: bool) -> wgpu::Color {
    let f = |c: f32| {
        if encode {
            f64::from(linear_to_srgb(c.clamp(0.0, 1.0)))
        } else {
            f64::from(c)
        }
    };
    wgpu::Color {
        r: f(color.r),
        g: f(color.g),
        b: f(color.b),
        a: f64::from(color.a),
    }
}

fn mul_color(a: Color, b: Color) -> Color {
    Color::new(a.r * b.r, a.g * b.g, a.b * b.b, a.a * b.a)
}

// ---------------------------------------------------------------------------
// Renderer
// ---------------------------------------------------------------------------

/// Realises a [`Scene`] on a device and encodes frames.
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
    next_epoch: u64,
    frame_index: u64,
    time_seconds: f32,
    /// `(queue id, flushes)` of the upload queue used by the last encode.
    last_upload_mark: Option<(u64, u64)>,
    scratch_growth: u64,
    /// The sample count resolved by [`Renderer::resolve_sample_count`].
    resolved_samples: Option<(SampleKey, u32)>,
    /// Identity of the view behind [`FrameContext::scene_color`]; see
    /// [`FrameContext::scene_color_generation`].
    scene_color_generation: u64,
}

/// What a resolved sample count depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SampleKey {
    color: wgpu::TextureFormat,
    depth: Option<wgpu::TextureFormat>,
    requested: u32,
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
            next_epoch: 1,
            frame_index: 0,
            time_seconds: 0.0,
            last_upload_mark: None,
            scratch_growth: 0,
            resolved_samples: None,
            scene_color_generation: 0,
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

    /// The MSAA sample count in use for the current settings: the count of
    /// the attachments of the last encoded frame, or, before a frame was
    /// encoded with these settings, the count found by
    /// [`Renderer::resolve_sample_count`]. `None` if neither is known yet
    /// (no frame encoded and nothing resolved since the settings or the
    /// device last changed).
    ///
    /// [`Engine`](crate::Engine) resolves the count when it is created, so
    /// [`Engine::sample_count`](crate::Engine::sample_count) is always
    /// known.
    pub fn sample_count(&self) -> Option<u32> {
        self.resolved_samples
            .filter(|(key, _)| {
                key.requested == self.settings.sample_count
                    && key.depth == self.settings.depth_format
            })
            .map(|(_, samples)| samples)
    }

    /// Resolves, without rendering, the MSAA sample count this renderer
    /// will use for a target of `format` with the current settings: the
    /// requested count rounded down to a power of two and stepped down
    /// (8 → 4 → 2 → 1) while `device` rejects a multisampled colour or depth
    /// attachment (probed with 1×1 textures). The result is cached and
    /// reported by [`Renderer::sample_count`] until a frame is encoded; the
    /// frame itself applies the same rule to its attachments, so the two
    /// agree.
    ///
    /// Call it as soon as the device and the target format are known (for
    /// example when a surface is configured). If [`FrameHooks`] render the
    /// main pass into an intermediate texture, pass that format.
    pub fn resolve_sample_count(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> u32 {
        let key = SampleKey {
            color: format,
            depth: self.settings.depth_format,
            requested: self.settings.sample_count,
        };
        if self.device.as_ref() != Some(device) {
            self.invalidate_device();
            self.device = Some(device.clone());
        }
        if let Some((cached, samples)) = self.resolved_samples {
            if cached == key {
                return samples;
            }
        }
        let samples = probe_sample_count(device, format, key.depth, key.requested);
        self.resolved_samples = Some((key, samples));
        samples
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
    /// [`RenderError::ResourceUnavailable`] and skipped.
    pub fn invalidate_device(&mut self) {
        self.device = None;
        self.core = None;
        self.mirrors = Mirrors::default();
        self.pipelines = Pipelines::default();
        self.samplers.clear();
        self.attachments.clear();
        self.synced_revision = 0;
        self.synced_removal_epoch = 0;
        self.last_upload_mark = None;
        self.resolved_samples = None;
    }

    /// Drops caches that are rebuilt on demand (pipelines, samplers not in
    /// use, transient attachments, scratch capacity). Call on memory
    /// pressure.
    pub fn trim(&mut self) {
        self.pipelines.clear_pipelines();
        self.pipelines.layouts.clear();
        self.samplers.clear();
        self.attachments.clear();
        self.draws = Vec::new();
    }

    fn record(&mut self, error: RenderError) {
        if self.errors.len() < MAX_ERRORS {
            self.errors.push(error);
        } else {
            self.dropped_errors += 1;
        }
    }

    fn ensure_core(&mut self, device: &wgpu::Device, uploads: &mut UploadQueue) {
        if self.core.is_some() {
            return;
        }
        let frame_layout = pipeline::frame_layout(device);
        let material_layout = pipeline::material_layout(device);
        let frame_buffer = create_buffer(
            device,
            "engine frame globals",
            crate::uniforms::FRAME_GLOBALS_SIZE,
            wgpu::BufferUsages::UNIFORM,
        );
        let frame_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine frame globals"),
            layout: &frame_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buffer.as_entire_binding(),
            }],
        });
        let white = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("engine white"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        uploads.stage_texture(
            &white,
            crate::upload::TextureRegion {
                mip_level: 0,
                x: 0,
                y: 0,
                width: 1,
                height: 1,
            },
            4,
            &[255; 4],
        );
        let defaults_buffer = create_buffer(
            device,
            "engine default attributes",
            std::mem::size_of_val(&DEFAULT_ATTRIBUTE_BYTES) as u64,
            wgpu::BufferUsages::VERTEX,
        );
        // Cannot fail: offset 0, 48 bytes.
        let _ = uploads.stage_buffer(
            &defaults_buffer,
            0,
            bytemuck::cast_slice(&DEFAULT_ATTRIBUTE_BYTES),
        );
        let default_sampler = self.sampler(device, SamplerDesc::LINEAR);
        // Storage-buffer layouts for 1..=4 buffers, needed while building
        // material bind groups.
        for count in 1..=crate::shader::MATERIAL_BUFFER_SLOTS as u8 {
            self.pipelines.buffer_layout(device, count);
        }
        let instance_capacity = 64 * INSTANCE_STRIDE;
        self.core = Some(Core {
            frame_layout,
            material_layout,
            frame_buffer,
            frame_group,
            white_view: white.create_view(&wgpu::TextureViewDescriptor::default()),
            default_sampler,
            defaults_buffer,
            instances: create_buffer(
                device,
                "engine instances",
                instance_capacity,
                wgpu::BufferUsages::VERTEX,
            ),
            instance_capacity,
        });
    }

    fn sampler(&mut self, device: &wgpu::Device, desc: SamplerDesc) -> wgpu::Sampler {
        let desc = desc.normalized();
        self.samplers
            .entry(desc)
            .or_insert_with(|| device.create_sampler(&desc.to_wgpu()))
            .clone()
    }

    // ------------------------------------------------------------ syncing

    fn sync_resources(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        uploads: &mut UploadQueue,
    ) {
        if scene.removal_epoch != self.synced_removal_epoch {
            self.mirrors.retain_live(scene);
            self.synced_removal_epoch = scene.removal_epoch;
        }
        if scene.resource_revision == self.synced_revision {
            return;
        }
        let release = scene.retention() == ResourceRetention::ReleaseAfterUpload;
        self.sync_textures(device, scene, uploads, release);
        self.sync_buffers(device, scene, uploads);
        self.sync_shaders(device, scene);
        self.sync_meshes(device, scene, uploads, release);
        self.sync_materials(device, scene, uploads);
        self.synced_revision = scene.resource_revision;
    }

    fn sync_textures(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        uploads: &mut UploadQueue,
        release: bool,
    ) {
        for (index, generation, entry) in scene.textures.iter_mut() {
            let current = lookup(&self.mirrors.textures, index, generation, |m| m.generation);
            if current.is_some_and(|m| m.revision == entry.revision) {
                continue;
            }
            let Some(levels) = entry.levels.clone() else {
                self.errors.push(RenderError::ResourceUnavailable(format!(
                    "texture {index} was released after upload and cannot be re-created"
                )));
                continue;
            };
            let info = entry.info;
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("scene texture"),
                size: wgpu::Extent3d {
                    width: info.width,
                    height: info.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: info.mip_level_count,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: texture_format(info.format),
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            for level in 0..levels.levels.len() {
                uploads.stage_level(&texture, &levels, level);
            }
            if release {
                entry.levels = None;
            }
            let sampler = {
                let desc = info.options.sampler.normalized();
                self.samplers
                    .entry(desc)
                    .or_insert_with(|| device.create_sampler(&desc.to_wgpu()))
                    .clone()
            };
            self.next_epoch += 1;
            *slot(&mut self.mirrors.textures, index) = Some(TextureMirror {
                generation,
                revision: entry.revision,
                epoch: self.next_epoch,
                view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
                sampler,
            });
        }
    }

    fn sync_buffers(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        uploads: &mut UploadQueue,
    ) {
        for (index, generation, entry) in scene.buffers.iter_mut() {
            let mirror = slot(&mut self.mirrors.buffers, index);
            match mirror {
                Some(m) if m.generation == generation && m.revision == entry.revision => {
                    if m.write_revision != entry.write_revision {
                        let (start, end) = entry.dirty.take().unwrap_or((0, entry.size));
                        uploads.stage_shared(
                            &m.buffer,
                            start,
                            &entry.data,
                            start as usize,
                            (end - start) as usize,
                        );
                        m.write_revision = entry.write_revision;
                    }
                }
                _ => {
                    let buffer = create_buffer(
                        device,
                        "scene storage buffer",
                        entry.size,
                        wgpu::BufferUsages::STORAGE,
                    );
                    uploads.stage_shared(&buffer, 0, &entry.data, 0, entry.size as usize);
                    entry.dirty = None;
                    self.next_epoch += 1;
                    *mirror = Some(BufferMirror {
                        generation,
                        revision: entry.revision,
                        write_revision: entry.write_revision,
                        epoch: self.next_epoch,
                        buffer,
                    });
                }
            }
        }
    }

    fn sync_shaders(&mut self, device: &wgpu::Device, scene: &Scene) {
        for (index, generation, entry) in scene.shaders.iter() {
            if lookup(&self.mirrors.shaders, index, generation, |m| m.generation).is_some() {
                continue;
            }
            let (module, error) = scope::capture(device, || {
                device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(&entry.info.name),
                    source: wgpu::ShaderSource::Wgsl((&*entry.source).into()),
                })
            });
            let module = match error {
                None => Some(module),
                Some(message) => {
                    self.record(RenderError::Shader(ShaderError::Device {
                        name: entry.info.name.clone(),
                        message,
                    }));
                    None
                }
            };
            *slot(&mut self.mirrors.shaders, index) = Some(ShaderMirror {
                generation,
                module,
                info: Arc::clone(&entry.info),
            });
        }
    }

    fn sync_meshes(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        uploads: &mut UploadQueue,
        release: bool,
    ) {
        for (index, generation, entry) in scene.meshes.iter_mut() {
            let existing = lookup(&self.mirrors.meshes, index, generation, |m| m.generation);
            let up_to_date = existing.is_some_and(|m| m.revision == entry.revision);
            if up_to_date {
                // Only vertex updates can be pending.
                let Some(Some(m)) = self.mirrors.meshes.get_mut(index as usize) else {
                    continue;
                };
                if m.vertex_revision == entry.vertex_revision {
                    continue;
                }
                match &entry.data {
                    Some(data) => {
                        let (start, end) =
                            entry.dirty.take().unwrap_or((0, entry.info.vertex_bytes()));
                        uploads.stage_mesh(
                            &m.vertex,
                            start,
                            data,
                            MeshPart::Vertices,
                            start as usize,
                            (end - start) as usize,
                        );
                    }
                    None => {
                        for (offset, bytes) in entry.patches.drain(..) {
                            // Patches are whole vertices: 4-byte aligned.
                            let _ = uploads.stage_buffer_owned(&m.vertex, offset, bytes);
                        }
                    }
                }
                m.vertex_revision = entry.vertex_revision;
                continue;
            }
            let Some(data) = entry.data.clone() else {
                self.errors.push(RenderError::ResourceUnavailable(format!(
                    "mesh {index} was released after upload and cannot be re-created"
                )));
                continue;
            };
            let vertex_bytes = data.vertex_data.len() as u64;
            let dynamic = entry.info.usage == crate::scene::MeshUsage::Dynamic;
            let capacity = |len: u64| {
                if dynamic {
                    len.next_power_of_two()
                } else {
                    len
                }
            };
            let vertex = create_buffer(
                device,
                "scene vertices",
                capacity(vertex_bytes),
                wgpu::BufferUsages::VERTEX,
            );
            uploads.stage_mesh(
                &vertex,
                0,
                &data,
                MeshPart::Vertices,
                0,
                vertex_bytes as usize,
            );
            let index_buffer = data.indices.as_ref().map(|indices| {
                let len = indices.as_bytes().len();
                let buffer = create_buffer(
                    device,
                    "scene indices",
                    capacity(len as u64),
                    wgpu::BufferUsages::INDEX,
                );
                uploads.stage_mesh(&buffer, 0, &data, MeshPart::Indices, 0, len);
                (buffer, crate::convert::index_format(indices.format()))
            });
            let mesh_layout = self.pipelines.intern_layout(MeshLayoutKey {
                layout: entry.info.layout.clone(),
                topology: entry.info.topology,
                index_format: entry.info.index_format,
            });
            entry.dirty = None;
            entry.patches.clear();
            if release {
                entry.data = None;
            }
            *slot(&mut self.mirrors.meshes, index) = Some(MeshMirror {
                generation,
                revision: entry.revision,
                vertex_revision: entry.vertex_revision,
                vertex,
                index: index_buffer,
                element_count: data.element_count() as u32,
                mesh_layout,
                triangles: entry.info.triangle_count(),
            });
        }
    }

    fn sync_materials(&mut self, device: &wgpu::Device, scene: &Scene, uploads: &mut UploadQueue) {
        let Some(core) = self.core.as_ref() else {
            return;
        };
        let mut errors = Vec::new();
        for (index, generation, entry) in scene.materials.iter() {
            let material = &entry.material;
            let mut deps = [0u64; 8];
            for (i, t) in material.textures.iter().enumerate() {
                deps[i] = t
                    .and_then(|h| {
                        lookup(&self.mirrors.textures, h.index(), h.generation(), |m| {
                            m.generation
                        })
                    })
                    .map_or(0, |m| m.epoch);
            }
            for (i, b) in material.buffers.iter().take(4).enumerate() {
                deps[4 + i] = lookup(&self.mirrors.buffers, b.index(), b.generation(), |m| {
                    m.generation
                })
                .map_or(0, |m| m.epoch);
            }
            let previous = slot(&mut self.mirrors.materials, index)
                .take()
                .filter(|m| m.generation == generation);
            if let Some(m) = &previous {
                if m.revision == entry.revision && m.deps == deps {
                    self.mirrors.materials[index as usize] = previous;
                    continue;
                }
            }
            let params = previous.and_then(|m| m.params).unwrap_or_else(|| {
                create_buffer(
                    device,
                    "material params",
                    u64::from(MAX_PARAMS_SIZE),
                    wgpu::BufferUsages::UNIFORM,
                )
            });
            let gpu = match self.build_material(device, core, scene, material, &params, uploads) {
                Ok(gpu) => Some(gpu),
                Err(message) => {
                    errors.push(RenderError::Scene(
                        crate::error::SceneError::InvalidMaterial(format!(
                            "material {index}: {message}"
                        )),
                    ));
                    None
                }
            };
            self.mirrors.materials[index as usize] = Some(MaterialMirror {
                generation,
                revision: entry.revision,
                deps,
                params: Some(params),
                gpu,
            });
        }
        for e in errors {
            self.record(e);
        }
    }

    fn build_material(
        &self,
        device: &wgpu::Device,
        core: &Core,
        scene: &Scene,
        material: &crate::material::Material,
        params: &wgpu::Buffer,
        uploads: &mut UploadQueue,
    ) -> Result<MaterialGpu, String> {
        material.validate()?;
        let shader = lookup(
            &self.mirrors.shaders,
            material.shader.index(),
            material.shader.generation(),
            |m| m.generation,
        )
        .ok_or("its shader does not exist")?;
        if shader.module.is_none() {
            return Err(format!("shader `{}` failed to compile", shader.info.name));
        }
        if let Some(size) = shader.info.params_size {
            if (material.params.len() as u32) < size {
                return Err(format!(
                    "shader `{}` reads {size} parameter bytes but the material has {}",
                    shader.info.name,
                    material.params.len()
                ));
            }
        }
        if !material.params.is_empty() {
            uploads
                .stage_buffer(params, 0, &material.params)
                .map_err(|e| e.to_string())?;
        }
        let _ = scene;

        let mut views: [&wgpu::TextureView; MATERIAL_TEXTURE_SLOTS] =
            [&core.white_view; MATERIAL_TEXTURE_SLOTS];
        let mut samplers: [&wgpu::Sampler; MATERIAL_TEXTURE_SLOTS] =
            [&core.default_sampler; MATERIAL_TEXTURE_SLOTS];
        for (i, t) in material.textures.iter().enumerate() {
            if let Some(m) = t.and_then(|h| {
                lookup(&self.mirrors.textures, h.index(), h.generation(), |m| {
                    m.generation
                })
            }) {
                views[i] = &m.view;
                samplers[i] = &m.sampler;
            }
        }
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: params.as_entire_binding(),
        }];
        for i in 0..MATERIAL_TEXTURE_SLOTS {
            entries.push(wgpu::BindGroupEntry {
                binding: 1 + 2 * i as u32,
                resource: wgpu::BindingResource::TextureView(views[i]),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 2 + 2 * i as u32,
                resource: wgpu::BindingResource::Sampler(samplers[i]),
            });
        }
        let group1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("material"),
            layout: &core.material_layout,
            entries: &entries,
        });

        let (group2, group2_key) = if let Some(raw) = &material.raw_bind_group {
            (
                Group2Bind::Raw(Arc::clone(&raw.group)),
                Group2Key::Raw((*raw.layout).clone()),
            )
        } else if !material.buffers.is_empty() {
            let mut buffers = Vec::with_capacity(material.buffers.len());
            for (i, b) in material.buffers.iter().enumerate() {
                let m = lookup(&self.mirrors.buffers, b.index(), b.generation(), |m| {
                    m.generation
                })
                .ok_or_else(|| format!("storage buffer {i} does not exist"))?;
                buffers.push(&m.buffer);
            }
            let count = buffers.len() as u8;
            let layout = self.pipelines.buffer_layouts[usize::from(count)]
                .as_ref()
                .ok_or("internal: missing storage buffer layout")?;
            let entries: Vec<_> = buffers
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("material storage buffers"),
                layout,
                entries: &entries,
            });
            (Group2Bind::Owned(group), Group2Key::Buffers(count))
        } else {
            (Group2Bind::None, Group2Key::None)
        };
        if shader.info.uses_group2 && group2_key == Group2Key::None {
            return Err(format!(
                "shader `{}` uses @group(2) but the material binds no buffers or bind group",
                shader.info.name
            ));
        }
        Ok(MaterialGpu {
            shader: material.shader,
            state: material.render_state,
            group1,
            group2,
            group2_key,
            pipelines: Vec::new(),
            pipelines_epoch: self.pipelines.epoch,
        })
    }

    // ----------------------------------------------------------- encoding

    /// Encodes one frame of `scene` into `target`.
    ///
    /// Resources that changed since the last call are (re)created and
    /// their bytes staged in `uploads`, together with the frame globals and
    /// instance data. `hooks` run before and after the main pass. Nothing
    /// is submitted: flush `uploads` with
    /// [`UploadQueue::flush`] and then submit
    /// [`EncodedFrame::commands`]. Calling `encode` again with the same
    /// queue before flushing it is an error ([`RenderError::PendingUploads`]).
    /// If a frame is abandoned (or `encode` fails), call
    /// [`UploadQueue::discard`]; the next encode then re-creates every GPU
    /// resource so nothing references unwritten data.
    ///
    /// Nodes whose mesh, material, shader or pipeline is unavailable are
    /// skipped (counted in [`RenderStats::nodes_skipped`], details via
    /// [`Renderer::take_errors`]); the frame is still produced.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        target: &FrameTarget<'_>,
        hooks: &mut dyn FrameHooks,
        uploads: &mut UploadQueue,
    ) -> Result<EncodedFrame, RenderError> {
        let max = device.limits().max_texture_dimension_2d;
        if target.width == 0 || target.height == 0 || target.width > max || target.height > max {
            return Err(RenderError::InvalidTarget(format!(
                "size {}x{} (allowed 1..={max})",
                target.width, target.height
            )));
        }
        let started = Instant::now();
        let mark = (uploads.id(), uploads.flush_count());
        if self.last_upload_mark == Some(mark) && !uploads.is_empty() {
            return Err(RenderError::PendingUploads);
        }
        if self.device.as_ref() != Some(device) {
            self.invalidate_device();
            self.device = Some(device.clone());
        }
        let capacities_before = (self.draws.capacity(), uploads.capacities());
        let staged_before = uploads.pending_bytes();

        if self.last_upload_mark == Some(mark) {
            // The previous frame's uploads were discarded rather than
            // flushed: re-create everything so no mirror references
            // unwritten data.
            self.core = None;
            self.mirrors = Mirrors::default();
            self.synced_revision = 0;
            self.synced_removal_epoch = 0;
        }
        self.ensure_core(device, uploads);
        self.sync_resources(device, scene, uploads);
        // Mark the queue now: if this encode fails below and the caller
        // discards the queue, the next encode re-uploads everything.
        self.last_upload_mark = Some((uploads.id(), uploads.flush_count()));

        let intermediate = hooks.intermediate_format();
        let main_format = intermediate.unwrap_or(target.format);
        let attachment_key = AttachmentKey {
            width: target.width,
            height: target.height,
            color: main_format,
            requested_samples: self.settings.sample_count,
            depth: self.settings.depth_format,
            intermediate,
        };
        let reallocated = self
            .attachments
            .ensure(device, attachment_key)
            .map_err(RenderError::InvalidTarget)?;
        self.resolved_samples = Some((
            SampleKey {
                color: main_format,
                depth: self.settings.depth_format,
                requested: self.settings.sample_count,
            },
            self.attachments.samples,
        ));
        // A new intermediate view, or the caller's view (which can be a
        // different one every frame), is a new scene colour.
        if reallocated || self.attachments.intermediate.is_none() {
            self.scene_color_generation += 1;
        }
        let scene_color_generation = self.scene_color_generation;
        let target_key = TargetKey {
            color: main_format,
            depth: self.settings.depth_format,
            samples: self.attachments.samples,
        };

        let mut stats = RenderStats {
            sample_count: self.attachments.samples,
            ..RenderStats::default()
        };
        self.build_draws(device, scene, target_key, &mut stats);
        draw_list::sort(&mut self.draws);

        let Some(core) = self.core.as_mut() else {
            return Err(RenderError::InvalidTarget(
                "renderer core missing".to_owned(),
            ));
        };

        // Instance data, written in sorted draw order.
        let total_instances: u64 = self.draws.iter().map(|d| u64::from(d.instances)).sum();
        let instance_bytes = total_instances * INSTANCE_STRIDE;
        if instance_bytes > core.instance_capacity {
            let capacity = instance_bytes.max(core.instance_capacity * 2);
            core.instances = create_buffer(
                device,
                "engine instances",
                capacity,
                wgpu::BufferUsages::VERTEX,
            );
            core.instance_capacity = capacity;
        }
        let draws = &self.draws;
        let nodes = &scene.nodes;
        uploads.stage_buffer_with(&core.instances, 0, instance_bytes as usize, |dst| {
            let mut offset = 0;
            let mut write = |record: InstanceRecord| {
                dst[offset..offset + INSTANCE_STRIDE as usize]
                    .copy_from_slice(bytemuck::bytes_of(&record));
                offset += INSTANCE_STRIDE as usize;
            };
            for draw in draws {
                let Some(node) = nodes.get_by_index(draw.node) else {
                    continue;
                };
                match &node.instances {
                    None => write(InstanceRecord::new(&node.transform, node.tint)),
                    Some(instances) => {
                        for instance in instances {
                            write(InstanceRecord::new(
                                &(node.transform * instance.transform),
                                mul_color(node.tint, instance.tint),
                            ));
                        }
                    }
                }
            }
        })?;

        let encode_srgb = needs_manual_srgb(main_format);
        let globals = FrameGlobals::new(&FrameGlobalsInput {
            camera: scene.camera(),
            ambient: scene.ambient(),
            directional: scene.directional(),
            width: target.width,
            height: target.height,
            time_seconds: self.time_seconds,
            encode_srgb,
            frame_index: self.frame_index,
        });
        uploads.stage_buffer(&core.frame_buffer, 0, bytemuck::bytes_of(&globals))?;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("engine frame"),
        });
        let scene_color = self
            .attachments
            .intermediate
            .as_ref()
            .unwrap_or(target.color_view);
        let core = &*core;
        hooks.before_main_pass(&mut FrameContext {
            device,
            encoder: &mut encoder,
            uploads,
            output_view: target.color_view,
            output_format: target.format,
            width: target.width,
            height: target.height,
            scene_color,
            scene_color_format: main_format,
            scene_color_generation,
            frame_globals: &core.frame_group,
            frame_globals_layout: &core.frame_layout,
            scene,
            time_seconds: self.time_seconds,
            frame_index: self.frame_index,
            mirrors: &self.mirrors,
        });

        {
            let (view, resolve_target, store) = match &self.attachments.msaa {
                Some(msaa) => (msaa, Some(scene_color), wgpu::StoreOp::Discard),
                None => (scene_color, None, wgpu::StoreOp::Store),
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("engine main pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color(scene.clear_color(), encode_srgb)),
                        store,
                    },
                })],
                depth_stencil_attachment: self.attachments.depth.as_ref().map(|depth| {
                    wgpu::RenderPassDepthStencilAttachment {
                        view: depth,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, Some(&core.frame_group), &[]);
            if instance_bytes > 0 {
                pass.set_vertex_buffer(1, core.instances.slice(..instance_bytes));
            }
            let mut current_pipeline = u32::MAX;
            let mut current_material = u32::MAX;
            let mut current_mesh = u32::MAX;
            for batch in draw_list::batches(&self.draws) {
                let (Some(Some(pipeline)), Some(Some(material)), Some(Some(mesh))) = (
                    self.pipelines
                        .entries
                        .get(batch.pipeline as usize)
                        .map(|e| e.pipeline.as_ref().map(|p| (p, e.needs_defaults))),
                    self.mirrors
                        .materials
                        .get(batch.material as usize)
                        .map(|m| m.as_ref().and_then(|m| m.gpu.as_ref())),
                    self.mirrors
                        .meshes
                        .get(batch.mesh as usize)
                        .map(Option::as_ref),
                ) else {
                    continue;
                };
                if batch.pipeline != current_pipeline {
                    pass.set_pipeline(pipeline.0);
                    if pipeline.1 {
                        pass.set_vertex_buffer(2, core.defaults_buffer.slice(..));
                    }
                    current_pipeline = batch.pipeline;
                    stats.pipeline_switches += 1;
                }
                if batch.material != current_material {
                    pass.set_bind_group(1, Some(&material.group1), &[]);
                    match &material.group2 {
                        Group2Bind::None => {}
                        Group2Bind::Owned(g) => pass.set_bind_group(2, Some(g), &[]),
                        Group2Bind::Raw(g) => pass.set_bind_group(2, Some(&**g), &[]),
                    }
                    current_material = batch.material;
                }
                if batch.mesh != current_mesh {
                    pass.set_vertex_buffer(0, mesh.vertex.slice(..));
                    if let Some((buffer, format)) = &mesh.index {
                        pass.set_index_buffer(buffer.slice(..), *format);
                    }
                    current_mesh = batch.mesh;
                }
                let instances = batch.first_instance..batch.first_instance + batch.instance_count;
                if mesh.index.is_some() {
                    pass.draw_indexed(0..mesh.element_count, 0, instances);
                } else {
                    pass.draw(0..mesh.element_count, instances);
                }
                stats.draw_calls += 1;
                stats.instances += batch.instance_count;
                stats.triangles += mesh.triangles * u64::from(batch.instance_count);
            }
        }

        hooks.after_main_pass(&mut FrameContext {
            device,
            encoder: &mut encoder,
            uploads,
            output_view: target.color_view,
            output_format: target.format,
            width: target.width,
            height: target.height,
            scene_color,
            scene_color_format: main_format,
            scene_color_generation,
            frame_globals: &core.frame_group,
            frame_globals_layout: &core.frame_layout,
            scene,
            time_seconds: self.time_seconds,
            frame_index: self.frame_index,
            mirrors: &self.mirrors,
        });

        stats.upload_bytes = uploads.pending_bytes().saturating_sub(staged_before);
        if (self.draws.capacity(), uploads.capacities()) != capacities_before {
            self.scratch_growth += 1;
        }
        self.frame_index += 1;
        self.last_upload_mark = Some((uploads.id(), uploads.flush_count()));
        let commands = encoder.finish();
        stats.encode_time = started.elapsed();
        Ok(EncodedFrame { commands, stats })
    }

    /// Builds the unsorted draw list (one item per visible node).
    fn build_draws(
        &mut self,
        device: &wgpu::Device,
        scene: &Scene,
        target: TargetKey,
        stats: &mut RenderStats,
    ) {
        self.draws.clear();
        let view = scene.camera().view_matrix();
        let mut new_errors: Vec<RenderError> = Vec::new();
        let Self {
            draws,
            mirrors,
            pipelines,
            core,
            ..
        } = self;
        let Some(core) = core.as_ref() else {
            return;
        };
        for (seq, (index, _generation, node)) in scene.nodes.iter().enumerate() {
            if !node.visible {
                continue;
            }
            let instances = node.instance_count() as u32;
            if instances == 0 {
                continue;
            }
            let mesh_index = node.mesh.index();
            let Some(mesh) = lookup(&mirrors.meshes, mesh_index, node.mesh.generation(), |m| {
                m.generation
            }) else {
                stats.nodes_skipped += 1;
                continue;
            };
            let mesh_layout = mesh.mesh_layout;
            let material_index = node.material.index();
            let Some(Some(material)) =
                mirrors.materials.get_mut(material_index as usize).map(|m| {
                    m.as_mut()
                        .filter(|m| m.generation == node.material.generation())
                })
            else {
                stats.nodes_skipped += 1;
                continue;
            };
            let Some(gpu) = material.gpu.as_mut() else {
                stats.nodes_skipped += 1;
                continue;
            };
            if gpu.pipelines_epoch != pipelines.epoch {
                gpu.pipelines.clear();
                gpu.pipelines_epoch = pipelines.epoch;
            }
            let cached = gpu
                .pipelines
                .iter()
                .find(|(layout, t, _)| *layout == mesh_layout && *t == target)
                .map(|(_, _, p)| *p);
            let pipeline = match cached {
                Some(p) => p,
                None => {
                    let key = PipelineKey {
                        shader: gpu.shader,
                        mesh_layout,
                        state: gpu.state,
                        group2: gpu.group2_key.clone(),
                        target,
                    };
                    let p = resolve_pipeline(
                        device,
                        core,
                        &mirrors.shaders,
                        pipelines,
                        key,
                        stats,
                        &mut new_errors,
                    );
                    gpu.pipelines.push((mesh_layout, target, p));
                    p
                }
            };
            let Some(pipeline) = pipeline else {
                stats.nodes_skipped += 1;
                continue;
            };
            let blended = gpu.state.blend.is_blended();
            let key = if blended {
                let origin = view * node.transform.w_axis;
                draw_list::blended_key(-origin.z, pipeline)
            } else {
                draw_list::opaque_key(pipeline, material_index, mesh_index)
            };
            draws.push(DrawItem {
                key,
                seq: seq as u32,
                pipeline,
                material: material_index,
                mesh: mesh_index,
                node: index,
                instances,
                blended,
            });
            stats.nodes_drawn += 1;
        }
        for e in new_errors {
            self.record(e);
        }
    }
}

/// Finds or creates the pipeline for `key`. Failures are cached too, so a
/// broken pipeline is reported once rather than every frame.
fn resolve_pipeline(
    device: &wgpu::Device,
    core: &Core,
    shaders: &[Option<ShaderMirror>],
    pipelines: &mut Pipelines,
    key: PipelineKey,
    stats: &mut RenderStats,
    errors: &mut Vec<RenderError>,
) -> Option<u32> {
    if let Some(&index) = pipelines.map.get(&key) {
        return pipelines.entries[index as usize]
            .pipeline
            .as_ref()
            .map(|_| index);
    }
    let index = pipelines.entries.len() as u32;
    let mut entry = PipelineEntry {
        pipeline: None,
        needs_defaults: false,
    };
    let shader = lookup(shaders, key.shader.index(), key.shader.generation(), |m| {
        m.generation
    });
    let mesh = pipelines
        .mesh_layout_list
        .get(key.mesh_layout as usize)
        .cloned();
    if let (Some(shader), Some(module), Some(mesh)) =
        (shader, shader.and_then(|s| s.module.as_ref()), mesh)
    {
        match pipeline::plan_vertex_inputs(&mesh.layout, &shader.info) {
            Err(message) => errors.push(RenderError::Shader(ShaderError::Interface {
                name: shader.info.name.clone(),
                message,
            })),
            Ok(plan) => {
                let group2_layout = match &key.group2 {
                    Group2Key::None => None,
                    Group2Key::Buffers(n) => Some(pipelines.buffer_layout(device, *n).clone()),
                    Group2Key::Raw(layout) => Some(layout.clone()),
                };
                let layout = pipelines
                    .layouts
                    .entry(key.group2.clone())
                    .or_insert_with(|| {
                        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                            label: Some("engine material pipeline"),
                            bind_group_layouts: &[
                                Some(&core.frame_layout),
                                Some(&core.material_layout),
                                group2_layout.as_ref(),
                            ],
                            immediate_size: 0,
                        })
                    })
                    .clone();
                let (pipeline, error) = scope::capture(device, || {
                    pipeline::create_render_pipeline(
                        device,
                        &PipelineDesc {
                            label: &shader.info.name,
                            module,
                            info: &shader.info,
                            layout: &layout,
                            mesh: &mesh,
                            plan: &plan,
                            state: &key.state,
                            target: &key.target,
                        },
                    )
                });
                match error {
                    None => {
                        entry.pipeline = Some(pipeline);
                        entry.needs_defaults = !plan.defaults.is_empty();
                        stats.pipelines_created += 1;
                    }
                    Some(message) => errors.push(RenderError::Shader(ShaderError::Device {
                        name: shader.info.name.clone(),
                        message,
                    })),
                }
            }
        }
    }
    let ok = entry.pipeline.is_some();
    pipelines.entries.push(entry);
    pipelines.map.insert(key, index);
    ok.then_some(index)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manual_srgb_only_for_unorm_display_formats() {
        assert!(needs_manual_srgb(wgpu::TextureFormat::Rgba8Unorm));
        assert!(needs_manual_srgb(wgpu::TextureFormat::Bgra8Unorm));
        assert!(!needs_manual_srgb(wgpu::TextureFormat::Rgba8UnormSrgb));
        assert!(!needs_manual_srgb(wgpu::TextureFormat::Bgra8UnormSrgb));
        assert!(!needs_manual_srgb(wgpu::TextureFormat::Rgba16Float));
    }

    #[test]
    fn clear_color_is_encoded_for_unorm_targets() {
        let c = clear_color(Color::rgb(0.5, 0.0, 1.0), true);
        assert!((c.r - 0.7353).abs() < 1e-3, "{c:?}");
        assert!(
            c.g.abs() < 1e-6 && (c.b - 1.0).abs() < 1e-6 && c.a == 1.0,
            "{c:?}"
        );
        let raw = clear_color(Color::rgb(0.5, 0.0, 1.0), false);
        assert_eq!(raw.r, 0.5);
    }

    #[test]
    fn default_settings() {
        let s = RenderSettings::default();
        assert_eq!(s.sample_count, 4);
        assert_eq!(s.depth_format, Some(wgpu::TextureFormat::Depth32Float));
    }
}
