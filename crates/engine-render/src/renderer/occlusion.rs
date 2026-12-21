//! GPU-driven occlusion culling: two-phase, against a hierarchical depth
//! buffer (Hi-Z) of the depth prepass.
//!
//! Every instance of a cullable batch (an opaque batch of the depth prepass
//! whose nodes have static bounds and allow culling) is tested on the GPU.
//! Each frame:
//!
//! 1. The first cull pass copies the instances that were visible in the
//!    previous frame and are inside the view frustum into a compacted
//!    instance buffer, counting them into indirect draw arguments; the
//!    depth prepass draws them.
//! 2. The Hi-Z pyramid is built from that depth: each level holds the
//!    farthest depth of the texels it covers.
//! 3. The second cull pass tests every instance against the frustum and
//!    the pyramid. Visible ones go to the main pass's list; visible ones the
//!    first phase did not draw also go to a second prepass list, drawn into
//!    the depth buffer before the main pass. The result is kept as the next
//!    frame's history.
//!
//! An instance is hidden only if the nearest depth of its world bounds is
//! farther than every depth of the pyramid texels covering its screen
//! rectangle (widened by a pixel), so culling does not change a pixel, and
//! an instance that becomes visible is drawn in the same frame. The history
//! only decides how much the first phase draws: when the batch layout
//! changes it is reset to "all visible".
//!
//! The material shaders are unchanged: they read the compacted instance
//! records through the usual instance vertex buffer.

use engine_core::Aabb;
use engine_core::glam::Mat4;

use super::shared::create_buffer;
use crate::draw_list::Batch;
use crate::error::{RenderError, ShaderError};
use crate::postfx::ComputeTask;
use crate::uniforms::INSTANCE_STRIDE;
use crate::upload::UploadQueue;

use super::{FeatureJobs, FeatureResults, FeatureTask, TaskJob};

/// Most Hi-Z levels (a 32 768-texel side).
const MAX_LEVELS: usize = 16;
/// `u32` words per batch in the batch buffer: three sets of five indirect
/// arguments (first prepass phase, second prepass phase, main pass), the
/// batch's first instance and its mesh's local bounds.
const BATCH_WORDS: usize = 32;
/// Byte size of [`BATCH_WORDS`].
const BATCH_BYTES: u64 = BATCH_WORDS as u64 * 4;
/// Offset of a list's indirect arguments in a batch's words.
const ARGS_WORDS: usize = 5;
const FIRST_INSTANCE_WORD: usize = 15;
const BOUNDS_WORD: usize = 16;
/// The state of an instance outside every cullable batch.
const NOT_CULLED: u32 = 0x7fff_ffff;
/// Threads per cull workgroup.
const WORKGROUP: u32 = 64;
/// Pixels across and down a workgroup of `build_halves`.
const HALVES_WORKGROUP: u32 = 16;
/// Counters after the last batch: instances tested, drawn by the first
/// prepass phase, by the second and by the main pass.
pub(crate) const COUNTERS: usize = 4;

/// The instance lists of a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum List {
    /// Drawn by the depth prepass before the pyramid is built.
    FirstPhase = 0,
    /// Drawn by the depth prepass after the second cull pass.
    SecondPhase = 1,
    /// Drawn by the main pass.
    Main = 2,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct CullParams {
    view_proj: [[f32; 4]; 4],
    /// `[width, height, Hi-Z levels, instances]`.
    screen: [u32; 4],
    /// `[batches, collect_counts, 0, 0]`.
    counts: [u32; 4],
    /// Hi-Z level sizes, two per entry.
    levels: [[u32; 4]; MAX_LEVELS / 2],
}

/// The pyramid build; `SOURCE` and `LOAD` are replaced for the depth
/// buffer (single or multisampled) and for the previous level.
///
/// `build` makes any level from the one above it (or the depth buffer),
/// one thread per texel. `build_halves` makes the same level 0 from a depth
/// buffer of even width and height, where every texel covers exactly the
/// 2 x 2 pixels under it, with one thread per pixel: neighbouring threads
/// then read neighbouring pixels, which reads a multisampled depth buffer
/// much faster on Apple GPUs (on an M5 Pro at 1206 x 2622 with 4 samples,
/// about 170 instead of 415 microseconds).
const BUILD_WGSL: &str = "
@group(0) @binding(0) var source: SOURCE;
@group(0) @binding(1) var destination: texture_storage_2d<r32float, write>;

fn load(p: vec2<i32>) -> f32 {
    LOAD
}

// Each texel covers the source texels [floor(x s / d), ceil((x + 1) s / d)),
// so every source texel is covered by texel floor(i d / s).
@compute @workgroup_size(8, 8)
fn build(@builtin(global_invocation_id) id: vec3<u32>) {
    let dst = textureDimensions(destination);
    if (id.x >= dst.x || id.y >= dst.y) {
        return;
    }
    let src = textureDimensions(source);
    let lo = id.xy * src / dst;
    let hi = min(((id.xy + vec2<u32>(1u)) * src + dst - vec2<u32>(1u)) / dst, src);
    var farthest = 0.0;
    for (var y = lo.y; y < hi.y; y++) {
        for (var x = lo.x; x < hi.x; x++) {
            farthest = max(farthest, load(vec2<i32>(vec2<u32>(x, y))));
        }
    }
    textureStore(destination, id.xy, vec4<f32>(farthest, 0.0, 0.0, 0.0));
}

// The farthest depth of each pixel of a 16 x 16 block.
var<workgroup> pixels: array<f32, 256>;

@compute @workgroup_size(16, 16)
fn build_halves(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
) {
    var depth = 0.0;
    if (all(id.xy < textureDimensions(source))) {
        depth = load(vec2<i32>(id.xy));
    }
    pixels[index] = depth;
    workgroupBarrier();
    // The source is twice the destination: the thread of each texel's
    // top-left pixel combines its 2 x 2 pixels.
    let texel = id.xy / 2u;
    if (all(local.xy % 2u == vec2<u32>(0u)) && all(texel < textureDimensions(destination))) {
        let farthest = max(
            max(pixels[index], pixels[index + 1u]),
            max(pixels[index + 16u], pixels[index + 17u]),
        );
        textureStore(destination, texel, vec4<f32>(farthest, 0.0, 0.0, 0.0));
    }
}
";

const CULL_WGSL: &str = "
struct Record {
    model: mat4x4<f32>,
    tint: vec4<f32>,
};
struct Params {
    view_proj: mat4x4<f32>,
    screen: vec4<u32>,
    counts: vec4<u32>,
    levels: array<vec4<u32>, 8>,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> records: array<Record>;
@group(0) @binding(2) var<storage, read_write> culled: array<Record>;
@group(0) @binding(3) var<storage, read_write> batches: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> state: array<u32>;
@group(0) @binding(5) var hiz: texture_2d<f32>;

const BATCH_WORDS: u32 = 32u;
const ARGS_WORDS: u32 = 5u;
const FIRST_INSTANCE_WORD: u32 = 15u;
const BOUNDS_WORD: u32 = 16u;
const NOT_CULLED: u32 = 0x7fffffffu;
const HIDDEN: u32 = 0x80000000u;

fn word(i: u32) -> f32 {
    return bitcast<f32>(atomicLoad(&batches[i]));
}

// The clip-space corners of the world bounds of batch `b`'s mesh under
// `model`.
fn corners(b: u32, model: mat4x4<f32>) -> array<vec4<f32>, 8> {
    let base = b * BATCH_WORDS + BOUNDS_WORD;
    let lo = vec3<f32>(word(base), word(base + 1u), word(base + 2u));
    let hi = vec3<f32>(word(base + 3u), word(base + 4u), word(base + 5u));
    let centre = (model * vec4<f32>((lo + hi) * 0.5, 1.0)).xyz;
    let axes = mat3x3<f32>(abs(model[0].xyz), abs(model[1].xyz), abs(model[2].xyz));
    let extent = axes * ((hi - lo) * 0.5);
    var out: array<vec4<f32>, 8>;
    for (var i = 0u; i < 8u; i++) {
        let pick = vec3<bool>((i & 1u) != 0u, (i & 2u) != 0u, (i & 4u) != 0u);
        let p = centre + select(-extent, extent, pick);
        out[i] = params.view_proj * vec4<f32>(p, 1.0);
    }
    return out;
}

// Whether every corner is outside one of the six clip planes.
fn outside(clip: array<vec4<f32>, 8>) -> bool {
    var c = clip;
    var left = true;
    var right = true;
    var bottom = true;
    var top = true;
    var near = true;
    var far = true;
    for (var i = 0u; i < 8u; i++) {
        let p = c[i];
        left = left && p.x < -p.w;
        right = right && p.x > p.w;
        bottom = bottom && p.y < -p.w;
        top = top && p.y > p.w;
        near = near && p.z < 0.0;
        far = far && p.z > p.w;
    }
    return left || right || bottom || top || near || far;
}

fn level_size(level: u32) -> vec2<u32> {
    let v = params.levels[level / 2u];
    return select(v.xy, v.zw, (level & 1u) == 1u);
}

// Whether the bounds are behind the pyramid's depth everywhere they could
// cover.
fn occluded(clip: array<vec4<f32>, 8>) -> bool {
    let levels = params.screen.z;
    if (levels == 0u) {
        return false;
    }
    var c = clip;
    var lo = vec2<f32>(1e30);
    var hi = vec2<f32>(-1e30);
    var nearest = 1.0;
    for (var i = 0u; i < 8u; i++) {
        let p = c[i];
        // Crossing the camera plane: no screen rectangle.
        if (p.w <= 1e-6) {
            return false;
        }
        let ndc = p.xyz / p.w;
        lo = min(lo, ndc.xy);
        hi = max(hi, ndc.xy);
        nearest = min(nearest, ndc.z);
    }
    // Pixels: x to the right, y down; one pixel wider on every side.
    let size = vec2<f32>(params.screen.xy);
    let p0 = (vec2<f32>(lo.x, -hi.y) * 0.5 + 0.5) * size;
    let p1 = (vec2<f32>(hi.x, -lo.y) * 0.5 + 0.5) * size;
    let top = size - vec2<f32>(1.0);
    var a = vec2<u32>(clamp(floor(p0) - 1.0, vec2<f32>(0.0), top));
    var b = vec2<u32>(clamp(floor(p1) + 1.0, vec2<f32>(0.0), top));
    // The first level where the rectangle spans at most 2 x 2 texels,
    // mapping pixels down the levels as the build covers them.
    var previous = params.screen.xy;
    for (var level = 0u; level < levels; level++) {
        let s = level_size(level);
        a = a * s / previous;
        b = b * s / previous;
        previous = s;
        if ((b.x - a.x <= 1u && b.y - a.y <= 1u) || level + 1u == levels) {
            let l = i32(level);
            let farthest = max(
                max(textureLoad(hiz, vec2<i32>(a), l).r, textureLoad(hiz, vec2<i32>(vec2<u32>(b.x, a.y)), l).r),
                max(textureLoad(hiz, vec2<i32>(vec2<u32>(a.x, b.y)), l).r, textureLoad(hiz, vec2<i32>(b), l).r),
            );
            return nearest > farthest;
        }
    }
    return false;
}

fn append(b: u32, list: u32, record: Record) {
    let base = b * BATCH_WORDS;
    let slot = atomicAdd(&batches[base + list * ARGS_WORDS + 1u], 1u);
    let first = atomicLoad(&batches[base + FIRST_INSTANCE_WORD]);
    culled[list * params.screen.w + first + slot] = record;
    if (params.counts.y != 0u) {
        atomicAdd(&batches[params.counts.x * BATCH_WORDS + 1u + list], 1u);
    }
}

@compute @workgroup_size(64)
fn first_phase(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= params.screen.w) {
        return;
    }
    let s = state[i];
    let b = s & NOT_CULLED;
    if (b == NOT_CULLED || (s & HIDDEN) != 0u) {
        return;
    }
    let record = records[i];
    if (outside(corners(b, record.model))) {
        return;
    }
    append(b, 0u, record);
}

@compute @workgroup_size(64)
fn second_phase(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= params.screen.w) {
        return;
    }
    let s = state[i];
    let b = s & NOT_CULLED;
    if (b == NOT_CULLED) {
        return;
    }
    if (params.counts.y != 0u) {
        atomicAdd(&batches[params.counts.x * BATCH_WORDS], 1u);
    }
    let record = records[i];
    let clip = corners(b, record.model);
    let visible = !outside(clip) && !occluded(clip);
    state[i] = b | select(HIDDEN, 0u, visible);
    if (!visible) {
        return;
    }
    append(b, 2u, record);
    // The first phase drew the instances visible in the previous frame.
    if ((s & HIDDEN) != 0u) {
        append(b, 1u, record);
    }
}
";

/// Source of a pyramid build pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BuildSource {
    Depth,
    DepthMultisampled,
    Level,
}

impl BuildSource {
    fn wgsl(self) -> String {
        let (source, load) = match self {
            Self::Depth => ("texture_depth_2d", "return textureLoad(source, p, 0);"),
            Self::DepthMultisampled => (
                "texture_depth_multisampled_2d",
                "var farthest = 0.0;
    for (var s = 0u; s < textureNumSamples(source); s++) {
        farthest = max(farthest, textureLoad(source, p, i32(s)));
    }
    return farthest;",
            ),
            Self::Level => ("texture_2d<f32>", "return textureLoad(source, p, 0).r;"),
        };
        BUILD_WGSL.replace("SOURCE", source).replace("LOAD", load)
    }

    fn binding(self) -> wgpu::BindingType {
        let (sample_type, multisampled) = match self {
            Self::Depth => (wgpu::TextureSampleType::Depth, false),
            Self::DepthMultisampled => (wgpu::TextureSampleType::Depth, true),
            Self::Level => (wgpu::TextureSampleType::Float { filterable: false }, false),
        };
        wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled,
        }
    }
}

/// Whether `device` can run the culling passes: compute shaders with four
/// storage buffers and a storage texture.
pub(super) fn supported(device: &wgpu::Device) -> bool {
    let limits = device.limits();
    limits.max_storage_buffers_per_shader_stage >= 4
        && limits.max_storage_textures_per_shader_stage >= 1
        && limits.max_compute_invocations_per_workgroup >= WORKGROUP
        && limits.max_compute_workgroup_size_x >= WORKGROUP
}

/// The Hi-Z pyramid of a target size.
struct Pyramid {
    /// Target size.
    size: (u32, u32),
    /// Whether level 0 is exactly half the target size (even width and
    /// height), so `build_halves` can make it.
    halves: bool,
    /// Level sizes, from half the target size down to 1 × 1.
    levels: Vec<(u32, u32)>,
    /// Storage views of each level.
    storage: Vec<wgpu::TextureView>,
    /// Bind groups building level `i + 1` from level `i`.
    level_groups: Vec<wgpu::BindGroup>,
    /// Every level, for the cull pass.
    all: wgpu::TextureView,
}

/// A growable GPU buffer.
struct Growable {
    buffer: Option<wgpu::Buffer>,
    label: &'static str,
    usage: wgpu::BufferUsages,
}

impl Growable {
    fn new(label: &'static str, usage: wgpu::BufferUsages) -> Self {
        Self {
            buffer: None,
            label,
            usage,
        }
    }

    /// Makes room for `size` bytes, within the limit checked by
    /// [`fits_limits`]. Returns the buffer and whether it was replaced.
    fn ensure(&mut self, device: &wgpu::Device, size: u64) -> (&wgpu::Buffer, bool) {
        let previous = self.buffer.as_ref().map_or(256, wgpu::Buffer::size);
        if size > previous {
            let limit = device.limits().max_buffer_size;
            let capacity = size.max(previous * 2).next_multiple_of(256).min(limit);
            let buffer = self
                .buffer
                .insert(create_buffer(device, self.label, capacity, self.usage));
            (buffer, true)
        } else {
            let recreated = self.buffer.is_none();
            let buffer = self.buffer.get_or_insert_with(|| {
                let capacity = previous.min(device.limits().max_buffer_size);
                create_buffer(device, self.label, capacity, self.usage)
            });
            (buffer, recreated)
        }
    }
}

/// Whether a frame of `instances` main-pass instances and `batch_bytes` of
/// batch words fits the device: every buffer the cull passes bind within the
/// storage binding and buffer size limits, and one workgroup per 64
/// instances within the dispatch limit. A frame that does not fit is drawn
/// without culling.
fn fits_limits(limits: &wgpu::Limits, instances: u32, batch_bytes: u64) -> bool {
    let instance_bytes = u64::from(instances) * INSTANCE_STRIDE;
    let bindings = [
        instance_bytes,
        3 * instance_bytes,
        batch_bytes,
        u64::from(instances) * 4,
    ];
    let binding_limit = limits.max_storage_buffer_binding_size;
    bindings
        .iter()
        .all(|&bytes| bytes <= binding_limit && bytes <= limits.max_buffer_size)
        && instances.div_ceil(WORKGROUP) <= limits.max_compute_workgroups_per_dimension
}

/// Whether the frame can run a second depth phase for its eligible batches.
pub(super) fn frame_fits(limits: &wgpu::Limits, instances: u32, culled_batches: usize) -> bool {
    culled_batches != 0
        && fits_limits(
            limits,
            instances,
            ((culled_batches * BATCH_WORDS + COUNTERS) * 4) as u64,
        )
}

/// One frame's culling: which batches are culled, by index in the frame's
/// batch order.
pub(super) struct Plan {
    /// For each batch of the frame, its cull slot, if it is culled.
    pub(super) slots: Vec<Option<u32>>,
    /// Instances of the main pass.
    instances: u32,
    /// Instances in cullable batches.
    pub(super) tested: u32,
    group: wgpu::BindGroup,
    batches: wgpu::Buffer,
    culled: wgpu::Buffer,
}

/// Bindings that can change between cull passes. The layout and uniform
/// buffer are fixed for this Occlusion's lifetime, and every offset is zero.
struct CullGroup {
    buffers: [wgpu::Buffer; 4],
    sizes: [u64; 4],
    hiz: wgpu::TextureView,
    group: wgpu::BindGroup,
}

impl CullGroup {
    fn matches(
        &self,
        buffers: [&wgpu::Buffer; 4],
        sizes: [u64; 4],
        hiz: &wgpu::TextureView,
    ) -> bool {
        self.sizes == sizes && &self.hiz == hiz && self.buffers.iter().eq(buffers)
    }
}

pub(super) struct Occlusion {
    build: [ComputeTask; 3],
    /// `build_halves` from the single and multisampled depth buffer.
    halves: [ComputeTask; 2],
    build_layouts: [wgpu::BindGroupLayout; 3],
    first: ComputeTask,
    second: ComputeTask,
    cull_layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    pyramid: Option<Pyramid>,
    /// Builds level 0 from the depth buffer, keyed by the depth buffer's
    /// generation and variant.
    depth_group: Option<(u64, wgpu::BindGroup)>,
    cull_group: Option<CullGroup>,
    batches: Growable,
    state: Growable,
    culled: Growable,
    /// The batch layout the state buffer was written for:
    /// `(first instance, instances, cull slot)` per batch.
    layout: Vec<(u32, u32, Option<u32>)>,
    words: Vec<u32>,
}

/// An [`Occlusion`] whose pipelines are being created
/// ([`super::Renderer::with_feature_passes`]).
pub(super) struct OcclusionPlan {
    build_layouts: [wgpu::BindGroupLayout; 3],
    cull_layout: wgpu::BindGroupLayout,
    build: [TaskJob; 3],
    halves: [TaskJob; 2],
    first: TaskJob,
    second: TaskJob,
}

impl Occlusion {
    /// The passes, created one after the other on the calling thread.
    #[cfg(test)]
    fn new(device: &wgpu::Device) -> Result<Self, ShaderError> {
        let mut jobs = super::FeatureJobs::default();
        let plan = Self::plan(device, &mut jobs);
        plan.finish(device, &mut jobs.create_all(device))
    }

    /// Makes the bind group layouts and describes the pipelines (made by
    /// [`OcclusionPlan::finish`]).
    pub(super) fn plan(device: &wgpu::Device, jobs: &mut FeatureJobs) -> OcclusionPlan {
        let sources = [
            BuildSource::Depth,
            BuildSource::DepthMultisampled,
            BuildSource::Level,
        ];
        let build_layouts = sources.map(|source| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("engine hi-z build"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: source.binding(),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::R32Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            })
        });
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let cull_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("engine occlusion culling"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<CullParams>() as u64
                        ),
                    },
                    count: None,
                },
                storage(1, true),
                storage(2, false),
                storage(3, false),
                storage(4, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: BuildSource::Level.binding(),
                    count: None,
                },
            ],
        });
        let mut task = |label, wgsl: String, entry_point, layout: &wgpu::BindGroupLayout| {
            jobs.task(FeatureTask {
                label,
                wgsl,
                entry_point,
                layouts: vec![layout.clone()],
            })
        };
        let hi_z = "engine hi-z build";
        let build = [0, 1, 2].map(|i| task(hi_z, sources[i].wgsl(), "build", &build_layouts[i]));
        let halves =
            [0, 1].map(|i| task(hi_z, sources[i].wgsl(), "build_halves", &build_layouts[i]));
        let cull = "engine occlusion culling";
        let first = task(cull, CULL_WGSL.to_owned(), "first_phase", &cull_layout);
        let second = task(cull, CULL_WGSL.to_owned(), "second_phase", &cull_layout);
        OcclusionPlan {
            build_layouts,
            cull_layout,
            build,
            halves,
            first,
            second,
        }
    }
}

impl OcclusionPlan {
    /// The passes, once their pipelines were created: the first error in
    /// the order the three level builds, the two half builds, the two cull
    /// phases.
    pub(super) fn finish(
        self,
        device: &wgpu::Device,
        created: &mut FeatureResults,
    ) -> Result<Occlusion, ShaderError> {
        let (hi_z, cull) = ("engine hi-z build", "engine occlusion culling");
        let build = [
            created.task(self.build[0], hi_z)?,
            created.task(self.build[1], hi_z)?,
            created.task(self.build[2], hi_z)?,
        ];
        let halves = [
            created.task(self.halves[0], hi_z)?,
            created.task(self.halves[1], hi_z)?,
        ];
        let first = created.task(self.first, cull)?;
        let second = created.task(self.second, cull)?;
        let (build_layouts, cull_layout) = (self.build_layouts, self.cull_layout);
        let storage_usage = wgpu::BufferUsages::STORAGE;
        Ok(Occlusion {
            build,
            halves,
            build_layouts,
            first,
            second,
            cull_layout,
            params: create_buffer(
                device,
                "engine occlusion culling params",
                std::mem::size_of::<CullParams>() as u64,
                wgpu::BufferUsages::UNIFORM,
            ),
            pyramid: None,
            depth_group: None,
            cull_group: None,
            batches: Growable::new(
                "engine occlusion culling batches",
                storage_usage | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_SRC,
            ),
            state: Growable::new("engine occlusion culling state", storage_usage),
            culled: Growable::new(
                "engine occlusion culling instances",
                storage_usage | wgpu::BufferUsages::VERTEX,
            ),
            layout: Vec::new(),
            words: Vec::new(),
        })
    }
}

impl Occlusion {
    /// Forgets the history (every instance counts as visible next frame).
    pub(super) fn reset(&mut self) {
        self.layout.clear();
    }

    fn ensure_pyramid(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        if self.pyramid.as_ref().is_some_and(|p| p.size == size) {
            return;
        }
        self.depth_group = None;
        let mut levels = Vec::new();
        let mut level = ((size.0 / 2).max(1), (size.1 / 2).max(1));
        loop {
            levels.push(level);
            if level == (1, 1) || levels.len() == MAX_LEVELS {
                break;
            }
            level = ((level.0 / 2).max(1), (level.1 / 2).max(1));
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("engine hi-z"),
            size: wgpu::Extent3d {
                width: levels[0].0,
                height: levels[0].1,
                depth_or_array_layers: 1,
            },
            mip_level_count: levels.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
        });
        let level_view = |level: usize| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("engine hi-z level"),
                base_mip_level: level as u32,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let storage: Vec<_> = (0..levels.len()).map(level_view).collect();
        let level_groups = (1..levels.len())
            .map(|level| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("engine hi-z build"),
                    layout: &self.build_layouts[2],
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&storage[level - 1]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&storage[level]),
                        },
                    ],
                })
            })
            .collect();
        let all = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.pyramid = Some(Pyramid {
            size,
            halves: size.0.is_multiple_of(2)
                && size.1.is_multiple_of(2)
                && levels[0] == (size.0 / 2, size.1 / 2),
            levels,
            storage,
            level_groups,
            all,
        });
    }

    /// Plans the frame's culling for its sorted `batches` (cullable ones
    /// marked by `Batch::cull`) of `instances` main-pass instances, whose
    /// records are in `records`, and stages its uploads. `mesh` gives a
    /// batch mesh's local bounds and element count. `None` when no batch is
    /// culled, or when the frame's buffers or dispatch would not fit the
    /// device's limits (see [`fits_limits`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare(
        &mut self,
        device: &wgpu::Device,
        uploads: &mut UploadQueue,
        batches: &[Batch],
        mesh: impl Fn(u32) -> Option<(Aabb, u32)>,
        records: &wgpu::Buffer,
        instances: u32,
        view_proj: Mat4,
        size: (u32, u32),
        collect_counts: bool,
    ) -> Result<Option<Plan>, RenderError> {
        let mut slots = Vec::with_capacity(batches.len());
        let mut layout = Vec::with_capacity(batches.len());
        self.words.clear();
        let mut tested = 0u32;
        for batch in batches {
            let slot = batch
                .cull
                .then(|| mesh(batch.mesh))
                .flatten()
                .map(|(aabb, elements)| {
                    let slot = (self.words.len() / BATCH_WORDS) as u32;
                    let mut words = [0u32; BATCH_WORDS];
                    // The instance counts start at 0; the element count
                    // is the same in every list.
                    for list in 0..3 {
                        words[list * ARGS_WORDS] = elements;
                    }
                    words[FIRST_INSTANCE_WORD] = batch.first_instance;
                    let corners = [aabb.min, aabb.max];
                    for (i, v) in corners.iter().flat_map(|c| c.to_array()).enumerate() {
                        words[BOUNDS_WORD + i] = v.to_bits();
                    }
                    self.words.extend_from_slice(&words);
                    tested += batch.instance_count;
                    slot
                });
            slots.push(slot);
            layout.push((batch.first_instance, batch.instance_count, slot));
        }
        if tested == 0 {
            return Ok(None);
        }
        let batch_count = (self.words.len() / BATCH_WORDS) as u32;
        self.words.extend_from_slice(&[0; COUNTERS]);
        if !frame_fits(&device.limits(), instances, batch_count as usize) {
            return Ok(None);
        }
        let batch_bytes = (self.words.len() * 4) as u64;
        self.ensure_pyramid(device, size);
        let Some(pyramid) = &self.pyramid else {
            return Ok(None);
        };
        let mut levels = [[0u32; 4]; MAX_LEVELS / 2];
        for (i, (w, h)) in pyramid.levels.iter().enumerate() {
            levels[i / 2][(i % 2) * 2] = *w;
            levels[i / 2][(i % 2) * 2 + 1] = *h;
        }
        let params = CullParams {
            view_proj: view_proj.to_cols_array_2d(),
            screen: [size.0, size.1, pyramid.levels.len() as u32, instances],
            counts: [batch_count, u32::from(collect_counts), 0, 0],
            levels,
        };
        uploads.stage_buffer(&self.params, 0, bytemuck::bytes_of(&params))?;
        let (batch_buffer, batches_recreated) = self.batches.ensure(device, batch_bytes);
        uploads.stage_buffer(batch_buffer, 0, bytemuck::cast_slice(&self.words))?;
        let instance_bytes = u64::from(instances) * INSTANCE_STRIDE;
        let (culled, _) = self.culled.ensure(device, 3 * instance_bytes);
        let state_bytes = u64::from(instances) * 4;
        let (state_buffer, state_recreated) = self.state.ensure(device, state_bytes);
        // A new batch layout (or a new state buffer) starts from "every
        // instance visible".
        if batches_recreated || state_recreated || layout != self.layout {
            let mut state = vec![NOT_CULLED; instances as usize];
            for &(first, count, slot) in &layout {
                if let Some(slot) = slot {
                    state[first as usize..(first + count) as usize].fill(slot);
                }
            }
            uploads.stage_buffer(state_buffer, 0, bytemuck::cast_slice(&state))?;
            self.layout = layout;
        }
        fn buffer(binding: u32, buffer: &wgpu::Buffer, size: u64) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(size),
                }),
            }
        }
        let buffers = [records, culled, batch_buffer, state_buffer];
        let sizes = [instance_bytes, 3 * instance_bytes, batch_bytes, state_bytes];
        let hiz = &pyramid.all;
        if self
            .cull_group
            .as_ref()
            .is_some_and(|group| !group.matches(buffers, sizes, hiz))
        {
            self.cull_group = None;
        }
        let bindings = self.cull_group.get_or_insert_with(|| {
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("engine occlusion culling"),
                layout: &self.cull_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params.as_entire_binding(),
                    },
                    buffer(1, records, instance_bytes),
                    buffer(2, culled, 3 * instance_bytes),
                    buffer(3, batch_buffer, batch_bytes),
                    buffer(4, state_buffer, state_bytes),
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(hiz),
                    },
                ],
            });
            CullGroup {
                buffers: buffers.map(Clone::clone),
                sizes,
                hiz: hiz.clone(),
                group,
            }
        });
        Ok(Some(Plan {
            slots,
            instances,
            tested,
            group: bindings.group.clone(),
            batches: batch_buffer.clone(),
            culled: culled.clone(),
        }))
    }

    fn dispatch(&self, encoder: &mut wgpu::CommandEncoder, plan: &Plan, task: &ComputeTask) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("engine occlusion culling"),
            timestamp_writes: None,
        });
        pass.set_pipeline(task.pipeline());
        pass.set_bind_group(0, Some(&plan.group), &[]);
        pass.dispatch_workgroups(plan.instances.div_ceil(WORKGROUP), 1, 1);
    }

    /// Records the first cull pass.
    pub(super) fn encode_first(&self, encoder: &mut wgpu::CommandEncoder, plan: &Plan) {
        self.dispatch(encoder, plan, &self.first);
    }

    /// Records the pyramid build from `depth` (`samples` samples, its
    /// buffer's `generation`) and the second cull pass.
    pub(super) fn encode_second(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        plan: &Plan,
        depth: &wgpu::TextureView,
        samples: u32,
        generation: u64,
    ) -> Option<u32> {
        let variant = usize::from(samples > 1);
        let key = generation * 2 + variant as u64;
        let pyramid = self.pyramid.as_ref()?;
        if self.depth_group.as_ref().is_none_or(|(k, _)| *k != key) {
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("engine hi-z build"),
                layout: &self.build_layouts[variant],
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&pyramid.storage[0]),
                    },
                ],
            });
            self.depth_group = Some((key, group));
        }
        let (_, depth_group) = self.depth_group.as_ref()?;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("engine hi-z build"),
                timestamp_writes: None,
            });
            for (level, &(w, h)) in pyramid.levels.iter().enumerate() {
                let (task, group, groups) = match level {
                    0 if pyramid.halves => (
                        &self.halves[variant],
                        depth_group,
                        (
                            pyramid.size.0.div_ceil(HALVES_WORKGROUP),
                            pyramid.size.1.div_ceil(HALVES_WORKGROUP),
                        ),
                    ),
                    0 => (
                        &self.build[variant],
                        depth_group,
                        (w.div_ceil(8), h.div_ceil(8)),
                    ),
                    _ => (
                        &self.build[2],
                        &pyramid.level_groups[level - 1],
                        (w.div_ceil(8), h.div_ceil(8)),
                    ),
                };
                pass.set_pipeline(task.pipeline());
                pass.set_bind_group(0, Some(group), &[]);
                pass.dispatch_workgroups(groups.0, groups.1, 1);
            }
        }
        self.dispatch(encoder, plan, &self.second);
        Some(pyramid.levels.len() as u32)
    }

    /// Releases re-creatable GPU state. Command buffers already recorded
    /// still own their resource references, so no buffers are destroyed here.
    pub(super) fn trim(&mut self) {
        self.pyramid = None;
        self.depth_group = None;
        self.cull_group = None;
        self.batches.buffer = None;
        self.state.buffer = None;
        self.culled.buffer = None;
        self.layout = Vec::new();
        self.words = Vec::new();
    }
}

impl Plan {
    /// The indirect arguments of `list` for cull slot `slot`: the buffer and
    /// the byte offset (indexed or not, the instance count is the second
    /// word and the first instance 0).
    pub(super) fn args(&self, slot: u32, list: List) -> (&wgpu::Buffer, u64) {
        (
            &self.batches,
            u64::from(slot) * BATCH_BYTES + (list as u64) * ARGS_WORDS as u64 * 4,
        )
    }

    /// The compacted instance records of `list` for the batch whose
    /// instances start at `first_instance`.
    pub(super) fn instances(&self, list: List, first_instance: u32) -> wgpu::BufferSlice<'_> {
        let start =
            (list as u64 * u64::from(self.instances) + u64::from(first_instance)) * INSTANCE_STRIDE;
        let end = (list as u64 + 1) * u64::from(self.instances) * INSTANCE_STRIDE;
        self.culled.slice(start..end)
    }

    /// Copies the frame's counters (`[tested, drawn by the first prepass
    /// phase, by the second, by the main pass]`) into `buffer` at
    /// `offset`.
    pub(super) fn encode_counts(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        buffer: &wgpu::Buffer,
        offset: u64,
    ) {
        let batches = self.slots.iter().flatten().count() as u64;
        encoder.copy_buffer_to_buffer(
            &self.batches,
            batches * BATCH_BYTES,
            buffer,
            offset,
            Some(COUNTERS as u64 * 4),
        );
    }
}

impl Occlusion {
    pub(super) fn inventory(&self, collector: &mut super::budget::Collector) {
        collector.buffer(&self.params);
        if let Some(pyramid) = &self.pyramid {
            collector.view(super::budget::TextureOwner::Occlusion, &pyramid.all);
            collector.vec(&pyramid.levels);
            collector.vec(&pyramid.storage);
            collector.vec(&pyramid.level_groups);
        }
        for growable in [&self.batches, &self.state, &self.culled] {
            if let Some(buffer) = &growable.buffer {
                collector.buffer(buffer);
            }
        }
        collector.vec(&self.layout);
        collector.vec(&self.words);
        collector.pipelines(7, 0, 0, 4);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::validate_wgsl_with_info;

    fn gpu_context() -> Option<crate::GpuContext> {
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

    #[test]
    fn cull_binding_cache_tracks_resources_and_ranges_and_releases_on_trim() {
        let Some(context) = gpu_context() else { return };
        let device = context.device();
        if !supported(device) {
            return;
        }
        let mut culler = Occlusion::new(device).expect("occlusion");
        let records = || create_buffer(device, "test records", 4096, wgpu::BufferUsages::STORAGE);
        let record_buffer = records();
        let batch = |first_instance, instance_count| Batch {
            pipeline: 0,
            material: 0,
            mesh: 0,
            first_instance,
            instance_count,
            immediates: None,
            prepass: Some(0),
            cull: true,
        };
        let prepare =
            |culler: &mut Occlusion, batches: &[Batch], records: &wgpu::Buffer, instances, size| {
                culler
                    .prepare(
                        device,
                        &mut UploadQueue::new(),
                        batches,
                        |_| {
                            Some((
                                Aabb {
                                    min: engine_core::glam::Vec3::ZERO,
                                    max: engine_core::glam::Vec3::ONE,
                                },
                                3,
                            ))
                        },
                        records,
                        instances,
                        Mat4::IDENTITY,
                        size,
                        false,
                    )
                    .expect("prepare")
            };
        let two_batches = [batch(0, 1), batch(1, 2)];
        let size = (32, 32);
        let group = prepare(&mut culler, &two_batches, &record_buffer, 3, size)
            .unwrap()
            .group;
        let reused = prepare(&mut culler, &two_batches, &record_buffer, 3, size)
            .unwrap()
            .group;
        assert_eq!(reused, group);

        let replacement_records = records();
        let new_records = prepare(&mut culler, &two_batches, &replacement_records, 3, size)
            .unwrap()
            .group;
        assert_ne!(new_records, reused);
        // The new target size has the same level-0 extent, but creates a different Hi-Z view.
        let size = (33, 33);
        let new_view = prepare(&mut culler, &two_batches, &replacement_records, 3, size)
            .unwrap()
            .group;
        assert_ne!(new_view, new_records);

        let bound_buffers = culler.cull_group.as_ref().unwrap().buffers.clone();
        let fewer_batches = [batch(0, 3)];
        let new_batch_range = prepare(&mut culler, &fewer_batches, &replacement_records, 3, size)
            .unwrap()
            .group;
        assert_eq!(culler.cull_group.as_ref().unwrap().buffers, bound_buffers);
        assert_ne!(new_batch_range, new_view, "batch binding range");

        let fewer_instances = [batch(0, 2)];
        let new_instance_ranges =
            prepare(&mut culler, &fewer_instances, &replacement_records, 2, size)
                .unwrap()
                .group;
        assert_eq!(culler.cull_group.as_ref().unwrap().buffers, bound_buffers);
        assert_ne!(
            new_instance_ranges, new_batch_range,
            "instance binding ranges"
        );

        let mut previous = new_instance_ranges;
        // Replace each output identity independently while keeping every range constant.
        for binding in 1..=3 {
            let buffer = match binding {
                1 => &mut culler.culled,
                2 => &mut culler.batches,
                _ => &mut culler.state,
            };
            buffer.buffer = None;
            let next = prepare(&mut culler, &fewer_instances, &replacement_records, 2, size)
                .unwrap()
                .group;
            assert_ne!(next, previous, "buffer binding {binding}");
            previous = next;
        }

        culler.trim();
        assert!(culler.pyramid.is_none());
        assert!(culler.depth_group.is_none());
        assert!(culler.cull_group.is_none());
        assert!(culler.batches.buffer.is_none());
        assert!(culler.state.buffer.is_none());
        assert!(culler.culled.buffer.is_none());
        assert_eq!(culler.layout.capacity(), 0);
        assert_eq!(culler.words.capacity(), 0);
        assert!(prepare(&mut culler, &[], &replacement_records, 0, size).is_none());
        assert!(culler.cull_group.is_none());
        let after_trim = prepare(&mut culler, &fewer_instances, &replacement_records, 2, size)
            .unwrap()
            .group;
        assert_ne!(after_trim, previous);
        assert!(context.errors().take().is_empty());
    }

    #[test]
    fn diagnostic_atomics_only_write_when_counts_are_requested() {
        use crate::{
            Engine, EngineConfig, GpuConfig, Material, Node, OffscreenTarget, RenderSettings,
        };
        use engine_core::{
            Camera, Color,
            glam::{Vec2, Vec3},
            primitives,
        };
        let render = RenderSettings {
            sample_count: 1,
            occlusion_culling: true,
            ..RenderSettings::default()
        };
        let mut engine = match Engine::new_headless(
            &GpuConfig::default(),
            EngineConfig {
                render,
                headless_size: (32, 32),
                ..EngineConfig::default()
            },
        ) {
            Ok(engine) => engine,
            Err(error) if std::env::var("W3D_REQUIRE_GPU").is_ok_and(|v| v == "1") => {
                panic!("W3D_REQUIRE_GPU=1 but no GPU is available: {error}")
            }
            Err(error) => {
                eprintln!("SKIPPED (no GPU adapter): {error}");
                return;
            }
        };
        if !supported(engine.device()) {
            return;
        }
        let scene = engine.scene_mut();
        scene.set_camera(Camera::orthographic(2.0, 0.1, 10.0).looking_at(
            Vec3::Z * 3.0,
            Vec3::ZERO,
            Vec3::Y,
        ));
        let mesh = scene.add_mesh(primitives::quad(Vec2::ONE)).unwrap();
        let material = scene.add_material(Material::unlit(Color::WHITE)).unwrap();
        scene.add_node(Node::new(mesh, material));
        let target =
            OffscreenTarget::new(engine.device(), 32, 32, wgpu::TextureFormat::Rgba8UnormSrgb)
                .unwrap();
        let destination = engine.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("diagnostic readback"),
            size: 32,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        for requested in [false, true, false] {
            if requested {
                engine
                    .renderer_mut()
                    .write_occlusion_culling_counts(&destination, 16);
            }
            let stats = engine.render_to(&target).expect("render");
            assert_eq!(stats.occlusion_tested_instances, 1);
            let culler = engine.renderer().occlusion.as_ref().expect("culler");
            let batch = culler.batches.buffer.as_ref().expect("batch buffer");
            let mut encoder = engine
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            // Inspect the same counter words even when the frame carried no user request.
            encoder.copy_buffer_to_buffer(batch, BATCH_BYTES, &destination, 0, Some(16));
            engine
                .queue()
                .submit([encoder.finish()])
                .expect("submit readback");
            let slice = destination.slice(..);
            slice.map_async(wgpu::MapMode::Read, |result| result.expect("map"));
            engine
                .device()
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            let bytes = slice.get_mapped_range().expect("mapped");
            let raw: &[u32] = bytemuck::cast_slice(&bytes);
            assert_eq!(&raw[..4], if requested { &[1, 1, 0, 1] } else { &[0; 4] });
            if requested {
                assert_eq!(&raw[4..], &raw[..4]);
            }
            drop(bytes);
            destination.unmap();
            assert!(engine.take_errors().is_empty());
        }
    }

    #[test]
    fn frames_past_the_device_limits_are_not_culled() {
        let limits = wgpu::Limits::downlevel_defaults();
        let binding = limits.max_storage_buffer_binding_size;
        // The culled lists hold three records per instance: the largest
        // binding.
        let most = (binding / (3 * INSTANCE_STRIDE)) as u32;
        assert!(fits_limits(&limits, most, 1024));
        assert!(!fits_limits(&limits, most + 1, 1024));
        assert!(!fits_limits(&limits, 1000, binding + 4));
        let instance_limit = 3 * 1_000 * INSTANCE_STRIDE;
        let mut small_buffer = wgpu::Limits {
            max_buffer_size: instance_limit,
            ..limits.clone()
        };
        assert!(fits_limits(&small_buffer, 1_000, 1024));
        small_buffer.max_buffer_size -= 4;
        assert!(!fits_limits(&small_buffer, 1_000, 1024));
        // The dispatch limit, with the bindings out of the way.
        let roomy = wgpu::Limits {
            max_storage_buffer_binding_size: u64::MAX,
            max_buffer_size: u64::MAX,
            ..limits.clone()
        };
        let groups = roomy.max_compute_workgroups_per_dimension;
        assert!(fits_limits(&roomy, groups * WORKGROUP, 1024));
        assert!(!fits_limits(&roomy, groups * WORKGROUP + 1, 1024));
    }

    #[test]
    fn the_shaders_validate() {
        for source in [
            BuildSource::Depth,
            BuildSource::DepthMultisampled,
            BuildSource::Level,
        ] {
            validate_wgsl_with_info("build", &source.wgsl()).unwrap();
        }
        validate_wgsl_with_info("cull", CULL_WGSL).unwrap();
        assert_eq!(std::mem::size_of::<CullParams>(), 224);
        assert_eq!(INSTANCE_STRIDE, 80);
    }

    /// Writes a different depth to every sample of every pixel.
    const FILL_WGSL: &str = "
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.5, 1.0);
}

@fragment
fn fs_main(
    @builtin(position) p: vec4<f32>,
    @builtin(sample_index) sample: u32,
) -> @builtin(frag_depth) f32 {
    var h = (u32(p.x) * 73856093u) ^ (u32(p.y) * 19349663u) ^ (sample * 83492791u);
    h = (h ^ (h >> 16u)) * 0x45d9f3bu;
    h = (h ^ (h >> 16u)) * 0x45d9f3bu;
    h = h ^ (h >> 16u);
    return f32(h >> 8u) / 16777216.0;
}
";

    /// Level 0 of `depth` built by `task`, read back.
    fn level_zero(
        context: &crate::GpuContext,
        task: &ComputeTask,
        layout: &wgpu::BindGroupLayout,
        depth: &wgpu::TextureView,
        size: (u32, u32),
        groups: (u32, u32),
    ) -> Vec<f32> {
        let device = context.device();
        let (width, height) = (size.0 / 2, size.1 / 2);
        let level = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("level 0"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = level.create_view(&wgpu::TextureViewDescriptor::default());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(depth),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        });
        let row = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row * height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(task.pipeline());
            pass.set_bind_group(0, Some(&group), &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
        }
        encoder.copy_texture_to_buffer(
            level.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            level.size(),
        );
        context.queue().submit([encoder.finish()]);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.expect("map"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let bytes = readback.slice(..).get_mapped_range().expect("mapped");
        (0..height)
            .flat_map(|y| {
                let start = (y * row) as usize;
                bytemuck::cast_slice::<u8, f32>(&bytes[start..start + width as usize * 4]).to_vec()
            })
            .collect()
    }

    /// `build_halves` makes exactly the level 0 that `build` makes, from
    /// single and multisampled depth, for sizes that are and are not
    /// multiples of its 16-pixel workgroup.
    #[test]
    fn the_pixel_build_matches_the_texel_build() {
        let Some(context) = gpu_context() else { return };
        let device = context.device();
        let occlusion = Occlusion::new(device).expect("occlusion");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(FILL_WGSL.into()),
        });
        for samples in [1, 4] {
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: samples,
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                multiview_mask: None,
                cache: None,
            });
            for size in [(70, 46), (64, 32), (2, 2)] {
                let depth = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("depth"),
                    size: wgpu::Extent3d {
                        width: size.0,
                        height: size.1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Depth32Float,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                });
                let view = depth.create_view(&wgpu::TextureViewDescriptor::default());
                let mut encoder = device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: None,
                        color_attachments: &[],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(1.0),
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_pipeline(&pipeline);
                    pass.draw(0..3, 0..1);
                }
                context.queue().submit([encoder.finish()]);
                let variant = usize::from(samples > 1);
                let layout = &occlusion.build_layouts[variant];
                let texels = level_zero(
                    &context,
                    &occlusion.build[variant],
                    layout,
                    &view,
                    size,
                    ((size.0 / 2).div_ceil(8), (size.1 / 2).div_ceil(8)),
                );
                let pixels = level_zero(
                    &context,
                    &occlusion.halves[variant],
                    layout,
                    &view,
                    size,
                    (
                        size.0.div_ceil(HALVES_WORKGROUP),
                        size.1.div_ceil(HALVES_WORKGROUP),
                    ),
                );
                assert_eq!(texels.len(), (size.0 / 2 * size.1 / 2) as usize);
                // Not the clear value, and not all alike: the fill ran.
                assert!(texels.iter().all(|&d| d < 1.0), "{samples}x {size:?}");
                assert!(
                    texels.len() == 1 || texels.iter().any(|&d| d != texels[0]),
                    "{samples}x {size:?}"
                );
                let differing = texels
                    .iter()
                    .zip(&pixels)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(differing, 0, "{samples}x {size:?}");
            }
        }
    }
}
