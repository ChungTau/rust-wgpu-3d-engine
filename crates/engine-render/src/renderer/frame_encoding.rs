//! Built-in frame attachment planning and command recording diagnostics.

use engine_core::glam::Mat4;
use engine_core::{Camera, Frustum};

use super::EffectiveFeatures;
use crate::streaming::session::FrameId;
use crate::target::Attachments;

/// A logical frame resource. Arrays, cubes and mip chains include all their subresources.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum FrameResource {
    /// The caller's output.
    Output,
    /// A separate single-sample scene color.
    SceneColor,
    /// Multisample scene color.
    MultisampleColor,
    /// Camera depth.
    Depth,
    /// Directional shadow layers.
    DirectionalShadow,
    /// Local-light shadow layers.
    LocalShadow,
    /// OIT accumulated color.
    TransparencyAccumulation,
    /// OIT revealage.
    TransparencyRevealage,
    /// Baked sky cube.
    EnvironmentSky,
    /// Filtered environment cube.
    EnvironmentSpecular,
    /// Source panorama.
    EnvironmentSource,
    /// First phase indirect culling data.
    PreviousOcclusion,
    /// Second phase indirect culling data.
    CurrentOcclusion,
    /// GPU occlusion history.
    OcclusionHistory,
    /// Hierarchical depth.
    DepthPyramid,
    /// Ambient occlusion before filtering.
    RawAmbientOcclusion,
    /// Filtered ambient occlusion.
    AmbientOcclusion,
    /// Bloom mip chain.
    Bloom,
    /// Packed IDs from visibility rendering.
    VisibilityId,
    /// GPU cluster draw arguments and feedback.
    ClusterCulling,
    /// Optional GPU diagnostic copy destination.
    Readback,
    /// Compacted cluster indices and indirect arguments.
    ClusterCompaction,
    /// The local light mask texture used by forward shading.
    LocalLightMask,
}

/// Built-in scheduling dependencies. Mesh buffers, material inputs and
/// other external reads are outside the frame resource set.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FrameResources(u32);

impl FrameResources {
    /// Tests whether the set includes the resource.
    pub const fn contains(self, resource: FrameResource) -> bool {
        self.0 & (1 << resource as u32) != 0
    }

    fn from_slice(resources: &[FrameResource]) -> Self {
        let mut set = Self::default();
        for &resource in resources {
            set.insert(resource);
        }
        set
    }

    fn insert(&mut self, resource: FrameResource) {
        self.0 |= 1 << resource as u32;
    }
}

/// An operation in the built-in renderer's command stream.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum FramePass {
    /// Equirectangular or procedural sky conversion.
    EnvironmentConvert,
    /// Environment mip generation.
    EnvironmentDownsample,
    /// Specular environment prefilter.
    EnvironmentPrefilter,
    /// GPU cluster culling.
    ClusterCull,
    /// Copy of cluster feedback.
    ClusterReadback,
    /// Directional shadow depth layers.
    DirectionalShadows,
    /// Local shadow depth layers.
    LocalShadows,
    /// GPU culling using the last frame's visibility.
    OcclusionFirst,
    /// The first depth prepass, including the single-phase case.
    DepthPrepass,
    /// Build the depth pyramid in one compute pass.
    DepthPyramid,
    /// GPU culling using the current pyramid.
    OcclusionSecond,
    /// Additional depth for newly visible instances.
    DepthPrepassSecond,
    /// Screen-space ambient occlusion.
    AmbientOcclusion,
    /// Ambient occlusion filter.
    AmbientOcclusionBlur,
    /// Forward color pass, including in-pass transparency.
    Forward,
    /// Visibility ID and depth pass.
    VisibilityIdentify,
    /// Visibility material resolve.
    VisibilityResolve,
    /// Copy of visibility ID and depth.
    VisibilityReadback,
    /// Copy of GPU occlusion counters.
    OcclusionReadback,
    /// Bloom threshold and first downsample.
    BloomPrefilter,
    /// Further bloom downsamples.
    BloomDownsample,
    /// Bloom accumulation into finer mips.
    BloomUpsample,
    /// HDR to final output conversion.
    ToneMap,
    /// Compact surviving cluster indices into draw ranges.
    ClusterCompact,
    /// Build local light masks from view-space bounds.
    ViewLightMasks,
}

/// Operation applied to an attachment at the beginning of a GPU pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum AttachmentLoad {
    /// Initialize from a clear value.
    Clear,
    /// Retain previous contents.
    Load,
    /// Discard previous contents.
    Discard,
}

/// The attachment operations of a recorded GPU pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct FrameAttachment {
    /// Attached resource.
    pub resource: FrameResource,
    /// Load at pass begin.
    pub load: AttachmentLoad,
    /// Store at pass end.
    pub store: wgpu::StoreOp,
    /// Single-sample resolve destination, when used.
    pub resolve: Option<FrameResource>,
}

impl FrameAttachment {
    pub(in crate::renderer) fn new<T>(
        resource: FrameResource,
        ops: wgpu::Operations<T>,
        resolve: Option<FrameResource>,
    ) -> Self {
        Self {
            resource,
            load: match ops.load {
                wgpu::LoadOp::Clear(_) => AttachmentLoad::Clear,
                wgpu::LoadOp::Load => AttachmentLoad::Load,
                wgpu::LoadOp::DontCare(_) => AttachmentLoad::Discard,
            },
            store: ops.store,
            resolve,
        }
    }

    pub(in crate::renderer) const fn stored(resource: FrameResource, load: AttachmentLoad) -> Self {
        Self {
            resource,
            load,
            store: wgpu::StoreOp::Store,
            resolve: None,
        }
    }
}

/// Commands recorded by built-in passes. Indirect draws count even when
/// GPU culling subsequently sets their instance count to zero.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct FrameWork {
    /// Draw commands.
    pub draws: u32,
    /// Compute dispatch commands.
    pub dispatches: u32,
    /// Pipeline bind calls, including the first bind of each pass.
    pub pipeline_binds: u32,
    /// Bind group calls, including the first bind to a slot.
    pub bind_group_calls: u32,
}

impl FrameWork {
    pub(in crate::renderer) const fn fullscreen(count: u32) -> Self {
        Self {
            draws: count,
            dispatches: 0,
            pipeline_binds: count,
            bind_group_calls: count,
        }
    }

    pub(in crate::renderer) const fn compute(dispatches: u32) -> Self {
        Self {
            draws: 0,
            dispatches,
            pipeline_binds: dispatches,
            bind_group_calls: dispatches,
        }
    }

    fn add(&mut self, rhs: Self) {
        self.draws = self.draws.saturating_add(rhs.draws);
        self.dispatches = self.dispatches.saturating_add(rhs.dispatches);
        self.pipeline_binds = self.pipeline_binds.saturating_add(rhs.pipeline_binds);
        self.bind_group_calls = self.bind_group_calls.saturating_add(rhs.bind_group_calls);
    }
}

/// A contiguous group of operations with matching dependencies and
/// attachment operations. Repeated cube faces or layers may share an entry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct RecordedPass {
    /// Operation.
    pub kind: FramePass,
    /// Number of passes or copy commands in the group.
    pub count: u32,
    /// Reads, including attachment loads.
    pub reads: FrameResources,
    /// Writes, including attachments that are later discarded.
    pub writes: FrameResources,
    /// Commands summed across the group.
    pub work: FrameWork,
    attachments: [Option<FrameAttachment>; 4],
}

impl RecordedPass {
    const EMPTY: Self = Self {
        kind: FramePass::Forward,
        count: 0,
        reads: FrameResources(0),
        writes: FrameResources(0),
        work: FrameWork {
            draws: 0,
            dispatches: 0,
            pipeline_binds: 0,
            bind_group_calls: 0,
        },
        attachments: [None; 4],
    };

    /// Attachment operations in bind order, followed by any depth attachment.
    pub fn attachments(&self) -> impl Iterator<Item = &FrameAttachment> {
        self.attachments.iter().flatten()
    }
}

/// The observed lifetime of a resource in the built-in schedule.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct FrameResourceLifetime {
    /// Index of its first use in the recorded pass groups.
    pub first: usize,
    /// Index of its last use in the recorded pass groups, inclusive.
    pub last: usize,
}

/// Logical operations from known built-in attachment descriptors.
/// These counters do not measure bandwidth or physical memory traffic.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AttachmentOperations {
    /// Loads that preserve prior attachment contents.
    pub loads: u64,
    /// Clear operations at pass start.
    pub clears: u64,
    /// Pass starts with intentionally unspecified prior contents.
    pub discard_loads: u64,
    /// Stores preserving content for a later consumer or the output.
    pub stores: u64,
    /// Pass ends discarding attachment content.
    pub discard_stores: u64,
    /// Multisample resolutions into single-sample destinations.
    pub resolves: u64,
}

// The current schedule needs at most one group per kind.
const PASS_GROUP_CAPACITY: usize = 32;

/// The most recent successful encode with diagnostics enabled. These
/// describe recorded work. Per-pass GPU time, device-memory bandwidth and
/// the instances actually executed by an indirect draw are unavailable.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct FrameDiagnostics {
    /// Renderer-local index of the encode.
    pub frame_index: u64,
    /// Generation of the device that recorded the commands.
    pub device_generation: u64,
    /// Stream frame and attempt when a visibility frame plan exists.
    pub stream_frame: Option<(FrameId, u64)>,
    /// Output extent in pixels.
    pub extent: [u32; 2],
    /// Output color format.
    pub format: wgpu::TextureFormat,
    /// Effective features and reasons for capability fallbacks.
    pub features: EffectiveFeatures,
    /// Commands and accesses from custom hooks are outside pass diagnostics.
    pub has_custom_hooks: bool,
    /// Net increase in staging entries during this encode, including hook writes.
    pub upload_writes: usize,
    /// Net increase in staged bytes during this encode, including hook writes.
    pub upload_bytes: u64,
    /// Active and optional idle attachment allocation and selection status.
    pub attachment_pool: crate::AttachmentPoolReport,
    /// Built-in command totals.
    pub work: FrameWork,
    passes: [RecordedPass; PASS_GROUP_CAPACITY],
    len: usize,
    complete: bool,
}

impl FrameDiagnostics {
    pub(super) fn new(
        frame_index: u64,
        device_generation: u64,
        extent: [u32; 2],
        format: wgpu::TextureFormat,
        features: EffectiveFeatures,
    ) -> Self {
        Self {
            frame_index,
            device_generation,
            stream_frame: None,
            extent,
            format,
            features,
            has_custom_hooks: false,
            upload_writes: 0,
            upload_bytes: 0,
            attachment_pool: crate::AttachmentPoolReport::default(),
            work: FrameWork::default(),
            passes: [RecordedPass::EMPTY; PASS_GROUP_CAPACITY],
            len: 0,
            complete: true,
        }
    }

    /// Built-in work in recording order.
    pub fn passes(&self) -> &[RecordedPass] {
        &self.passes[..self.len]
    }

    /// Whether all groups fit in the fixed-size schedule. Command totals
    /// cover all built-in groups even if the schedule overflowed.
    pub fn passes_complete(&self) -> bool {
        self.complete
    }

    /// Logical attachment operations across recorded built-in passes.
    /// Returns no totals when the pass list is incomplete.
    pub fn attachment_operations(&self) -> Option<AttachmentOperations> {
        if !self.passes_complete() {
            return None;
        }
        let mut ops = AttachmentOperations::default();
        for pass in self.passes() {
            let count = u64::from(pass.count);
            for attachment in pass.attachments() {
                match attachment.load {
                    AttachmentLoad::Load => ops.loads += count,
                    AttachmentLoad::Clear => ops.clears += count,
                    AttachmentLoad::Discard => ops.discard_loads += count,
                }
                if attachment.store == wgpu::StoreOp::Store {
                    ops.stores += count;
                } else {
                    ops.discard_stores += count;
                }
                if attachment.resolve.is_some() {
                    ops.resolves += count;
                }
            }
        }
        Some(ops)
    }

    /// First and last built-in uses. External and cross-frame uses are
    /// outside these bounds. An unused resource has no lifetime.
    pub fn lifetime(&self, resource: FrameResource) -> Option<FrameResourceLifetime> {
        if !self.complete {
            return None;
        }
        let used =
            |pass: &RecordedPass| pass.reads.contains(resource) || pass.writes.contains(resource);
        let first = self.passes().iter().position(used)?;
        let last = first + self.passes()[first..].iter().rposition(used)?;
        Some(FrameResourceLifetime { first, last })
    }

    pub(in crate::renderer) fn record(
        &mut self,
        kind: FramePass,
        count: u32,
        reads: &[FrameResource],
        writes: &[FrameResource],
        attachments: &[Option<FrameAttachment>],
        work: FrameWork,
    ) {
        if count == 0 {
            return;
        }
        self.work.add(work);
        let mut pass = RecordedPass {
            kind,
            count,
            reads: FrameResources::from_slice(reads),
            writes: FrameResources::from_slice(writes),
            work,
            ..RecordedPass::EMPTY
        };
        for (slot, attachment) in pass
            .attachments
            .iter_mut()
            .zip(attachments.iter().flatten())
        {
            *slot = Some(*attachment);
            if attachment.load == AttachmentLoad::Load {
                pass.reads.insert(attachment.resource);
            }
            pass.writes.insert(attachment.resource);
            if let Some(resolve) = attachment.resolve {
                pass.writes.insert(resolve);
            }
        }
        debug_assert!(attachments.iter().flatten().count() <= pass.attachments.len());
        if self.len > 0 && self.complete {
            let prev = &mut self.passes[self.len - 1];
            if prev.kind == pass.kind
                && prev.reads == pass.reads
                && prev.writes == pass.writes
                && prev.attachments == pass.attachments
            {
                prev.count = prev.count.saturating_add(pass.count);
                prev.work.add(pass.work);
                return;
            }
        }
        if let Some(slot) = self.passes.get_mut(self.len) {
            *slot = pass;
            self.len += 1;
        } else {
            self.complete = false;
        }
    }
}

/// Camera transforms and conservative frustum shared by the view's draw
/// selection and passes. Shadow selection uses the light-space frusta.
pub(super) struct FrameView {
    pub view: Mat4,
    pub projection: Mat4,
    pub view_projection: Mat4,
    pub frustum: Option<Frustum>,
}

impl FrameView {
    pub(super) fn new(camera: &Camera, aspect: f32, frustum_culling: bool) -> Self {
        let view = camera.view_matrix();
        let projection = camera.projection_matrix(aspect);
        let view_projection = projection * view;
        Self {
            view,
            projection,
            view_projection,
            frustum: frustum_culling.then(|| Frustum::from_view_projection(&view_projection)),
        }
    }
}

/// The same choices drive the forward pass descriptor and diagnostics.
pub(super) struct ForwardAttachments<'a> {
    pub color_view: &'a wgpu::TextureView,
    pub resolve_target: Option<&'a wgpu::TextureView>,
    pub depth_view: Option<&'a wgpu::TextureView>,
    pub color: FrameResource,
    pub resolve: Option<FrameResource>,
    pub depth_ops: wgpu::Operations<f32>,
}

impl<'a> ForwardAttachments<'a> {
    pub(super) fn new(
        attachments: &'a Attachments,
        output: &'a wgpu::TextureView,
        load_depth: bool,
    ) -> Self {
        let attachments = &attachments.active;
        let (color, view) = attachments
            .intermediate
            .as_ref()
            .map_or((FrameResource::Output, output), |view| {
                (FrameResource::SceneColor, view)
            });
        let (color_view, resolve_target, color, resolve) =
            attachments
                .msaa
                .as_ref()
                .map_or((view, None, color, None), |msaa| {
                    (
                        msaa,
                        Some(view),
                        FrameResource::MultisampleColor,
                        Some(color),
                    )
                });
        Self {
            color_view,
            resolve_target,
            color,
            resolve,
            depth_view: attachments.depth.as_ref(),
            depth_ops: wgpu::Operations {
                load: if load_depth {
                    wgpu::LoadOp::Load
                } else {
                    wgpu::LoadOp::Clear(1.0)
                },
                store: wgpu::StoreOp::Discard,
            },
        }
    }

    pub(super) fn color_ops(&self, clear: wgpu::Color) -> wgpu::Operations<wgpu::Color> {
        wgpu::Operations {
            load: wgpu::LoadOp::Clear(clear),
            store: if self.resolve.is_some() {
                wgpu::StoreOp::Discard
            } else {
                wgpu::StoreOp::Store
            },
        }
    }
}
