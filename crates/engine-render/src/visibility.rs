//! Optional visibility-buffer rendering and accepted frame metadata.

use std::sync::{Arc, OnceLock};

use crate::ext;
use crate::streaming::cluster::ClusterMode;
use crate::streaming::session::{
    AllocationId, AspectMask, FrameId, ResidentLease, ResourceShape, SessionError, SubmittedFrame,
    Usage,
};

/// Requested color path for a cooked scene.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum VisibilityMode {
    /// Use ordinary rendering without collecting frame products or visibility statistics.
    #[default]
    Disabled,
    /// Record the reference forward path and collect accepted frame metadata.
    Forward,
    /// Request visibility-buffer rendering, with forward fallback when unavailable.
    Visibility,
}

/// Why a visibility request used the forward path or was disabled.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum VisibilityReason {
    /// Visibility is disabled.
    Disabled,
    /// A forward reference was explicitly requested.
    Reference,
    /// The requested visibility pass ran.
    #[default]
    None,
    /// There is no live cooked session for the recording.
    NoSession,
    /// No compatible complete cut is present.
    NoCut,
    /// The recording device lacks required features or limits.
    UnsupportedDevice,
    /// An actual attachment format or usage is unsupported.
    Format,
    /// Frame passes or output semantics are incompatible.
    UnsupportedFrame,
    /// The selected material cannot be reconstructed by the visibility shader.
    UnsupportedMaterial,
    /// Page geometry data does not match the supported layout.
    Layout,
    /// Optional CPU position evidence was unavailable.
    MissingProof,
    /// The projection requires clipping.
    Clipping,
    /// A primitive cannot be reconstructed with the required bounds.
    Degenerate,
    /// The checked selection changed before recording.
    Stale,
    /// A size or numeric limit was exceeded.
    Limit,
    /// Optional resources do not fit the remaining budget.
    Budget,
    /// Optional passes or uses do not fit the receipt.
    ReceiptCapacity,
    /// A required GPU pipeline was unavailable.
    Pipeline,
}

/// Submitted visibility work recorded for one accepted frame.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct VisibilityStats {
    /// Submitted frame identity, including the owner and device generation.
    pub frame: FrameId,
    /// Exact attempt of this recording.
    pub attempt: u64,
    /// Configured path.
    pub requested: VisibilityMode,
    /// Color path that produced the accepted frame.
    pub effective: VisibilityMode,
    /// Result of checking the selected path.
    pub reason: VisibilityReason,
    /// Draw strategy supplying visibility, if selected.
    pub input: ClusterMode,
    /// Number of slots for the selected draw strategy.
    pub slots: u32,
    /// Recorded visibility draw calls.
    pub draws: u32,
    /// Distinct physical geometry pages used by visibility.
    pub pages: u32,
    /// Triangle count before GPU culling.
    pub triangles: u64,
    /// Logical device bytes used by the visibility attachments.
    pub attachment_bytes: u64,
    /// Logical bytes used by the visibility table.
    pub table_bytes: u64,
    /// Logical bytes used by the visibility index sequence.
    pub index_bytes: u64,
    /// Optional payload bytes uploaded for this recording.
    pub upload_bytes: u64,
    /// Optional diagnostic readback bytes.
    pub readback_bytes: u64,
}

/// Projection and depth-comparison convention.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DepthConvention {
    /// Clip depth spans zero to one and smaller depth wins, including equal depth.
    ZeroToOneLessEqual,
}

/// Color encoding of values stored in a frame product.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum FrameTransfer {
    /// Linear-light values.
    Linear,
    /// Encoded for the sRGB transfer function.
    Srgb,
}

/// Why a previous accepted projection is unavailable for temporal use.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum HistoryReset {
    /// Accepted history is still compatible.
    None,
    /// The mode was enabled or reconfigured.
    #[default]
    Initial,
    /// The device generation changed.
    Device,
    /// The surface or output generation changed.
    Surface,
    /// The selected view changed.
    View,
    /// Scene contents, cut or selected texture bindings changed.
    Scene,
    /// The size, format, sample count or frame settings changed.
    Output,
    /// The camera projection changed without a continuity guarantee.
    Camera,
    /// The preceding attempt was dropped or declined.
    Dropped,
    /// A caller requested a reset.
    Explicit,
    /// The host resumed after idling.
    Idle,
    /// An observed time did not continue the previous clock timeline.
    Timeline,
    /// The exact physical reads could not be compared. Forward frames using
    /// cooked environment cubes or sampling more than eight streamed texture
    /// identities do not retain history.
    Unavailable,
}

/// Clock domain of an observed timestamp.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum FrameClock {
    /// Engine monotonic clock, relative to this process's observation origin.
    EngineMonotonic,
    /// Apple host monotonic clock, relative to its system timebase.
    AppleMonotonic,
    /// Time elapsed between GPU timestamps from a single submission.
    GpuTimestampInterval,
}

/// What supplied a timing observation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum FrameTimeSource {
    /// Host frame entry.
    HostSample,
    /// Host display prediction.
    DisplayPrediction,
    /// The host observed successful submission.
    Submission,
    /// The host observed native completion.
    Completion,
    /// Paired GPU timestamps.
    GpuTimestamps,
}

/// A timestamp or interval in its declared clock domain.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct FrameTime {
    /// Nanoseconds in the specified domain.
    pub nanos: u64,
    /// Source timebase. Compare timestamps only in the same domain and host lifetime.
    pub clock: FrameClock,
    /// Where the observation came from.
    pub source: FrameTimeSource,
}

/// Observations for one exact recording, when available from the host.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct FrameTiming {
    /// CPU frame-entry timestamp.
    pub sampled: Option<FrameTime>,
    /// Host-estimated presentation timestamp.
    pub predicted_display: Option<FrameTime>,
    /// Time the host observed successful submission. A fast completion may
    /// already have been recorded by the native observer.
    pub submitted: Option<FrameTime>,
    /// Observed native completion timestamp.
    pub completed: Option<FrameTime>,
    /// A measured GPU timestamp interval for this exact frame.
    pub gpu_interval: Option<FrameTime>,
}

impl FrameTime {
    pub(crate) fn sample(nanos: u64, clock: FrameClock) -> Self {
        Self {
            nanos,
            clock,
            source: FrameTimeSource::HostSample,
        }
    }
}

/// Backend timing witness associated with one exact pending renderer recording.
///
/// Hosts may report times in its original domain. This handle never grants access
/// to frame data, command recording, or acceptance.
#[derive(Clone, Debug)]
pub struct FrameObserver(Arc<Observation>);

#[derive(Debug)]
struct Observation {
    frame: FrameId,
    attempt: u64,
    sample: FrameTime,
    submitted: OnceLock<FrameTime>,
    completed: OnceLock<FrameTime>,
}

impl FrameObserver {
    pub(crate) fn new(frame: FrameId, attempt: u64, sample: FrameTime) -> Self {
        Self(Arc::new(Observation {
            frame,
            attempt,
            sample,
            submitted: OnceLock::new(),
            completed: OnceLock::new(),
        }))
    }

    /// Reports the exact host submission time after matching positive submission evidence.
    pub fn observe_submission(&self, frame: &SubmittedFrame, nanos: u64) {
        if (frame.id(), frame.attempt()) == (self.0.frame, self.0.attempt)
            && nanos >= self.0.sample.nanos
        {
            let _ = self.0.submitted.set(FrameTime {
                nanos,
                clock: self.0.sample.clock,
                source: FrameTimeSource::Submission,
            });
        }
    }

    /// Reports the exact native completion in the original host clock domain.
    pub fn observe_completion(&self, nanos: u64) {
        if self.0.submitted.get().is_some() && nanos >= self.0.sample.nanos {
            let _ = self.0.completed.set(FrameTime {
                nanos,
                clock: self.0.sample.clock,
                source: FrameTimeSource::Completion,
            });
        }
    }

    pub(crate) fn merge(&self, timing: &mut FrameTiming) {
        timing.submitted = self.0.submitted.get().copied();
        timing.completed = self.0.completed.get().copied();
    }
}

/// Immutable accepted view state and current observations for one exact frame.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct FramePlan {
    /// Submitted frame identity, including owner and device generation.
    pub frame: FrameId,
    /// Exact recording attempt.
    pub attempt: u64,
    /// Unique identity of the encoded output.
    pub output_id: u64,
    /// Scene identity.
    pub scene: u64,
    /// Accepted revision of that scene.
    pub scene_revision: u64,
    /// Selected cooked view.
    pub view: u32,
    /// Generation of the view history.
    pub view_generation: u64,
    /// Host surface generation, or zero for an unlabelled target.
    pub surface_generation: u64,
    /// Epoch of the exact geometry cut.
    pub cut_epoch: u64,
    /// Input allocation size in pixels.
    pub allocation: [u32; 2],
    /// Active input rectangle as x, y, width, height in pixels.
    pub content: [u32; 4],
    /// Output size in pixels.
    pub output: [u32; 2],
    /// Format of the host color output.
    pub format: wgpu::TextureFormat,
    /// Format of an intermediate color attachment, when used.
    pub intermediate_format: Option<wgpu::TextureFormat>,
    /// Encoding of the final stored color, when known.
    pub transfer: Option<FrameTransfer>,
    /// Applied exposure in stops, when reported by the renderer.
    pub exposure: Option<f32>,
    /// Resolved sample count.
    pub samples: u32,
    /// Clip depth and comparison convention.
    pub depth: DepthConvention,
    /// Current unjittered view-projection matrix in column-major order.
    pub view_projection: [f32; 16],
    /// Compatible last accepted matrix in column-major order.
    pub previous_view_projection: Option<[f32; 16]>,
    /// Subpixel offset in input pixels.
    pub jitter_pixels: [f32; 2],
    /// Why temporal continuity is unavailable.
    pub reset: HistoryReset,
    /// Exact-frame timing observations.
    pub timing: FrameTiming,
    pub(crate) products: ProductDescriptions,
}

impl FramePlan {
    /// Describes a product actually made by this accepted frame, when available.
    pub fn product(&self, kind: FrameProductKind) -> Option<FrameProduct> {
        match kind {
            FrameProductKind::SceneColor => self.products.color,
            FrameProductKind::Depth => self.products.depth,
            FrameProductKind::Id => self.products.id,
            FrameProductKind::Motion | FrameProductKind::Reactive | FrameProductKind::History => {
                None
            }
        }
    }
}

/// A named frame product with an optional producer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum FrameProductKind {
    /// The accepted output color attachment.
    SceneColor,
    /// Retained scene depth for a pass consumer.
    Depth,
    /// Packed visibility identifiers.
    Id,
    /// Motion vectors, when an active producer provides them.
    Motion,
    /// Reactive mask, when an active producer provides it.
    Reactive,
    /// Temporal history, when an active producer provides it.
    History,
}

/// Metadata for one verified product. It conveys no access to the allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct FrameProduct {
    /// Exact producer frame, including owner and device generation.
    pub frame: FrameId,
    /// Exact producer attempt.
    pub attempt: u64,
    /// Version of the producer's output.
    pub version: u64,
    /// Allocation identity when held by a stream lease.
    pub allocation: Option<AllocationId>,
    /// Physical allocation extent in pixels.
    pub extent: [u32; 2],
    /// Valid content rectangle in pixels, as x, y, width, height.
    pub content: [u32; 4],
    /// Actual format of the verified product.
    pub format: wgpu::TextureFormat,
    /// Texture aspect used by this product.
    pub aspect: wgpu::TextureAspect,
    /// Actual sample count of this product.
    pub samples: u32,
    /// Uses verified for the product during this recording.
    pub usage: wgpu::TextureUsages,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ProductDescriptions {
    color: Option<FrameProduct>,
    depth: Option<FrameProduct>,
    id: Option<FrameProduct>,
}

struct Product {
    view: wgpu::TextureView,
    desc: FrameProduct,
}

/// Borrowed frame scope. Only its verified products may be bound by the resolve pass.
pub(crate) struct FrameProducts<'a> {
    plan: &'a FramePlan,
    depth: Option<Product>,
    id: Option<Product>,
    color: Option<(ext::TextureViewRef<'a>, FrameProduct)>,
}

impl<'a> FrameProducts<'a> {
    pub(crate) fn new(plan: &'a FramePlan) -> Self {
        Self {
            plan,
            depth: None,
            id: None,
            color: None,
        }
    }

    pub(crate) fn insert(
        &mut self,
        kind: FrameProductKind,
        view: &wgpu::TextureView,
        lease: &ResidentLease,
        format: wgpu::TextureFormat,
        size: [u32; 2],
        usage: wgpu::TextureUsages,
    ) -> Result<(), SessionError> {
        use wgpu::{TextureAspect, TextureFormat, TextureUsages};

        let (slot, expected_format, aspects, view_aspect, texel_bytes) = match kind {
            FrameProductKind::Depth => (
                &mut self.depth,
                TextureFormat::Depth32Float,
                AspectMask::DEPTH,
                TextureAspect::DepthOnly,
                4,
            ),
            FrameProductKind::Id => (
                &mut self.id,
                TextureFormat::Rg32Uint,
                AspectMask::COLOR,
                TextureAspect::All,
                8,
            ),
            _ => return Err(SessionError::InvalidResource),
        };
        let id = lease.id();
        if id.owner != self.plan.frame.owner {
            return Err(SessionError::WrongOwner);
        }
        if id.device_generation != self.plan.frame.device_generation {
            return Err(SessionError::WrongDevice);
        }
        let attachment = TextureUsages::RENDER_ATTACHMENT;
        let sampled = TextureUsages::TEXTURE_BINDING;
        let legal = attachment | sampled | TextureUsages::COPY_SRC;
        let texture = lease
            .downcast_resource::<wgpu::Texture>()
            .ok_or(SessionError::InvalidResource)?;
        let descriptor = lease.descriptor();
        let physical_bytes = u64::from(size[0])
            .checked_mul(u64::from(size[1]))
            .and_then(|pixels| pixels.checked_mul(texel_bytes))
            .and_then(|bytes| bytes.checked_mul(u64::from(texture.sample_count())));

        let texture_size = texture.size();
        let [x, y, width, height] = self.plan.content;
        let valid_content = width > 0
            && height > 0
            && x.checked_add(width).is_some_and(|right| right <= size[0])
            && y.checked_add(height)
                .is_some_and(|bottom| bottom <= size[1]);
        let declared_usage = Usage::ATTACHMENT | Usage::SAMPLED;
        let used = if usage.contains(TextureUsages::COPY_SRC) {
            declared_usage | Usage::COPY_SRC
        } else {
            declared_usage
        };

        if slot.is_some()
            || format != expected_format
            || texture.format() != format
            || view.texture() != texture
            || texture.dimension() != wgpu::TextureDimension::D2
            || size != self.plan.allocation
            || !valid_content
            || [texture_size.width, texture_size.height] != size
            || texture_size.depth_or_array_layers != 1
            || texture.mip_level_count() != 1
            || texture.sample_count() != self.plan.samples
            || texture.usage() != usage
            || !usage.contains(attachment | sampled)
            || !legal.contains(usage)
            || descriptor.usages != used
            || physical_bytes != Some(descriptor.gpu_bytes)
            || descriptor.shape
                != (ResourceShape::Texture {
                    mips: 1,
                    layers: 1,
                    aspects,
                })
        {
            return Err(SessionError::InvalidResource);
        }

        // A raw TextureView exposes its texture but omits its subresource descriptor.
        // Build the verified full view here from the exact lease allocation.
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(format),
            dimension: Some(wgpu::TextureViewDimension::D2),
            usage: Some(usage),
            aspect: view_aspect,
            mip_level_count: Some(1),
            array_layer_count: Some(1),
            ..Default::default()
        });
        *slot = Some(Product {
            view,
            desc: FrameProduct {
                frame: self.plan.frame,
                attempt: self.plan.attempt,
                version: self.plan.output_id,
                allocation: Some(id),
                extent: size,
                content: self.plan.content,
                format,
                samples: texture.sample_count(),
                usage,
                aspect: view_aspect,
            },
        });
        Ok(())
    }

    pub(crate) fn require(
        &self,
        kind: FrameProductKind,
        usage: wgpu::TextureUsages,
    ) -> Result<&wgpu::TextureView, SessionError> {
        match kind {
            FrameProductKind::Depth => &self.depth,
            FrameProductKind::Id => &self.id,
            _ => return Err(SessionError::InvalidResource),
        }
        .as_ref()
        .filter(|product| !usage.is_empty() && product.desc.usage.contains(usage))
        .map(|product| &product.view)
        .ok_or(SessionError::InvalidResource)
    }

    pub(crate) fn borrow_color(&mut self, view: &'a wgpu::TextureView) -> Result<(), SessionError> {
        let desc = Self::describe_color(self.plan, view).ok_or(SessionError::InvalidResource)?;
        self.color = Some((
            ext::TextureViewRef::new(view, self.plan.frame.device_generation),
            desc,
        ));
        Ok(())
    }

    pub(crate) fn descriptions(&self) -> ProductDescriptions {
        ProductDescriptions {
            color: self.color.map(|(_, desc)| desc),
            depth: self.depth.as_ref().map(|product| product.desc),
            id: self.id.as_ref().map(|product| product.desc),
        }
    }

    pub(crate) fn forward(plan: &FramePlan, view: &wgpu::TextureView) -> ProductDescriptions {
        ProductDescriptions {
            color: Self::describe_color(plan, view),
            ..ProductDescriptions::default()
        }
    }

    fn describe_color(plan: &FramePlan, view: &wgpu::TextureView) -> Option<FrameProduct> {
        let texture = view.texture();
        let size = texture.size();
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
        if texture.format() != plan.format
            || texture.dimension() != wgpu::TextureDimension::D2
            || [size.width, size.height] != plan.output
            || size.depth_or_array_layers != 1
            || texture.mip_level_count() != 1
            || !texture.usage().contains(usage)
        {
            return None;
        }
        Some(FrameProduct {
            frame: plan.frame,
            attempt: plan.attempt,
            version: plan.output_id,
            allocation: None,
            extent: plan.output,
            content: [0, 0, size.width, size.height],
            format: texture.format(),
            samples: texture.sample_count(),
            usage,
            aspect: wgpu::TextureAspect::All,
        })
    }

    pub(crate) fn color_attachment(&self) -> Option<ext::TextureViewRef<'_>> {
        self.color.map(|(view, _)| view)
    }
}
