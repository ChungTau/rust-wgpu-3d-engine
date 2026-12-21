//! Opt-in modes and limits for paged geometry culling and request feedback.

#[cfg(test)]
pub(crate) mod dispatch_audit;
pub(crate) mod feedback;

use std::fmt;

use engine_core::Aabb;
use wgpu::{DownlevelFlags, Features, TextureFormat, TextureFormatFeatures};

use crate::handle::{MeshHandle, NodeHandle, TextureHandle};
use crate::renderer::RenderSettings;

use super::ResourceKey;
use super::session::{AllocationId, FrameId, SessionError};

/// Selects the main color pass strategy for supported paged geometry.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum ClusterMode {
    /// Draw the existing resident pages directly.
    #[default]
    Direct,
    /// Draw the slots selected by the CPU reference culler.
    CpuOracle,
    /// Request compute culling and indexed indirect draws.
    Indirect,
    /// Use indexed indirect draws when available and above the slot threshold.
    Auto,
}

/// Selects the source of optional refinement hints.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum ClusterFeedback {
    /// Use existing CPU visibility and demand.
    #[default]
    Cpu,
    /// Request asynchronous GPU feedback from the desktop Engine.
    Desktop,
}

/// Configuration of the optional cluster path. Defaults to ordinary direct rendering.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ClusterOptions {
    mode: ClusterMode,
    feedback: ClusterFeedback,
    slab_compaction: bool,
    min_slots: u32,
    max_slots: u32,
    max_requests: u32,
    max_bytes: u64,
}

impl Default for ClusterOptions {
    fn default() -> Self {
        Self::new(ClusterMode::Direct)
    }
}

impl ClusterOptions {
    /// Creates options with CPU demand and conservative per-recording limits.
    pub const fn new(mode: ClusterMode) -> Self {
        Self {
            mode,
            feedback: ClusterFeedback::Cpu,
            slab_compaction: false,
            min_slots: 256,
            max_slots: 65_536,
            max_requests: 4_096,
            max_bytes: 16 << 20,
        }
    }

    /// Requests a feedback strategy. Host authority still governs its availability.
    pub const fn with_feedback(mut self, feedback: ClusterFeedback) -> Self {
        self.feedback = feedback;
        self
    }

    /// Enables a compact indirect path for compatible slab-backed geometry.
    ///
    /// The attached streaming session must also opt in to geometry slabs.
    pub const fn with_slab_compaction(mut self, enabled: bool) -> Self {
        self.slab_compaction = enabled;
        self
    }

    /// Whether compact indirect rendering was requested.
    pub const fn slab_compaction(self) -> bool {
        self.slab_compaction
    }

    /// Sets per-recording ceilings of at most 65,536 slots, 4,096 requests and
    /// 16 MiB of additional storage. Each ceiling must be nonzero.
    /// Device limits, host grants and the streaming ledgers may limit work further.
    pub fn with_limits(
        mut self,
        slots: u32,
        requests: u32,
        bytes: u64,
    ) -> Result<Self, SessionError> {
        let ceilings = Self::default();
        if !(1..=ceilings.max_slots).contains(&slots)
            || !(1..=ceilings.max_requests).contains(&requests)
            || !(1..=ceilings.max_bytes).contains(&bytes)
        {
            return Err(SessionError::InvalidLimits);
        }
        self.max_slots = slots;
        self.max_requests = requests;
        self.max_bytes = bytes;
        Ok(self)
    }

    /// Sets the minimum candidate slot count for Auto. A threshold above the
    /// slot ceiling leaves Auto on the direct path.
    pub const fn with_min_slots(mut self, slots: u32) -> Self {
        self.min_slots = slots;
        self
    }

    /// Requested draw mode.
    pub const fn mode(self) -> ClusterMode {
        self.mode
    }

    /// Requested source of refinement hints.
    pub const fn feedback(self) -> ClusterFeedback {
        self.feedback
    }

    /// Slot threshold for Auto.
    pub const fn min_slots(self) -> u32 {
        self.min_slots
    }

    /// Maximum candidate slots per recording.
    pub const fn max_slots(self) -> u32 {
        self.max_slots
    }

    /// Maximum distinct refinement requests represented per recording.
    pub const fn max_requests(self) -> u32 {
        self.max_requests
    }

    /// Maximum additional storage in bytes per recording.
    pub const fn max_bytes(self) -> u64 {
        self.max_bytes
    }
}

/// Capabilities of the device that will actually record cluster commands.
///
/// The snapshot keeps a private device identity for exact matching. It does
/// not request features or create pipelines.
#[derive(Clone, Debug)]
pub struct ClusterCapabilities {
    device: wgpu::Device,
    downlevel: DownlevelFlags,
    features: Features,
    limits: wgpu::Limits,
    visibility_id: TextureFormatFeatures,
    visibility_depth: TextureFormatFeatures,
}

impl ClusterCapabilities {
    /// Captures effective capabilities from the device and the adapter that created it.
    /// A caller with a mismatched adapter or stale device must recapture the snapshot.
    pub fn query(adapter: &wgpu::Adapter, device: &wgpu::Device) -> Self {
        let features = device.features();
        let adapters_match = adapter.get_info() == device.adapter_info();
        let downlevel = if adapters_match {
            adapter.get_downlevel_capabilities().flags
        } else {
            DownlevelFlags::empty()
        };
        let use_adapter = features.contains(Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
            || !downlevel.contains(DownlevelFlags::WEBGPU_TEXTURE_FORMAT_SUPPORT);
        let format_support = |format: TextureFormat| {
            if !adapters_match || !features.contains(format.required_features()) {
                TextureFormatFeatures {
                    allowed_usages: wgpu::TextureUsages::empty(),
                    flags: wgpu::TextureFormatFeatureFlags::empty(),
                }
            } else if use_adapter {
                adapter.get_texture_format_features(format)
            } else {
                format.guaranteed_format_features(features)
            }
        };
        Self {
            device: device.clone(),
            downlevel,
            features,
            limits: device.limits(),
            visibility_id: format_support(TextureFormat::Rg32Uint),
            visibility_depth: format_support(TextureFormat::Depth32Float),
        }
    }

    /// True only for the wgpu device used to capture this snapshot.
    pub fn matches_device(&self, device: &wgpu::Device) -> bool {
        self.device.eq(device)
    }

    /// Downlevel capabilities reported by the supplying adapter.
    pub const fn downlevel_flags(&self) -> DownlevelFlags {
        self.downlevel
    }

    /// Features enabled on the device.
    pub const fn features(&self) -> Features {
        self.features
    }

    /// Limits of the device as created.
    pub const fn limits(&self) -> &wgpu::Limits {
        &self.limits
    }

    /// Captured attachment support for the packed visibility ID and depth formats.
    pub fn format_features(&self, format: TextureFormat) -> Option<TextureFormatFeatures> {
        match format {
            TextureFormat::Rg32Uint => Some(self.visibility_id),
            TextureFormat::Depth32Float => Some(self.visibility_depth),
            _ => None,
        }
    }
}

/// Why an optional strategy declined work or used the ordinary fallback.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum ClusterReason {
    /// The requested strategy ran.
    #[default]
    None,
    /// The caller selected ordinary rendering or CPU demand.
    Disabled,
    /// The host does not permit asynchronous mapping.
    RestrictedHost,
    /// A live cooked streaming session is required.
    NoSession,
    /// A capability snapshot for the recording device is required.
    WrongDevice,
    /// The device lacks compute or indexed indirect execution.
    UnsupportedDevice,
    /// The current frame or batch has unsupported rendering semantics.
    IncompatibleFrame,
    /// There were no eligible batches.
    NoEligibleBatches,
    /// The candidate count is below the Auto threshold.
    BelowThreshold,
    /// A checked count, byte product or device limit rejected the input.
    Limit,
    /// An input changed or could not be verified for this recording.
    StaleInput,
    /// The allocation or upload budgets cannot absorb optional work.
    Budget,
    /// Remaining receipt capacity is reserved for ordinary work.
    ReceiptCapacity,
    /// The compute pipeline could not be created.
    PipelineUnavailable,
    /// All asynchronous feedback slots are occupied.
    FeedbackBusy,
    /// There is no new frontier to sample in this frame.
    NoFeedbackWork,
    /// The requested geometry has not settled on a fully resident cut.
    MissingGeometry,
}

/// Cluster work tied to an accepted presentation.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct ClusterStats {
    /// Exact frame identity including owner and device generation.
    pub frame: Option<FrameId>,
    /// Cut epoch used by the frame.
    pub cut_epoch: u64,
    /// Configured draw strategy.
    pub requested: ClusterMode,
    /// Strategy that actually produced the cluster batches.
    pub effective: ClusterMode,
    /// Why the requested draw strategy declined work.
    pub reason: ClusterReason,
    /// Configured feedback strategy.
    pub feedback_requested: ClusterFeedback,
    /// Strategy that actually supplied this frame's refinement hints.
    pub feedback_effective: ClusterFeedback,
    /// Why the requested feedback strategy declined work.
    pub feedback_reason: ClusterReason,
    /// Main-pass batches using the selected cluster strategy.
    pub cluster_batches: u32,
    /// Main-pass batches taking the ordinary direct path.
    pub direct_batches: u32,
    /// Distinct placements represented in the slot table.
    pub placements: u32,
    /// Distinct physical page reads referenced by the slot table.
    pub page_reads: u32,
    /// Renderable slots represented in the slot table.
    pub resident_slots: u32,
    /// Slots representing nondrawable requests.
    pub request_slots: u32,
    /// Submitted compute workgroups.
    pub workgroups: u32,
    /// Number of indexed argument records submitted.
    pub argument_records: u32,
    /// Actual indirect draw calls encoded.
    pub indirect_calls: u32,
    /// Why the slab-backed indirect path declined work.
    pub compact_reason: ClusterReason,
    /// Physical indirect calls emitted for compacted ranges.
    pub compact_calls: u32,
    /// Compute dispatch commands issued for compacted slabs.
    pub compact_dispatches: u32,
    /// The compact output reused an ordered same-device GPU allocation.
    pub compact_scratch_reused: bool,
    /// Charged GPU range descriptors for the compaction pass.
    pub compact_config_bytes: u64,
    /// Charged compact index scratch, including capacity for rejected slots.
    pub compact_index_bytes: u64,
    /// Charged GPU indirect arguments for compacted ranges.
    pub compact_argument_bytes: u64,
    /// Charged host-side range planning capacity during recording.
    pub compact_cpu_bytes: u64,
    /// Bytes occupied by the frozen argument records.
    pub argument_bytes: u64,
    /// Triangle upper bound before GPU culling.
    pub triangle_upper_bound: u64,
    /// Number of slots retained by the CPU reference strategy, when used.
    pub oracle_retained: Option<u32>,
    /// The exact immutable table was reused.
    pub table_cache_hit: bool,
    /// Table bytes built for this frame.
    pub table_bytes_built: u64,
    /// Table bytes staged for upload by this frame.
    pub table_bytes_uploaded: u64,
    /// Peak charged staging bytes for optional work.
    pub staging_high_water: u64,
    /// Charged immutable GPU table bytes still live.
    pub table_gpu_bytes: u64,
    /// Charged GPU argument and compute-output bytes still live.
    pub output_gpu_bytes: u64,
    /// Charged GPU readback buffer bytes still live.
    pub readback_gpu_bytes: u64,
    /// Actual GPU measurements, once an accepted observation is available.
    pub observation: Option<ClusterObservation>,
    /// Accumulated feedback lifecycle counters.
    pub feedback: ClusterFeedbackStats,
}

/// An asynchronous observation labelled with the frame that produced it.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct ClusterObservation {
    /// Originating submitted and accepted frame.
    pub frame: FrameId,
    /// Slots tested by the GPU, if collected.
    pub tested: Option<u32>,
    /// Slots retained by the GPU, if collected.
    pub retained: Option<u32>,
    /// Set request bits in the accepted report.
    pub request_bits: u32,
    /// Accepted frames between submission and map resolution.
    pub map_latency_frames: Option<u64>,
    /// Elapsed time between submission and map resolution.
    pub map_latency: Option<std::time::Duration>,
    /// Full cluster GPU cost, when measured.
    pub gpu_interval: Option<std::time::Duration>,
}

/// Bounded-value totals for desktop feedback and its ordinary stream requests.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct ClusterFeedbackStats {
    /// Readback copies submitted.
    pub copies: u64,
    /// Bytes copied to readback buffers.
    pub copy_bytes: u64,
    /// Samples skipped because the ring was full.
    pub busy: u64,
    /// Reports lost to failed submission or asynchronous mapping.
    pub failed: u64,
    /// Reports rejected for overflow or malformed contents.
    pub overflow: u64,
    /// Reports invalidated by discard, teardown or failed presentation.
    pub canceled: u64,
    /// Reports that no longer match the current drawing inputs.
    pub stale: u64,
    /// Hints accepted for the live request frontier.
    pub hints_accepted: u64,
    /// Actual reads dispatched with accepted GPU hint provenance.
    pub matching_reads: u64,
    /// Exact bytes requested by these reads.
    pub matching_read_bytes: u64,
    /// Page or mip parts delivered by these reads.
    pub delivered: u64,
    /// Delivered bytes from these reads.
    pub delivered_bytes: u64,
    /// Page or mip parts made resident by accepted publication.
    pub published: u64,
    /// Published source bytes from these reads.
    pub published_bytes: u64,
}

/// Identity of one placement in a scene and its generational node.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PlacementKey {
    scene: u64,
    node: NodeHandle,
    member: PlacementMember,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum PlacementMember {
    Keyed { id: u64, birth: u64 },
    Anonymous { ordinal: u32, population: u64 },
}

impl PlacementKey {
    pub(crate) const fn keyed(scene: u64, node: NodeHandle, id: u64, birth: u64) -> Self {
        Self {
            scene,
            node,
            member: PlacementMember::Keyed { id, birth },
        }
    }

    pub(crate) const fn anonymous(
        scene: u64,
        node: NodeHandle,
        ordinal: u32,
        population: u64,
    ) -> Self {
        Self {
            scene,
            node,
            member: PlacementMember::Anonymous {
                ordinal,
                population,
            },
        }
    }

    /// Scene that issued the placement.
    pub const fn scene_id(self) -> u64 {
        self.scene
    }

    /// Generational node handle of the placement.
    pub const fn node(self) -> NodeHandle {
        self.node
    }

    /// Caller-assigned identity for a keyed placement.
    pub const fn instance_id(self) -> Option<u64> {
        match self.member {
            PlacementMember::Keyed { id, .. } => Some(id),
            PlacementMember::Anonymous { .. } => None,
        }
    }
}

/// Why a keyed placement update was rejected before mutation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum PlacementError {
    /// The node is absent or its generation is stale.
    StaleNode,
    /// The same explicit instance ID occurred twice in the node.
    DuplicateId(u64),
    /// The number of instances exceeds a supported index range.
    TooManyInstances,
    /// Storage for the requested update was unavailable.
    Capacity,
    /// A placement identity or revision cannot advance without wrapping.
    IdentityExhausted,
}

impl fmt::Display for PlacementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::StaleNode => "placement node is stale or absent",
            Self::DuplicateId(id) => return write!(f, "duplicate placement instance ID {id}"),
            Self::TooManyInstances => "placement count exceeds supported indices",
            Self::Capacity => "placement identity storage is unavailable",
            Self::IdentityExhausted => "placement identity space exhausted",
        })
    }
}

impl std::error::Error for PlacementError {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct FeedbackPermit {
    pub(crate) slot: u8,
    pub(crate) generation: u64,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct FeedbackId {
    pub(crate) frame: FrameId,
    pub(crate) attempt: u64,
    pub(crate) slot: u8,
    pub(crate) generation: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct FrameStamp {
    pub(crate) frame: FrameId,
    pub(crate) attempt: u64,
    pub(crate) scene: u64,
    pub(crate) revision: u64,
    pub(crate) view: u32,
    pub(crate) view_generation: u64,
    pub(crate) cut: u64,
    pub(crate) binding_revision: u64,
    pub(crate) texture_revision: u64,
    pub(crate) extent: [u32; 2],
    pub(crate) format: TextureFormat,
    pub(crate) intermediate: Option<TextureFormat>,
    pub(crate) settings: RenderSettings,
    pub(crate) sample_count: u32,
    pub(crate) view_projection_bits: [u32; 16],
    pub(crate) population_revision: u64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct GeometryHint {
    pub(crate) mesh: MeshHandle,
    pub(crate) binding: u64,
    pub(crate) revision: u64,
    pub(crate) parent: u32,
    pub(crate) child: u32,
    pub(crate) key: ResourceKey,
    pub(crate) stored: u64,
    pub(crate) parent_bounds: Aabb,
    pub(crate) child_bounds: Aabb,
    pub(crate) error: f32,
    pub(crate) has_split_below: bool,
    pub(crate) prior_refine: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct MipHint {
    pub(crate) texture: TextureHandle,
    pub(crate) binding: u64,
    pub(crate) revision: u64,
    pub(crate) allocation: AllocationId,
    pub(crate) view_epoch: u64,
    pub(crate) source_base: u32,
    pub(crate) next_base: u32,
    pub(crate) dimensions: [u32; 2],
    pub(crate) key: ResourceKey,
    pub(crate) stored: u64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum TargetHint {
    Geometry(GeometryHint),
    Mip(MipHint),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct QualifiedHint<T> {
    pub(crate) target: T,
    pub(crate) bit: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DispatchOrigin {
    Cpu,
    Gpu(FeedbackId, u32),
}

#[cfg(test)]
mod tests;
