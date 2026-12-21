use super::AssetKey;
use crate::streaming::SourceId;

/// Current state of a metadata-backed mesh in this renderer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GeometryState {
    /// The installation does not have all required submitted roots.
    PendingRoots,
    /// A complete published cut is available.
    Resident,
    /// The previous complete cut is available while detail is requested.
    WaitingChildren,
    /// Capacity currently limits a pending install, its detail, or its visibility.
    Limited,
    /// A terminal error prevents publishing the affected geometry.
    Failed,
}

/// Bounded diagnostic for rejecting a geometry page or group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GeometryFailure {
    /// The immutable source registration is no longer available.
    SourceClosed,
    /// An indexed entry does not match its expected geometry payload.
    UnsupportedLayout,
    /// Authenticated metadata or sibling correspondence is invalid.
    InvalidMetadata,
    /// A page checksum did not match the source index.
    Checksum,
    /// The source could not deliver the page.
    ReadFailed,
    /// A page exceeds the maximum readable size.
    PageTooLarge,
    /// The minimum complete set exceeds a streaming budget.
    GroupBudget,
    /// The upload does not fit the configured renderer ceiling.
    UploadTooLarge,
    /// The device cannot construct a required allocation.
    DeviceCapacity,
    /// The current reads or a needed page write cannot fit the receipt.
    ReceiptCapacity,
    /// The logical mesh was changed or removed.
    Revoked,
}

/// Snapshot of geometry residency for one logical mesh.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct GeometryInfo {
    /// Source registration used by the install.
    pub source: SourceId,
    /// Asset identity and revision.
    pub asset: AssetKey,
    /// Mesh ordinal in the authored asset table.
    pub mesh: u32,
    /// State of this mesh's complete current cut.
    pub state: GeometryState,
    /// Epoch of the current cut.
    pub cut_epoch: u64,
    /// Resident parts, including ancestors and unused detail.
    pub resident_pages: u32,
    /// Parts in the current cut.
    pub active_pages: u32,
    /// Desired parts currently unavailable.
    pub missing_pages: u32,
    /// Triangles in the current cut per placement.
    pub triangles: u64,
    /// Largest observed refinement demand in an active view, in pixels.
    /// Flat authored splits use their projected footprint. Other branches
    /// use the projected positional error.
    pub projected_error_px: f32,
    /// Reason the renderer is retaining a fallback or suppressing the mesh.
    pub fallback: Option<GeometryFailure>,
}

/// Availability of the requested geometry scheduling policy.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum GeometrySchedulingStatus {
    /// The standard geometry window was requested.
    #[default]
    Standard,
    /// The wider window is available for coalescible geometry.
    DenseFile,
    /// Hub limits leave no capacity above the standard window.
    HubCapacity,
    /// Only the standard window could reserve its CPU bookkeeping.
    ControlBudget,
}

/// Monotonic geometry activity counters and current residency.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct GeometryStats {
    /// Availability of the requested CPU scheduling policy.
    pub scheduling_status: GeometrySchedulingStatus,
    /// Maximum pending and ready geometry pages allowed by this runtime.
    pub scheduling_window_limit: u32,
    /// Largest simultaneous pending and ready geometry workload observed.
    pub scheduling_peak_window: u32,
    /// Authenticated geometry-index bytes represented by installs.
    pub index_bytes: u64,
    /// Content parts requested from the shared worker.
    pub requested_pages: u64,
    /// Stored bytes requested, including rereads.
    pub requested_bytes: u64,
    /// Pending parts canceled before acceptance.
    pub canceled_pages: u64,
    /// Stored bytes of pending worker requests canceled before acceptance.
    pub canceled_request_bytes: u64,
    /// Parts retried after pressure or abandoned recording.
    pub retried_pages: u64,
    /// Stored bytes represented by pages returned to the retry queue.
    pub retried_request_bytes: u64,
    /// Verified content delivered, including shared and cached bytes.
    pub delivered_bytes: u64,
    /// Verified bytes attributed to fresh I/O.
    pub fresh_read_bytes: u64,
    /// Verified bytes delivered from shared or cached reads.
    pub cache_hit_bytes: u64,
    /// Delivered bytes whose request was no longer current.
    pub late_bytes: u64,
    /// Delivered bytes rejected by typed validation.
    pub rejected_bytes: u64,
    /// Upload candidates whose detached decode passed.
    pub candidate_pages: u64,
    /// Tight bytes of decoded upload candidates.
    pub candidate_bytes: u64,
    /// Pages accepted by the guarded upload queue.
    pub staged_pages: u64,
    /// Tight bytes accepted by the guarded upload queue.
    pub staged_bytes: u64,
    /// Pages flushed to the host queue.
    pub flushed_pages: u64,
    /// Tight bytes flushed to the host queue.
    pub flushed_bytes: u64,
    /// Pages with positive host submission evidence.
    pub submitted_pages: u64,
    /// Tight bytes with positive host submission evidence.
    pub submitted_bytes: u64,
    /// Pages admitted to published residency.
    pub published_pages: u64,
    /// Tight bytes admitted to published residency.
    pub published_bytes: u64,
    /// GPU backing bytes of resident pages, counting each shared slab once including cold slots.
    pub resident_gpu_bytes: u64,
    /// GPU backing bytes of pages in the cut, counting each shared slab once.
    pub active_gpu_bytes: u64,
    /// GPU backing bytes of pages pinned as roots or fallback ancestors.
    pub pinned_gpu_bytes: u64,
    /// Peak GPU backing bytes of resident pages.
    pub peak_resident_gpu_bytes: u64,
    /// High-water mark in the shared renderer retained CPU ledger.
    pub peak_retained_cpu_bytes: u64,
    /// Current desired parts missing from residency.
    pub missing_pages: u64,
    /// Root or replacement obligations subject to an admission limit.
    /// Counted once per installation or replacement parent.
    pub limited_groups: u64,
    /// Root or replacement obligations with a terminal error.
    /// Counted once per installation or replacement parent.
    pub failed_groups: u64,
    /// Complete cut switches accepted by positive draw submission.
    pub cut_switches: u64,
    /// Submitted main-color paged draw calls.
    pub main_draw_calls: u64,
    /// Submitted main-color paged triangles across all instances.
    pub main_triangles: u64,
    /// Submitted main-depth paged draw calls.
    pub depth_draw_calls: u64,
    /// Submitted main-depth paged triangles across all instances.
    pub depth_triangles: u64,
    /// Submitted directional-shadow paged draw calls.
    pub directional_shadow_draw_calls: u64,
    /// Submitted directional-shadow paged triangles across instances and layers.
    pub directional_shadow_triangles: u64,
    /// Submitted local-shadow paged draw calls.
    pub local_shadow_draw_calls: u64,
    /// Submitted local-shadow paged triangles across instances and layers.
    pub local_shadow_triangles: u64,
    /// Bounded hierarchy visits across placement sweeps.
    pub placement_node_visits: u64,
}
