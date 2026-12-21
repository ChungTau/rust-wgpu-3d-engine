use std::sync::Arc;

use crate::streaming::codec::NativeEncoding;
use crate::streaming::ktx2::{self, TextureVariantKey};
use crate::streaming::manifest::{AssetKey, TextureRole, VariantError};
use crate::streaming::session::AllocationId;
use crate::streaming::{Cost, SourceId, StreamError};

/// Outcome of an individual streamed texture attempt.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Rejection {
    /// Native contract, capability or candidate directory validation failed.
    Variant(Arc<VariantError>),
    /// The renderer's material cannot use this shader sampling contract.
    UnsupportedSampling,
    /// KTX2 prefix or mip identity verification failed.
    Container(Arc<ktx2::Error>),
    /// The asynchronous worker failed to read or authenticate a page.
    Page(StreamError),
    /// A permanent extent, byte, allocation or staging limit was exceeded.
    TooLarge(&'static str),
    /// Current CPU, GPU or staging availability delays the replacement.
    Budget,
    /// Current scheduler or frame capacity delays the replacement.
    Capacity,
    /// The proposal was recorded but did not have publication evidence yet.
    Deferred,
    /// A newer request superseded this proposal.
    Superseded,
    /// Backend validation rejected the prepared resource.
    UploadRejected,
    /// The backend rejected optional mip reuse and the complete upload will be retried.
    MipReuseUnavailable,
    /// All preferred and fallback encodings failed.
    NoUsableVariant,
}

/// Bounded evidence for the most recent refused candidate of a logical texture.
#[derive(Clone, Debug)]
pub struct TextureFailure {
    /// Exact variant, if a candidate was selected.
    pub variant: Option<TextureVariantKey>,
    /// Source mip, when the failure concerns a specific level.
    pub level: Option<u32>,
    /// Typed reason for this refusal.
    pub reason: Rejection,
}

/// Current logical residency and acquisition status.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum TextureState {
    /// Ordinary Scene placeholder, with no requested work.
    Placeholder,
    /// Waiting for or validating a prefix or a mip.
    Reading,
    /// Complete CPU chain awaiting frame admission or publication.
    Ready,
    /// A submitted physical image is the effective selection.
    Resident,
    /// The current request is permanently refused in this generation.
    Failed,
    /// A cold texture was trimmed and waits for new demand.
    Suspended,
}

/// Resident image identity established by a publication receipt.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResidentImage {
    /// Validated native encoding and shader sampling requirements.
    pub encoding: NativeEncoding,
    /// Exact GPU format.
    pub format: wgpu::TextureFormat,
    /// Selected variant key.
    pub variant: TextureVariantKey,
    /// Full dimensions of the selected variant before choosing a base.
    pub variant_dimensions: [u32; 2],
    /// Dimensions of the active GPU allocation.
    pub extent: [u32; 2],
    /// First source level in the active physical allocation.
    pub source_base: u32,
    /// Last source level in the active physical allocation.
    pub last_level: u32,
    /// Actual number of resident mips.
    pub mip_count: u32,
    /// Logical view identity for this selection.
    pub view_epoch: u64,
    /// Physical allocation owned by the active device generation.
    pub allocation: AllocationId,
    /// Submitted main-color use of this same allocation was acknowledged.
    pub visible_use: bool,
}

/// Read-only logical texture status, including the last positively published image.
#[derive(Clone, Debug)]
pub struct ResidentInfo {
    /// Immutable registered content source.
    pub source: SourceId,
    /// Asset identity inside the pack.
    pub asset: AssetKey,
    /// Index in the asset manifest.
    pub logical_index: u32,
    /// Authored channel semantics.
    pub role: TextureRole,
    /// Original source dimensions.
    pub original_dimensions: [u32; 2],
    /// Target dimensions selected offline.
    pub target_dimensions: [u32; 2],
    /// Renderer-local binding identity.
    pub binding_epoch: u64,
    /// Effective renderer device generation.
    pub device_generation: u64,
    /// Desired source base from explicit demand or the available view observations.
    pub requested_base: Option<u32>,
    /// Current request status independent of any previous resident.
    pub state: TextureState,
    /// Effective published image, if any.
    pub image: Option<ResidentImage>,
    /// Selected raw fallback after an earlier candidate failed.
    pub fallback: bool,
    /// Last recorded rejection. A failed replacement can coexist with a resident.
    pub last_failure: Option<TextureFailure>,
}

/// Bounded cumulative counters and current residency for a renderer.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TextureStats {
    /// Requested optional features.
    pub wanted: wgpu::Features,
    /// Adapter features offered.
    pub offered: wgpu::Features,
    /// Features enabled on this device.
    pub enabled: wgpu::Features,
    /// This generation's texture dimension limit.
    pub max_texture_dimension_2d: u32,
    /// Effective host service ceiling for page bodies.
    pub max_page_bytes: u64,
    /// Effective permanent tight upload ceiling.
    pub max_upload_bytes: u64,
    /// Per-runtime CPU storage cap.
    pub max_retained_bytes: u64,
    /// Fresh successfully verified reads attributed to this consumer.
    pub fresh_mip_bytes: u64,
    /// Verified mip bytes delivered by the worker, including cache hits.
    pub delivered_mip_bytes: u64,
    /// Delivered mip bytes shared or cached rather than attributed as fresh I/O.
    pub shared_mip_bytes: u64,
    /// Bytes copied into detached mip owners.
    pub captured_mip_bytes: u64,
    /// Requested native compressed promotion policy.
    pub mip_reuse: super::MipReuse,
    /// Optional copy attempts retried as complete uploads after backend rejection.
    pub mip_reuse_retries: u64,
    /// Tight bytes of compressed suffixes submitted as GPU copies.
    pub copied_mip_bytes: u64,
    /// Local mip bytes borrowed from existing complete chains.
    pub reused_mip_bytes: u64,
    /// Delivered authenticated prefix and manifest bytes.
    pub metadata_bytes: u64,
    /// Delivered authenticated geometry bytes.
    pub geometry_bytes: u64,
    /// Delivered bytes ignored because their request identity was stale.
    pub discarded_late_bytes: u64,
    /// Actual bytes staged in the trusted upload path.
    pub staged_bytes: u64,
    /// Actual tight bytes flushed in a trusted queue section.
    pub flushed_bytes: u64,
    /// Actual tight bytes associated with trusted submission.
    pub submitted_bytes: u64,
    /// Bytes of newly published complete textures.
    pub published_bytes: u64,
    /// Physical images acknowledged by a main-color submission for the first time.
    pub newly_visible_images: u64,
    /// Tight GPU bytes in current renderer texture selections.
    pub resident_gpu_bytes: u64,
    /// Tight GPU bytes in pinned lower-resolution alternatives.
    pub retained_tail_gpu_bytes: u64,
    /// Current detached and installed CPU charges in this runtime's retention ledger.
    pub retained_cpu_bytes: u64,
    /// Current shared ledger charges, including other consumers.
    pub global_used: Cost,
    /// Peak shared ledger charges.
    pub global_peak: Cost,
    /// Current device charges, including staging and in-flight records.
    pub device_used: Cost,
    /// Peak device ledger charges.
    pub device_peak: Cost,
    /// Number of detected candidate, transfer or upload faults.
    pub faults: u64,
    /// Base or resource selections that have changed.
    pub selection_revision: u64,
}
