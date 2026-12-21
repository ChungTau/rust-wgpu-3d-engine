//! Opt-in renderer streaming, physical resource leases, and host completion receipts.
//!
//! A session has one renderer owner. The renderer retains opaque leases while building
//! commands. Only the host that attaches the session receives retirement authority.

mod buffers;
mod geometry;
mod pages;
mod receipts;
mod resources;
mod retirement;
mod textures;
mod visibility_proof;

// One bake uniform, two cluster inputs and two visibility inputs.
pub(crate) const MAX_TRANSIENT_UPLOADS: usize = 5;

pub use buffers::{BufferCandidate, BufferStatus, BufferTarget, PendingBuffer, ServiceReport};
#[cfg(test)]
pub(crate) use geometry::GeometryProposalState;
pub(crate) use geometry::{
    GEOMETRY_SLAB_PAGES, GeometryCandidate, GeometryIntent, GeometryProposalWitness, GeometrySlab,
    GeometrySlabPlan, GeometryTarget, PendingGeometry,
};
pub(crate) use pages::{PageClient, PagePair, TextureWait};
pub use receipts::{
    CompletionSource, CompletionToken, DeferredUploads, ExecutionLane, FrameId, FrameUses, PassId,
    Phase, Receipt, SubmittedFrame,
};
pub use resources::{
    Access, AllocationId, AspectMask, OwnerId, PendingResource, ResidentLease, ResourceDescriptor,
    ResourceRange, ResourceShape, ResourceUse, Usage,
};
pub(crate) use resources::{ClusterBufferCost, ClusterCost, TableCharge};

pub use retirement::{OrphanedRetirementStats, Retirement, RetirementDomain};
pub(crate) use textures::{PendingTexture, TextureCandidate, TextureIntent, TextureTarget};
pub(crate) use visibility_proof::PositionPin;

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Weak};

use super::{Budget, Consumer, Cost, LimitError, Reservation, StreamError};
use buffers::{Binding, BufferSlot};
use receipts::Timeline;

pub(crate) type GeometryRetirementObserver =
    dyn Fn(u64, &dyn Fn(&ResidentLease) -> bool) -> Option<u64> + Send + Sync;

static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);

/// CPU scheduling policy for paged geometry.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum GeometryScheduling {
    /// Keep up to four geometry pages in the request and ready window.
    #[default]
    Standard,
    /// Allow a wider window for adjacent, already wanted file-backed geometry.
    ///
    /// The window also depends on the hub's configured per-consumer and global
    /// capacity. Sparse geometry and sources without read-ahead support keep
    /// the standard window.
    DenseFile,
}

/// Limits on renderer-owned streaming tables. Byte and shared slot caps are separate ledgers.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct SessionLimits {
    /// Number of live logical buffer bindings.
    pub max_bindings: usize,
    /// Total live frames, including deferred and quarantined receipts across device generations.
    pub max_frames: usize,
    /// Passes in a frame. Supported range is 1 through 128.
    pub max_passes: usize,
    /// Resource references in a single frame.
    pub max_uses: usize,
    /// Independent completion tokens per receipt.
    pub max_completions: usize,
    /// Maximum size of one renderer-streamed storage buffer.
    pub max_buffer_bytes: u64,
}

impl Default for SessionLimits {
    fn default() -> Self {
        Self {
            max_bindings: 128,
            max_frames: 8,
            max_passes: 64,
            max_uses: 512,
            max_completions: 4,
            max_buffer_bytes: 16 << 20,
        }
    }
}

/// A rejected streaming operation. Existing valid residency survives a rejection.
#[derive(Debug)]
#[non_exhaustive]
pub enum SessionError {
    /// The scheduler rejected a request or delivered a source or payload error.
    Scheduler(StreamError),
    /// A budget rejected a reservation.
    Budget(LimitError),
    /// A single operation can never fit in the configured ledgers.
    TooLarge,
    /// A fixed-capacity session table is full.
    Capacity,
    /// Invalid limits or two handles to the same ledger.
    InvalidLimits,
    /// The session's host capability was already taken.
    HostAlreadyAttached,
    /// Work was requested before a trusted host attached the session.
    HostNotAttached,
    /// The backend lacks trustworthy native submission evidence for streaming.
    UnsupportedBackend,
    /// No active device or the supplied device generation is stale.
    WrongDevice,
    /// An allocation, receipt or pass belongs to a different owner.
    WrongOwner,
    /// A logical target was removed, replaced, or written after the request.
    StaleTarget,
    /// The pack entry is absent or is not a compatible whole-buffer payload.
    InvalidBufferPage,
    /// A resource description is empty or inconsistent.
    InvalidResource,
    /// The pass, range, access or usage does not match the allocation.
    InvalidUse,
    /// An overlapping read/write or write/write is missing a dependency.
    UnorderedUse,
    /// The receipt is not at the required stage of its lifetime.
    FrameState,
    /// Completion tokens are empty, duplicated or mismatched.
    InvalidCompletion,
    /// An identity or epoch cannot be advanced safely.
    IdentityExhausted,
}

impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Scheduler(error) => return fmt::Display::fmt(error, f),
            Self::Budget(error) => return fmt::Display::fmt(error, f),
            Self::TooLarge => "streaming operation exceeds configured ledgers",
            Self::Capacity => "streaming session table has reached its capacity",
            Self::InvalidLimits => "invalid session limits or aliased budgets",
            Self::HostAlreadyAttached => "streaming host authority has already been taken",
            Self::HostNotAttached => "streaming session requires a host",
            Self::UnsupportedBackend => "streaming requires trustworthy native submission evidence",
            Self::WrongDevice => "wrong or inactive streaming device generation",
            Self::WrongOwner => "resource belongs to another streaming owner",
            Self::StaleTarget => "streamed resource target is no longer current",
            Self::InvalidBufferPage => "incompatible streaming buffer page",
            Self::InvalidResource => "invalid streaming resource description",
            Self::InvalidUse => "invalid streaming resource use",
            Self::UnorderedUse => "overlapping resource use lacks a dependency",
            Self::FrameState => "unexpected streaming frame state",
            Self::InvalidCompletion => "invalid or mismatched GPU completion tokens",
            Self::IdentityExhausted => "streaming identity space exhausted",
        })
    }
}

impl std::error::Error for SessionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Scheduler(error) => Some(error),
            Self::Budget(error) => Some(error),
            _ => None,
        }
    }
}

impl From<StreamError> for SessionError {
    fn from(value: StreamError) -> Self {
        Self::Scheduler(value)
    }
}

impl From<LimitError> for SessionError {
    fn from(value: LimitError) -> Self {
        Self::Budget(value)
    }
}

#[derive(Clone)]
pub(crate) struct ClusterServiceWake(Weak<Timeline>);

impl ClusterServiceWake {
    pub(crate) fn notify(&self, generation: u64) {
        if let Some(timeline) = self.0.upgrade()
            && timeline.generation() == Some(generation)
        {
            timeline.notify_proposal_released();
        }
    }
}

struct DualReservation {
    global: Reservation,
    device: Reservation,
}

impl DualReservation {
    fn split(&mut self, cost: Cost) -> Result<Self, SessionError> {
        Ok(Self {
            global: self.global.split(cost)?,
            device: self.device.split(cost)?,
        })
    }
}

/// One shared staging charge spanning CPU upload storage and the backend receipt.
#[derive(Clone)]
pub(crate) struct StagingHold {
    _charge: Arc<DualReservation>,
    _payload_reservation: Option<Arc<Reservation>>,
}

impl StagingHold {
    /// Keeps the moved Vec charged on the upload guard's clone until flush or discard.
    pub(crate) fn with_payload_reservation(mut self, reservation: Reservation) -> Self {
        self._payload_reservation = Some(Arc::new(reservation));
        self
    }
}

/// Snapshot of renderer residency and its two accounting scopes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SessionStats {
    /// Usage of the authoritative consumer-global ledger.
    pub global: Cost,
    /// Usage of the current device ledger, possibly shared with other renderers.
    pub device: Cost,
    /// Current exact logical buffer bindings.
    pub bindings: usize,
    /// Ready pages awaiting renderer admission.
    pub ready_buffers: usize,
    /// Published renderer-local buffer residents.
    pub resident_buffers: usize,
    /// Logical bytes in published buffer residents, excluding separately retained mirrors.
    pub resident_bytes: u64,
    /// Frames that still own a slot.
    pub held_frames: usize,
    /// Frames whose flushed work has no positive submission proof.
    pub quarantined_frames: usize,
    /// Changes that can invalidate a streamed mirror or a material bind group.
    pub resident_epoch: u64,
}

/// Overlapping streaming ledger scopes and receipt counts for one session.
///
/// Global and device charges may refer to the same physical allocation. Read
/// the scopes independently. Each ledger is sampled under its own lock.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SessionAccounting {
    /// Global consumer ledger, possibly used by more than one session.
    pub global: super::LedgerAccounting,
    /// Current device ledger, possibly shared by renderers.
    pub device: super::LedgerAccounting,
    /// All local slots still held, including quarantined work.
    pub held_frames: usize,
    /// A subset of held frames that lack submission proof.
    pub quarantined_frames: usize,
}

/// One renderer's bounded CPU demand, physical allocation identity, and GPU lifetime state.
///
/// The session itself never sees a device API. Its leases keep opaque backend resources alive
/// after a renderer drops its mirrors or even the session itself.
pub struct StreamSession {
    consumer: Consumer,
    global: Budget,
    device: Budget,
    timeline: Arc<Timeline>,
    limits: SessionLimits,
    bindings: BTreeMap<BufferSlot, Binding>,
    buffer_cursor: Option<BufferSlot>,
    pages_first: bool,
    resident_epoch: u64,
    next_serial: u64,
    next_request: u64,
    recency: u64,
    host_attached: bool,
    geometry_slab_batching: bool,
    geometry_scheduling: GeometryScheduling,
    compact_scratch: resources::WeakResidentLease,
}

impl StreamSession {
    /// Creates a session with separate global and device accounting.
    pub fn new(
        consumer: Consumer,
        device_budget: Budget,
        limits: SessionLimits,
    ) -> Result<Self, SessionError> {
        let global = consumer.budget();
        if global.same_ledger(&device_budget)
            || limits.max_bindings == 0
            || limits.max_frames == 0
            || !(1..=128).contains(&limits.max_passes)
            || limits.max_uses == 0
            || limits.max_completions == 0
            || limits.max_buffer_bytes < 16
        {
            return Err(SessionError::InvalidLimits);
        }
        consumer.set_page_budget_wait(&device_budget, None)?;
        let owner = OwnerId::next(&NEXT_OWNER)?;
        let timeline = Arc::new(Timeline::new(owner, limits, consumer.service_notifier()));
        Ok(Self {
            consumer,
            global,
            device: device_budget,
            timeline,
            limits,
            bindings: BTreeMap::new(),
            buffer_cursor: None,
            pages_first: false,
            resident_epoch: 0,
            next_serial: 0,
            next_request: 0,
            recency: 0,
            host_attached: false,
            geometry_slab_batching: false,
            geometry_scheduling: GeometryScheduling::default(),
            compact_scratch: resources::WeakResidentLease::default(),
        })
    }

    /// Enables optional shared GPU backing for compatible paged geometry.
    ///
    /// Disabled by default. Set this before attaching the session to a host.
    /// This option persists across device replacement, where pages are loaded
    /// again under the new device's limits. Logical cuts, page identifiers and
    /// upload receipts remain page-local. Unsupported paths and insufficient
    /// budget can still use standalone pages.
    pub fn set_geometry_slab_batching(&mut self, enabled: bool) -> Result<(), SessionError> {
        if self.host_attached {
            return Err(SessionError::HostAlreadyAttached);
        }
        self.geometry_slab_batching = enabled;
        Ok(())
    }

    pub(crate) fn geometry_slab_batching(&self) -> bool {
        self.geometry_slab_batching
    }

    /// Selects the geometry scheduling policy before attaching this session.
    pub fn set_geometry_scheduling(
        &mut self,
        policy: GeometryScheduling,
    ) -> Result<(), SessionError> {
        if self.host_attached {
            return Err(SessionError::HostAlreadyAttached);
        }
        self.geometry_scheduling = policy;
        Ok(())
    }

    pub(crate) fn geometry_scheduling(&self) -> GeometryScheduling {
        self.geometry_scheduling
    }

    /// Claims this session's sole retirement capability at attachment.
    ///
    /// A host attaching an externally constructed session must call this itself and reject an
    /// already attached session. Keep the returned authority within host-owned state.
    pub fn attach_host(&mut self) -> Result<Retirement, SessionError> {
        self.attach_host_in(&RetirementDomain::new(self.global.clone()))
    }

    /// Claims a host authority in an application-owned recovery domain.
    ///
    /// The domain must have the same authoritative global ledger as the consumer.
    pub fn attach_host_in(
        &mut self,
        recovery: &RetirementDomain,
    ) -> Result<Retirement, SessionError> {
        if self.host_attached {
            return Err(SessionError::HostAlreadyAttached);
        }
        if !recovery.matches(&self.global) {
            return Err(SessionError::InvalidLimits);
        }
        let authority = Retirement::new(self.timeline.clone(), recovery.clone())?;
        self.host_attached = true;
        Ok(authority)
    }

    /// Physical owner identity, independent of the scheduler's consumer and logical scene IDs.
    pub fn owner(&self) -> OwnerId {
        self.timeline.owner
    }

    /// Selects the effective device generation; subsequent generations must increase.
    pub fn activate_device(&mut self, generation: u64) -> Result<(), SessionError> {
        if self.timeline.activate(generation)? {
            self.discard_visibility_proof();
            let _ = self.consumer.set_page_budget_wait(&self.device, None);
            let _ = self
                .consumer
                .set_texture_budget_wait(&self.device, None, None);
            self.retain_buffers(|_| false);
        }
        Ok(())
    }

    /// Selects a new generation and a fresh or shared device ledger.
    ///
    /// Earlier receipts continue charging their original device until the host retires them.
    pub fn replace_device(&mut self, generation: u64, budget: Budget) -> Result<(), SessionError> {
        if budget.same_ledger(&self.global) {
            return Err(SessionError::InvalidLimits);
        }
        if !self.timeline.activation_needed(generation)? {
            return if budget.same_ledger(&self.device) {
                Ok(())
            } else {
                Err(SessionError::WrongDevice)
            };
        }
        self.consumer.set_page_budget_wait(&budget, None)?;
        self.timeline.activate(generation)?;
        self.discard_visibility_proof();
        let _ = self.consumer.set_texture_budget_wait(&budget, None, None);
        self.device = budget;
        self.retain_buffers(|_| false);
        Ok(())
    }

    /// Returns the currently selected generation when it is still active.
    pub fn device_generation(&self) -> Option<u64> {
        self.timeline.generation()
    }

    /// Epoch of changes that require refreshed buffer mirrors and draw bindings.
    pub fn resident_epoch(&self) -> u64 {
        self.resident_epoch
    }

    /// Read-only observation used only after a geometry GPU budget shortfall.
    pub(crate) fn geometry_retirement_observer(
        &self,
        generation: u64,
    ) -> Box<GeometryRetirementObserver> {
        let timeline = self.timeline.clone();
        Box::new(move |through, pending| {
            timeline.held_geometry_upload(generation, through, pending)
        })
    }

    pub(crate) fn trim_optional_cpu(&self) {
        for budget in [&self.global, &self.device] {
            budget.reclaim_optional_cpu(Cost {
                cpu: budget.cap().cpu,
                ..Cost::default()
            });
        }
    }

    /// Current and peak ledger usage, including resources held for completion.
    pub fn accounting(&self) -> SessionAccounting {
        let (held_frames, quarantined_frames) = self.timeline.counts();
        SessionAccounting {
            global: self.global.accounting(),
            device: self.device.accounting(),
            held_frames,
            quarantined_frames,
        }
    }

    /// Current renderer and ledger totals.
    pub fn stats(&self) -> SessionStats {
        let (held_frames, quarantined_frames) = self.timeline.counts();
        let mut snapshot = SessionStats {
            global: self.global.used(),
            device: self.device.used(),
            bindings: self.bindings.len(),
            held_frames,
            quarantined_frames,
            resident_epoch: self.resident_epoch,
            ..SessionStats::default()
        };
        for binding in self.bindings.values() {
            snapshot.ready_buffers += usize::from(binding.is_ready());
            if let Some(resident) = binding.resident() {
                snapshot.resident_buffers += 1;
                snapshot.resident_bytes = snapshot.resident_bytes.saturating_add(resident.bytes());
            }
        }
        snapshot
    }

    /// Reserves one bounded receipt slot before recording any work.
    pub fn begin_frame(&mut self, generation: u64) -> Result<FrameUses, SessionError> {
        self.require_host()?;
        self.timeline.require_frame_capacity(generation)?;
        let charge = self.reserve(Cost {
            slots: 1,
            ..Cost::default()
        })?;
        let serial = self.serial()?;
        self.timeline.begin_frame(generation, serial, charge, true)
    }

    pub(crate) fn cluster_service_wake(&self) -> ClusterServiceWake {
        ClusterServiceWake(Arc::downgrade(&self.timeline))
    }

    fn require_host(&self) -> Result<(), SessionError> {
        if self.host_attached {
            Ok(())
        } else {
            Err(SessionError::HostNotAttached)
        }
    }

    fn serial(&mut self) -> Result<u64, SessionError> {
        increment(&mut self.next_serial)
    }

    fn reserve(&self, cost: Cost) -> Result<DualReservation, SessionError> {
        let reserved = self.reserve_without_wake(cost);
        if matches!(reserved, Err(SessionError::Budget(LimitError::Exceeded))) {
            let _ = self
                .consumer
                .wake_on_budget_available(cost, &self.device, cost);
        }
        reserved
    }

    fn reserve_without_wake(&self, cost: Cost) -> Result<DualReservation, SessionError> {
        if self.global.cap().checked_sub(cost).is_none()
            || self.device.cap().checked_sub(cost).is_none()
        {
            return Err(SessionError::TooLarge);
        }
        let global = self.global.reserve(cost)?;
        let device = self.device.reserve(cost)?;
        Ok(DualReservation { global, device })
    }

    fn bump_epoch(&mut self) {
        self.resident_epoch = self.resident_epoch.saturating_add(1);
    }
}

impl Drop for StreamSession {
    fn drop(&mut self) {
        self.discard_visibility_proof();
        self.timeline.close();
        self.retain_buffers(|_| false);
    }
}

fn increment(value: &mut u64) -> Result<u64, SessionError> {
    *value = value
        .checked_add(1)
        .ok_or(SessionError::IdentityExhausted)?;
    Ok(*value)
}
