use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use crate::streaming::budget::lock;

use super::geometry::GeometryProposals;
use super::visibility_proof::VisibilityProof;
use super::{
    Access, AllocationId, AspectMask, BufferCandidate, BufferTarget, DualReservation,
    GeometryCandidate, GeometryIntent, OwnerId, PendingBuffer, PendingGeometry, PendingResource,
    PendingTexture, ResidentLease, ResourceRange, ResourceUse, RetirementDomain, SessionError,
    SessionLimits, StagingHold, TextureCandidate, TextureIntent, TextureTarget, Usage, increment,
};

/// Identifies a FIFO execution lane within one renderer and device generation.
///
/// Reuse a lane only when the host guarantees submissions on it are ordered by the backend.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ExecutionLane(u32);

impl ExecutionLane {
    /// The host-owned wgpu FIFO lane.
    pub const WGPU: Self = Self(0);

    /// A separate, host-assigned execution lane. Nonzero IDs are available for native lanes.
    pub const fn new(id: u32) -> Self {
        Self(id)
    }
}

/// Describes what a pass does with its actual allocation references.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Phase {
    /// A CPU-staged upload that can be deferred before it reaches the device.
    Upload,
    /// A raster depth pass.
    Depth,
    /// A raster draw pass.
    Draw,
    /// A compute pass.
    Compute,
    /// Device-side copy operations.
    Copy,
    /// Copy or mapping lifetime for host readback.
    Readback,
    /// Work that consumes the final display product.
    Present,
    /// Work recorded by a trusted native backend.
    Native,
}

/// Lifetime identity of one renderer frame, regardless of the backend's submission numbering.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct FrameId {
    /// Renderer that declared the physical work.
    pub owner: OwnerId,
    /// Effective device generation.
    pub device_generation: u64,
    /// Monotonic serial within the renderer owner.
    pub serial: u64,
}

impl FrameId {
    /// Wraps the actual observed backend marker in the exact frame identity.
    pub fn completion(self, source: CompletionSource, value: u64) -> CompletionToken {
        CompletionToken {
            frame: self,
            source,
            value,
        }
    }
}

/// Names the host observer that supplies a frame completion.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CompletionSource(u32);

impl CompletionSource {
    /// The host's wgpu completion observer.
    pub const WGPU: Self = Self(0);
    /// A native Metal completion observer.
    pub const METAL: Self = Self(1);

    /// Creates another host-defined completion namespace.
    pub const fn new(id: u32) -> Self {
        Self(id)
    }
}

/// Exact completion key for a particular host observer and submission.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CompletionToken {
    /// Frame identity, including renderer owner and device generation.
    pub frame: FrameId,
    /// Observer responsible for this completion.
    pub source: CompletionSource,
    /// Observer-defined exact submitted value.
    pub value: u64,
}

/// A pass registered in one recording incarnation of a frame.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PassId {
    frame: FrameId,
    incarnation: u64,
    index: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum State {
    Recording,
    Sealed,
    Deferred,
    Flushed,
    Submitted,
    Quarantined,
}

impl State {
    fn may_have_device_work(self) -> bool {
        matches!(self, Self::Flushed | Self::Submitted | Self::Quarantined)
    }
}

#[derive(Clone, Copy)]
struct Pass {
    phase: Phase,
    lane: ExecutionLane,
    ancestors: u128,
}

struct RecordedUse {
    pass: usize,
    lease: ResidentLease,
    usage: ResourceUse,
    staged: bool,
    visible: bool,
    _staging: Option<StagingHold>,
}

enum StagedCandidate {
    Buffer(BufferCandidate),
    Texture(TextureCandidate),
    Geometry(GeometryCandidate),
}

impl StagedCandidate {
    fn already_recorded(&self, frame: &FrameRecord) -> bool {
        match self {
            Self::Buffer(candidate) => frame.candidates.iter().any(|prior| {
                prior.target() == candidate.target() && prior.epoch() == candidate.epoch()
            }),
            Self::Texture(candidate) => {
                frame.has_texture_candidate(candidate.intent().target(), candidate.intent().epoch())
            }
            Self::Geometry(candidate) => frame
                .geometry
                .staged
                .iter()
                .any(|prior| prior.same_page(candidate.intent())),
        }
    }

    fn require_current(&self) -> Result<(), SessionError> {
        let current = match self {
            Self::Buffer(_) => true,
            Self::Texture(candidate) => candidate.intent().current(),
            Self::Geometry(candidate) => candidate.intent().current(),
        };
        if current {
            Ok(())
        } else {
            Err(SessionError::StaleTarget)
        }
    }
}

struct Staged {
    reservation: Option<StagingHold>,
    candidate: Option<StagedCandidate>,
}

#[derive(Default)]
struct MixedDraws {
    sampled: Vec<Arc<TextureIntent>>,
    buffers: Vec<(BufferTarget, AllocationId)>,
}

struct GeometryDraw {
    intent: Arc<GeometryIntent>,
    allocation: AllocationId,
    color: bool,
}

#[derive(Default)]
struct FrameGeometry {
    staged: Vec<GeometryCandidate>,
    draws: Vec<GeometryDraw>,
    cut_epoch: Option<u64>,
    paint: Option<GeometryPaint>,
}

impl FrameGeometry {
    fn require_current_staged(&self) -> Result<(), SessionError> {
        if self.staged.iter().all(|page| page.intent().current()) {
            Ok(())
        } else {
            Err(SessionError::StaleTarget)
        }
    }

    fn require_current_draws(&self) -> Result<(), SessionError> {
        if self.draws.iter().all(|draw| draw.intent.current()) {
            Ok(())
        } else {
            Err(SessionError::StaleTarget)
        }
    }

    fn take_submission(&mut self, timeline: &Arc<Timeline>) -> Option<Box<SubmittedGeometry>> {
        if self.staged.is_empty() && self.draws.is_empty() && self.paint.is_none() {
            return None;
        }
        for page in &self.staged {
            page.note_submitted();
        }
        Some(Box::new(SubmittedGeometry {
            timeline: Arc::downgrade(timeline),
            candidates: std::mem::take(&mut self.staged),
            draws: std::mem::take(&mut self.draws),
            cut_epoch: self.cut_epoch.take(),
            paint: self.paint.take(),
        }))
    }
}

struct FrameRecord {
    state: State,
    incarnation: u64,
    passes: Vec<Pass>,
    uses: Vec<RecordedUse>,
    // Exclusive end of the last write or read-write in uses.
    write_prefix_len: usize,
    candidates: Vec<BufferCandidate>,
    textures: Vec<TextureCandidate>,
    geometry: FrameGeometry,
    mixed_draws: Option<Box<MixedDraws>>,
    outstanding: Vec<CompletionToken>,
    deferred_passes: usize,
    _slot: DualReservation,
}

impl FrameRecord {
    fn check_capacity(
        &self,
        limits: &SessionLimits,
        passes: usize,
        uses: usize,
    ) -> Result<(), SessionError> {
        if passes > limits.max_passes.saturating_sub(self.passes.len())
            || uses > limits.max_uses.saturating_sub(self.uses.len())
        {
            return Err(SessionError::Capacity);
        }
        Ok(())
    }

    fn push_use(&mut self, usage: RecordedUse) {
        let can_write = usage.usage.access != Access::Read;
        self.uses.push(usage);
        if can_write {
            self.write_prefix_len = self.uses.len();
        }
    }

    fn transition(&mut self, from: State, to: State) -> Result<(), SessionError> {
        if self.state != from {
            return Err(SessionError::FrameState);
        }
        self.state = to;
        Ok(())
    }

    fn has_texture_candidate(&self, target: TextureTarget, epoch: u64) -> bool {
        self.textures.iter().any(|candidate| {
            candidate.intent().target() == target && candidate.intent().epoch() == epoch
        })
    }

    fn require_current_textures(&self) -> Result<(), SessionError> {
        if self
            .textures
            .iter()
            .any(|candidate| !candidate.intent().current())
        {
            return Err(SessionError::StaleTarget);
        }
        Ok(())
    }

    fn submission_textures(&self, timeline: &Arc<Timeline>) -> Option<Box<SubmittedTextures>> {
        let mut visible = Vec::new();
        for usage in self.uses.iter().filter(|usage| usage.visible) {
            let allocation = usage.lease.id();
            if !visible.contains(&allocation) {
                visible.push(allocation);
            }
        }
        let buffer_draws = self
            .mixed_draws
            .as_ref()
            .map_or(&[][..], |draws| draws.buffers.as_slice());
        if self.textures.is_empty() && visible.is_empty() && buffer_draws.is_empty() {
            return None;
        }
        Some(Box::new(SubmittedTextures {
            timeline: Arc::downgrade(timeline),
            candidates: self.textures.clone(),
            visible,
            buffer_draws: buffer_draws.to_vec(),
        }))
    }

    fn discard_commands(&mut self) -> Vec<RecordedUse> {
        self.mixed_draws = None;
        self.geometry.draws.clear();
        self.geometry.cut_epoch = None;
        self.geometry.paint = None;
        let retained = self
            .uses
            .iter()
            .filter(|usage| usage.staged)
            .fold(0, |set, usage| set | pass_bit(usage.pass));
        let remap = |index| (retained & (pass_bit(index) - 1)).count_ones() as usize;
        let (kept, dropped): (Vec<_>, Vec<_>) = std::mem::take(&mut self.uses)
            .into_iter()
            .partition(|usage| usage.staged);
        self.uses = kept;
        self.write_prefix_len = self
            .uses
            .iter()
            .rposition(|usage| usage.usage.access != Access::Read)
            .map_or(0, |index| index + 1);
        for usage in &mut self.uses {
            usage.pass = remap(usage.pass);
        }
        self.passes = std::mem::take(&mut self.passes)
            .into_iter()
            .enumerate()
            .filter_map(|(index, mut pass)| {
                if retained & pass_bit(index) == 0 {
                    return None;
                }
                let mut ancestors = pass.ancestors & retained;
                let mut compressed = 0;
                while ancestors != 0 {
                    let ancestor = ancestors.trailing_zeros() as usize;
                    compressed |= pass_bit(remap(ancestor));
                    ancestors &= !pass_bit(ancestor);
                }
                pass.ancestors = compressed;
                Some(pass)
            })
            .collect();
        self.deferred_passes = self.passes.len();
        dropped
    }
}

fn pass_bit(index: usize) -> u128 {
    1_u128 << index
}

#[derive(Default)]
struct TimelineState {
    generation: Option<(u64, bool)>,
    frames: BTreeMap<FrameId, FrameRecord>,
    host_alive: bool,
    frame_wait: bool,
    orphan_recovery: Option<RetirementDomain>,
}

impl TimelineState {
    fn require_generation(&self, generation: u64) -> Result<(), SessionError> {
        if !self.host_alive {
            return Err(SessionError::HostNotAttached);
        }
        if self.generation == Some((generation, true)) {
            Ok(())
        } else {
            Err(SessionError::WrongDevice)
        }
    }

    fn activation_needed(&self, generation: u64) -> Result<bool, SessionError> {
        match self.generation {
            Some((old, true)) if old == generation => Ok(false),
            Some((old, _)) if old >= generation => Err(SessionError::WrongDevice),
            _ => Ok(true),
        }
    }

    fn require_frame_capacity(
        &mut self,
        limit: usize,
        wake_when_available: bool,
    ) -> Result<(), SessionError> {
        if self.frames.len() < limit {
            return Ok(());
        }
        self.frame_wait |= wake_when_available;
        Err(SessionError::Capacity)
    }

    fn has_candidate(&self, target: BufferTarget, epoch: u64) -> bool {
        self.frames.values().any(|record| {
            record
                .candidates
                .iter()
                .any(|candidate| candidate.target() == target && candidate.epoch() == epoch)
        })
    }

    fn has_texture_candidate(&self, intent: &TextureIntent) -> bool {
        self.frames
            .values()
            .any(|record| record.has_texture_candidate(intent.target(), intent.epoch()))
    }

    fn recording(&mut self, id: FrameId) -> Result<&mut FrameRecord, SessionError> {
        self.require_generation(id.device_generation)?;
        let record = self.frames.get_mut(&id).ok_or(SessionError::FrameState)?;
        if record.state != State::Recording {
            return Err(SessionError::FrameState);
        }
        Ok(record)
    }
}

pub(super) struct Timeline {
    pub(super) owner: OwnerId,
    pub(super) geometry_proposals: GeometryProposals,
    pub(super) visibility_proof: VisibilityProof,
    limits: SessionLimits,
    notify_service: Box<dyn Fn() + Send + Sync>,
    state: Mutex<TimelineState>,
}

impl Timeline {
    pub(super) fn new(
        owner: OwnerId,
        limits: SessionLimits,
        notify_service: impl Fn() + Send + Sync + 'static,
    ) -> Self {
        Self {
            owner,
            geometry_proposals: GeometryProposals::default(),
            visibility_proof: VisibilityProof::default(),
            limits,
            notify_service: Box::new(notify_service),
            state: Mutex::new(TimelineState::default()),
        }
    }

    pub(super) fn attach_host(&self) -> Result<(), SessionError> {
        let mut state = lock(&self.state);
        if state.host_alive {
            return Err(SessionError::HostAlreadyAttached);
        }
        state.host_alive = true;
        Ok(())
    }

    pub(super) fn orphan(&self, recovery: RetirementDomain) -> bool {
        let mut state = lock(&self.state);
        state.host_alive = false;
        state.frame_wait = false;
        let outstanding = state
            .frames
            .values()
            .any(|record| record.state.may_have_device_work());
        if outstanding {
            // Keep the charged archive alive even if every application-root recovery
            // handle is prematurely lost. Genuine evidence through a surviving domain
            // clone breaks this anchor after its final outstanding frame retires.
            state.orphan_recovery = Some(recovery);
        }
        drop(state);
        self.cancel_visibility_proof(None);
        outstanding
    }

    pub(super) fn clear_orphan_anchor(&self) {
        let removed = lock(&self.state).orphan_recovery.take();
        drop(removed);
    }

    pub(super) fn pending_count(&self) -> usize {
        lock(&self.state)
            .frames
            .values()
            .filter(|record| record.state.may_have_device_work())
            .count()
    }

    pub(super) fn has_in_flight(&self) -> bool {
        lock(&self.state)
            .frames
            .values()
            .any(|record| record.state == State::Submitted)
    }

    pub(super) fn has_in_flight_for(&self, generation: u64) -> bool {
        lock(&self.state).frames.iter().any(|(id, record)| {
            id.device_generation == generation && record.state == State::Submitted
        })
    }

    pub(super) fn activation_needed(&self, generation: u64) -> Result<bool, SessionError> {
        lock(&self.state).activation_needed(generation)
    }

    pub(super) fn activate(&self, generation: u64) -> Result<bool, SessionError> {
        let mut state = lock(&self.state);
        if !state.activation_needed(generation)? {
            return Ok(false);
        }
        state.generation = Some((generation, true));
        state.frame_wait = false;
        Ok(true)
    }

    pub(super) fn close(&self) {
        let mut state = lock(&self.state);
        if let Some((generation, _)) = state.generation {
            state.generation = Some((generation, false));
        }
        state.frame_wait = false;
    }

    pub(super) fn generation(&self) -> Option<u64> {
        let state = lock(&self.state);
        let (generation, live) = state.generation?;
        (live && state.host_alive).then_some(generation)
    }

    pub(super) fn require_generation(&self, generation: u64) -> Result<(), SessionError> {
        lock(&self.state).require_generation(generation)
    }

    pub(super) fn require_frame_capacity(&self, generation: u64) -> Result<(), SessionError> {
        let mut state = lock(&self.state);
        state.require_generation(generation)?;
        state.require_frame_capacity(self.limits.max_frames, true)
    }

    pub(super) fn buffer_frame_available(&self, target: BufferTarget, epoch: u64) -> bool {
        let mut state = lock(&self.state);
        state.require_generation(target.device_generation).is_ok()
            && !state.has_candidate(target, epoch)
            && state
                .require_frame_capacity(self.limits.max_frames, true)
                .is_ok()
    }

    pub(super) fn texture_opportunity(
        &self,
        generation: u64,
        intent: Option<&TextureIntent>,
        arm_frame_wait: bool,
    ) -> (bool, bool) {
        let mut state = lock(&self.state);
        let pinned =
            intent.is_some_and(|intent| intent.pinned() || state.has_texture_candidate(intent));
        let available = state.require_generation(generation).is_ok()
            && state
                .require_frame_capacity(self.limits.max_frames, arm_frame_wait && !pinned)
                .is_ok();
        (available, pinned)
    }

    pub(super) fn notify_proposal_released(&self) {
        (self.notify_service)();
    }

    pub(super) fn texture_recording_available(
        &self,
        intent: &TextureIntent,
    ) -> Result<bool, SessionError> {
        let state = lock(&self.state);
        let generation = intent.target().device_generation;
        state.require_generation(generation)?;
        if !intent.current() {
            return Err(SessionError::StaleTarget);
        }
        if intent.pinned() || state.has_texture_candidate(intent) {
            return Ok(false);
        }
        if !state.frames.iter().any(|(id, frame)| {
            id.device_generation == generation && frame.state == State::Recording
        }) {
            return Err(SessionError::FrameState);
        }
        Ok(true)
    }

    pub(super) fn geometry_recording_available(&self, generation: u64) -> Result<(), SessionError> {
        let state = lock(&self.state);
        state.require_generation(generation)?;
        if state.frames.iter().any(|(id, frame)| {
            id.device_generation == generation && frame.state == State::Recording
        }) {
            Ok(())
        } else {
            Err(SessionError::FrameState)
        }
    }

    pub(super) fn counts(&self) -> (usize, usize) {
        let state = lock(&self.state);
        let quarantined = state
            .frames
            .values()
            .filter(|record| matches!(record.state, State::Flushed | State::Quarantined))
            .count();
        (state.frames.len(), quarantined)
    }

    pub(super) fn begin_frame(
        self: &Arc<Self>,
        generation: u64,
        serial: u64,
        slot: DualReservation,
        wake_when_available: bool,
    ) -> Result<FrameUses, SessionError> {
        let id = FrameId {
            owner: self.owner,
            device_generation: generation,
            serial,
        };
        let mut state = lock(&self.state);
        state.require_generation(generation)?;
        state.require_frame_capacity(self.limits.max_frames, wake_when_available)?;
        state.frames.insert(
            id,
            FrameRecord {
                state: State::Recording,
                incarnation: 0,
                passes: Vec::new(),
                uses: Vec::new(),
                write_prefix_len: 0,
                candidates: Vec::new(),
                textures: Vec::new(),
                geometry: FrameGeometry::default(),
                mixed_draws: None,
                outstanding: Vec::new(),
                deferred_passes: 0,
                _slot: slot,
            },
        );
        Ok(FrameUses(FrameRef {
            id,
            timeline: self.clone(),
        }))
    }

    pub(super) fn has_candidate(&self, target: BufferTarget, epoch: u64) -> bool {
        lock(&self.state).has_candidate(target, epoch)
    }

    /// Newest still-held geometry upload in the checked generation and cohort.
    pub(super) fn held_geometry_upload(
        &self,
        generation: u64,
        through: u64,
        pending: &dyn Fn(&ResidentLease) -> bool,
    ) -> Option<u64> {
        let state = lock(&self.state);
        let end = FrameId {
            owner: self.owner,
            device_generation: generation,
            serial: through,
        };
        let start = FrameId { serial: 0, ..end };
        state
            .frames
            .range(start..=end)
            .rev()
            .find_map(|(id, record)| {
                (record.state.may_have_device_work()
                    && record.uses[..record.write_prefix_len].iter().any(|usage| {
                        usage.staged
                            && usage.lease.key().key.kind
                                == crate::streaming::manifest::GEOMETRY_KIND
                            && pending(&usage.lease)
                    }))
                .then_some(id.serial)
            })
    }

    pub(super) fn is_referenced(&self, allocation: AllocationId) -> bool {
        lock(&self.state).frames.values().any(|record| {
            record
                .uses
                .iter()
                .any(|access| access.lease.id() == allocation)
        })
    }

    pub(super) fn reusable_wgpu_buffer(&self, allocation: AllocationId) -> bool {
        let state = lock(&self.state);
        state.frames.values().all(|record| {
            record
                .uses
                .iter()
                .filter(|access| access.lease.id() == allocation)
                .all(|access| {
                    record.state == State::Submitted
                        && record.passes[access.pass].lane == ExecutionLane::WGPU
                })
        })
    }

    fn add_pass(
        &self,
        id: FrameId,
        phase: Phase,
        lane: ExecutionLane,
        after: &[PassId],
    ) -> Result<PassId, SessionError> {
        let mut state = lock(&self.state);
        let record = state.recording(id)?;
        if record.passes.len() >= self.limits.max_passes || after.len() > record.passes.len() {
            return Err(SessionError::Capacity);
        }
        let mut ancestors = 0;
        for dependency in after {
            let parent = checked_pass(id, record, *dependency)?;
            ancestors |= parent.ancestors | pass_bit(dependency.index);
        }
        let index = record.passes.len();
        record.passes.push(Pass {
            phase,
            lane,
            ancestors,
        });
        Ok(PassId {
            frame: id,
            incarnation: record.incarnation,
            index,
        })
    }

    fn record(
        &self,
        id: FrameId,
        lease: ResidentLease,
        pass: PassId,
        usage: ResourceUse,
        staged: Option<Staged>,
    ) -> Result<(), SessionError> {
        let allocation = lease.id();
        if allocation.owner != id.owner {
            return Err(SessionError::WrongOwner);
        }
        if allocation.device_generation != id.device_generation {
            return Err(SessionError::WrongDevice);
        }
        if !usage.valid(&lease) {
            return Err(SessionError::InvalidUse);
        }
        let mut state = lock(&self.state);
        state.require_generation(id.device_generation)?;
        let record = state.frames.get(&id).ok_or(SessionError::FrameState)?;
        if record.state != State::Recording {
            return Err(SessionError::FrameState);
        }
        let pass_details = checked_pass(id, record, pass)?;
        if (pass_details.phase == Phase::Upload) != staged.is_some() {
            return Err(SessionError::InvalidUse);
        }
        if usage.access == Access::Read
            && record.uses.iter().any(|prior| {
                prior.pass == pass.index && prior.lease.id() == allocation && prior.usage == usage
            })
        {
            return Ok(());
        }
        if record.uses.len() >= self.limits.max_uses {
            return Err(SessionError::Capacity);
        }
        if let Some(candidate) = staged.as_ref().and_then(|staged| staged.candidate.as_ref()) {
            candidate.require_current()?;
            if state
                .frames
                .values()
                .any(|frame| candidate.already_recorded(frame))
            {
                return Err(SessionError::FrameState);
            }
        }
        check_order(&state, id, pass, pass_details, allocation, usage)?;
        let record = state.recording(id)?;
        let is_staged = staged.is_some();
        let (staging, candidate) = staged
            .map(|staged| (staged.reservation, staged.candidate))
            .unwrap_or_default();
        record.push_use(RecordedUse {
            pass: pass.index,
            lease,
            usage,
            staged: is_staged,
            visible: false,
            _staging: staging,
        });
        match candidate {
            Some(StagedCandidate::Buffer(candidate)) => record.candidates.push(candidate),
            Some(StagedCandidate::Texture(candidate)) => record.textures.push(candidate),
            Some(StagedCandidate::Geometry(candidate)) => record.geometry.staged.push(candidate),
            None => {}
        }
        Ok(())
    }

    pub(super) fn complete(&self, token: CompletionToken) -> bool {
        let mut state = lock(&self.state);
        let Some(frame) = state.frames.get_mut(&token.frame) else {
            return false;
        };
        if frame.state != State::Submitted {
            return false;
        }
        let Some(index) = frame
            .outstanding
            .iter()
            .position(|pending| *pending == token)
        else {
            return false;
        };
        frame.outstanding.swap_remove(index);
        if !frame.outstanding.is_empty() {
            return false;
        }
        let removed = state.frames.remove(&token.frame);
        let completed = removed.is_some();
        let retry_textures = removed
            .as_ref()
            .is_some_and(|frame| !frame.textures.is_empty());
        self.release_frames(state, removed, retry_textures);
        completed
    }

    pub(super) fn retire_device(&self, generation: u64) -> usize {
        let mut state = lock(&self.state);
        if state.generation == Some((generation, true)) {
            state.generation = Some((generation, false));
            state.frame_wait = false;
        }
        let ids: Vec<_> = state
            .frames
            .iter()
            .filter(|(id, record)| {
                id.device_generation == generation && record.state.may_have_device_work()
            })
            .map(|(id, _)| *id)
            .collect();
        let removed: Vec<_> = ids
            .iter()
            .filter_map(|id| state.frames.remove(id))
            .collect();
        let count = removed.len();
        let retry_textures = removed.iter().any(|frame| !frame.textures.is_empty());
        self.release_frames(state, removed, retry_textures);
        self.cancel_visibility_proof(Some(generation));
        count
    }

    fn release_frames<T>(
        &self,
        mut state: MutexGuard<'_, TimelineState>,
        removed: T,
        retry_textures: bool,
    ) {
        let available = state.frames.len() < self.limits.max_frames;
        let frame_wait = available && std::mem::take(&mut state.frame_wait);
        let wake = state.host_alive
            && state.generation.is_some_and(|(_, active)| active)
            && (frame_wait || retry_textures);
        drop(state);
        drop(removed);
        if wake {
            (self.notify_service)();
        }
    }

    fn abandon(&self, id: FrameId) -> bool {
        let mut state = lock(&self.state);
        let Some(record) = state.frames.get_mut(&id) else {
            return false;
        };
        if record.state.may_have_device_work() {
            if record.state == State::Flushed {
                record.state = State::Quarantined;
                // Uncertain writes still charge the physical allocations and staging.
                // This receipt can no longer deliver positive publication evidence.
                let abandoned = std::mem::take(&mut record.geometry.staged);
                drop(state);
                drop(abandoned);
            }
            return false;
        }
        let removed = state.frames.remove(&id);
        let discarded = removed.is_some();
        let retry_textures = removed
            .as_ref()
            .is_some_and(|frame| !frame.textures.is_empty());
        self.release_frames(state, removed, retry_textures);
        discarded
    }
}

fn check_order(
    state: &TimelineState,
    id: FrameId,
    pass: PassId,
    pass_details: &Pass,
    allocation: AllocationId,
    usage: ResourceUse,
) -> Result<(), SessionError> {
    for (other_id, other) in &state.frames {
        let scan_len = if usage.access == Access::Read {
            other.write_prefix_len
        } else {
            other.uses.len()
        };
        for prior in &other.uses[..scan_len] {
            #[cfg(test)]
            order_tests::count_comparison();
            if prior.lease.id() != allocation || !usage.conflicts(prior.usage) {
                continue;
            }
            let ordered = if *other_id == id {
                pass_details.ancestors & pass_bit(prior.pass) != 0
                    || other.passes[prior.pass].ancestors & pass_bit(pass.index) != 0
            } else {
                other.state == State::Submitted
                    && other.passes[prior.pass].lane == pass_details.lane
            };
            if !ordered {
                return Err(SessionError::UnorderedUse);
            }
        }
    }
    Ok(())
}

fn checked_pass(id: FrameId, record: &FrameRecord, pass: PassId) -> Result<&Pass, SessionError> {
    if pass.frame.owner != id.owner {
        return Err(SessionError::WrongOwner);
    }
    if pass.frame.device_generation != id.device_generation {
        return Err(SessionError::WrongDevice);
    }
    if pass.frame != id || pass.incarnation != record.incarnation {
        return Err(SessionError::InvalidUse);
    }
    record
        .passes
        .get(pass.index)
        .ok_or(SessionError::InvalidUse)
}

struct FrameRef {
    id: FrameId,
    timeline: Arc<Timeline>,
}

impl Drop for FrameRef {
    fn drop(&mut self) {
        self.timeline.abandon(self.id);
    }
}

/// The mutable recording for a single frame. Drop discards unsubmitted references.
#[must_use]
pub struct FrameUses(FrameRef);

impl FrameUses {
    /// Id assigned at the start of the frame.
    pub fn id(&self) -> FrameId {
        self.0.id
    }

    /// Exact recording incarnation, including after reopening deferred uploads.
    pub(crate) fn attempt(&self) -> Result<u64, SessionError> {
        let mut state = lock(&self.0.timeline.state);
        state.recording(self.0.id).map(|frame| frame.incarnation)
    }

    /// Checks all additional passes and ranges before an optional bake records any.
    pub(crate) fn check_capacity(&self, passes: usize, uses: usize) -> Result<(), SessionError> {
        let mut state = lock(&self.0.timeline.state);
        let frame = state.recording(self.0.id)?;
        frame.check_capacity(&self.0.timeline.limits, passes, uses)
    }

    /// Checks the pass budget and reserves the first geometry pass's receipt entries.
    pub(crate) fn prepare_geometry_reads(
        &mut self,
        other_uses: usize,
        geometry_draws: usize,
    ) -> Result<(), SessionError> {
        // Each geometry draw contributes one vertex use and one index use.
        let uses = other_uses.saturating_add(geometry_draws.saturating_mul(2));
        let mut state = lock(&self.0.timeline.state);
        let frame = state.recording(self.0.id)?;
        frame.check_capacity(&self.0.timeline.limits, 1, uses)?;
        // Let later passes grow geometrically. Reserving each small addition
        // exactly would repeatedly copy the receipt in a many-shadow frame.
        if !frame.geometry.draws.is_empty() {
            return Ok(());
        }
        frame
            .uses
            .try_reserve_exact(uses)
            .map_err(|_| SessionError::Capacity)?;
        frame
            .geometry
            .draws
            .try_reserve_exact(geometry_draws)
            .map_err(|_| SessionError::Capacity)
    }

    pub(crate) fn fits_empty(&self, passes: usize, uses: usize) -> bool {
        let limits = &self.0.timeline.limits;
        passes <= limits.max_passes && uses <= limits.max_uses
    }

    /// Registers a real pass and its already recorded dependencies.
    ///
    /// The trusted encoder must implement each listed dependency. Across execution lanes
    /// that includes the backend synchronization associated with the dependency.
    pub fn add_pass(
        &mut self,
        phase: Phase,
        lane: ExecutionLane,
        after: &[PassId],
    ) -> Result<PassId, SessionError> {
        self.0.timeline.add_pass(self.0.id, phase, lane, after)
    }

    /// Adds the actual referenced range to the lifetime receipt.
    pub fn record_use(
        &mut self,
        pass: PassId,
        lease: &ResidentLease,
        usage: ResourceUse,
    ) -> Result<(), SessionError> {
        self.0
            .timeline
            .record(self.0.id, lease.clone(), pass, usage, None)
    }

    /// Registers a staged generic upload and its opaque physical allocation.
    ///
    /// The upload range is the actual range the host will flush. Multiple ranges may be
    /// declared as one only when they form the complete stated range.
    pub fn stage_resource<T: Send + Sync + 'static>(
        &mut self,
        pass: PassId,
        pending: PendingResource,
        resource: T,
        range: super::ResourceRange,
    ) -> Result<ResidentLease, SessionError> {
        let (lease, staging) = pending.retain(resource);
        self.0.timeline.record(
            self.0.id,
            lease.clone(),
            pass,
            ResourceUse {
                range,
                usage: Usage::COPY_DST,
                access: Access::Write,
            },
            Some(Staged {
                reservation: staging,
                candidate: None,
            }),
        )?;
        Ok(lease)
    }

    /// Registers a prepared whole-buffer replacement immediately before staging its backend write.
    pub fn stage_buffer<T: Send + Sync + 'static>(
        &mut self,
        pass: PassId,
        pending: PendingBuffer,
        resource: T,
    ) -> Result<BufferCandidate, SessionError> {
        let (candidate, staging) = pending.retain(resource)?;
        self.0.timeline.record(
            self.0.id,
            candidate.lease().clone(),
            pass,
            ResourceUse::buffer(0, candidate.target().size, Usage::COPY_DST, Access::Write),
            Some(Staged {
                reservation: Some(staging),
                candidate: Some(StagedCandidate::Buffer(candidate.clone())),
            }),
        )?;
        Ok(candidate)
    }

    /// Registers the whole physical mip chain in the existing upload pass.
    pub(crate) fn stage_texture<T: Send + Sync + 'static>(
        &mut self,
        pass: PassId,
        pending: PendingTexture,
        resource: T,
    ) -> Result<TextureCandidate, SessionError> {
        let (candidate, staging) = pending.retain(resource)?;
        self.0.timeline.record(
            self.0.id,
            candidate.lease().clone(),
            pass,
            ResourceUse {
                range: candidate.intent().range(),
                usage: Usage::COPY_DST,
                access: Access::Write,
            },
            Some(Staged {
                reservation: Some(staging),
                candidate: Some(StagedCandidate::Texture(candidate.clone())),
            }),
        )?;
        Ok(candidate)
    }

    /// Pins the complete source suffix alongside the destination's deferred upload.
    /// The backend re-records the copy into each attempt's actual command stream.
    pub(crate) fn stage_texture_copy_source(
        &mut self,
        pass: PassId,
        lease: &ResidentLease,
        source_mips: u32,
    ) -> Result<(), SessionError> {
        self.0.timeline.record(
            self.0.id,
            lease.clone(),
            pass,
            ResourceUse {
                range: ResourceRange::Texture {
                    base_mip: 0,
                    mip_count: source_mips,
                    base_layer: 0,
                    layer_count: 1,
                    aspects: AspectMask::COLOR,
                },
                usage: Usage::COPY_SRC,
                access: Access::Read,
            },
            Some(Staged {
                reservation: None,
                candidate: None,
            }),
        )
    }

    pub(crate) fn texture_candidate(
        &self,
        intent: &Arc<TextureIntent>,
    ) -> Option<TextureCandidate> {
        if !intent.current() {
            return None;
        }
        let mut state = lock(&self.0.timeline.state);
        state
            .recording(self.0.id)
            .ok()?
            .textures
            .iter()
            .find(|candidate| Arc::ptr_eq(candidate.intent(), intent))
            .cloned()
    }

    /// Register the immutable logical page before moving its payload to the backend guard.
    /// A slab lease addresses that page's vertex and index subranges as a disjoint virtual
    /// buffer. The lease pins both physical ranges together for the full receipt lifetime.
    pub(crate) fn stage_geometry<T: Send + Sync + 'static>(
        &mut self,
        pass: PassId,
        pending: PendingGeometry,
        resource: T,
    ) -> Result<GeometryCandidate, SessionError> {
        let (candidate, staging) = pending.retain(resource)?;
        let staged = candidate.staged_reference();
        self.0.timeline.record(
            self.0.id,
            candidate.lease().clone(),
            pass,
            ResourceUse::buffer(
                0,
                candidate.intent().bytes(),
                Usage::COPY_DST,
                Access::Write,
            ),
            Some(Staged {
                reservation: Some(staging),
                candidate: Some(StagedCandidate::Geometry(candidate)),
            }),
        )?;
        Ok(staged)
    }

    pub(crate) fn geometry_candidate(
        &self,
        intent: &Arc<GeometryIntent>,
    ) -> Option<GeometryCandidate> {
        if !intent.current() {
            return None;
        }
        let mut state = lock(&self.0.timeline.state);
        state
            .recording(self.0.id)
            .ok()?
            .geometry
            .staged
            .iter()
            .find(|candidate| Arc::ptr_eq(candidate.intent(), intent))
            .map(GeometryCandidate::staged_reference)
    }

    /// Record both byte ranges atomically, with separate evidence for every real draw pass.
    pub(crate) fn record_geometry(
        &mut self,
        pass: PassId,
        candidate: &GeometryCandidate,
        vertices: Range<u32>,
        indices: Range<u32>,
        color: bool,
    ) -> Result<(), SessionError> {
        self.record_geometry_reads(pass, candidate, color, || {
            candidate.intent().reads(vertices, indices)
        })
    }

    /// Pins a published page and records only its logical index subrange.
    /// The page lease retains the matching ranges in the shared physical slab.
    pub(crate) fn record_slab_index_storage(
        &mut self,
        pass: PassId,
        candidate: &GeometryCandidate,
    ) -> Result<(), SessionError> {
        if candidate.slab().is_none() {
            return Err(SessionError::InvalidUse);
        }
        candidate.require_published()?;
        let (_, vertex_bytes, index_count) = candidate.intent().layout();
        self.record_use(
            pass,
            candidate.lease(),
            ResourceUse::buffer(
                vertex_bytes,
                u64::from(index_count) * 4,
                Usage::STORAGE,
                Access::Read,
            ),
        )
    }

    /// Records the actual complete storage range sampled by visibility resolve.
    pub(crate) fn record_geometry_storage(
        &mut self,
        pass: PassId,
        candidate: &GeometryCandidate,
        color: bool,
    ) -> Result<(), SessionError> {
        if candidate.slab().is_some() {
            return Err(SessionError::InvalidUse);
        }
        self.record_geometry_reads(pass, candidate, color, || {
            Ok([ResourceUse::buffer(
                0,
                candidate.lease().bytes(),
                Usage::STORAGE,
                Access::Read,
            )])
        })
    }

    fn record_geometry_reads<const N: usize>(
        &mut self,
        pass: PassId,
        candidate: &GeometryCandidate,
        color: bool,
        reads: impl FnOnce() -> Result<[ResourceUse; N], SessionError>,
    ) -> Result<(), SessionError> {
        let id = self.0.id;
        let lease = candidate.lease();
        let allocation = lease.id();
        if allocation.owner != id.owner {
            return Err(SessionError::WrongOwner);
        }
        if allocation.device_generation != id.device_generation {
            return Err(SessionError::WrongDevice);
        }
        candidate.require_published()?;
        let reads = reads()?;

        let mut state = lock(&self.0.timeline.state);
        let frame = state.recording(id)?;
        let details = *checked_pass(id, frame, pass)?;
        match details.phase {
            Phase::Draw => {}
            Phase::Depth if !color => {}
            _ => return Err(SessionError::InvalidUse),
        }
        if self
            .0
            .timeline
            .limits
            .max_uses
            .saturating_sub(frame.uses.len())
            < reads.len()
        {
            return Err(SessionError::Capacity);
        }
        for usage in reads {
            if !usage.valid(lease) {
                return Err(SessionError::InvalidUse);
            }
            check_order(&state, id, pass, &details, allocation, usage)?;
        }
        let frame = state.recording(id)?;
        for usage in reads {
            frame.push_use(RecordedUse {
                pass: pass.index,
                lease: lease.clone(),
                usage,
                staged: false,
                visible: false,
                _staging: None,
            });
        }
        frame.geometry.draws.push(GeometryDraw {
            intent: candidate.intent().clone(),
            allocation,
            color,
        });
        Ok(())
    }

    /// Associates the cut actually emitted by this frame with its geometry draws.
    pub(crate) fn record_geometry_cut(&mut self, epoch: u64) -> Result<(), SessionError> {
        let mut state = lock(&self.0.timeline.state);
        let geometry = &mut state.recording(self.0.id)?.geometry;
        if epoch == 0 || geometry.draws.is_empty() {
            return Err(SessionError::InvalidUse);
        }
        if geometry.cut_epoch.is_some_and(|cut| cut != epoch) {
            return Err(SessionError::StaleTarget);
        }
        geometry.cut_epoch = Some(epoch);
        Ok(())
    }

    pub(crate) fn record_geometry_paint(
        &mut self,
        scene: u64,
        revision: u64,
        epoch: u64,
        work: [[u64; 2]; 4],
    ) -> Result<(), SessionError> {
        let mut state = lock(&self.0.timeline.state);
        let geometry = &mut state.recording(self.0.id)?.geometry;
        if epoch == 0
            || geometry.paint.is_some()
            || geometry.cut_epoch.is_some_and(|cut| cut != epoch)
            || geometry.draws.is_empty() != work.iter().all(|counts| counts[0] == 0)
        {
            return Err(SessionError::InvalidUse);
        }
        geometry.paint = Some(GeometryPaint {
            scene,
            revision,
            epoch,
            work,
        });
        Ok(())
    }

    pub(crate) fn has_geometry_paint(&self) -> bool {
        let mut state = lock(&self.0.timeline.state);
        state
            .recording(self.0.id)
            .is_ok_and(|frame| frame.geometry.paint.is_some())
    }

    /// Acknowledges an actual sampled use in a main-color draw, for subsequent publication.
    pub(crate) fn mark_visible(
        &mut self,
        pass: PassId,
        lease: &ResidentLease,
    ) -> Result<(), SessionError> {
        let id = self.0.id;
        if lease.id().owner != id.owner {
            return Err(SessionError::WrongOwner);
        }
        if lease.id().device_generation != id.device_generation {
            return Err(SessionError::WrongDevice);
        }
        let mut state = lock(&self.0.timeline.state);
        let frame = state.recording(id)?;
        if checked_pass(id, frame, pass)?.phase != Phase::Draw {
            return Err(SessionError::InvalidUse);
        }
        let usage = frame
            .uses
            .iter_mut()
            .find(|usage| {
                usage.pass == pass.index
                    && usage.lease.id() == lease.id()
                    && usage.usage.usage == Usage::SAMPLED
                    && usage.usage.access == Access::Read
            })
            .ok_or(SessionError::InvalidUse)?;
        usage.visible = true;
        Ok(())
    }

    /// Guards a recorded cooked sampling read through the point of queue admission.
    pub(crate) fn guard_texture_read(
        &mut self,
        pass: PassId,
        lease: &ResidentLease,
        intent: &Arc<TextureIntent>,
    ) -> Result<(), SessionError> {
        let id = self.0.id;
        if !intent.current() || intent.encoding().validate_native().is_err() {
            return Err(SessionError::StaleTarget);
        }
        if lease.key() != intent.key()
            || lease.revision() != intent.target().logical_revision
            || lease.id().device_generation != intent.target().device_generation
        {
            return Err(SessionError::InvalidResource);
        }
        let mut state = lock(&self.0.timeline.state);
        let frame = state.recording(id)?;
        checked_pass(id, frame, pass)?;
        if !frame.uses.iter().any(|usage| {
            usage.pass == pass.index
                && usage.lease.id() == lease.id()
                && usage.usage.usage == Usage::SAMPLED
                && usage.usage.access == Access::Read
        }) {
            return Err(SessionError::InvalidUse);
        }
        let draws = frame.mixed_draws.get_or_insert_with(Default::default);
        if !draws.sampled.iter().any(|guard| Arc::ptr_eq(guard, intent)) {
            draws.sampled.push(intent.clone());
        }
        Ok(())
    }

    /// Records accepted-use evidence for the opt-in mixed resource eviction order.
    pub(crate) fn mark_buffer_draw(
        &mut self,
        pass: PassId,
        target: BufferTarget,
        lease: &ResidentLease,
    ) -> Result<(), SessionError> {
        let id = self.0.id;
        if lease.revision() != target.logical_revision
            || lease.id().device_generation != target.device_generation
        {
            return Err(SessionError::InvalidResource);
        }
        let mut state = lock(&self.0.timeline.state);
        let frame = state.recording(id)?;
        if !matches!(
            checked_pass(id, frame, pass)?.phase,
            Phase::Draw | Phase::Depth
        ) || !frame.uses.iter().any(|usage| {
            usage.pass == pass.index
                && usage.lease.id() == lease.id()
                && usage.usage.usage == Usage::STORAGE
                && usage.usage.access == Access::Read
        }) {
            return Err(SessionError::InvalidUse);
        }
        let draws = frame.mixed_draws.get_or_insert_with(Default::default);
        let drawn = (target, lease.id());
        if !draws.buffers.contains(&drawn) {
            draws.buffers.push(drawn);
        }
        Ok(())
    }

    /// Returns an exact staged candidate that is still current, including one from deferred writes.
    pub fn buffer_candidate(&self, target: BufferTarget) -> Option<BufferCandidate> {
        let state = lock(&self.0.timeline.state);
        state.require_generation(target.device_generation).ok()?;
        state
            .frames
            .get(&self.0.id)?
            .candidates
            .iter()
            .find(|candidate| candidate.target() == target && candidate.is_current())
            .cloned()
    }

    /// Reissued pass IDs of writes that were deferred into this recording.
    pub fn deferred_passes(&self) -> Vec<PassId> {
        let state = lock(&self.0.timeline.state);
        let Some(record) = state.frames.get(&self.0.id) else {
            return Vec::new();
        };
        (0..record.deferred_passes)
            .map(|index| PassId {
                frame: self.0.id,
                incarnation: record.incarnation,
                index,
            })
            .collect()
    }

    /// Closes the frame for further encoding, before any writes are flushed.
    pub fn seal(self) -> Result<Receipt, SessionError> {
        let mut state = lock(&self.0.timeline.state);
        state
            .recording(self.0.id)?
            .transition(State::Recording, State::Sealed)?;
        drop(state);
        Ok(Receipt(self.0))
    }
}

/// A sealed frame awaiting admission by the trusted host.
#[must_use]
pub struct Receipt(FrameRef);

impl Receipt {
    /// Exact frame identity for creating backend completion tokens.
    pub fn id(&self) -> FrameId {
        self.0.id
    }

    /// Discards unflushed work after the host discards its staged backend writes.
    ///
    /// If writes were already flushed, this leaves them quarantined.
    pub fn discard(self) -> bool {
        self.0.timeline.abandon(self.0.id)
    }

    /// Keeps precisely the staged upload operations and drops the unexecuted command references.
    ///
    /// The host must defer the very same staged writes in its backend upload storage.
    pub fn defer(self) -> Result<DeferredUploads, SessionError> {
        self.defer_many(&[])
    }

    /// Removes the bounded transient staged generic allocations before compacting passes.
    pub(crate) fn defer_many(
        self,
        abandoned: &[AllocationId],
    ) -> Result<DeferredUploads, SessionError> {
        if abandoned.len() > super::MAX_TRANSIENT_UPLOADS {
            return Err(SessionError::InvalidResource);
        }
        let mut state = lock(&self.0.timeline.state);
        state.require_generation(self.0.id.device_generation)?;
        let frame = state
            .frames
            .get_mut(&self.0.id)
            .ok_or(SessionError::FrameState)?;
        frame.require_current_textures()?;
        frame.geometry.require_current_staged()?;
        for (index, &allocation) in abandoned.iter().enumerate() {
            if abandoned[..index].contains(&allocation)
                || !frame
                    .uses
                    .iter()
                    .any(|usage| usage.staged && usage.lease.id() == allocation)
                || frame
                    .candidates
                    .iter()
                    .any(|candidate| candidate.lease().id() == allocation)
                || frame
                    .textures
                    .iter()
                    .any(|candidate| candidate.lease().id() == allocation)
                || frame
                    .geometry
                    .staged
                    .iter()
                    .any(|candidate| candidate.lease().id() == allocation)
            {
                return Err(SessionError::InvalidResource);
            }
        }
        frame.transition(State::Sealed, State::Deferred)?;
        for usage in &mut frame.uses {
            if abandoned.contains(&usage.lease.id()) {
                usage.staged = false;
            }
        }
        let dropped = frame.discard_commands();
        drop(state);
        drop(dropped);
        Ok(DeferredUploads(self.0))
    }

    /// Marks the point of no return immediately before the host actually flushes writes or submits.
    ///
    /// From this point onwards a missing submission or a dropped receipt leaves charged
    /// quarantine. Call only after host admission has succeeded.
    pub fn mark_flushed(&mut self) -> Result<(), SessionError> {
        let mut state = lock(&self.0.timeline.state);
        state.require_generation(self.0.id.device_generation)?;
        let frame = state
            .frames
            .get_mut(&self.0.id)
            .ok_or(SessionError::FrameState)?;
        frame.require_current_textures()?;
        frame.geometry.require_current_staged()?;
        frame.geometry.require_current_draws()?;
        if frame
            .mixed_draws
            .as_ref()
            .is_some_and(|draws| draws.sampled.iter().any(|intent| !intent.current()))
        {
            return Err(SessionError::StaleTarget);
        }
        frame.transition(State::Sealed, State::Flushed)
    }

    /// Registers actual backend submission evidence. Record every participating completion token.
    ///
    /// On success the host can publish exact current candidates. An invalid token leaves flushed
    /// resources charged, so the host can recover evidence or quarantine the frame.
    pub fn mark_submitted(
        &mut self,
        tokens: &[CompletionToken],
    ) -> Result<SubmittedFrame, SessionError> {
        if tokens.is_empty()
            || tokens.len() > self.0.timeline.limits.max_completions
            || tokens
                .iter()
                .enumerate()
                .any(|(index, token)| token.frame != self.0.id || tokens[..index].contains(token))
        {
            return Err(SessionError::InvalidCompletion);
        }
        let mut state = lock(&self.0.timeline.state);
        let frame = state
            .frames
            .get_mut(&self.0.id)
            .ok_or(SessionError::FrameState)?;
        if !matches!(frame.state, State::Flushed | State::Quarantined) {
            return Err(SessionError::FrameState);
        }
        frame.state = State::Submitted;
        frame.outstanding.extend_from_slice(tokens);
        Ok(SubmittedFrame {
            id: self.0.id,
            attempt: frame.incarnation,
            candidates: frame.candidates.clone(),
            textures: frame.submission_textures(&self.0.timeline),
            geometry: frame.geometry.take_submission(&self.0.timeline),
        })
    }

    /// Surrenders an uncertain flushed receipt to the host's quarantine.
    ///
    /// A genuinely unflushed frame instead discards its references.
    pub fn quarantine(self) {
        self.0.timeline.abandon(self.0.id);
    }
}

/// Upload operations whose real backend writes were deferred before submission.
#[must_use]
pub struct DeferredUploads(FrameRef);

impl DeferredUploads {
    /// Reopens this slot for a new frame's passes, preserving the deferred upload references.
    ///
    /// The host reuses the real deferred writes and orders the new work after the returned
    /// frame's deferred passes. Old pass IDs cease to be valid.
    pub fn reopen(self) -> Result<FrameUses, SessionError> {
        let mut state = lock(&self.0.timeline.state);
        state.require_generation(self.0.id.device_generation)?;
        let frame = state
            .frames
            .get_mut(&self.0.id)
            .ok_or(SessionError::FrameState)?;
        frame.require_current_textures()?;
        frame.geometry.require_current_staged()?;
        frame.transition(State::Deferred, State::Recording)?;
        increment(&mut frame.incarnation)?;
        drop(state);
        Ok(FrameUses(self.0))
    }

    /// Discards the references after the host discards the corresponding backend writes.
    pub fn discard(self) {
        self.0.timeline.abandon(self.0.id);
    }
}

/// Proof that a host registered a submission, used to publish matching candidates exactly once.
#[must_use]
pub struct SubmittedFrame {
    id: FrameId,
    attempt: u64,
    pub(super) candidates: Vec<BufferCandidate>,
    textures: Option<Box<SubmittedTextures>>,
    geometry: Option<Box<SubmittedGeometry>>,
}

struct SubmittedGeometry {
    timeline: Weak<Timeline>,
    candidates: Vec<GeometryCandidate>,
    draws: Vec<GeometryDraw>,
    cut_epoch: Option<u64>,
    paint: Option<GeometryPaint>,
}

pub(crate) struct GeometryPaint {
    scene: u64,
    revision: u64,
    pub(crate) epoch: u64,
    pub(crate) work: [[u64; 2]; 4],
}

impl SubmittedGeometry {
    fn active(&self, generation: u64) -> bool {
        self.timeline
            .upgrade()
            .is_some_and(|timeline| timeline.generation() == Some(generation))
    }
}

struct SubmittedTextures {
    timeline: Weak<Timeline>,
    candidates: Vec<TextureCandidate>,
    visible: Vec<AllocationId>,
    buffer_draws: Vec<(BufferTarget, AllocationId)>,
}

impl SubmittedTextures {
    fn active(&self, generation: u64) -> bool {
        self.timeline
            .upgrade()
            .is_some_and(|timeline| timeline.generation() == Some(generation))
    }
}

impl SubmittedFrame {
    /// Exact identity of the submitted frame.
    pub fn id(&self) -> FrameId {
        self.id
    }

    pub(crate) fn attempt(&self) -> u64 {
        self.attempt
    }

    pub(crate) fn take_textures(
        &mut self,
        owner: OwnerId,
    ) -> Result<Vec<TextureCandidate>, SessionError> {
        self.require_owner(owner)?;
        let Some(textures) = &mut self.textures else {
            return Ok(Vec::new());
        };
        let mut candidates = std::mem::take(&mut textures.candidates);
        if textures.active(self.id.device_generation) {
            candidates.retain(|candidate| candidate.intent().current());
        } else {
            candidates.clear();
        }
        Ok(candidates)
    }

    pub(crate) fn take_visible_textures(
        &mut self,
        owner: OwnerId,
    ) -> Result<Vec<AllocationId>, SessionError> {
        self.require_owner(owner)?;
        let Some(textures) = &mut self.textures else {
            return Ok(Vec::new());
        };
        let mut visible = std::mem::take(&mut textures.visible);
        if !textures.active(self.id.device_generation) {
            visible.clear();
        }
        Ok(visible)
    }

    pub(crate) fn take_visible_buffers(
        &mut self,
        owner: OwnerId,
    ) -> Result<Vec<(BufferTarget, AllocationId)>, SessionError> {
        self.require_owner(owner)?;
        let Some(textures) = &mut self.textures else {
            return Ok(Vec::new());
        };
        let mut buffers = std::mem::take(&mut textures.buffer_draws);
        if !textures.active(self.id.device_generation) {
            buffers.clear();
        }
        Ok(buffers)
    }

    pub(crate) fn take_geometry(
        &mut self,
        owner: OwnerId,
    ) -> Result<Vec<GeometryCandidate>, SessionError> {
        self.require_owner(owner)?;
        let Some(geometry) = &mut self.geometry else {
            return Ok(Vec::new());
        };
        let mut candidates = std::mem::take(&mut geometry.candidates);
        if geometry.active(self.id.device_generation) {
            candidates.retain(|candidate| candidate.intent().current());
        } else {
            candidates.clear();
        }
        Ok(candidates)
    }

    /// Consumes the submitted color-frame observation and work for its four geometry passes.
    pub(crate) fn take_geometry_paint(
        &mut self,
        owner: OwnerId,
        scene: u64,
        revision: u64,
    ) -> Result<Option<GeometryPaint>, SessionError> {
        self.require_owner(owner)?;
        let Some(geometry) = &mut self.geometry else {
            return Ok(None);
        };
        let paint = geometry.paint.take();
        Ok(paint.filter(|paint| {
            paint.scene == scene
                && paint.revision == revision
                && geometry.active(self.id.device_generation)
                && geometry.draws.iter().all(|draw| draw.intent.current())
        }))
    }

    /// Takes the cut before taking individual draw uses.
    pub(crate) fn take_geometry_cut(
        &mut self,
        owner: OwnerId,
    ) -> Result<Option<u64>, SessionError> {
        self.require_owner(owner)?;
        let Some(geometry) = &mut self.geometry else {
            return Ok(None);
        };
        let epoch = geometry.cut_epoch.take();
        if geometry.active(self.id.device_generation)
            && !geometry.draws.is_empty()
            && geometry.draws.iter().all(|draw| draw.intent.current())
        {
            return Ok(epoch);
        }
        Ok(None)
    }

    /// Visits current draw evidence once in recording order. Take paint and cut observations
    /// first, since both validate their draw intents before this method consumes them.
    pub(crate) fn visit_geometry_draws(
        &mut self,
        owner: OwnerId,
        mut visit: impl FnMut(&Arc<GeometryIntent>, AllocationId, bool),
    ) -> Result<(), SessionError> {
        self.require_owner(owner)?;
        let Some(geometry) = &mut self.geometry else {
            return Ok(());
        };
        let draws = std::mem::take(&mut geometry.draws);
        if geometry.active(self.id.device_generation) {
            for draw in draws {
                if draw.intent.current() {
                    visit(&draw.intent, draw.allocation, draw.color);
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn take_geometry_draws(
        &mut self,
        owner: OwnerId,
    ) -> Result<Vec<(AllocationId, bool)>, SessionError> {
        let mut draws = Vec::new();
        self.visit_geometry_draws(owner, |_, allocation, color| {
            draws.push((allocation, color));
        })?;
        Ok(draws)
    }

    fn require_owner(&self, owner: OwnerId) -> Result<(), SessionError> {
        if owner == self.id.owner {
            Ok(())
        } else {
            Err(SessionError::WrongOwner)
        }
    }
}

#[cfg(test)]
mod order_tests;

#[cfg(test)]
mod mixed_draw_tests {
    use super::*;
    use crate::streaming::codec::{Decode, Sampling, TextureEncoding, TextureFormat};
    use crate::streaming::ktx2::KTX2_MIP_KIND;
    use crate::streaming::session::{
        AspectMask, ResourceDescriptor, ResourceRange, ResourceShape, Retirement, StreamSession,
    };
    use crate::streaming::{Budget, Cost, Key, ResourceKey, SourceId, StreamHub, StreamLimits};

    fn sampled_frame() -> (
        StreamHub,
        StreamSession,
        Retirement,
        Receipt,
        Arc<TextureIntent>,
    ) {
        let hub = StreamHub::new(
            Budget::new(Cost {
                cpu: 32 << 20,
                gpu: 64,
                staging: 1024,
                slots: 128,
            }),
            StreamLimits::default(),
        )
        .unwrap();
        let consumer = hub.subscribe(Arc::new(|| {})).unwrap();
        let mut session = StreamSession::new(
            consumer,
            Budget::new(Cost {
                cpu: 1024,
                gpu: 64,
                staging: 1024,
                slots: 4,
            }),
            SessionLimits::default(),
        )
        .unwrap();
        let retirement = session.attach_host().unwrap();
        session.activate_device(1).unwrap();
        let key = ResourceKey {
            source: SourceId {
                namespace: 1,
                version: 1,
            },
            key: Key {
                asset: 1,
                revision: 1,
                variant: 1,
                part: 0,
                kind: KTX2_MIP_KIND,
            },
        };
        let target = TextureTarget {
            scene_id: 1,
            slot: 1,
            generation: 1,
            logical_revision: 1,
            device_generation: 1,
            binding_epoch: 1,
        };
        let encoding = TextureEncoding::native(
            TextureFormat::Rgba8Unorm,
            Decode::Direct,
            Sampling::Filtering,
        );
        let intent = TextureIntent::new(target, 1, key, encoding, [1, 1], 1, 4).unwrap();
        let lease = session
            .reserve_resource(
                key,
                1,
                1,
                ResourceDescriptor {
                    shape: ResourceShape::Texture {
                        mips: 1,
                        layers: 1,
                        aspects: AspectMask::COLOR,
                    },
                    gpu_bytes: 4,
                    usages: Usage::SAMPLED,
                },
                0,
            )
            .unwrap()
            .retain_unstaged(())
            .unwrap();
        let mut frame = session.begin_frame(1).unwrap();
        let pass = frame
            .add_pass(Phase::Draw, ExecutionLane::WGPU, &[])
            .unwrap();
        assert!(matches!(
            frame.guard_texture_read(pass, &lease, &intent),
            Err(SessionError::InvalidUse)
        ));
        frame
            .record_use(
                pass,
                &lease,
                ResourceUse {
                    range: ResourceRange::Texture {
                        base_mip: 0,
                        mip_count: 1,
                        base_layer: 0,
                        layer_count: 1,
                        aspects: AspectMask::COLOR,
                    },
                    usage: Usage::SAMPLED,
                    access: Access::Read,
                },
            )
            .unwrap();
        frame.guard_texture_read(pass, &lease, &intent).unwrap();
        frame.mark_visible(pass, &lease).unwrap();
        (hub, session, retirement, frame.seal().unwrap(), intent)
    }

    #[test]
    fn draw_only_intent_is_rechecked_before_guarded_admission() {
        let (_hub, session, _retirement, mut receipt, intent) = sampled_frame();
        intent.revoke();
        assert!(matches!(
            receipt.mark_flushed(),
            Err(SessionError::StaleTarget)
        ));
        assert_eq!(session.stats().held_frames, 1);
        drop(receipt);
        assert_eq!(session.stats().held_frames, 0);
        assert_eq!(session.stats().device.gpu, 0);
    }

    #[test]
    fn revocation_after_admission_keeps_uncertain_draw_only_use_charged() {
        let (_hub, session, retirement, mut receipt, intent) = sampled_frame();
        receipt.mark_flushed().unwrap();
        intent.revoke();
        receipt.quarantine();
        assert_eq!(session.stats().quarantined_frames, 1);
        assert_eq!(session.stats().device.gpu, 4);
        assert_eq!(retirement.retire_device(1), 1);
        assert_eq!(session.stats().device.gpu, 0);
    }
}
