use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};

use crate::streaming::codec::TextureEncoding;
use crate::streaming::ktx2::KTX2_MIP_KIND;
use crate::streaming::{Budget, Consumer, Cost, LimitError, ResourceKey, StreamError};

use super::{
    AllocationId, AspectMask, DualReservation, PendingResource, ResidentLease, ResourceDescriptor,
    ResourceRange, ResourceShape, SessionError, StagingHold, StreamSession, TextureWait, Usage,
    receipts::Timeline,
};

/// Logical binding identity, independent of a particular replacement proposal.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct TextureTarget {
    pub(crate) scene_id: u64,
    pub(crate) slot: u32,
    pub(crate) generation: u32,
    pub(crate) logical_revision: u64,
    pub(crate) device_generation: u64,
    pub(crate) binding_epoch: u64,
}

/// Validated immutable metadata for one proposal; revocation is shared with in-progress work.
#[derive(Debug)]
pub(crate) struct TextureIntent {
    target: TextureTarget,
    epoch: u64,
    key: ResourceKey,
    encoding: TextureEncoding,
    dimensions: [u32; 2],
    mips: u32,
    bytes: u64,
    staging_bytes: u64,
    active: AtomicBool,
    pinned: AtomicBool,
}

impl TextureIntent {
    #[cfg(test)]
    pub(crate) fn new(
        target: TextureTarget,
        epoch: u64,
        key: ResourceKey,
        encoding: TextureEncoding,
        source_dimensions: [u32; 2],
        mips: u32,
        bytes: u64,
    ) -> Result<Arc<Self>, SessionError> {
        Self::from_chain(target, epoch, key, encoding, source_dimensions, mips, bytes).map(Arc::new)
    }

    pub(crate) fn from_chain(
        target: TextureTarget,
        epoch: u64,
        key: ResourceKey,
        encoding: TextureEncoding,
        source_dimensions: [u32; 2],
        mips: u32,
        bytes: u64,
    ) -> Result<Self, SessionError> {
        let format = encoding
            .validate_native()
            .map_err(|_| SessionError::InvalidResource)?
            .format;
        let source_mips = u32::BITS
            - source_dimensions[0]
                .max(source_dimensions[1])
                .leading_zeros();
        let base = key.key.part;
        if key.key.kind != KTX2_MIP_KIND
            || epoch == 0
            || source_dimensions.contains(&0)
            || base >= source_mips
            || mips != source_mips - base
        {
            return Err(SessionError::InvalidResource);
        }

        let dimensions = source_dimensions.map(|dimension| (dimension >> base).max(1));
        if !format.can_be_gpu_base(dimensions[0], dimensions[1]) {
            return Err(SessionError::InvalidResource);
        }
        let mut tight_bytes = 0_u64;
        let mut staging_bytes = 0_u64;
        for level in 0..mips {
            let [width, height] = dimensions.map(|dimension| (dimension >> level).max(1));
            let layout = format
                .block_layout(width, height)
                .ok_or(SessionError::TooLarge)?;
            tight_bytes = tight_bytes
                .checked_add(layout.bytes)
                .ok_or(SessionError::TooLarge)?;

            // wgpu's write_texture may use padded backend rows, including at small mips.
            let alignment = u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
            let padded_pitch = u64::from(layout.bytes_per_row).div_ceil(alignment) * alignment;
            let padded_level = padded_pitch
                .checked_mul(u64::from(layout.block_rows))
                .ok_or(SessionError::TooLarge)?;
            staging_bytes = staging_bytes
                .checked_add(padded_level)
                .ok_or(SessionError::TooLarge)?;
        }
        if bytes != tight_bytes {
            return Err(SessionError::InvalidResource);
        }

        Ok(Self {
            target,
            epoch,
            key,
            encoding,
            dimensions,
            mips,
            bytes,
            staging_bytes,
            active: AtomicBool::new(true),
            pinned: AtomicBool::new(false),
        })
    }

    pub(crate) fn target(&self) -> TextureTarget {
        self.target
    }

    pub(crate) fn epoch(&self) -> u64 {
        self.epoch
    }

    pub(crate) fn key(&self) -> ResourceKey {
        self.key
    }

    pub(crate) fn encoding(&self) -> TextureEncoding {
        self.encoding
    }

    pub(crate) fn dimensions(&self) -> [u32; 2] {
        self.dimensions
    }

    pub(crate) fn mips(&self) -> u32 {
        self.mips
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Conservative estimate of backend staging capacity for the whole upload.
    pub(crate) fn staging_bytes(&self) -> u64 {
        self.staging_bytes
    }

    pub(crate) fn revoke(&self) {
        self.active.store(false, Ordering::Release);
    }

    pub(crate) fn current(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    pub(crate) fn pinned(&self) -> bool {
        self.pinned.load(Ordering::Acquire)
    }

    pub(super) fn range(&self) -> ResourceRange {
        ResourceRange::Texture {
            base_mip: 0,
            mip_count: self.mips(),
            base_layer: 0,
            layer_count: 1,
            aspects: AspectMask::COLOR,
        }
    }

    fn descriptor(&self) -> ResourceDescriptor {
        ResourceDescriptor {
            shape: ResourceShape::Texture {
                mips: self.mips(),
                layers: 1,
                aspects: AspectMask::COLOR,
            },
            gpu_bytes: self.bytes(),
            usages: Usage::COPY_DST | Usage::SAMPLED,
        }
    }

    /// Exact admission predicate shared by payload acquisition and texture preparation.
    pub(crate) fn admission_peak(
        &self,
        consumer: &Consumer,
        needs_frame: bool,
    ) -> Option<(Cost, Cost)> {
        let mut device = self.charge();
        if needs_frame {
            device = device.checked_add(FRAME_SLOT)?;
        }
        let global = device.checked_add(delivery_headroom(consumer))?;
        Some((global, device))
    }

    fn charge(&self) -> Cost {
        Cost {
            gpu: self.bytes(),
            staging: self.staging_bytes(),
            slots: 1,
            ..Cost::default()
        }
    }
}

/// Holds the proposal through recording, deferral, retirement and delayed publication.
#[derive(Debug)]
struct TextureProposal {
    intent: Arc<TextureIntent>,
    timeline: Weak<Timeline>,
}

impl Drop for TextureProposal {
    fn drop(&mut self) {
        self.intent.pinned.store(false, Ordering::Release);
        if let Some(timeline) = self.timeline.upgrade() {
            timeline.notify_proposal_released();
        }
    }
}

/// A precharged allocation and staging hold. It owns no CPU payloads.
#[must_use]
pub(crate) struct PendingTexture {
    proposal: Arc<TextureProposal>,
    resource: PendingResource,
    staging: StagingHold,
}

impl PendingTexture {
    pub(crate) fn staging_hold(&self) -> StagingHold {
        self.staging.clone()
    }

    pub(super) fn retain<T: Send + Sync + 'static>(
        self,
        resource: T,
    ) -> Result<(TextureCandidate, StagingHold), SessionError> {
        if !self.proposal.intent.current() {
            return Err(SessionError::StaleTarget);
        }
        let lease = self.resource.retain_unstaged(resource)?;
        Ok((
            TextureCandidate {
                proposal: self.proposal,
                lease,
            },
            self.staging,
        ))
    }
}

#[derive(Clone, Debug)]
pub(crate) struct TextureCandidate {
    proposal: Arc<TextureProposal>,
    lease: ResidentLease,
}

impl TextureCandidate {
    pub(crate) fn intent(&self) -> &Arc<TextureIntent> {
        &self.proposal.intent
    }

    pub(crate) fn lease(&self) -> &ResidentLease {
        &self.lease
    }
}

pub(super) const FRAME_SLOT: Cost = Cost {
    slots: 1,
    cpu: 0,
    staging: 0,
    gpu: 0,
};

pub(super) fn has_room(ledger: &Budget, required: Cost) -> bool {
    ledger
        .cap()
        .checked_sub(required)
        .is_some_and(|room| room.checked_sub(ledger.used()).is_some())
}

pub(super) fn delivery_headroom(consumer: &Consumer) -> Cost {
    // A detail delivery preserves a separate root slot. If detail delivery is disabled
    // by the hub, only preserve a root slot.
    Cost {
        slots: if consumer.limits().max_deliveries > 1 {
            2
        } else {
            1
        },
        ..Cost::default()
    }
}

impl StreamSession {
    pub(crate) fn texture_consumer(&self) -> &Consumer {
        &self.consumer
    }

    fn texture_peak(&self, intent: &TextureIntent, needs_frame: bool) -> Option<(Cost, Cost)> {
        intent.admission_peak(&self.consumer, needs_frame)
    }

    pub(crate) fn texture_opportunity(
        &self,
        generation: u64,
    ) -> impl Fn(Option<&TextureIntent>, bool) -> (bool, bool) + Send + Sync + 'static + use<> {
        let timeline = self.timeline.clone();
        move |intent, arm_frame_wait| {
            timeline.texture_opportunity(generation, intent, arm_frame_wait)
        }
    }

    /// A hard ledger-cap check, independent of transient residency and reservations.
    pub(crate) fn texture_cost_fits(&self, intent: &TextureIntent) -> bool {
        self.texture_peak(intent, true)
            .is_some_and(|(global, device)| {
                self.global.cap().checked_sub(global).is_some()
                    && self.device.cap().checked_sub(device).is_some()
            })
    }

    /// Gate new recording even when all selected textures are already resident.
    pub(crate) fn texture_frame_available(&self, generation: u64) -> bool {
        if self.timeline.require_frame_capacity(generation).is_err() {
            return false;
        }
        if has_room(&self.global, FRAME_SLOT) && has_room(&self.device, FRAME_SLOT) {
            return true;
        }
        let _ = self
            .consumer
            .wake_on_budget_available(FRAME_SLOT, &self.device, FRAME_SLOT);
        false
    }

    pub(crate) fn texture_may_prepare(&self, intent: &TextureIntent) -> bool {
        if !intent.current() || !self.texture_cost_fits(intent) || {
            let (frame, pinned) = self.timeline.texture_opportunity(
                intent.target().device_generation,
                Some(intent),
                true,
            );
            !frame || pinned
        } {
            return false;
        }
        let Some((global, device)) = self.texture_peak(intent, true) else {
            return false;
        };
        if has_room(&self.global, global) && has_room(&self.device, device) {
            return true;
        }
        let _ = self.texture_wait(TextureWait::Frame, Some((global, device)));
        false
    }

    /// Charge one physical allocation in the current recording. Its frame slot was already
    /// paid, and will become available for subsequent frames when this one retires.
    pub(crate) fn prepare_texture(
        &mut self,
        intent: Arc<TextureIntent>,
    ) -> Result<Option<PendingTexture>, SessionError> {
        if !self.timeline.texture_recording_available(&intent)? {
            return Ok(None);
        }
        if !self.texture_cost_fits(&intent) {
            return Err(SessionError::TooLarge);
        }
        let cost = intent.charge();
        let headroom = delivery_headroom(&self.consumer);
        let allocation = (|| -> Result<DualReservation, LimitError> {
            let global = self.global.reserve_protecting(cost, headroom)?;
            let device = self.device.reserve(cost)?;
            Ok(DualReservation { global, device })
        })();
        if matches!(allocation, Err(LimitError::Exceeded)) {
            let peak = self
                .texture_peak(&intent, false)
                .ok_or(SessionError::TooLarge)?;
            match self.texture_wait(TextureWait::Upload, Some(peak)) {
                Err(SessionError::Scheduler(StreamError::TooLarge)) => {
                    return Err(SessionError::TooLarge);
                }
                result => result?,
            }
        }
        let allocation = allocation?;
        let id = self.allocation_id(intent.target().device_generation)?;
        let mut resource = PendingResource::new(
            id,
            intent.key(),
            intent.target().logical_revision,
            intent.descriptor(),
            allocation,
            cost.staging,
        )?;
        let staging = resource.take_staging().ok_or(SessionError::FrameState)?;
        intent.pinned.store(true, Ordering::Release);
        Ok(Some(PendingTexture {
            proposal: Arc::new(TextureProposal {
                intent,
                timeline: Arc::downgrade(&self.timeline),
            }),
            resource,
            staging,
        }))
    }

    pub(crate) fn texture_in_use(&self, id: AllocationId) -> bool {
        self.timeline.is_referenced(id)
    }
}

#[cfg(test)]
mod tests;
