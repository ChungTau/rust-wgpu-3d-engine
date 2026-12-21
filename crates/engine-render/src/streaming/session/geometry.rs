use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, Weak};

use crate::streaming::budget::lock;
use crate::streaming::manifest::GEOMETRY_KIND;
use crate::streaming::{Consumer, Cost, LimitError, ResourceKey, StreamError};

use super::receipts::Timeline;
use super::textures::{FRAME_SLOT, delivery_headroom, has_room};
use super::{
    Access, AllocationId, DualReservation, PendingResource, ResidentLease, ResourceDescriptor,
    ResourceUse, SessionError, StagingHold, StreamSession, TextureWait, Usage,
};

mod slabs;

pub(crate) use slabs::{GEOMETRY_SLAB_PAGES, GeometrySlab, GeometrySlabPlan};
use slabs::{GeometryBinding, GeometrySlabPage};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct GeometryTarget {
    pub(crate) scene_id: u64,
    pub(crate) slot: u32,
    pub(crate) generation: u32,
    pub(crate) logical_revision: u64,
    pub(crate) device_generation: u64,
    pub(crate) binding_epoch: u64,
}

type GeometryIdentity = (GeometryTarget, ResourceKey, u64);

/// One immutable vertex slab followed by absolute, page-local u32 indices.
#[derive(Debug)]
pub(crate) struct GeometryIntent {
    identity: GeometryIdentity,
    stride: u32,
    vertex_count: u32,
    vertex_bytes: u64,
    index_count: u32,
    descriptor: ResourceDescriptor,
    current: AtomicBool,
}

impl GeometryIntent {
    pub(crate) fn new(
        target: GeometryTarget,
        epoch: u64,
        key: ResourceKey,
        stride: u32,
        vertex_bytes: u64,
        index_count: u32,
        storage: bool,
    ) -> Result<Arc<Self>, SessionError> {
        if epoch == 0
            || key.key.kind != GEOMETRY_KIND
            || key.key.variant != 0
            || key.key.part == 0
            || stride == 0
            || !stride.is_multiple_of(wgpu::VERTEX_ALIGNMENT as u32)
            || vertex_bytes == 0
            || !vertex_bytes.is_multiple_of(u64::from(stride))
            || index_count == 0
            || !index_count.is_multiple_of(3)
        {
            return Err(SessionError::InvalidResource);
        }
        let vertex_count =
            u32::try_from(vertex_bytes / u64::from(stride)).map_err(|_| SessionError::TooLarge)?;
        let bytes = vertex_bytes
            .checked_add(u64::from(index_count) * 4)
            .ok_or(SessionError::TooLarge)?;
        let mut usages = Usage::COPY_DST | Usage::VERTEX | Usage::INDEX;
        if storage {
            usages = usages | Usage::STORAGE;
        }
        Ok(Arc::new(Self {
            identity: (target, key, epoch),
            stride,
            vertex_count,
            vertex_bytes,
            index_count,
            descriptor: ResourceDescriptor::buffer(bytes, usages),
            current: AtomicBool::new(true),
        }))
    }

    pub(crate) fn target(&self) -> GeometryTarget {
        self.identity.0
    }

    pub(crate) fn key(&self) -> ResourceKey {
        self.identity.1
    }

    pub(crate) fn epoch(&self) -> u64 {
        self.identity.2
    }

    pub(crate) fn layout(&self) -> (u32, u64, u32) {
        (self.stride, self.vertex_bytes, self.index_count)
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.descriptor.gpu_bytes
    }

    pub(crate) fn descriptor(&self) -> ResourceDescriptor {
        self.descriptor
    }

    pub(crate) fn current(&self) -> bool {
        self.current.load(Ordering::Acquire)
    }

    pub(crate) fn revoke(&self) {
        self.current.store(false, Ordering::Release);
    }

    pub(super) fn reads(
        &self,
        vertices: Range<u32>,
        indices: Range<u32>,
    ) -> Result<[ResourceUse; 2], SessionError> {
        if vertices.is_empty()
            || vertices.end > self.vertex_count
            || indices.is_empty()
            || indices.end > self.index_count
        {
            return Err(SessionError::InvalidUse);
        }
        let stride = u64::from(self.stride);
        Ok([
            ResourceUse::buffer(
                u64::from(vertices.start) * stride,
                u64::from(vertices.end - vertices.start) * stride,
                Usage::VERTEX,
                Access::Read,
            ),
            ResourceUse::buffer(
                self.vertex_bytes + u64::from(indices.start) * 4,
                u64::from(indices.end - indices.start) * 4,
                Usage::INDEX,
                Access::Read,
            ),
        ])
    }

    fn charge(&self, in_slab: bool) -> Cost {
        Cost {
            gpu: if in_slab { 0 } else { self.bytes() },
            staging: self.bytes(),
            slots: 1,
            ..Cost::default()
        }
    }

    /// Exact peak for the page, including protected delivery and optional frame headroom.
    pub(crate) fn admission_peak(
        &self,
        consumer: &Consumer,
        needs_frame: bool,
    ) -> Option<(Cost, Cost)> {
        self.placement_peak(consumer, needs_frame, false)
    }

    fn placement_peak(
        &self,
        consumer: &Consumer,
        needs_frame: bool,
        in_slab: bool,
    ) -> Option<(Cost, Cost)> {
        let mut device = self.charge(in_slab);
        if needs_frame {
            device = device.checked_add(FRAME_SLOT)?;
        }
        let global = device.checked_add(delivery_headroom(consumer))?;
        Some((global, device))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub(crate) enum GeometryProposalState {
    Recording,
    Submitted,
    Published,
}

/// The runtime only keeps a weak witness. The receipt can be dropped independently of
/// the renderer's intent, or of the physical lease held for device retirement.
#[derive(Clone, Debug)]
pub(crate) struct GeometryProposalWitness(Weak<GeometryProposal>);

impl GeometryProposalWitness {
    pub(crate) fn state(&self) -> Option<GeometryProposalState> {
        self.0.upgrade().map(|proposal| proposal.state())
    }

    pub(crate) fn slab(&self) -> Option<Arc<GeometrySlab>> {
        self.0.upgrade()?.slab.upgrade()
    }

    pub(crate) fn matches(&self, candidate: &GeometryCandidate) -> bool {
        candidate
            .publication
            .as_ref()
            .is_some_and(|proposal| std::ptr::eq(self.0.as_ptr(), Arc::as_ptr(proposal)))
    }
}

#[derive(Default)]
pub(super) struct GeometryProposals(Mutex<BTreeMap<GeometryIdentity, Weak<GeometryProposal>>>);

impl GeometryProposals {
    pub(super) fn contains(&self, intent: &GeometryIntent) -> bool {
        lock(&self.0)
            .get(&intent.identity)
            .is_some_and(|proposal| proposal.strong_count() != 0)
    }

    fn reserve(
        &self,
        timeline: &Arc<Timeline>,
        intent: Arc<GeometryIntent>,
        allocation: AllocationId,
        slab: Weak<GeometrySlab>,
    ) -> Result<Arc<GeometryProposal>, SessionError> {
        let mut proposals = lock(&self.0);
        if proposals
            .get(&intent.identity)
            .is_some_and(|prior| prior.strong_count() != 0)
        {
            return Err(SessionError::FrameState);
        }
        let proposal = Arc::new(GeometryProposal {
            intent,
            allocation,
            slab,
            state: AtomicU8::new(GeometryProposalState::Recording as u8),
            timeline: Arc::downgrade(timeline),
        });
        proposals.insert(proposal.intent.identity, Arc::downgrade(&proposal));
        Ok(proposal)
    }
}

#[derive(Debug)]
struct GeometryProposal {
    intent: Arc<GeometryIntent>,
    allocation: AllocationId,
    slab: Weak<GeometrySlab>,
    state: AtomicU8,
    timeline: Weak<Timeline>,
}

impl GeometryProposal {
    fn state(&self) -> GeometryProposalState {
        match self.state.load(Ordering::Acquire) {
            state if state == GeometryProposalState::Published as u8 => {
                GeometryProposalState::Published
            }
            state if state == GeometryProposalState::Submitted as u8 => {
                GeometryProposalState::Submitted
            }
            _ => GeometryProposalState::Recording,
        }
    }
}

impl Drop for GeometryProposal {
    fn drop(&mut self) {
        if let Some(timeline) = self.timeline.upgrade() {
            let mut proposals = lock(&timeline.geometry_proposals.0);
            if proposals
                .get(&self.intent.identity)
                .is_some_and(|witness| std::ptr::eq(witness.as_ptr(), self))
            {
                proposals.remove(&self.intent.identity);
            }
            drop(proposals);
            if self.intent.current() && self.state() != GeometryProposalState::Published {
                timeline.notify_proposal_released();
            }
        }
    }
}

/// Precharges the exact physical page and its staging. The payload has its own CPU reservation.
#[must_use]
pub(crate) struct PendingGeometry {
    resource: PendingResource,
    slab_page: Option<GeometrySlabPage>,
    staging: StagingHold,
    proposal: Arc<GeometryProposal>,
}

impl PendingGeometry {
    pub(crate) fn staging_hold(&self) -> StagingHold {
        self.staging.clone()
    }

    pub(crate) fn slab_binding(&self) -> Option<GeometryBinding<'_>> {
        Some(self.slab_page.as_ref()?.binding())
    }

    pub(crate) fn proposal_witness(&self) -> GeometryProposalWitness {
        GeometryProposalWitness(Arc::downgrade(&self.proposal))
    }

    pub(super) fn retain<T: Send + Sync + 'static>(
        self,
        resource: T,
    ) -> Result<(GeometryCandidate, StagingHold), SessionError> {
        if !self.proposal.intent.current() {
            return Err(SessionError::StaleTarget);
        }
        let lease = if let Some(page) = self.slab_page {
            self.resource.retain_unstaged(page)?
        } else {
            self.resource.retain_unstaged(resource)?
        };
        Ok((
            GeometryCandidate {
                lease,
                intent: self.proposal.intent.clone(),
                publication: Some(self.proposal),
            },
            self.staging,
        ))
    }
}

/// Identifies an exact physical allocation. Only submitted proof can publish it for drawing.
#[derive(Clone, Debug)]
pub(crate) struct GeometryCandidate {
    lease: ResidentLease,
    intent: Arc<GeometryIntent>,
    publication: Option<Arc<GeometryProposal>>,
}

impl GeometryCandidate {
    pub(crate) fn intent(&self) -> &Arc<GeometryIntent> {
        &self.intent
    }

    pub(crate) fn lease(&self) -> &ResidentLease {
        &self.lease
    }

    pub(crate) fn slab(&self) -> Option<&Arc<GeometrySlab>> {
        Self::lease_slab(&self.lease)
    }

    pub(crate) fn lease_slab(lease: &ResidentLease) -> Option<&Arc<GeometrySlab>> {
        Some(&lease.downcast_resource::<GeometrySlabPage>()?.slab)
    }

    pub(crate) fn gpu_binding(&self) -> Option<GeometryBinding<'_>> {
        if let Some(page) = self.lease.downcast_resource::<GeometrySlabPage>() {
            return Some(page.binding());
        }
        let (_, vertex_bytes, index_count) = self.intent.layout();
        Some(GeometryBinding {
            buffer: self.lease.downcast_resource()?,
            slab: None,
            vertices: 0..vertex_bytes,
            slab_vertex_end: vertex_bytes,
            page_indices: vertex_bytes..self.intent.bytes(),
            slab_indices: 0..index_count,
            vertex_prefix: 0,
        })
    }

    pub(super) fn same_page(&self, intent: &GeometryIntent) -> bool {
        self.intent.identity == intent.identity
    }

    pub(super) fn staged_reference(&self) -> Self {
        Self {
            lease: self.lease.clone(),
            intent: self.intent.clone(),
            publication: None,
        }
    }

    pub(super) fn note_submitted(&self) {
        if let Some(proposal) = &self.publication {
            proposal
                .state
                .store(GeometryProposalState::Submitted as u8, Ordering::Release);
        }
    }

    /// Finalizes publication after the runtime has checked its current target and witness.
    pub(crate) fn finish_publication(&self) -> Result<(), SessionError> {
        if !self.intent.current() {
            return Err(SessionError::StaleTarget);
        }
        let proposal = self.exact_proposal()?;
        if !proposal.timeline.upgrade().is_some_and(|timeline| {
            timeline.generation() == Some(self.lease.id().device_generation)
        }) {
            return Err(SessionError::WrongDevice);
        }
        proposal
            .state
            .compare_exchange(
                GeometryProposalState::Submitted as u8,
                GeometryProposalState::Published as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .map_err(|_| SessionError::FrameState)?;
        Ok(())
    }

    pub(super) fn require_published(&self) -> Result<(), SessionError> {
        if !self.intent.current() {
            return Err(SessionError::StaleTarget);
        }
        if self.exact_proposal()?.state() != GeometryProposalState::Published {
            return Err(SessionError::FrameState);
        }
        Ok(())
    }

    fn exact_proposal(&self) -> Result<&GeometryProposal, SessionError> {
        let proposal = self
            .publication
            .as_deref()
            .ok_or(SessionError::FrameState)?;
        if proposal.allocation != self.lease.id() || !Arc::ptr_eq(&proposal.intent, &self.intent) {
            return Err(SessionError::InvalidResource);
        }
        Ok(proposal)
    }
}

impl StreamSession {
    pub(crate) fn geometry_cost_fits(&self, intent: &GeometryIntent) -> bool {
        self.limits.max_uses >= 2
            && intent.bytes() <= self.limits.max_buffer_bytes
            && intent
                .admission_peak(&self.consumer, true)
                .is_some_and(|(global, device)| {
                    self.global.cap().checked_sub(global).is_some()
                        && self.device.cap().checked_sub(device).is_some()
                })
    }

    pub(crate) fn geometry_may_prepare(&self, intent: &GeometryIntent) -> bool {
        self.geometry_placement_may_prepare(intent, false)
    }

    pub(crate) fn geometry_placement_may_prepare(
        &self,
        intent: &GeometryIntent,
        in_slab: bool,
    ) -> bool {
        if !intent.current()
            || !self.geometry_cost_fits(intent)
            || self.timeline.geometry_proposals.contains(intent)
            || self
                .timeline
                .require_frame_capacity(intent.target().device_generation)
                .is_err()
        {
            return false;
        }
        let Some((global, device)) = intent.placement_peak(&self.consumer, true, in_slab) else {
            return false;
        };
        if has_room(&self.global, global) && has_room(&self.device, device) {
            return true;
        }
        let _ = self.texture_wait(TextureWait::GeometryFrame, Some((global, device)));
        false
    }

    pub(crate) fn prepare_geometry(
        &mut self,
        intent: Arc<GeometryIntent>,
    ) -> Result<Option<PendingGeometry>, SessionError> {
        self.prepare_geometry_placement(intent, None)
    }

    pub(crate) fn prepare_geometry_in_slab(
        &mut self,
        intent: Arc<GeometryIntent>,
        slab: &Arc<GeometrySlab>,
    ) -> Result<Option<PendingGeometry>, SessionError> {
        let Some(page) = slab.claim(&intent) else {
            return Ok(None);
        };
        self.prepare_geometry_placement(intent, Some(page))
    }

    fn prepare_geometry_placement(
        &mut self,
        intent: Arc<GeometryIntent>,
        slab_page: Option<GeometrySlabPage>,
    ) -> Result<Option<PendingGeometry>, SessionError> {
        self.timeline
            .geometry_recording_available(intent.target().device_generation)?;
        if !intent.current() {
            return Err(SessionError::StaleTarget);
        }
        if self.timeline.geometry_proposals.contains(&intent) {
            return Ok(None);
        }
        if !self.geometry_cost_fits(&intent) {
            return Err(SessionError::TooLarge);
        }

        let in_slab = slab_page.is_some();
        let cost = intent.charge(in_slab);
        let allocation = (|| -> Result<DualReservation, LimitError> {
            let global = self
                .global
                .reserve_protecting(cost, delivery_headroom(&self.consumer))?;
            let device = self.device.reserve(cost)?;
            Ok(DualReservation { global, device })
        })();
        if matches!(allocation, Err(LimitError::Exceeded)) {
            let peak = intent
                .placement_peak(&self.consumer, false, in_slab)
                .ok_or(SessionError::TooLarge)?;
            match self.texture_wait(TextureWait::GeometryUpload, Some(peak)) {
                Err(SessionError::Scheduler(StreamError::TooLarge)) => {
                    return Err(SessionError::TooLarge);
                }
                result => result?,
            }
        }
        let allocation = allocation?;
        let id = self.allocation_id(intent.target().device_generation)?;
        let mut descriptor = intent.descriptor();
        if slab_page.as_ref().is_some_and(|page| {
            page.binding()
                .buffer
                .usage()
                .contains(wgpu::BufferUsages::STORAGE)
        }) {
            descriptor.usages = descriptor.usages | Usage::STORAGE;
        }
        let mut resource = PendingResource::new(
            id,
            intent.key(),
            intent.target().logical_revision,
            descriptor,
            allocation,
            cost.staging,
        )?;
        let staging = resource.take_staging().ok_or(SessionError::FrameState)?;
        let proposal = self.timeline.geometry_proposals.reserve(
            &self.timeline,
            intent,
            id,
            slab_page
                .as_ref()
                .map_or_else(Weak::new, |page| Arc::downgrade(&page.slab)),
        )?;
        Ok(Some(PendingGeometry {
            resource,
            slab_page,
            staging,
            proposal,
        }))
    }

    pub(crate) fn geometry_in_use(&self, id: AllocationId) -> bool {
        self.timeline.is_referenced(id)
    }
}

#[cfg(test)]
mod tests;
