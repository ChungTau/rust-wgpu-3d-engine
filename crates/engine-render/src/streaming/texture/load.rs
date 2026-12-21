use std::collections::HashMap;
use std::mem::size_of;
use std::sync::Arc;

use engine_core::{
    MaterialDesc, MeshData, ModelPrimitive, VertexAttribute, VertexFormat, VertexSemantic,
};

use crate::streaming::cluster::{
    ClusterFeedbackStats, FeedbackId, MipHint, QualifiedHint, feedback::HintResult,
};
use crate::streaming::codec::TextureCapabilities;
use crate::streaming::geometry::{GeometryIndex, GeometryLimits, INDEX_PAYLOAD};
use crate::streaming::manifest::{
    self, AssetKey, AssetManifest, CookedTexture, Geometry, GeometryPrimitive, TextureVariant,
};
use crate::streaming::session::{
    AllocationId, OwnerId, PageClient, SessionError, StreamSession, TextureCandidate,
    TextureIntent, TextureWait,
};
use crate::streaming::{
    Budget, Consumer, ConsumerId, Cost, Entry, PageLease, Priority, RequestId, Reservation,
    ResourceKey, SourceId, SourceStatus, StreamError, TargetStamp,
};
use crate::uniforms::PbrParams;
use crate::{Scene, Scoped, TextureHandle};

use super::asset::{AssetCharge, AssetData, AssetGeometry, cpu, placeholder_format};
use super::demand::{Coverage, Demand, ReadyChain, ResidentChain};
use super::selection::DeviceFormats;
use super::{
    AssetTicket, CookedAsset, CookedError, CookedInstance, Rejection, ResidentInfo, TextureLimits,
    TextureStats,
};

pub(crate) struct TextureRuntime {
    loads: AssetLoads,
    demand: Demand,
    policy: TextureLimits,
    assets_first: bool,
    service_ceiling: u64,
}

impl TextureRuntime {
    pub(crate) fn cluster_mip(
        &self,
        handle: TextureHandle,
        allocation: AllocationId,
        view_epoch: u64,
    ) -> Option<MipHint> {
        self.demand.cluster_mip(handle, allocation, view_epoch)
    }

    pub(crate) fn offer_cluster(
        &mut self,
        hint: QualifiedHint<MipHint>,
        source: FeedbackId,
    ) -> HintResult {
        self.demand.offer_cluster(hint, source)
    }

    pub(crate) fn cluster_dispatch_stats(&self) -> ClusterFeedbackStats {
        self.demand.cluster_dispatch_stats()
    }

    pub(crate) fn clear_cluster_hints(&mut self) {
        self.demand.clear_cluster_hints();
    }

    #[cfg(test)]
    pub(crate) fn lock_cluster_cpu(&mut self, key: ResourceKey) -> bool {
        self.demand.lock_cluster_cpu(key)
    }

    #[cfg(test)]
    pub(crate) fn cluster_cpu_locked(&self, key: ResourceKey) -> bool {
        self.demand.cluster_cpu_locked(key)
    }

    /// Streaming cost of texture tails already pinned and still needed by this renderer.
    pub(crate) fn geometry_obligations(&self, consumer: &Consumer) -> (Cost, Cost) {
        self.demand.geometry_obligations(consumer)
    }

    pub(crate) fn new(
        owner: OwnerId,
        generation: u64,
        budgets: (Budget, Budget),
        caps: TextureCapabilities,
        policy: TextureLimits,
        service_ceiling: u64,
    ) -> Result<Self, CookedError> {
        Self::with_formats(
            owner,
            generation,
            budgets,
            DeviceFormats::new(caps),
            policy,
            service_ceiling,
        )
    }

    fn with_formats(
        owner: OwnerId,
        generation: u64,
        (global, device): (Budget, Budget),
        formats: DeviceFormats,
        policy: TextureLimits,
        service_ceiling: u64,
    ) -> Result<Self, CookedError> {
        let limits = policy.clone().checked(service_ceiling)?;
        let retained = Budget::new(cpu(limits.max_retained_bytes));
        let demand = Demand::new(
            owner,
            generation,
            (global.clone(), device.clone(), retained.clone()),
            limits.clone(),
            formats,
        );
        let slots = limits.max_assets as usize;
        // Per accepted ticket: slot, request lookup including table slack,
        // and independent Arc/control allocations that outlive a service step.
        let control_bytes =
            (size_of::<Option<Load>>() as u64 + 4 * size_of::<(RequestId, Pending)>() as u64 + 128)
                .checked_mul(slots as u64)
                .ok_or(CookedError::TooLarge("asset controls"))?;
        if control_bytes > global.cap().cpu {
            return Err(CookedError::TooLarge("asset controls"));
        }
        let control = global
            .reserve_mandatory(cpu(control_bytes), Default::default())
            .map_err(StreamError::from)?;
        let mut loads = Vec::new();
        loads
            .try_reserve_exact(slots)
            .map_err(|_| StreamError::Allocation)?;
        loads.resize_with(slots, || None);
        let mut pending = HashMap::new();
        pending
            .try_reserve(slots)
            .map_err(|_| StreamError::Allocation)?;
        let actual = array_bytes::<Option<Load>>(loads.capacity())?
            + array_bytes::<(RequestId, Pending)>(pending.capacity())?
            + pending.capacity() as u64;
        if actual > control_bytes {
            return Err(CookedError::TooLarge("asset controls"));
        }
        Ok(Self {
            demand,
            policy,
            assets_first: true,
            service_ceiling,
            loads: AssetLoads {
                owner,
                generation,
                consumer_id: None,
                slots: loads,
                pending,
                next_ticket: 0,
                next_request: 0,
                cursor: 0,
                global,
                device,
                retained,
                limits,
                _control: control,
            },
        })
    }

    pub(crate) fn request_cooked(
        &mut self,
        consumer: &Consumer,
        scene: &Scene,
        source: SourceId,
        asset: AssetKey,
    ) -> Result<AssetTicket, CookedError> {
        self.loads.request(consumer, scene.id(), source, asset)
    }

    pub(crate) fn take_cooked(
        &mut self,
        ticket: AssetTicket,
    ) -> Result<Option<CookedAsset>, CookedError> {
        self.loads.take(ticket)
    }

    pub(crate) fn cancel_cooked(&mut self, consumer: &Consumer, ticket: AssetTicket) -> bool {
        let cancelled = self.loads.cancel(consumer, ticket);
        if cancelled {
            self.sync_capture_wait(consumer);
        }
        cancelled
    }

    pub(crate) fn invalidate_loads(
        &mut self,
        consumer: &Consumer,
        scene: Option<u64>,
        generation: u64,
    ) {
        if self.loads.consumer_id != Some(consumer.id()) {
            return;
        }
        for index in 0..self.loads.slots.len() {
            let Some(ticket) = self.loads.slots[index].as_ref().map(|load| load.ticket) else {
                continue;
            };
            if scene != Some(ticket.scene) || generation != ticket.device_generation {
                self.loads.cancel(consumer, ticket);
            }
        }
    }
    pub(crate) fn bind_cooked(
        &mut self,
        session: &StreamSession,
        scene: &Scene,
        instance: &CookedInstance,
    ) -> Result<(), CookedError> {
        self.demand.bind(session, scene, instance)
    }

    pub(crate) fn unbind_cooked(
        &mut self,
        session: &StreamSession,
        scene: &Scene,
        instance: &CookedInstance,
    ) -> bool {
        let changed = self.demand.unbind(session, scene, instance);
        if changed {
            self.sync_capture_wait(session.texture_consumer());
        }
        changed
    }

    pub(crate) fn validate(
        &mut self,
        session: &StreamSession,
        scene: &Scene,
        generation: u64,
    ) -> bool {
        let consumer = session.texture_consumer();
        self.invalidate_loads(consumer, Some(scene.id()), generation);
        let changed = self.demand.validate(session, scene, generation);
        self.sync_capture_wait(consumer);
        changed
    }

    pub(crate) fn invalidate(&mut self, session: &StreamSession) {
        let consumer = session.texture_consumer();
        self.invalidate_loads(consumer, None, self.loads.generation);
        self.demand.invalidate(session);
        self.sync_capture_wait(consumer);
    }

    pub(crate) fn set_service_ceiling(
        &mut self,
        session: &StreamSession,
        bytes: u64,
    ) -> Result<(), CookedError> {
        if session.owner() != self.loads.owner {
            return Err(CookedError::WrongOwner);
        }
        if bytes == self.service_ceiling {
            return Ok(());
        }
        let limits = self.policy.clone().checked(bytes)?;
        self.service_ceiling = bytes;
        let consumer = session.texture_consumer();
        self.loads.limits = limits.clone();
        self.loads.enforce_page_ceiling(consumer);
        self.demand.set_limits(consumer, limits);
        self.sync_capture_wait(consumer);
        Ok(())
    }

    pub(crate) fn set_upload_allowance(&mut self, bytes: u64) {
        self.demand.set_upload_allowance(bytes);
    }

    pub(crate) fn set_receipt_available(&mut self, available: bool) {
        self.demand.set_receipt_available(available);
    }

    pub(crate) fn retained_budget(&self) -> Budget {
        self.loads.retained.clone()
    }

    pub(crate) fn max_candidates_per_frame(&self) -> u32 {
        self.loads.limits.max_candidates_per_frame
    }

    pub(crate) fn request_texture_base(
        &mut self,
        session: &StreamSession,
        scene: &Scene,
        texture: Scoped<TextureHandle>,
        base: Option<u32>,
    ) -> Result<(), CookedError> {
        self.demand.explicit(session, scene, texture, base)?;
        self.sync_capture_wait(session.texture_consumer());
        Ok(())
    }

    pub(crate) fn set_environment(
        &mut self,
        session: &StreamSession,
        selection: Option<(TextureHandle, u32)>,
    ) -> bool {
        let changed = self.demand.set_environment(session, selection);
        if changed {
            self.sync_capture_wait(session.texture_consumer());
        }
        changed
    }

    pub(crate) fn ready(&self) -> impl Iterator<Item = &ReadyChain> {
        self.demand.ready()
    }

    pub(crate) fn next_ready_after(
        &self,
        previous: Option<(bool, TextureHandle)>,
        start: Option<TextureHandle>,
    ) -> Option<&ReadyChain> {
        self.demand.next_ready_after(previous, start)
    }

    pub(crate) fn resident(&self, handle: TextureHandle) -> Option<&ResidentChain> {
        self.demand.resident(handle)
    }

    pub(crate) fn proposal_current(&self, intent: &Arc<TextureIntent>) -> bool {
        self.demand.proposal_current(intent)
    }

    pub(crate) fn carry_view_epoch(&mut self, floor: u64) -> u64 {
        self.demand.carry_view_epoch(floor)
    }

    pub(crate) fn allocate_view_epoch(&mut self) -> Result<u64, CookedError> {
        self.demand.allocate_view_epoch()
    }

    pub(crate) fn selection_revision(&self) -> u64 {
        self.demand.selection_revision()
    }

    pub(crate) fn publish(&mut self, candidate: TextureCandidate, epoch: u64, clock: u64) -> bool {
        self.demand.publish(candidate, epoch, clock)
    }

    pub(crate) fn mark_visible(&mut self, id: AllocationId, clock: u64) {
        self.demand.mark_visible(id, clock);
    }

    pub(crate) fn reject(&mut self, intent: &Arc<TextureIntent>, why: Rejection) {
        self.demand.reject(intent, why);
    }

    pub(crate) fn reserve_view_storage(
        &self,
        session: &StreamSession,
        bytes: u64,
    ) -> Result<(Reservation, Reservation), CookedError> {
        let charge = AssetCharge::capture(
            session.texture_consumer(),
            &self.loads.retained,
            bytes,
            0,
            true,
        )?;
        Ok(charge.into_tokens())
    }

    pub(crate) fn coverage_revision(&self) -> Option<u64> {
        self.demand.coverage_revision()
    }

    pub(crate) fn has_view(&self, slot: u32) -> bool {
        self.demand.has_view(slot)
    }

    pub(crate) fn has_coverage_binding(&self, handle: TextureHandle) -> bool {
        self.demand.has_coverage_binding(handle)
    }

    pub(crate) fn mark_view_incomplete(&mut self, session: &StreamSession, slot: u32) {
        self.demand
            .mark_view_incomplete(session.texture_consumer(), slot);
    }

    pub(crate) fn confirm_view(&mut self, session: &StreamSession) {
        self.demand.confirm_view(session.texture_consumer());
    }

    pub(crate) fn begin_view_step(
        &mut self,
        view: u32,
        restart: bool,
        new_frame: bool,
    ) -> Result<(), CookedError> {
        self.demand.begin_view_step(view, restart, new_frame)
    }

    pub(crate) fn observe_placement(&mut self, samples: [Option<Coverage>; 5]) {
        self.demand.observe_placement(samples);
    }

    pub(crate) fn finish_view_step(&mut self, session: &StreamSession, complete: bool) -> bool {
        self.demand
            .finish_view_step(session.texture_consumer(), complete)
    }

    #[cfg(test)]
    fn begin_view(&mut self, view: u32) -> Result<(), CookedError> {
        self.begin_view_step(view, true, true)
    }

    #[cfg(test)]
    fn observe(&mut self, sample: Coverage) {
        self.observe_placement([Some(sample), None, None, None, None]);
    }

    #[cfg(test)]
    fn end_view(&mut self, session: &StreamSession, complete: bool) -> bool {
        self.finish_view_step(session, complete)
    }

    pub(crate) fn touch_view(&mut self, session: &StreamSession, view: u32) {
        self.demand.touch_view(session.texture_consumer(), view);
    }

    pub(crate) fn clear_view(&mut self, session: &StreamSession, view: u32) -> bool {
        self.demand.clear_view(session.texture_consumer(), view)
    }

    pub(crate) fn oldest_idle(&self, session: &StreamSession) -> Option<(u64, TextureHandle)> {
        self.oldest_idle_for_trim(session, false)
    }

    pub(crate) fn oldest_idle_for_trim(
        &self,
        session: &StreamSession,
        force: bool,
    ) -> Option<(u64, TextureHandle)> {
        self.demand.oldest_idle(session, force)
    }

    pub(crate) fn trim_one(
        &mut self,
        session: &StreamSession,
        handle: TextureHandle,
        force: bool,
    ) -> bool {
        self.demand.trim_for_session(session, handle, force)
    }

    pub(crate) fn trim_logical_bytes(&self) -> u64 {
        let stats = self.demand.stats();
        stats
            .resident_gpu_bytes
            .saturating_add(stats.retained_tail_gpu_bytes)
    }

    pub(crate) fn mip_copy_enabled(&self) -> bool {
        self.loads.limits.mip_reuse == super::MipReuse::CompressedSuffix
    }

    pub(crate) fn disable_mip_reuse(&mut self, intent: &Arc<TextureIntent>) {
        self.demand.disable_mip_reuse(intent);
    }

    pub(crate) fn resident_info(&self, handle: TextureHandle) -> Option<ResidentInfo> {
        self.demand.info(handle)
    }

    pub(crate) fn stats(&self) -> TextureStats {
        self.demand.stats()
    }

    pub(crate) fn note_staged(&mut self, bytes: u64) {
        self.demand.note_staged(bytes);
    }

    fn loads_may_advance(&self, consumer: &Consumer) -> bool {
        self.loads.consumer_id == Some(consumer.id()) && self.loads.next_action(consumer).is_some()
    }

    fn sync_capture_wait(&mut self, consumer: &Consumer) {
        if self.loads.consumer_id != Some(consumer.id()) && !self.demand.owns(consumer) {
            return;
        }
        let _ =
            consumer.set_texture_budget_wait(&self.loads.device, Some(TextureWait::Capture), None);
        self.loads.arm_capture_waits(consumer);
        self.demand.arm_capture_waits(consumer);
    }
}

impl PageClient for TextureRuntime {
    fn deliver(
        &mut self,
        consumer: &Consumer,
        request: RequestId,
        target: TargetStamp,
        key: ResourceKey,
        result: Result<PageLease, StreamError>,
    ) {
        match key.key.kind {
            manifest::MANIFEST_KIND | manifest::GEOMETRY_KIND => {
                if let Ok(lease) = &result {
                    let current =
                        self.loads.consumer_id == Some(consumer.id())
                            && self.loads.pending.get(&request).is_some_and(|pending| {
                                pending.stamp == target && pending.key == key
                            });
                    self.demand.asset_bytes(
                        key.key.kind == manifest::GEOMETRY_KIND,
                        lease.bytes().len() as u64,
                        current,
                    );
                }
                self.loads.deliver(consumer, request, target, key, result);
            }
            super::super::ktx2::KTX2_PREFIX_KIND | super::super::ktx2::KTX2_MIP_KIND => {
                self.demand.deliver(consumer, request, target, key, result);
            }
            _ => {}
        }
    }

    fn advance(&mut self, consumer: &Consumer, steps: u32) -> bool {
        for _ in 0..steps {
            let assets = self.loads_may_advance(consumer);
            let textures = self.demand.may_advance(consumer);
            if assets && (self.assets_first || !textures) {
                self.assets_first = false;
                self.loads.advance(consumer, 1);
            } else if textures {
                self.assets_first = true;
                self.demand.advance(consumer);
            } else {
                break;
            }
        }
        steps != 0 && self.may_advance(consumer)
    }

    fn may_advance(&self, consumer: &Consumer) -> bool {
        self.loads_may_advance(consumer) || self.demand.may_advance(consumer)
    }

    fn refresh_waits(&mut self, consumer: &Consumer) {
        self.sync_capture_wait(consumer);
    }

    fn runnable(&self) -> bool {
        self.loads.runnable() || self.demand.runnable()
    }
}

struct AssetLoads {
    owner: OwnerId,
    generation: u64,
    consumer_id: Option<ConsumerId>,
    slots: Vec<Option<Load>>,
    pending: HashMap<RequestId, Pending>,
    next_ticket: u64,
    next_request: u64,
    cursor: usize,
    global: Budget,
    device: Budget,
    retained: Budget,
    limits: TextureLimits,
    _control: crate::streaming::Reservation,
}

struct Load {
    ticket: AssetTicket,
    source: SourceId,
    asset: AssetKey,
    manifest: Option<PreparedManifest>,
    pin: Option<Arc<()>>,
    state: State,
    retried_capture: bool,
}

struct PreparedManifest {
    manifest: AssetManifest,
    charge: AssetCharge,
}

enum State {
    Queued(Wait),
    Reading {
        id: RequestId,
        charge: AssetCharge,
        entry: Entry,
        retry_cost: Cost,
    },
    Complete(Result<CookedAsset, CookedError>),
}

#[derive(Clone, Copy)]
enum Wait {
    Now,
    Source,
    Capacity(u64),
    Budget(Cost),
}

#[derive(Clone, Copy)]
struct Pending {
    ticket: AssetTicket,
    key: ResourceKey,
    stamp: TargetStamp,
}

impl AssetLoads {
    fn request(
        &mut self,
        consumer: &Consumer,
        scene: u64,
        source: SourceId,
        asset: AssetKey,
    ) -> Result<AssetTicket, CookedError> {
        if !consumer.budget().same_ledger(&self.global)
            || self.consumer_id.is_some_and(|id| id != consumer.id())
        {
            return Err(CookedError::WrongOwner);
        }
        let slot = self
            .slots
            .iter()
            .position(Option::is_none)
            .ok_or(SessionError::Capacity)?;
        let serial = self
            .next_ticket
            .checked_add(1)
            .ok_or(SessionError::IdentityExhausted)?;
        u32::try_from(serial).map_err(|_| SessionError::IdentityExhausted)?;
        let ticket = AssetTicket {
            owner: self.owner,
            scene,
            device_generation: self.generation,
            slot: slot as u32,
            serial,
        };
        self.consumer_id = Some(consumer.id());
        self.next_ticket = serial;
        self.slots[slot] = Some(Load {
            ticket,
            source,
            asset,
            manifest: None,
            pin: None,
            state: State::Queued(Wait::Now),
            retried_capture: false,
        });
        consumer.service_notifier()();
        Ok(ticket)
    }

    fn ticket_index(&self, ticket: AssetTicket) -> Result<usize, CookedError> {
        if ticket.owner != self.owner {
            return Err(CookedError::WrongOwner);
        }
        let index = ticket.slot as usize;
        self.slots
            .get(index)
            .and_then(Option::as_ref)
            .filter(|load| load.ticket == ticket)
            .map(|_| index)
            .ok_or(CookedError::StaleTicket)
    }

    fn take(&mut self, ticket: AssetTicket) -> Result<Option<CookedAsset>, CookedError> {
        let index = self.ticket_index(ticket)?;
        if !matches!(
            self.slots[index].as_ref().map(|load| &load.state),
            Some(State::Complete(_))
        ) {
            return Ok(None);
        }
        match self.slots[index].take().map(|load| load.state) {
            Some(State::Complete(result)) => result.map(Some),
            _ => Err(CookedError::StaleTicket),
        }
    }

    fn cancel(&mut self, consumer: &Consumer, ticket: AssetTicket) -> bool {
        if self.consumer_id != Some(consumer.id()) {
            return false;
        }
        let Ok(index) = self.ticket_index(ticket) else {
            return false;
        };
        if let Some(Load {
            state: State::Reading { id, .. },
            ..
        }) = self.slots[index].take()
        {
            self.pending.remove(&id);
            consumer.cancel(id);
        }
        true
    }

    fn runnable(&self) -> bool {
        self.slots
            .iter()
            .flatten()
            .any(|load| matches!(load.state, State::Queued(Wait::Now)))
    }

    fn advance(&mut self, consumer: &Consumer, steps: u32) -> bool {
        if self.consumer_id != Some(consumer.id()) || steps == 0 {
            return false;
        }
        for _ in 0..steps {
            let Some(index) = self.next_action(consumer) else {
                break;
            };
            self.cursor = (index + 1) % self.slots.len();
            let Some(mut load) = self.slots[index].take() else {
                continue;
            };
            if let Err(error) = self.submit_page(consumer, &mut load) {
                load.finish(consumer, Err(error));
            }
            self.slots[index] = Some(load);
        }
        self.next_action(consumer).is_some()
    }

    fn next_action(&self, consumer: &Consumer) -> Option<usize> {
        (0..self.slots.len())
            .map(|offset| (self.cursor + offset) % self.slots.len())
            .find(|&index| {
                let Some(load) = &self.slots[index] else {
                    return false;
                };
                match load.state {
                    State::Queued(Wait::Now) => true,
                    State::Queued(Wait::Source) => !matches!(
                        consumer.watch_source_status(load.source),
                        Some(SourceStatus::Opening)
                    ),
                    State::Queued(Wait::Capacity(epoch)) => {
                        consumer.capacity_epoch() != epoch
                            || consumer.source_status(load.source).is_none()
                    }
                    State::Queued(Wait::Budget(cost)) => {
                        fits(&self.global, cost) || consumer.source_status(load.source).is_none()
                    }
                    State::Reading { .. } => consumer.source_status(load.source).is_none(),
                    State::Complete(_) => false,
                }
            })
    }

    fn arm_capture_waits(&mut self, consumer: &Consumer) {
        for load in self.slots.iter_mut().flatten() {
            let State::Queued(Wait::Budget(cost)) = load.state else {
                continue;
            };
            if let Err(error) = consumer.set_texture_budget_wait(
                &self.device,
                Some(TextureWait::Capture),
                Some((cost, Cost::default())),
            ) {
                let error = match error {
                    StreamError::TooLarge => CookedError::TooLarge("asset decode retry peak"),
                    StreamError::Closed => CookedError::UnavailableSource(load.source),
                    _ => error.into(),
                };
                load.finish(consumer, Err(error));
            }
        }
    }

    fn enforce_page_ceiling(&mut self, consumer: &Consumer) {
        for load in self.slots.iter_mut().flatten() {
            if let State::Reading { id, .. } = load.state {
                let too_large = self
                    .pending
                    .get(&id)
                    .and_then(|pending| consumer.entry(pending.key))
                    .is_some_and(|entry| entry.decoded > self.limits.max_page_bytes);
                if too_large {
                    self.pending.remove(&id);
                    consumer.cancel(id);
                    load.finish(consumer, Err(CookedError::TooLarge("page body")));
                }
            }
        }
    }

    fn submit_page(&mut self, consumer: &Consumer, load: &mut Load) -> Result<(), CookedError> {
        match consumer.watch_source_status(load.source) {
            Some(SourceStatus::Opening) => {
                load.state = State::Queued(Wait::Source);
                return Ok(());
            }
            Some(SourceStatus::Failed(error)) => return Err(error.into()),
            Some(SourceStatus::Ready) => {}
            None => {
                if let State::Reading { id, .. } = load.state {
                    self.pending.remove(&id);
                    consumer.cancel(id);
                }
                return Err(CookedError::UnavailableSource(load.source));
            }
        }
        let pin = consumer
            .pin_source(load.source)
            .map_err(|_| CookedError::UnavailableSource(load.source))?;
        if load
            .pin
            .as_ref()
            .is_some_and(|prior| !Arc::ptr_eq(prior, &pin))
        {
            return Err(CookedError::UnavailableSource(load.source));
        }
        load.pin = Some(pin);
        let geometry = load
            .manifest
            .as_ref()
            .and_then(|prepared| prepared.manifest.geometry);
        let part = geometry.map_or_else(
            || load.asset.manifest_key(),
            |geometry| geometry.page_key(load.asset),
        );
        let key = ResourceKey {
            source: load.source,
            key: part,
        };
        let entry = consumer
            .entry(key)
            .ok_or(manifest::Error::Directory(part))?;
        let page_bytes = entry.decoded;
        let limits = self.limits.manifest;
        let hub = consumer.limits();
        let root = page_bytes <= hub.max_root_bytes;
        if page_bytes > self.limits.max_page_bytes
            || page_bytes > hub.max_page_bytes
            || (geometry.is_none() && !root)
        {
            return Err(CookedError::TooLarge("page body"));
        }

        let (capture_bytes, prior) = if let Some(prepared) = &load.manifest {
            let reference =
                geometry.ok_or(manifest::Error::Invalid("missing geometry reference"))?;
            let capture = if entry.payload == INDEX_PAYLOAD {
                GeometryIndex::check_entry(load.asset, reference, &entry, limits)?;
                if standalone_entry(consumer, key) != Some(entry) {
                    return Err(manifest::Error::Directory(part).into());
                }
                add_bytes(
                    GeometryIndex::capture_bytes(page_bytes, self.geometry_limits(consumer))?,
                    INDEX_CHARGE_OVERHEAD,
                )?
            } else {
                reference.check_entry(load.asset, &entry, limits)?;
                geometry_capture_bytes(page_bytes, &prepared.manifest, limits)?
            };
            (capture, prepared.charge.bytes())
        } else {
            load.asset.check_manifest_entry(&entry, limits)?;
            (manifest_capture_bytes(page_bytes, limits)?, 0)
        };
        let peak_bytes = add_bytes(capture_bytes, prior)?;
        if peak_bytes > self.retained.cap().cpu {
            return Err(CookedError::TooLarge("detached asset data"));
        }
        // The private retained budget is deliberately bounded independently of the hub.
        // Existing assets must be released before retrying an exhausted retained budget.
        if !fits(&self.retained, cpu(capture_bytes)) {
            return Err(SessionError::Capacity.into());
        }
        let retry_cost = consumer
            .capture_headroom(page_bytes, root)?
            .checked_add(cpu(peak_bytes))
            .ok_or(CookedError::TooLarge("asset decode peak"))?;
        let charge =
            match AssetCharge::capture(consumer, &self.retained, capture_bytes, page_bytes, root) {
                Ok(charge) => charge,
                Err(StreamError::Backpressure) => return load.wait_for_capture(retry_cost),
                Err(StreamError::TooLarge) => {
                    return Err(CookedError::TooLarge("asset decode peak"));
                }
                Err(error) => return Err(error.into()),
            };

        let request_epoch = self
            .next_request
            .checked_add(1)
            .ok_or(SessionError::IdentityExhausted)?;
        let stamp = TargetStamp {
            scene_id: load.ticket.scene,
            slot: load.ticket.slot,
            generation: load.ticket.serial as u32,
            logical_revision: load.asset.revision,
            device_generation: load.ticket.device_generation,
            request_epoch,
        };
        let epoch = consumer.capacity_epoch();
        let priority = if root {
            Priority::ROOT
        } else {
            Priority::VISIBLE_MISSING
        };
        match consumer.request_cooked(key, stamp, priority) {
            Ok(id) => {
                self.next_request = request_epoch;
                self.pending.insert(
                    id,
                    Pending {
                        ticket: load.ticket,
                        key,
                        stamp,
                    },
                );
                load.state = State::Reading {
                    id,
                    charge,
                    entry,
                    retry_cost,
                };
            }
            Err(StreamError::Backpressure) => {
                consumer.wake_on_capacity_change(epoch)?;
                load.state = State::Queued(Wait::Capacity(epoch));
            }
            Err(StreamError::TooLarge) => return Err(CookedError::TooLarge("page request")),
            Err(error) => return Err(error.into()),
        }
        Ok(())
    }

    fn deliver(
        &mut self,
        consumer: &Consumer,
        request: RequestId,
        target: TargetStamp,
        key: ResourceKey,
        result: Result<PageLease, StreamError>,
    ) {
        if self.consumer_id != Some(consumer.id()) {
            return;
        }
        let Some(&pending) = self.pending.get(&request) else {
            return;
        };
        if pending.key != key || pending.stamp != target {
            return;
        }
        let Ok(index) = self.ticket_index(pending.ticket) else {
            return;
        };
        let Some(mut load) = self.slots[index].take() else {
            return;
        };
        let state = std::mem::replace(&mut load.state, State::Queued(Wait::Now));
        if let State::Reading {
            id,
            charge,
            entry,
            retry_cost,
        } = state
        {
            if id != request {
                load.state = State::Reading {
                    id,
                    charge,
                    entry,
                    retry_cost,
                };
                self.slots[index] = Some(load);
                return;
            }
            self.pending.remove(&request);
            let captured = match result {
                Ok(lease) if lease.key() == key && lease.entry() == entry => {
                    self.capture_page(consumer, &mut load, charge, &lease)
                }
                Ok(_) => Err(manifest::Error::Directory(key.key).into()),
                Err(StreamError::Backpressure) => {
                    drop(charge);
                    load.wait_for_capture(retry_cost).map(|()| None)
                }
                Err(error) => Err(error.into()),
            };
            match captured {
                Ok(Some(asset)) => load.finish(consumer, Ok(asset)),
                Ok(None) => {}
                Err(error) => load.finish(consumer, Err(error)),
            }
        } else {
            load.state = state;
        }
        self.slots[index] = Some(load);
    }

    fn capture_page(
        &self,
        consumer: &Consumer,
        load: &mut Load,
        charge: AssetCharge,
        lease: &PageLease,
    ) -> Result<Option<CookedAsset>, CookedError> {
        let pin = load
            .pin
            .as_ref()
            .ok_or(CookedError::UnavailableSource(load.source))?;
        let current = consumer
            .pin_source(load.source)
            .map_err(|_| CookedError::UnavailableSource(load.source))?;
        if !Arc::ptr_eq(&current, pin) {
            return Err(CookedError::UnavailableSource(load.source));
        }
        let limits = self.limits.manifest;
        let lookup = |key| consumer.entry(key);
        if let Some(prepared) = load.manifest.take() {
            let reference = prepared
                .manifest
                .geometry
                .ok_or(manifest::Error::Invalid("missing geometry reference"))?;
            let (geometry, bytes) = if lease.entry().payload == INDEX_PAYLOAD {
                let index = GeometryIndex::from_lease(
                    load.source,
                    load.asset,
                    reference,
                    self.geometry_limits(consumer),
                    lease,
                    |key| standalone_entry(consumer, key),
                )?;
                if index.primitives().iter().any(|primitive| {
                    primitive
                        .material
                        .is_some_and(|id| id as usize >= prepared.manifest.materials.len())
                }) {
                    return Err(manifest::Error::Invalid("geometry placement material").into());
                }
                let bytes = add_bytes(index.retained_bytes(), INDEX_CHARGE_OVERHEAD)?;
                (AssetGeometry::Paged(Box::new(index)), bytes)
            } else {
                let geometry =
                    reference.from_lease(load.source, load.asset, limits, lease, lookup)?;
                // Validate material mappings without keeping temporary ModelData arrays.
                drop(geometry.to_model(&prepared.manifest, limits)?);
                let bytes = geometry_bytes(&geometry)?;
                (AssetGeometry::Legacy(geometry), bytes)
            };
            let charge = Arc::new(charge.shrink(bytes)?);
            return self
                .ready(consumer, load, prepared, Some((geometry, charge)))
                .map(Some);
        }

        let manifest = AssetManifest::from_lease(load.source, load.asset, limits, lease, lookup)?;
        let charge = charge.shrink(manifest_bytes(&manifest)?)?;
        let prepared = PreparedManifest { manifest, charge };
        if prepared.manifest.geometry.is_some() {
            load.manifest = Some(prepared);
            Ok(None)
        } else {
            self.ready(consumer, load, prepared, None).map(Some)
        }
    }

    fn geometry_limits(&self, consumer: &Consumer) -> GeometryLimits {
        let mut limits = self.limits.geometry;
        let max_page_bytes = consumer.limits().max_page_bytes;
        limits.max_index_bytes = limits.max_index_bytes.min(max_page_bytes);
        limits.max_page_bytes = limits.max_page_bytes.min(max_page_bytes);
        limits
    }

    fn ready(
        &self,
        consumer: &Consumer,
        load: &Load,
        prepared: PreparedManifest,
        geometry: Option<(AssetGeometry, Arc<AssetCharge>)>,
    ) -> Result<CookedAsset, CookedError> {
        let geometry_upload_bytes =
            install_upload_bytes(&prepared.manifest, geometry.as_ref().map(|pair| &pair.0))?;
        if geometry_upload_bytes > self.limits.max_upload_bytes {
            return Err(CookedError::TooLarge("scene install upload"));
        }
        let (geometry, geometry_charge) = geometry
            .map(|(geometry, charge)| (Some(geometry), Some(charge)))
            .unwrap_or_default();
        let mut uv_spans = Vec::new();
        if let Some(geometry) = geometry.as_ref().and_then(AssetGeometry::legacy) {
            uv_spans
                .try_reserve_exact(geometry.meshes().len())
                .map_err(|_| StreamError::Allocation)?;
            uv_spans.extend(geometry.meshes().iter().map(|mesh| mesh_uv_spans(mesh)));
        }
        Ok(CookedAsset(Arc::new(AssetData {
            source: load.source,
            pin: load
                .pin
                .clone()
                .ok_or(CookedError::UnavailableSource(load.source))?,
            manifest: prepared.manifest,
            geometry,
            uv_spans,
            geometry_upload_bytes,
            geometry_charge,
            _manifest_charge: prepared.charge,
            global: self.global.clone(),
            retained: self.retained.clone(),
            scene_headroom: consumer.capture_headroom(0, true)?,
            limits: self.limits.clone(),
        })))
    }
}

impl Load {
    fn finish(&mut self, consumer: &Consumer, result: Result<CookedAsset, CookedError>) {
        self.manifest = None;
        self.pin = None;
        self.state = State::Complete(result);
        consumer.service_notifier()();
    }

    fn wait_for_capture(&mut self, cost: Cost) -> Result<(), CookedError> {
        if self.retried_capture {
            return Err(StreamError::Backpressure.into());
        }
        // Release partial typed data before waiting. The exact peak predicate
        // includes that data, so this load cannot hold room needed by its retry.
        self.manifest = None;
        self.retried_capture = true;
        self.state = State::Queued(Wait::Budget(cost));
        Ok(())
    }
}

// The index accounts for its own allocation. Also keep the separate shared
// reservation record and its strong/weak reference counts charged.
const INDEX_CHARGE_OVERHEAD: u64 = 64;

fn standalone_entry(consumer: &Consumer, key: ResourceKey) -> Option<Entry> {
    if consumer.parent(key).is_some() || consumer.dependency(key, 0).is_some() {
        return None;
    }
    consumer.entry(key)
}

fn fits(budget: &Budget, cost: Cost) -> bool {
    budget
        .cap()
        .checked_sub(budget.used())
        .and_then(|room| room.checked_sub(cost))
        .is_some()
}

fn add_bytes(a: u64, b: u64) -> Result<u64, CookedError> {
    a.checked_add(b)
        .ok_or(CookedError::TooLarge("allocation size"))
}

fn array_bytes<T>(count: usize) -> Result<u64, CookedError> {
    let bytes = size_of::<T>()
        .checked_mul(count)
        .ok_or(CookedError::TooLarge("allocation size"))?;
    Ok(bytes as u64)
}

// Wire minimums constrain allocations even for untrusted record counts.
// V1 uses 60 bytes per material, 69 per texture and 36 per variant.
fn manifest_capture_bytes(bytes: u64, limits: manifest::Limits) -> Result<u64, CookedError> {
    let records = |minimum: u64, limit: u32| (bytes / minimum).min(u64::from(limit)) as usize;
    let materials = records(60, limits.max_materials);
    let textures = records(69, limits.max_textures);
    let variants = records(36, limits.max_variants);
    add_bytes(
        bytes + size_of::<AssetData>() as u64 + 64,
        array_bytes::<manifest::Material>(materials)?
            + array_bytes::<CookedTexture>(textures)?
            + array_bytes::<TextureVariant>(variants)?
            + manifest_validation_bytes(materials, variants)?,
    )
}

fn manifest_validation_bytes(materials: usize, variants: usize) -> Result<u64, CookedError> {
    // HashSet tables for material/variant IDs, including bucket rounding and
    // control bytes. The validator reserves whole table capacities once.
    add_bytes(
        256 + array_bytes::<Option<u32>>(materials)? * 4,
        (array_bytes::<crate::streaming::ktx2::TextureVariantKey>(variants)? + variants as u64) * 4,
    )
}

fn manifest_bytes(manifest: &AssetManifest) -> Result<u64, CookedError> {
    let mut bytes = size_of::<AssetData>() as u64
        + 64
        + array_bytes::<manifest::Material>(manifest.materials.capacity())?
        + array_bytes::<CookedTexture>(manifest.textures.capacity())?;
    for material in &manifest.materials {
        bytes = add_bytes(bytes, label_bytes(&material.factors.name))?;
    }
    for texture in &manifest.textures {
        bytes = add_bytes(bytes, label_bytes(&texture.name))?;
        bytes = add_bytes(
            bytes,
            array_bytes::<TextureVariant>(texture.preferred.capacity())?,
        )?;
    }
    Ok(bytes)
}

fn geometry_capture_bytes(
    bytes: u64,
    manifest: &AssetManifest,
    limits: manifest::Limits,
) -> Result<u64, CookedError> {
    // Minimum V1 mesh is one standard vertex plus the wire mesh header.
    let meshes = (bytes / 59).min(u64::from(limits.max_meshes)) as usize;
    let primitives = (bytes / 73).min(u64::from(limits.max_primitives)) as usize;
    let materials = manifest.materials.len();
    let variants = manifest
        .textures
        .iter()
        .map(|texture| texture.preferred.len() + 1)
        .sum();
    let material_labels = manifest
        .materials
        .iter()
        .map(|m| label_bytes(&m.factors.name))
        .sum::<u64>();
    add_bytes(
        add_bytes(bytes, bytes)?,
        128 + array_bytes::<(
            Arc<MeshData>,
            MeshData,
            [VertexAttribute; 8],
            [usize; 2],
            Option<[f32; 2]>,
        )>(meshes)?
            + array_bytes::<(GeometryPrimitive, ModelPrimitive)>(primitives)?
            + array_bytes::<MaterialDesc>(materials)?
            + material_labels
            + manifest_validation_bytes(materials, variants)?,
    )
}

fn geometry_bytes(geometry: &Geometry) -> Result<u64, CookedError> {
    // Geometry::decode reserves both tables and all index/vertex vectors
    // exactly. Mesh layout attributes use the actual capacity.
    let mut bytes = 128
        + array_bytes::<(Arc<MeshData>, Option<[f32; 2]>)>(geometry.meshes().len())?
        + array_bytes::<GeometryPrimitive>(geometry.primitives().len())?;
    for mesh in geometry.meshes() {
        bytes = add_bytes(
            bytes,
            (2 * size_of::<usize>() + size_of::<MeshData>()) as u64,
        )?;
        bytes = add_bytes(
            bytes,
            array_bytes::<VertexAttribute>(mesh.layout.attributes.capacity())?,
        )?;
        bytes = add_bytes(bytes, mesh.vertex_data.capacity() as u64)?;
        let index_bytes = match &mesh.indices {
            Some(engine_core::Indices::U16(indices)) => array_bytes::<u16>(indices.capacity())?,
            Some(engine_core::Indices::U32(indices)) => array_bytes::<u32>(indices.capacity())?,
            None => 0,
        };
        bytes = add_bytes(bytes, index_bytes)?;
    }
    for primitive in geometry.primitives() {
        bytes = add_bytes(bytes, label_bytes(&primitive.name))?;
    }
    Ok(bytes)
}

fn mesh_uv_spans(mesh: &MeshData) -> Option<[f32; 2]> {
    let uv = mesh.layout.attributes.iter().find(|attribute| {
        attribute.semantic == VertexSemantic::TexCoord(0)
            && attribute.format == VertexFormat::Float32x2
    })?;
    let mut spans = [f32::INFINITY; 2];
    let read = |vertex: u32| -> Option<[f32; 2]> {
        let offset = (vertex as usize)
            .checked_mul(mesh.layout.stride as usize)?
            .checked_add(uv.offset as usize)?;
        let bytes = mesh.vertex_data.get(offset..offset.checked_add(8)?)?;
        Some([
            f32::from_ne_bytes(bytes[..4].try_into().ok()?),
            f32::from_ne_bytes(bytes[4..].try_into().ok()?),
        ])
    };
    for [a, b, c] in mesh.triangles() {
        let [a, b, c] = [read(a)?, read(b)?, read(c)?];
        for axis in 0..2 {
            let span = a[axis].max(b[axis]).max(c[axis]) - a[axis].min(b[axis]).min(c[axis]);
            spans[axis] = spans[axis].min(span);
        }
    }
    spans.iter().all(|span| span.is_finite()).then_some(spans)
}

fn label_bytes(label: &Option<String>) -> u64 {
    label.as_ref().map_or(0, |label| label.capacity() as u64)
}

fn install_upload_bytes(
    manifest: &AssetManifest,
    geometry: Option<&AssetGeometry>,
) -> Result<u64, CookedError> {
    let mut bytes = manifest
        .textures
        .iter()
        .map(|texture| u64::from(placeholder_format(texture).bytes_per_pixel()))
        .sum::<u64>();
    let needs_default = geometry.is_some_and(|geometry| {
        geometry
            .primitives()
            .iter()
            .any(|primitive| primitive.material.is_none())
    });
    let materials = manifest.materials.len() + usize::from(needs_default);
    bytes = add_bytes(bytes, array_bytes::<PbrParams>(materials)?)?;
    if let Some(geometry) = geometry.and_then(AssetGeometry::legacy) {
        for mesh in geometry.meshes() {
            bytes = add_bytes(bytes, mesh.vertex_data.len() as u64)?;
            if let Some(indices) = &mesh.indices {
                bytes = add_bytes(bytes, (indices.as_bytes().len() as u64).next_multiple_of(4))?;
            }
        }
    }
    Ok(bytes)
}

#[cfg(test)]
pub(super) mod tests;

#[cfg(test)]
mod playback_tests;
