use std::ops::Bound::{Excluded, Unbounded};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::streaming::{
    Cost, Entry, Event, PageLease, Priority, RequestId, ResourceKey, SourceStatus, StreamError,
    TargetStamp,
};

use super::{
    AllocationId, PageClient, PendingResource, ResidentLease, ResourceDescriptor, SessionError,
    StagingHold, StreamSession, SubmittedFrame, Usage, increment,
};

/// Exact identity and padded byte extent of one Scene storage-buffer slot.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct BufferTarget {
    /// Identity of the CPU Scene that owns the logical buffer.
    pub scene_id: u64,
    /// Slot index within the Scene.
    pub slot: u32,
    /// Handle generation within this slot.
    pub generation: u32,
    /// The buffer's write revision, including partial CPU edits.
    pub logical_revision: u64,
    /// Actual padded binding size, as reported by the Scene.
    pub size: u64,
    /// Effective renderer device generation.
    pub device_generation: u64,
}

impl BufferTarget {
    fn slot(self) -> BufferSlot {
        BufferSlot(self.scene_id, self.slot)
    }

    fn stamp(self, epoch: u64) -> TargetStamp {
        TargetStamp {
            scene_id: self.scene_id,
            slot: self.slot,
            generation: self.generation,
            logical_revision: self.logical_revision,
            device_generation: self.device_generation,
            request_epoch: epoch,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct BufferSlot(u64, u32);

/// Main state of a logical buffer demand. A previous resident can survive a replacement failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum BufferStatus {
    /// Waiting for source publication or scheduler headroom.
    Waiting,
    /// Request accepted by the asynchronous worker.
    Requested,
    /// Verified page ready for admission, or already being staged for this exact target.
    Ready,
    /// Current stream content has a submitted physical resident.
    Resident,
    /// A trim selected the Scene fallback until the caller rebinds.
    Evicted,
    /// The current version failed. Explicit rebind or a different version may retry.
    Failed,
}

/// Bounded work and valid changes observed in one session service call.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ServiceReport {
    /// An exact active request delivered a valid page.
    pub changed: bool,
    /// Scheduler events drained, including open events.
    pub count: u32,
    /// Sum of successful page bytes delivered by the scheduler.
    pub bytes: u64,
    /// Next event size if it exceeded the remaining byte allowance.
    pub next_required: Option<u64>,
    /// Additional service can make bounded progress without waiting for a new worker event.
    pub more: bool,
}

struct BindingIdentity {
    epoch: u64,
    active: AtomicBool,
}

impl BindingIdentity {
    fn new(epoch: u64) -> Self {
        Self {
            epoch,
            active: AtomicBool::new(true),
        }
    }

    fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    fn invalidate(&self) {
        self.active.store(false, Ordering::Release);
    }
}

pub(super) struct Binding {
    target: BufferTarget,
    key: ResourceKey,
    identity: Arc<BindingIdentity>,
    demand: Demand,
    resident: Option<ResidentLease>,
    recency: u64,
}

enum Demand {
    Waiting,
    Requested(RequestId),
    Ready(Arc<PageLease>),
    Resident,
    Evicted,
    Failed(SessionError),
}

impl Binding {
    pub(super) fn is_ready(&self) -> bool {
        matches!(self.demand, Demand::Ready(_))
    }

    pub(super) fn resident(&self) -> Option<&ResidentLease> {
        self.resident.as_ref()
    }

    fn cancel(&mut self, consumer: &crate::streaming::Consumer) {
        self.identity.invalidate();
        if let Demand::Requested(request) = self.demand {
            consumer.cancel(request);
        }
    }

    fn status(&self) -> BufferStatus {
        match self.demand {
            Demand::Waiting => BufferStatus::Waiting,
            Demand::Requested(_) => BufferStatus::Requested,
            Demand::Ready(_) => BufferStatus::Ready,
            Demand::Resident => BufferStatus::Resident,
            Demand::Evicted => BufferStatus::Evicted,
            Demand::Failed(_) => BufferStatus::Failed,
        }
    }
}

/// Validated whole-buffer page and dual-ledger reservation before backend staging.
#[must_use]
pub struct PendingBuffer {
    target: BufferTarget,
    identity: Arc<BindingIdentity>,
    page: Arc<PageLease>,
    resource: PendingResource,
    staging: StagingHold,
}

impl PendingBuffer {
    /// Exact target for this page.
    pub fn target(&self) -> BufferTarget {
        self.target
    }

    /// Verified bytes for the full padded buffer.
    pub fn bytes(&self) -> &[u8] {
        self.page.bytes()
    }

    /// Shares the admitted staging charge with the physical CPU upload bytes.
    pub(crate) fn staging_hold(&self) -> StagingHold {
        self.staging.clone()
    }

    pub(super) fn retain<T: Send + Sync + 'static>(
        self,
        backend_resource: T,
    ) -> Result<(BufferCandidate, StagingHold), SessionError> {
        if !self.identity.is_active() {
            return Err(SessionError::StaleTarget);
        }
        self.page.mark_used();
        let lease = self.resource.retain_unstaged(backend_resource)?;
        Ok((
            BufferCandidate {
                target: self.target,
                identity: self.identity,
                lease,
            },
            self.staging,
        ))
    }
}

/// Opaque physical candidate for one exact target and request epoch.
///
/// This is suitable for choosing a renderer-local mirror for the same frame. Publication to
/// later frames additionally requires the trusted host's actual submission receipt.
#[derive(Clone)]
pub struct BufferCandidate {
    target: BufferTarget,
    identity: Arc<BindingIdentity>,
    lease: ResidentLease,
}

impl BufferCandidate {
    /// Logical target revision, slot and device.
    pub fn target(&self) -> BufferTarget {
        self.target
    }

    /// Physical identity and lifetime of the candidate.
    pub fn lease(&self) -> &ResidentLease {
        &self.lease
    }

    pub(super) fn epoch(&self) -> u64 {
        self.identity.epoch
    }

    pub(super) fn is_current(&self) -> bool {
        self.identity.is_active()
    }
}

impl StreamSession {
    /// Registers an explicit demand for a whole `Bytes` page matching the actual padded size.
    ///
    /// A changed key for the identical target preserves its previous resident. An identical
    /// active binding is a no-op. Rebinding an evicted or failed demand creates a new epoch.
    pub fn bind_buffer(
        &mut self,
        target: BufferTarget,
        key: ResourceKey,
    ) -> Result<bool, SessionError> {
        self.require_host()?;
        self.timeline.require_generation(target.device_generation)?;
        if target.size < 16 || !target.size.is_multiple_of(4) || key.key.kind != 1 {
            return Err(SessionError::InvalidBufferPage);
        }
        if target.size > self.limits.max_buffer_bytes {
            return Err(SessionError::TooLarge);
        }
        let minimum = buffer_cost(target.size, 2)?;
        if self.global.cap().checked_sub(minimum).is_none()
            || self.device.cap().checked_sub(minimum).is_none()
        {
            return Err(SessionError::TooLarge);
        }
        if matches!(
            self.consumer.source_status(key.source),
            Some(SourceStatus::Ready)
        ) && !self
            .consumer
            .entry(key)
            .is_some_and(|entry| valid_entry(entry, target, key))
        {
            return Err(SessionError::InvalidBufferPage);
        }

        let slot = target.slot();
        if let Some(binding) = self.bindings.get(&slot) {
            if binding.target == target
                && binding.key == key
                && !matches!(binding.demand, Demand::Evicted | Demand::Failed(_))
            {
                return Ok(false);
            }
        } else if self.bindings.len() >= self.limits.max_bindings {
            return Err(SessionError::Capacity);
        }
        let identity = Arc::new(BindingIdentity::new(increment(&mut self.next_request)?));
        let mut binding = Binding {
            target,
            key,
            identity,
            demand: Demand::Waiting,
            resident: None,
            recency: 0,
        };
        if let Some(mut previous) = self.bindings.remove(&slot) {
            previous.cancel(&self.consumer);
            if previous.target == target {
                binding.resident = previous.resident;
                binding.recency = previous.recency;
            } else if previous.resident.is_some() {
                self.bump_epoch();
            }
        }
        self.bindings.insert(slot, binding);
        self.clear_idle_page_waits();
        Ok(true)
    }

    /// Cancels and removes one exact target, reverting its mirror to the Scene fallback.
    pub fn unbind_buffer(&mut self, target: BufferTarget) -> bool {
        if !self
            .bindings
            .get(&target.slot())
            .is_some_and(|binding| binding.target == target)
        {
            return false;
        }
        let Some(mut removed) = self.bindings.remove(&target.slot()) else {
            return false;
        };
        removed.cancel(&self.consumer);
        if removed.resident.is_some() {
            self.bump_epoch();
        }
        self.clear_idle_page_waits();
        true
    }

    /// Removes targets the renderer no longer recognizes. Call before service and encoding.
    pub fn retain_buffers(&mut self, mut current: impl FnMut(BufferTarget) -> bool) -> usize {
        let mut removed = 0;
        let mut invalidate = false;
        self.bindings.retain(|_, binding| {
            if current(binding.target) {
                return true;
            }
            binding.cancel(&self.consumer);
            invalidate |= binding.resident.is_some();
            removed += 1;
            false
        });
        if invalidate {
            self.bump_epoch();
        }
        if removed != 0 {
            self.clear_idle_page_waits();
        }
        removed
    }

    /// Current demand status for this exact target.
    pub fn buffer_status(&self, target: BufferTarget) -> Option<BufferStatus> {
        self.binding(target).map(Binding::status)
    }

    /// Failure associated with the current demand, if any.
    pub fn buffer_error(&self, target: BufferTarget) -> Option<&SessionError> {
        match &self.binding(target)?.demand {
            Demand::Failed(error) => Some(error),
            _ => None,
        }
    }

    /// Current submitted resident for an exact target, updating its LRU recency.
    pub fn buffer_resident(&mut self, target: BufferTarget) -> Option<ResidentLease> {
        self.timeline
            .require_generation(target.device_generation)
            .ok()?;
        self.recency = self.recency.saturating_add(1);
        let binding = self.bindings.get_mut(&target.slot())?;
        if binding.target != target {
            return None;
        }
        let resident = binding.resident.clone()?;
        binding.recency = self.recency;
        Some(resident)
    }

    /// Attempts bounded worker demand and drains verified events, without performing any I/O.
    pub fn service(&mut self, max_events: u32, max_bytes: u64) -> ServiceReport {
        self.service_inner(max_events, max_bytes, None)
    }

    pub(super) fn service_inner(
        &mut self,
        max_events: u32,
        max_bytes: u64,
        mut pages: Option<&mut dyn PageClient>,
    ) -> ServiceReport {
        let generation = self.device_generation();
        let mixed = pages.is_some();
        let mut changed = false;
        let deliver = |event| {
            let Event::Page {
                request,
                target,
                key,
                result,
            } = event
            else {
                return;
            };
            if key.key.kind != 1 {
                if let Some(client) = pages.as_deref_mut() {
                    client.deliver(&self.consumer, request, target, key, result);
                }
                return;
            }
            let slot = BufferSlot(target.scene_id, target.slot);
            let Some(binding) = self.bindings.get_mut(&slot) else {
                return;
            };
            if generation != Some(target.device_generation)
                || binding.target.stamp(binding.identity.epoch) != target
                || binding.key != key
                || !matches!(binding.demand, Demand::Requested(active) if active == request)
            {
                return;
            }
            binding.demand = match result {
                Ok(page)
                    if page.key() == key
                        && valid_entry(page.entry(), binding.target, key)
                        && page.bytes().len() as u64 == binding.target.size =>
                {
                    changed = true;
                    Demand::Ready(Arc::new(page))
                }
                Ok(_) => Demand::Failed(SessionError::InvalidBufferPage),
                Err(error) => Demand::Failed(error.into()),
            };
        };
        let report = if mixed {
            self.consumer.drain_mixed(max_events, max_bytes, deliver)
        } else {
            self.consumer.drain(max_events, max_bytes, deliver)
        };

        let mut pages_first = self.pages_first;
        if mixed && max_events != 0 {
            self.pages_first = !pages_first;
        }
        let mut buffer = self.next_waiting_buffer(generation, mixed);
        let mut more_pages = false;
        let mut probed_pages = false;
        for _ in 0..max_events {
            let prefer_pages = pages_first || buffer.is_none();
            if let Some(client) = pages
                .as_deref_mut()
                .filter(|client| prefer_pages && (!probed_pages || more_pages || client.runnable()))
            {
                pages_first = false;
                probed_pages = true;
                more_pages = client.advance(&self.consumer, 1);
            } else if let Some((slot, status)) = buffer.take() {
                pages_first = true;
                if self.advance_buffer(slot, status) {
                    buffer = self.next_waiting_buffer(generation, mixed);
                }
            } else {
                break;
            }
        }
        // A worker wake can make a page ready to retry before the client has observed it.
        // If buffers took the whole grant, give the other family a single service probe.
        let more = max_events != 0
            && (buffer.is_some()
                || more_pages
                || (mixed && !probed_pages)
                || (report.more
                    && (mixed || report.next_required.is_none_or(|bytes| bytes <= max_bytes))));
        ServiceReport {
            changed,
            count: report.count,
            bytes: report.bytes,
            next_required: report.next_required,
            more,
        }
    }

    fn next_waiting_buffer(
        &self,
        generation: Option<u64>,
        mixed: bool,
    ) -> Option<(BufferSlot, SourceStatus)> {
        let generation = generation?;
        let ready = |(&slot, binding): (&BufferSlot, &Binding)| {
            if binding.target.device_generation != generation
                || !matches!(binding.demand, Demand::Waiting)
            {
                return None;
            }
            let status = self.consumer.watch_source_status(binding.key.source)?;
            (!matches!(status, SourceStatus::Opening)).then_some((slot, status))
        };
        if let Some(cursor) = self.buffer_cursor.filter(|_| mixed) {
            self.bindings
                .range((Excluded(cursor), Unbounded))
                .find_map(ready)
                .or_else(|| self.bindings.range(..=cursor).find_map(ready))
        } else {
            self.bindings.iter().find_map(ready)
        }
    }

    fn advance_buffer(&mut self, slot: BufferSlot, status: SourceStatus) -> bool {
        self.buffer_cursor = Some(slot);
        let Some(binding) = self.bindings.get_mut(&slot) else {
            return true;
        };
        if let SourceStatus::Failed(error) = status {
            binding.demand = Demand::Failed(error.into());
            return true;
        }
        if !self
            .consumer
            .entry(binding.key)
            .is_some_and(|entry| valid_entry(entry, binding.target, binding.key))
        {
            binding.demand = Demand::Failed(SessionError::InvalidBufferPage);
            return true;
        }
        let epoch = self.consumer.capacity_epoch();
        match self.consumer.request(
            binding.key,
            binding.target.stamp(binding.identity.epoch),
            Priority::ROOT,
        ) {
            Ok(request) => binding.demand = Demand::Requested(request),
            Err(StreamError::SourceNotReady(_)) => {}
            Err(StreamError::Backpressure) => {
                let _ = self.consumer.wake_on_capacity_change(epoch);
                return false;
            }
            Err(error) => binding.demand = Demand::Failed(error.into()),
        }
        true
    }

    /// Whether this target can likely be prepared without waiting on a separate draw.
    ///
    /// Check this before OnDemand frame eligibility. For temporary byte or slot shortages a
    /// bounded one-shot worker wake rechecks the two ledgers. The eventual prepare is authoritative.
    pub fn buffer_may_prepare(&self, target: BufferTarget) -> bool {
        let Some(binding) = self.binding(target) else {
            return false;
        };
        if !binding.is_ready() {
            return false;
        }
        let Ok(cost) = buffer_cost(target.size, 2) else {
            return false;
        };
        if self.global.cap().checked_sub(cost).is_none()
            || self.device.cap().checked_sub(cost).is_none()
            || !self
                .timeline
                .buffer_frame_available(target, binding.identity.epoch)
        {
            return false;
        }

        let available = |ledger: &crate::streaming::Budget| {
            ledger
                .used()
                .checked_add(cost)
                .is_some_and(|used| ledger.cap().checked_sub(used).is_some())
        };
        let ready = available(&self.global) && available(&self.device);
        if !ready {
            let _ = self.consumer.set_page_budget_wait(&self.device, Some(cost));
        }
        ready
    }

    /// Reserves GPU and staging capacity before creating a buffer mirror and copying its bytes.
    ///
    /// A Ready page remains pinned on retryable failure. The peak includes the host's staged
    /// CPU copy and a separate backend staging copy during flush. No whole Scene copy is needed.
    pub fn prepare_buffer(
        &mut self,
        target: BufferTarget,
    ) -> Result<Option<PendingBuffer>, SessionError> {
        self.timeline.require_generation(target.device_generation)?;
        let Some(binding) = self.binding(target) else {
            return Err(SessionError::StaleTarget);
        };
        let Demand::Ready(page) = &binding.demand else {
            return Ok(None);
        };
        if self.timeline.has_candidate(target, binding.identity.epoch) {
            return Ok(None);
        }
        let page = page.clone();
        let identity = binding.identity.clone();
        let key = binding.key;
        let cost = buffer_cost(target.size, 1)?;
        let charged = self.reserve_without_wake(cost);
        if matches!(charged, Err(SessionError::Budget(_))) {
            // Arm from the failed attempt. The worker rechecks after registration.
            let _ = self.consumer.set_page_budget_wait(&self.device, Some(cost));
        }
        let allocation = charged?;
        let descriptor = ResourceDescriptor::buffer(target.size, Usage::COPY_DST | Usage::STORAGE);
        let id = self.allocation_id(target.device_generation)?;
        let mut resource = PendingResource::new(
            id,
            key,
            target.logical_revision,
            descriptor,
            allocation,
            cost.staging,
        )?;
        let staging = resource.take_staging().ok_or(SessionError::FrameState)?;
        Ok(Some(PendingBuffer {
            target,
            identity,
            page,
            resource,
            staging,
        }))
    }

    /// Publishes each exact matching candidate once, after actual host submission.
    ///
    /// The validator must compare against the live Scene, including buffer write revision.
    pub fn publish_buffers(
        &mut self,
        submitted: &mut SubmittedFrame,
        mut current: impl FnMut(BufferTarget) -> bool,
    ) -> Result<usize, SessionError> {
        if submitted.id().owner != self.owner() {
            return Err(SessionError::WrongOwner);
        }
        let generation = self.device_generation();
        let mut count = 0;
        for candidate in std::mem::take(&mut submitted.candidates) {
            let target = candidate.target;
            if generation != Some(target.device_generation)
                || !candidate.is_current()
                || !current(target)
            {
                continue;
            }
            let Some(binding) = self.bindings.get_mut(&target.slot()) else {
                continue;
            };
            if binding.target != target
                || !Arc::ptr_eq(&binding.identity, &candidate.identity)
                || binding.key != candidate.lease.key()
                || !binding.is_ready()
            {
                continue;
            }
            self.recency = self.recency.saturating_add(1);
            binding.recency = self.recency;
            binding.resident = Some(candidate.lease);
            binding.demand = Demand::Resident;
            count += 1;
        }
        if count != 0 {
            self.bump_epoch();
            self.clear_idle_page_waits();
        }
        Ok(count)
    }

    pub(crate) fn supports_cooked_recording(&self) -> bool {
        self.limits.max_passes >= 2 && self.limits.max_uses >= 2
    }

    pub(crate) fn stream_buffer_limit(&self) -> u64 {
        self.limits.max_buffer_bytes
    }

    pub(crate) fn stream_use_limit(&self) -> usize {
        self.limits.max_uses
    }

    pub(crate) fn tick_use_clock(&mut self) -> u64 {
        self.recency = self.recency.saturating_add(1);
        self.recency
    }

    pub(crate) fn note_buffer_use(
        &mut self,
        target: BufferTarget,
        allocation: AllocationId,
        clock: u64,
    ) {
        if let Some(binding) = self.bindings.get_mut(&target.slot())
            && binding.target == target
            && binding
                .resident()
                .is_some_and(|resident| resident.id() == allocation)
        {
            binding.recency = binding.recency.max(clock);
        }
    }

    pub(crate) fn logical_buffer_bytes(&self) -> u64 {
        self.logical_buffer_cost().gpu
    }

    pub(crate) fn logical_buffer_cost(&self) -> Cost {
        self.bindings.values().filter_map(Binding::resident).fold(
            Cost::default(),
            |mut cost, lease| {
                cost.gpu = cost.gpu.saturating_add(lease.bytes());
                cost.slots = cost.slots.saturating_add(1);
                cost
            },
        )
    }

    pub(crate) fn oldest_idle_buffer(&self) -> Option<(u64, BufferTarget)> {
        self.bindings
            .iter()
            .filter_map(|(&slot, binding)| {
                let resident = binding.resident()?;
                (!self.timeline.is_referenced(resident.id())).then_some((
                    binding.recency,
                    binding.key,
                    slot,
                    binding.target,
                ))
            })
            .min_by_key(|&(clock, key, slot, _)| (clock, key, slot))
            .map(|(clock, _, _, target)| (clock, target))
    }

    pub(crate) fn evict_idle_buffer(&mut self, target: BufferTarget) -> u64 {
        let Some(binding) = self.bindings.get_mut(&target.slot()) else {
            return 0;
        };
        if binding.target != target {
            return 0;
        }
        let Some(lease) = binding.resident() else {
            return 0;
        };
        if self.timeline.is_referenced(lease.id()) {
            return 0;
        }
        let bytes = lease.bytes();
        binding.cancel(&self.consumer);
        binding.resident = None;
        binding.demand = Demand::Evicted;
        self.bump_epoch();
        self.clear_idle_page_waits();
        bytes
    }

    /// Removes the least recently used idle residents down to the logical target, when possible.
    ///
    /// Active frame uses are protected. Independently retained mirrors remain charged until
    /// their owners release them. Trim restores Scene fallback until an explicit rebind.
    pub fn trim_gpu(&mut self, target_bytes: u64) -> u64 {
        let mut current = self
            .bindings
            .values()
            .filter_map(Binding::resident)
            .map(ResidentLease::bytes)
            .fold(0_u64, u64::saturating_add);
        let initial = current;
        if current <= target_bytes {
            return 0;
        }
        let mut victims: Vec<_> = self
            .bindings
            .iter()
            .filter_map(|(&slot, binding)| {
                let resident = binding.resident()?;
                (!self.timeline.is_referenced(resident.id())).then_some((
                    binding.recency,
                    binding.key,
                    slot,
                    resident.bytes(),
                ))
            })
            .collect();
        victims.sort_unstable();
        for (_, _, slot, bytes) in victims {
            if let Some(binding) = self.bindings.get_mut(&slot) {
                binding.cancel(&self.consumer);
                binding.resident = None;
                binding.demand = Demand::Evicted;
                current -= bytes;
                if current <= target_bytes {
                    break;
                }
            }
        }
        if current != initial {
            self.bump_epoch();
            self.clear_idle_page_waits();
        }
        initial - current
    }

    fn clear_idle_page_waits(&self) {
        if !self.bindings.values().any(Binding::is_ready) {
            let _ = self.consumer.set_page_budget_wait(&self.device, None);
        }
    }

    fn binding(&self, target: BufferTarget) -> Option<&Binding> {
        if self.device_generation() != Some(target.device_generation) {
            return None;
        }
        self.bindings
            .get(&target.slot())
            .filter(|binding| binding.target == target)
    }
}

fn buffer_cost(size: u64, slots: u32) -> Result<Cost, SessionError> {
    Ok(Cost {
        staging: size.checked_mul(2).ok_or(SessionError::TooLarge)?,
        gpu: size,
        slots,
        ..Cost::default()
    })
}

fn valid_entry(entry: Entry, target: BufferTarget, key: ResourceKey) -> bool {
    key.key == entry.key
        && key.key.kind == 1
        && entry.is_supported()
        && entry.stored == target.size
        && entry.decoded == target.size
}
