use std::mem::size_of;
use std::sync::atomic::{AtomicU32, AtomicU64};

use super::super::{Pack, Reservation, session::TextureWait};
use super::read_ahead::ReadAhead;
use super::*;

const RETAINED_TEXTURE_WAIT: usize = 3;

pub(super) const PAGE_OVERHEAD: u64 = (size_of::<Page>() + 2 * size_of::<usize>()) as u64;
const ERROR_BYTES: u64 = (size_of::<PackError>() + 2 * size_of::<usize>()) as u64;

pub(super) struct Owner {
    pub(super) shared: Arc<Shared>,
}

impl Drop for Owner {
    fn drop(&mut self) {
        self.shared.close();
    }
}

pub(super) struct Shared {
    pub(super) budget: Budget,
    pub(super) limits: StreamLimits,
    pub(super) signal: Arc<Signal>,
    pub(super) read_ahead: Arc<ReadAhead>,
    pub(super) trace: Arc<Mutex<IoStats>>,
    pub(super) state: Mutex<State>,
    pub(super) clock: Arc<AtomicU64>,
    pub(super) deliveries: Arc<DeliveryCounts>,
    fixed: Cost,
    _control: Reservation,
}

#[derive(Default)]
pub(super) struct State {
    pub(super) closed: bool,
    pub(super) sources: Vec<SourceRecord>,
    pub(super) consumers: Vec<ConsumerRecord>,
    pub(super) jobs: Vec<Job>,
    pub(super) subscriptions: Vec<Subscription>,
    pub(super) events: Vec<Delivery>,
    pub(super) cache: Vec<Arc<Page>>,
    pub(super) cached_bytes: u64,
    pub(super) dispatched: u8,
    pub(super) capacity_epoch: u64,
    pub(super) read_epoch: u64,
    next_request: u64,
}

pub(super) struct SourceRecord {
    pub(super) id: SourceId,
    pub(super) source: Arc<dyn Source>,
    pub(super) len: u64,
    pub(super) external: u64,
    pub(super) page_pins: Arc<()>,
    pub(super) phase: OpenPhase,
}

pub(super) enum OpenPhase {
    Pending {
        limits: PackLimits,
        memory: Reservation,
        retry: Option<Instant>,
        attempts: u8,
    },
    Reading,
    Ready(Arc<Index>),
    Failed(StreamError),
}

impl OpenPhase {
    fn status(&self) -> SourceStatus {
        match self {
            Self::Pending { .. } | Self::Reading => SourceStatus::Opening,
            Self::Ready(_) => SourceStatus::Ready,
            Self::Failed(error) => SourceStatus::Failed(error.clone()),
        }
    }
}

pub(super) struct Index {
    pub(super) pack: Pack,
    pub(super) read_ahead: bool,
    pub(super) failures: Mutex<Vec<Option<StreamError>>>,
    pub(super) _metadata: Reservation,
}

impl Index {
    pub(super) fn failure_bytes(entries: u64) -> Option<u64> {
        entries
            .checked_mul(size_of::<Option<StreamError>>() as u64 + ERROR_BYTES)?
            .checked_add((size_of::<Self>() + 2 * size_of::<usize>()) as u64)
    }

    pub(super) fn entry_index(&self, key: ResourceKey) -> Option<usize> {
        self.pack
            .entries()
            .binary_search_by_key(&key.key, |entry| entry.key)
            .ok()
    }
}

pub(super) struct ConsumerRecord {
    pub(super) id: ConsumerId,
    pub(super) wake: Weak<Wake>,
    deliveries: Arc<AtomicU32>,
    pub(super) capacity_wait: Option<u64>,
    pub(super) budget_wait: Option<BudgetWait>,
    pub(super) page_budget_waits: [Option<BudgetWait>; 2],
    pub(super) texture_budget_waits: [Option<TextureBudgetWait>; TextureWait::SLOT_COUNT],
    mixed_blocked_bytes: Option<u64>,
    pub(super) source_watches: Vec<SourceId>,
    pub(super) service_pending: bool,
}

pub(super) struct Job {
    pub(super) key: ResourceKey,
    pub(super) phase: JobPhase,
}

pub(super) enum JobPhase {
    Waiting {
        retry: Option<Instant>,
        attempts: u8,
    },
    Reading,
    Resolved(Result<Arc<Page>, StreamError>),
}

pub(super) struct BudgetWait {
    global_cost: Cost,
    device: Budget,
    device_cost: Cost,
}

impl BudgetWait {
    fn possible(&self, global: &Budget) -> bool {
        if global.same_ledger(&self.device) {
            self.global_cost
                .checked_add(self.device_cost)
                .and_then(|cost| global.cap().checked_sub(cost))
                .is_some()
        } else {
            global.cap().checked_sub(self.global_cost).is_some()
                && self.device.cap().checked_sub(self.device_cost).is_some()
        }
    }

    pub(super) fn exceeds_global_room(&self, room: Cost) -> bool {
        room.checked_sub(self.global_cost).is_none()
    }

    pub(super) fn relieve_optional_cpu(&self, global: &Budget) {
        if global.same_ledger(&self.device) {
            if let Some(cost) = self.global_cost.checked_add(self.device_cost) {
                global.reclaim_optional_cpu(cost);
            }
        } else {
            global.reclaim_optional_cpu(self.global_cost);
            self.device.reclaim_optional_cpu(self.device_cost);
        }
    }

    pub(super) fn ready(&self, global: &Budget) -> bool {
        if global.same_ledger(&self.device) {
            return self
                .global_cost
                .checked_add(self.device_cost)
                .is_some_and(|cost| fits(global, cost));
        }
        fits(global, self.global_cost) && fits(&self.device, self.device_cost)
    }
}

pub(super) struct TextureBudgetWait {
    exact: BudgetWait,
    // Only incomparable upload predicates need additional cold state.
    reconsider: Option<Box<BudgetRelief>>,
}

impl TextureBudgetWait {
    fn new(exact: BudgetWait) -> Self {
        Self {
            exact,
            reconsider: None,
        }
    }

    fn add(&mut self, next: BudgetWait, global: &Budget) {
        let covers = |larger: &BudgetWait, smaller: &BudgetWait| {
            larger
                .global_cost
                .checked_sub(smaller.global_cost)
                .is_some()
                && larger
                    .device_cost
                    .checked_sub(smaller.device_cost)
                    .is_some()
        };
        if covers(&next, &self.exact) {
            return;
        }
        if covers(&self.exact, &next) {
            self.exact = next;
            return;
        }

        // Preserve the whole exact predicate. Other candidates may fit independently when
        // one of their blocking dimensions has seen real relief since registration.
        let Some(relief) = BudgetRelief::new(&next, global) else {
            return;
        };
        if let Some(existing) = &mut self.reconsider {
            existing.global = highest_cost(existing.global, relief.global);
            existing.device = highest_cost(existing.device, relief.device);
            existing.ready_on_registration |= relief.ready_on_registration;
        } else {
            self.reconsider = Some(Box::new(relief));
        }
    }

    pub(super) fn relieve_optional_cpu(&self, budget: &Budget, room: Cost) {
        if !self.exact.exceeds_global_room(room) {
            self.exact.relieve_optional_cpu(budget);
        }
    }

    pub(super) fn should_wake(&self, budget: &Budget, room: Cost) -> bool {
        self.exact.exceeds_global_room(room)
            || self.exact.ready(budget)
            || self.reconsider.as_ref().is_some_and(|relief| {
                relief.ready_on_registration
                    || budget.used().checked_sub(relief.global).is_none()
                    || self
                        .exact
                        .device
                        .used()
                        .checked_sub(relief.device)
                        .is_none()
            })
    }
}

struct BudgetRelief {
    global: Cost,
    device: Cost,
    ready_on_registration: bool,
}

impl BudgetRelief {
    fn new(wait: &BudgetWait, budget: &Budget) -> Option<Self> {
        let (global, device) = if budget.same_ledger(&wait.device) {
            let combined = wait.global_cost.checked_add(wait.device_cost)?;
            (blocking_usage(budget, combined)?, Cost::default())
        } else {
            (
                blocking_usage(budget, wait.global_cost)?,
                blocking_usage(&wait.device, wait.device_cost)?,
            )
        };
        Some(Self {
            global,
            device,
            ready_on_registration: global == Cost::default() && device == Cost::default(),
        })
    }
}

fn blocking_usage(budget: &Budget, requested: Cost) -> Option<Cost> {
    let remaining = budget.cap().checked_sub(requested)?;
    let used = budget.used();
    Some(Cost {
        cpu: if used.cpu > remaining.cpu {
            used.cpu
        } else {
            0
        },
        gpu: if used.gpu > remaining.gpu {
            used.gpu
        } else {
            0
        },
        staging: if used.staging > remaining.staging {
            used.staging
        } else {
            0
        },
        slots: if used.slots > remaining.slots {
            used.slots
        } else {
            0
        },
    })
}

fn highest_cost(a: Cost, b: Cost) -> Cost {
    Cost {
        cpu: a.cpu.max(b.cpu),
        gpu: a.gpu.max(b.gpu),
        staging: a.staging.max(b.staging),
        slots: a.slots.max(b.slots),
    }
}

fn fits(budget: &Budget, cost: Cost) -> bool {
    budget
        .used()
        .checked_add(cost)
        .and_then(|needed| budget.cap().checked_sub(needed))
        .is_some()
}

#[derive(Clone, Copy)]
pub(super) struct Subscription {
    pub(super) id: RequestId,
    pub(super) consumer: ConsumerId,
    pub(super) key: ResourceKey,
    pub(super) target: TargetStamp,
    pub(super) priority: Priority,
    pub(super) pending: bool,
    pub(super) pressure_rejectable: bool,
    pub(super) lookahead: Option<(u32, u64)>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum Address {
    Open(SourceId),
    Page(RequestId),
}

pub(super) struct Delivery {
    pub(super) consumer: ConsumerId,
    pub(super) address: Address,
    pub(super) event: Option<Event>,
    pub(super) permit: Option<DeliveryPermit>,
}

#[derive(Default)]
pub(super) struct DeliveryCounts {
    total: AtomicU32,
    non_root: AtomicU32,
}

pub(super) struct DeliveryPermit {
    totals: Arc<DeliveryCounts>,
    consumer: Arc<AtomicU32>,
    root: bool,
    // Returned only after the state lock is released and the callback returns.
    _slot: Reservation,
}

impl Drop for DeliveryPermit {
    fn drop(&mut self) {
        self.totals.total.fetch_sub(1, Ordering::Relaxed);
        if !self.root {
            self.totals.non_root.fetch_sub(1, Ordering::Relaxed);
        }
        self.consumer.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Debug)]
pub(super) struct Page {
    pub(super) key: ResourceKey,
    pub(super) entry: Entry,
    pub(super) bytes: Vec<u8>,
    pub(super) clock: Arc<AtomicU64>,
    pub(super) last_used: AtomicU64,
    pub(super) _source_pin: Arc<()>,
    pub(super) _memory: Reservation,
}

impl Page {
    pub(super) fn mark_used(&self) {
        // Saturation keeps ordering well-defined even if a process lives long
        // enough to exhaust its 64-bit clock. The cache key breaks exact ties.
        let previous = self
            .clock
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |age| {
                Some(age.saturating_add(1))
            })
            .unwrap_or_default();
        self.last_used
            .fetch_max(previous.saturating_add(1), Ordering::Relaxed);
    }
}

#[derive(Default)]
pub(super) struct IoStats {
    pub(super) read_ahead: ReadAheadStats,
    pub(super) successful_reads: u64,
    pub(super) read_bytes: u64,
    pub(super) unknown_reads: u64,
    pub(super) last_read: Option<ReadRange>,
}

fn array<T>(max: u32) -> Result<Vec<T>, StreamError> {
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(max as usize)
        .map_err(|_| StreamError::Allocation)?;
    Ok(entries)
}

fn slot_cost(slots: u32) -> Cost {
    Cost {
        slots,
        ..Cost::default()
    }
}

impl Shared {
    pub(super) fn new(budget: Budget, limits: StreamLimits) -> Result<Arc<Self>, StreamError> {
        let cpu = [
            (
                limits.max_sources,
                size_of::<SourceRecord>() + ERROR_BYTES as usize + 2 * size_of::<usize>(),
            ),
            (
                limits.max_consumers,
                size_of::<ConsumerRecord>()
                    + size_of::<Wake>()
                    + size_of::<(ConsumerId, Weak<Wake>)>()
                    // Capture, upload and frame admission can each lazily allocate one snapshot.
                    + 3 * size_of::<BudgetRelief>()
                    + 6 * size_of::<usize>(),
            ),
            (limits.max_jobs, size_of::<Job>() + ERROR_BYTES as usize),
            (limits.max_subscriptions, size_of::<Subscription>()),
            (limits.max_deliveries, size_of::<Delivery>()),
            (limits.max_cached_pages, size_of::<Arc<Page>>()),
        ]
        .into_iter()
        .try_fold(
            (size_of::<Self>()
                + size_of::<Owner>()
                + size_of::<Signal>()
                + size_of::<ReadAhead>()
                + 2 * size_of::<usize>()
                + size_of::<Mutex<IoStats>>()
                + size_of::<DeliveryCounts>()
                + size_of::<AtomicU64>()
                + 18 * size_of::<usize>()) as u64,
            |sum, (count, entry)| sum.checked_add((count as u64).checked_mul(entry as u64)?),
        )
        .ok_or(StreamError::TooLarge)?;
        if limits.max_sources == 0
            || limits.max_consumers == 0
            || limits.max_jobs == 0
            || limits.max_subscriptions == 0
            || limits.max_deliveries == 0
            || limits.max_deliveries_per_consumer == 0
            || limits.max_subscriptions_per_consumer == 0
            || limits.max_root_bytes == 0
            || limits.max_root_bytes > limits.max_page_bytes
        {
            return Err(StreamError::InvalidLimits);
        }
        let watch_bytes = u64::from(limits.max_consumers)
            .checked_mul(u64::from(limits.max_sources))
            .and_then(|count| count.checked_mul(size_of::<SourceId>() as u64))
            .ok_or(StreamError::TooLarge)?;
        let fixed = Cost {
            cpu: cpu.checked_add(watch_bytes).ok_or(StreamError::TooLarge)?,
            ..Cost::default()
        };
        let protected_root = Self::root_headroom(limits)?;
        let min_cap = fixed
            .checked_add(protected_root)
            .ok_or(StreamError::InvalidLimits)?;
        budget
            .cap()
            .checked_sub(min_cap)
            .ok_or(StreamError::InvalidLimits)?;
        let control = budget.reserve_mandatory(fixed, protected_root)?;
        let state = State {
            sources: array(limits.max_sources)?,
            consumers: array(limits.max_consumers)?,
            jobs: array(limits.max_jobs)?,
            subscriptions: array(limits.max_subscriptions)?,
            events: array(limits.max_deliveries)?,
            cache: array(limits.max_cached_pages)?,
            next_request: 1,
            ..State::default()
        };
        let signal = Arc::new(Signal::default());
        budget
            .listen(&signal)
            .map_err(|_| StreamError::Allocation)?;
        Ok(Arc::new(Self {
            budget,
            limits,
            signal,
            state: Mutex::new(state),
            trace: Arc::default(),
            read_ahead: Arc::default(),
            clock: Arc::default(),
            deliveries: Arc::default(),
            fixed,
            _control: control,
        }))
    }

    fn root_headroom(limits: StreamLimits) -> Result<Cost, StreamError> {
        let cpu = limits
            .max_root_bytes
            .checked_add(PAGE_OVERHEAD)
            .ok_or(StreamError::TooLarge)?;
        Ok(Cost {
            cpu,
            slots: 1,
            ..Cost::default()
        })
    }

    pub(super) fn headroom(&self, root: bool) -> Result<Cost, StreamError> {
        if root {
            Ok(Cost::default())
        } else {
            Self::root_headroom(self.limits)
        }
    }

    pub(super) fn capture_headroom(
        &self,
        largest_page: u64,
        root: bool,
    ) -> Result<Cost, StreamError> {
        if largest_page == 0 {
            return Self::root_headroom(self.limits);
        }
        let limit = if root {
            self.limits.max_root_bytes
        } else {
            self.limits.max_page_bytes
        };
        if largest_page > limit || usize::try_from(largest_page).is_err() {
            return Err(StreamError::TooLarge);
        }
        let page = Cost {
            cpu: largest_page
                .checked_add(PAGE_OVERHEAD)
                .ok_or(StreamError::TooLarge)?,
            slots: 1,
            ..Cost::default()
        };
        page.checked_add(self.headroom(root)?)
            .ok_or(StreamError::TooLarge)
    }

    pub(super) fn reserve_capture(
        &self,
        id: ConsumerId,
        cpu: u64,
        largest_page: u64,
        root: bool,
    ) -> Result<Reservation, StreamError> {
        let cost = Cost {
            cpu,
            ..Cost::default()
        };
        let headroom = self.capture_headroom(largest_page, root)?;
        let required = cost.checked_add(headroom).ok_or(StreamError::TooLarge)?;
        let mut state = lock(&self.state);
        if state.closed || state.consumer(id).is_none() {
            return Err(StreamError::Closed);
        }
        self.permanent_room(&state, required)?;
        let reserve = || self.budget.reserve_protecting(cost, headroom);
        match self.budget.reserve_mandatory(cost, headroom) {
            Err(LimitError::Exceeded) => {
                // Pinned pages are required by a delivery, job, or application and cannot help.
                let cap = self.budget.cap();
                let used = self.budget.used();
                if cap.slots.saturating_sub(used.slots) >= required.slots {
                    let max_used = cap.cpu - required.cpu;
                    while self.budget.used().cpu > max_used && state.evict_one() {}
                }
                reserve().map_err(StreamError::from)
            }
            result => result.map_err(StreamError::from),
        }
    }

    fn permanent_room(&self, state: &State, required: Cost) -> Result<(), StreamError> {
        self.room_after_indexes(state)
            .checked_sub(required)
            .ok_or(StreamError::TooLarge)?;
        Ok(())
    }

    pub(super) fn permanent_budget_room(&self) -> Cost {
        self.room_after_indexes(&lock(&self.state))
    }

    pub(super) fn room_after_indexes(&self, state: &State) -> Cost {
        state
            .permanent_cost(self.fixed)
            .and_then(|cost| self.budget.cap().checked_sub(cost))
            .unwrap_or_default()
    }

    pub(super) fn open(
        &self,
        source: Arc<dyn Source>,
        limits: PackLimits,
        id: SourceId,
        len: u64,
        external: u64,
    ) -> Result<(), StreamError> {
        let mut state = lock(&self.state);
        if state.closed {
            return Err(StreamError::Closed);
        }
        if let Some(known) = state.sources.iter().find(|record| record.id == id) {
            return if Arc::ptr_eq(&source, &known.source) {
                Ok(())
            } else {
                Err(StreamError::SourceConflict(id))
            };
        }
        if state.sources.len() >= self.limits.max_sources as usize {
            return Err(StreamError::Backpressure);
        }
        state
            .sources
            .iter()
            .try_fold(external, |total, source| total.checked_add(source.external))
            .ok_or(StreamError::TooLarge)?;
        let memory = limits
            .open_peak_bytes()
            .map_err(|_| StreamError::TooLarge)?
            .checked_add(
                Index::failure_bytes(limits.max_entries as u64).ok_or(StreamError::TooLarge)?,
            )
            .ok_or(StreamError::TooLarge)?;
        let notices = state.consumers.len() as u32;
        let requested = Cost {
            cpu: memory,
            slots: notices,
            ..Cost::default()
        };
        let root = Self::root_headroom(self.limits)?;
        // Metadata remains live after the open. Preserve enough CPU room for a
        // root page. Opening is itself essential work and may use the last slot.
        let headroom = Cost { slots: 0, ..root };
        let permanent = self
            .fixed
            .checked_add(requested)
            .and_then(|cost| cost.checked_add(headroom))
            .ok_or(StreamError::TooLarge)?;
        if self.budget.cap().checked_sub(permanent).is_none() {
            return Err(StreamError::TooLarge);
        }
        if notices > self.limits.max_deliveries
            || state
                .consumers
                .iter()
                .any(|consumer| !self.has_delivery_room(consumer, true))
            || self.deliveries.total.load(Ordering::Relaxed) > self.limits.max_deliveries - notices
        {
            return Err(StreamError::Backpressure);
        }
        let mut peak = self.budget.reserve_mandatory(requested, headroom)?;
        for index in 0..state.consumers.len() {
            let consumer = &state.consumers[index];
            let event = Delivery {
                consumer: consumer.id,
                address: Address::Open(id),
                event: None,
                permit: Some(self.delivery_permit(consumer, true, peak.split(slot_cost(1))?)),
            };
            state.events.push(event);
        }
        state.sources.push(SourceRecord {
            id,
            source,
            len,
            external,
            page_pins: Arc::new(()),
            phase: OpenPhase::Pending {
                limits,
                memory: peak,
                retry: None,
                attempts: 0,
            },
        });
        self.signal.notify();
        Ok(())
    }

    pub(super) fn forget_source(&self, id: SourceId) -> Result<bool, StreamError> {
        let removed = {
            let mut state = lock(&self.state);
            if state.closed {
                return Err(StreamError::Closed);
            }
            let Some(index) = state.sources.iter().position(|source| source.id == id) else {
                return Ok(false);
            };
            let source = &state.sources[index];
            if matches!(source.phase, OpenPhase::Reading | OpenPhase::Pending { .. })
                || state.jobs.iter().any(|job| job.key.source == id)
                || state.subscriptions.iter().any(|sub| sub.key.source == id)
                || state
                    .events
                    .iter()
                    .any(|item| item.address == Address::Open(id))
            {
                return Err(StreamError::Backpressure);
            }
            let mut cached = 0;
            let mut bytes = 0;
            for page in state.cache.iter().filter(|page| page.key.source == id) {
                if Arc::strong_count(page) != 1 {
                    return Err(StreamError::Backpressure);
                }
                cached += 1;
                bytes += page.entry.decoded;
            }
            if Arc::strong_count(&source.page_pins) != cached + 1 {
                return Err(StreamError::Backpressure);
            }
            state.cache.retain(|page| page.key.source != id);
            state.cached_bytes -= bytes;
            state.capacity_changed();
            self.invalidate_read_ahead(&mut state);
            state.sources.remove(index)
        };
        self.signal.notify();
        // A custom source may have an application-defined destructor.
        drop(removed);
        Ok(true)
    }

    pub(super) fn subscribe(
        self: &Arc<Self>,
        callback: Arc<dyn Fn() + Send + Sync>,
    ) -> Result<Consumer, StreamError> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let mut state = lock(&self.state);
        if state.closed {
            return Err(StreamError::Closed);
        }
        if state.consumers.len() >= self.limits.max_consumers as usize {
            return Err(StreamError::Backpressure);
        }
        let id = ConsumerId(
            NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
                .map_err(|_| StreamError::IdExhausted)?,
        );
        let wake = Arc::new(Wake {
            active: AtomicBool::new(true),
            callback,
        });
        let source_watches = array(self.limits.max_sources)?;
        state.consumers.push(ConsumerRecord {
            id,
            wake: Arc::downgrade(&wake),
            deliveries: Arc::default(),
            capacity_wait: None,
            budget_wait: None,
            page_budget_waits: [None, None],
            texture_budget_waits: std::array::from_fn(|_| None),
            mixed_blocked_bytes: None,
            source_watches,
            service_pending: false,
        });
        Ok(Consumer {
            shared: self.clone(),
            id,
            wake,
        })
    }

    pub(super) fn notify_service(&self, id: ConsumerId) {
        let mut state = lock(&self.state);
        if let Some(consumer) = state.consumers.iter_mut().find(|item| item.id == id)
            && !consumer.service_pending
        {
            consumer.service_pending = true;
            self.signal.notify();
        }
    }

    pub(super) fn capacity_epoch(&self) -> u64 {
        lock(&self.state).capacity_epoch
    }

    pub(super) fn wake_on_capacity_change(
        &self,
        id: ConsumerId,
        observed: u64,
    ) -> Result<(), StreamError> {
        let mut state = lock(&self.state);
        let current = state.capacity_epoch;
        let consumer = state
            .consumers
            .iter_mut()
            .find(|item| item.id == id)
            .ok_or(StreamError::Closed)?;
        // A second family may arm after capacity advanced. Preserve a ready
        // wake that the worker has not yet claimed for this consumer.
        if consumer.capacity_wait.is_none_or(|wait| wait == current) {
            consumer.capacity_wait = Some(observed);
        }
        self.signal.notify();
        Ok(())
    }

    pub(super) fn wake_on_budget_available(
        &self,
        id: ConsumerId,
        global_cost: Cost,
        device: &Budget,
        device_cost: Cost,
    ) -> Result<(), StreamError> {
        let wait = BudgetWait {
            global_cost,
            device: device.clone(),
            device_cost,
        };
        if !wait.possible(&self.budget) {
            return Err(StreamError::TooLarge);
        }
        let mut state = lock(&self.state);
        let consumer = state
            .consumers
            .iter_mut()
            .find(|item| item.id == id)
            .ok_or(StreamError::Closed)?;
        device
            .listen(&self.signal)
            .map_err(|_| StreamError::Allocation)?;
        consumer.budget_wait = Some(wait);
        self.signal.notify();
        Ok(())
    }

    pub(super) fn set_page_budget_wait(
        &self,
        id: ConsumerId,
        device: &Budget,
        cost: Option<Cost>,
    ) -> Result<(), StreamError> {
        let mut state = lock(&self.state);
        let consumer = state
            .consumers
            .iter_mut()
            .find(|item| item.id == id)
            .ok_or(StreamError::Closed)?;
        let Some(cost) = cost else {
            device
                .listen(&self.signal)
                .map_err(|_| StreamError::Allocation)?;
            consumer.page_budget_waits = [None, None];
            return Ok(());
        };
        let at = match cost.slots {
            1 => 0,
            2 => 1,
            _ => return Err(StreamError::InvalidLimits),
        };
        // Buffer upload costs for one slot shape are ordered by their actual
        // byte size. Keep entire predicates, never a synthetic category minimum.
        if cost.cpu != 0 || cost.gpu.checked_mul(2) != Some(cost.staging) {
            return Err(StreamError::InvalidLimits);
        }
        let wait = BudgetWait {
            global_cost: cost,
            device: device.clone(),
            device_cost: cost,
        };
        if !wait.possible(&self.budget) {
            return Err(StreamError::TooLarge);
        }
        let waits = &mut consumer.page_budget_waits;
        let new_device = waits
            .iter()
            .flatten()
            .any(|current| !current.device.same_ledger(device));
        if new_device
            || waits[at]
                .as_ref()
                .is_none_or(|current| cost.gpu < current.global_cost.gpu)
        {
            device
                .listen(&self.signal)
                .map_err(|_| StreamError::Allocation)?;
            if new_device {
                *waits = [None, None];
            }
            waits[at] = Some(wait);
            self.signal.notify();
        }
        Ok(())
    }

    pub(super) fn set_texture_budget_wait(
        &self,
        id: ConsumerId,
        device: &Budget,
        slot: Option<TextureWait>,
        costs: Option<(Cost, Cost)>,
    ) -> Result<(), StreamError> {
        self.set_texture_wait(id, device, slot.map(|wait| wait as usize), costs)
    }

    fn set_texture_wait(
        &self,
        id: ConsumerId,
        device: &Budget,
        slot: Option<usize>,
        costs: Option<(Cost, Cost)>,
    ) -> Result<(), StreamError> {
        let mut state = lock(&self.state);
        let at = state
            .consumers
            .iter()
            .position(|item| item.id == id)
            .ok_or(StreamError::Closed)?;
        let Some(slot) = slot else {
            state.consumers[at].texture_budget_waits = std::array::from_fn(|_| None);
            return Ok(());
        };
        if costs.is_none() {
            state.consumers[at].texture_budget_waits[slot] = None;
        }
        let Some((global_cost, device_cost)) = costs else {
            return Ok(());
        };
        self.permanent_room(&state, global_cost)?;
        let next = BudgetWait {
            global_cost,
            device: device.clone(),
            device_cost,
        };
        if !next.possible(&self.budget) {
            return Err(StreamError::TooLarge);
        }
        // Check the new exact predicate before aggregating incomparable waits.
        next.relieve_optional_cpu(&self.budget);
        let consumer = &mut state.consumers[at];
        let wait = &mut consumer.texture_budget_waits[slot];
        if let Some(existing) = wait
            .as_mut()
            .filter(|wait| wait.exact.device.same_ledger(device))
        {
            existing.add(next, &self.budget);
        } else {
            device
                .listen(&self.signal)
                .map_err(|_| StreamError::Allocation)?;
            *wait = Some(TextureBudgetWait::new(next));
        }
        self.signal.notify();
        Ok(())
    }

    pub(super) fn has_delivery_room(&self, consumer: &ConsumerRecord, root: bool) -> bool {
        self.deliveries.total.load(Ordering::Relaxed) < self.limits.max_deliveries
            && (root
                || self.deliveries.non_root.load(Ordering::Relaxed)
                    < self.limits.max_deliveries - 1)
            && consumer.deliveries.load(Ordering::Relaxed) < self.limits.max_deliveries_per_consumer
    }

    pub(super) fn delivery_permit(
        &self,
        consumer: &ConsumerRecord,
        root: bool,
        slot: Reservation,
    ) -> DeliveryPermit {
        self.deliveries.total.fetch_add(1, Ordering::Relaxed);
        if !root {
            self.deliveries.non_root.fetch_add(1, Ordering::Relaxed);
        }
        consumer.deliveries.fetch_add(1, Ordering::Relaxed);
        DeliveryPermit {
            totals: self.deliveries.clone(),
            consumer: consumer.deliveries.clone(),
            root,
            _slot: slot,
        }
    }

    pub(super) fn request(
        &self,
        consumer_id: ConsumerId,
        key: ResourceKey,
        target: TargetStamp,
        priority: Priority,
        pressure_rejectable: bool,
        lookahead: Option<u32>,
    ) -> Result<RequestId, StreamError> {
        let mut state = lock(&self.state);
        if state.closed || state.consumer(consumer_id).is_none() {
            return Err(StreamError::Closed);
        }
        let existing = state
            .subscriptions
            .iter()
            .position(|sub| sub.consumer == consumer_id && sub.key == key && sub.target == target);
        if let Some(at) = existing {
            let accepted = &state.subscriptions[at];
            if !priority.order(accepted.priority).is_lt() {
                return Ok(accepted.id);
            }
        }
        let pack = state
            .index(key.source)
            .ok_or(StreamError::SourceNotReady(key.source))?;
        let entry = pack
            .pack
            .entry(key.key)
            .ok_or_else(|| StreamError::from(PackError::MissingEntry(key.key)))?;
        if !entry.is_supported() {
            return Err(PackError::UnsupportedType(key.key).into());
        }
        if existing.is_none()
            && !priority.root()
            && [
                self.limits.max_deliveries,
                self.limits.max_subscriptions,
                self.limits.max_jobs,
                self.budget.cap().slots,
            ]
            .contains(&1)
        {
            // These limits reserve the sole position for roots. In particular,
            // sharing a root's read never gives another subscriber a delivery slot.
            return Err(StreamError::TooLarge);
        }
        let page_limit = if priority.root() {
            self.limits.max_root_bytes
        } else {
            self.limits.max_page_bytes
        };
        let cpu = entry
            .decoded
            .checked_add(PAGE_OVERHEAD)
            .ok_or(StreamError::TooLarge)?;
        let fits = state
            .permanent_cost(self.fixed)
            .and_then(|cost| {
                cost.checked_add(Cost {
                    cpu,
                    slots: 1,
                    ..Cost::default()
                })
            })
            .and_then(|cost| cost.checked_add(self.headroom(priority.root()).ok()?))
            .and_then(|cost| self.budget.cap().checked_sub(cost))
            .is_some();
        if entry.decoded > page_limit || usize::try_from(entry.decoded).is_err() || !fits {
            return Err(StreamError::TooLarge);
        }

        if let Some(at) = existing {
            let accepted = &mut state.subscriptions[at];
            accepted.priority = priority;
            self.signal.notify();
            return Ok(accepted.id);
        }
        let per_consumer = state
            .subscriptions
            .iter()
            .filter(|sub| sub.consumer == consumer_id)
            .count();
        let limit = if priority.root() {
            self.limits.max_subscriptions
        } else {
            self.limits.max_subscriptions - 1
        };
        if state.subscriptions.len() >= limit as usize
            || per_consumer >= self.limits.max_subscriptions_per_consumer as usize
        {
            return Err(StreamError::Backpressure);
        }
        let new_job = state.jobs.iter().all(|job| job.key != key);
        let limit = if priority.root() {
            self.limits.max_jobs
        } else {
            self.limits.max_jobs - 1
        };
        if new_job && state.jobs.len() >= limit as usize {
            return Err(StreamError::Backpressure);
        }
        let id = RequestId(state.next_request);
        state.next_request = state
            .next_request
            .checked_add(1)
            .ok_or(StreamError::IdExhausted)?;
        let lookahead = lookahead.map(|end| (end, state.read_epoch));
        state.subscriptions.push(Subscription {
            id,
            key,
            consumer: consumer_id,
            target,
            priority,
            pending: true,
            pressure_rejectable,
            lookahead,
        });
        if new_job {
            state.jobs.push(Job {
                key,
                phase: JobPhase::Waiting {
                    retry: None,
                    attempts: 0,
                },
            });
        }
        self.signal.notify();
        Ok(id)
    }

    pub(super) fn cancel(&self, consumer: ConsumerId, request: RequestId) -> bool {
        let mut state = lock(&self.state);
        let Some(index) = state
            .subscriptions
            .iter()
            .position(|s| s.id == request && s.consumer == consumer)
        else {
            return false;
        };
        let sub = state.subscriptions.swap_remove(index);
        if sub.lookahead.is_some() {
            self.invalidate_read_ahead(&mut state);
        }
        state.capacity_changed();
        state.events.retain(|delivery| {
            delivery.address != Address::Page(request) || delivery.event.is_none()
        });
        state.remove_idle_jobs();
        self.signal.notify();
        true
    }

    pub(super) fn unsubscribe(&self, consumer: ConsumerId) {
        let mut state = lock(&self.state);
        state.consumers.retain(|record| record.id != consumer);
        self.invalidate_read_ahead(&mut state);
        let previous = state.subscriptions.len();
        state.subscriptions.retain(|sub| sub.consumer != consumer);
        if state.subscriptions.len() != previous {
            state.capacity_changed();
        }
        state.events.retain(|item| {
            item.consumer != consumer
                || (matches!(item.address, Address::Page(_)) && item.event.is_none())
        });
        state.remove_idle_jobs();
        self.signal.notify();
    }

    pub(super) fn drain(
        &self,
        consumer: ConsumerId,
        max_count: u32,
        max_bytes: u64,
        fit_first: bool,
        deliver: &mut dyn FnMut(Event),
    ) -> DrainReport {
        let mut report = DrainReport::default();
        loop {
            let mut delivery = {
                let mut state = lock(&self.state);
                let remaining = max_bytes - report.bytes;
                let mut fresh_fit = false;
                let mut ready = false;
                let within_count = report.count < max_count;
                let selected = state.events.iter().position(|delivery| {
                    let Some(event) = delivery
                        .event
                        .as_ref()
                        .filter(|_| delivery.consumer == consumer)
                    else {
                        return false;
                    };
                    let bytes = event.bytes();
                    ready = true;
                    fresh_fit |= bytes <= max_bytes;
                    if fit_first {
                        if bytes > remaining {
                            report.next_required.get_or_insert(bytes);
                        }
                        within_count && bytes <= remaining
                    } else {
                        // FIFO stops scanning at the first ready event.
                        if within_count && bytes > remaining {
                            report.next_required = Some(bytes);
                        }
                        true
                    }
                });
                let selected = selected
                    .filter(|_| fit_first || (within_count && report.next_required.is_none()));
                let Some(index) = selected else {
                    report.more = if fit_first { fresh_fit } else { ready };
                    if fit_first && max_count != 0 {
                        state.set_mixed_byte_wait(
                            consumer,
                            (ready && !fresh_fit).then_some(max_bytes),
                        );
                    }
                    return report;
                };
                let delivery = state.events.remove(index);
                report.bytes += delivery.event.as_ref().map_or(0, Event::bytes);
                if let Address::Page(request) = delivery.address {
                    state.subscriptions.retain(|sub| sub.id != request);
                    state.capacity_changed();
                    self.signal.notify();
                }
                delivery
            };
            if let Some(event) = delivery.event.take() {
                if let Event::Page {
                    result: Ok(page), ..
                } = &event
                {
                    page.mark_used();
                }
                report.count += 1;
                deliver(event);
            }
            // Releasing the delivery permit also publishes a budget wake.
        }
    }

    pub(super) fn close(&self) {
        let removed = {
            let mut state = lock(&self.state);
            if state.closed {
                return;
            }
            for consumer in &state.consumers {
                if let Some(wake) = consumer.wake.upgrade() {
                    wake.active.store(false, Ordering::Release);
                }
            }
            self.invalidate_read_ahead(&mut state);
            std::mem::replace(
                &mut *state,
                State {
                    closed: true,
                    ..State::default()
                },
            )
        };
        self.signal.notify();
        drop(removed);
    }

    pub(super) fn pin_source(
        &self,
        id: ConsumerId,
        source: SourceId,
    ) -> Result<Arc<()>, StreamError> {
        let state = lock(&self.state);
        if state.closed || state.consumer(id).is_none() {
            return Err(StreamError::Closed);
        }
        let record = state
            .source(source)
            .filter(|record| matches!(record.phase, OpenPhase::Ready(_)))
            .ok_or(StreamError::SourceNotReady(source))?;
        Ok(record.page_pins.clone())
    }

    pub(super) fn source_status(&self, source: SourceId) -> Option<SourceStatus> {
        Some(lock(&self.state).source(source)?.phase.status())
    }

    pub(super) fn watch_source_status(
        &self,
        id: ConsumerId,
        source: SourceId,
    ) -> Option<SourceStatus> {
        let mut state = lock(&self.state);
        let status = state.source(source)?.phase.status();
        if matches!(status, SourceStatus::Opening)
            && !state
                .events
                .iter()
                .any(|item| item.consumer == id && item.address == Address::Open(source))
            && let Some(consumer) = state.consumers.iter_mut().find(|item| item.id == id)
            && !consumer.source_watches.contains(&source)
        {
            // One watch per registered source. Completion removes it
            // before the registration can be forgotten or reused.
            consumer.source_watches.push(source);
        }
        Some(status)
    }

    pub(super) fn entry(&self, key: ResourceKey) -> Option<Entry> {
        lock(&self.state)
            .index(key.source)?
            .pack
            .entry(key.key)
            .copied()
    }

    pub(super) fn related(
        &self,
        key: ResourceKey,
        dependency: Option<usize>,
    ) -> Option<ResourceKey> {
        let state = lock(&self.state);
        let pack = &state.index(key.source)?.pack;
        let index = match dependency {
            Some(at) => *pack.dependencies(key.key)?.get(at)?,
            None => pack.parent(key.key)?,
        };
        Some(ResourceKey {
            source: key.source,
            key: pack.entries().get(index as usize)?.key,
        })
    }

    pub(super) fn stats(&self) -> StreamStats {
        let state = lock(&self.state);
        let io = lock(&self.trace);
        let (used, peak) = self.budget.snapshot();
        StreamStats {
            used,
            peak,
            external_source_bytes: state.sources.iter().map(|source| source.external).sum(),
            cached_pages: state.cache.len() as u32,
            cached_bytes: state.cached_bytes,
            jobs: state.jobs.len() as u32,
            subscriptions: state.subscriptions.len() as u32,
            deliveries: self.deliveries.total.load(Ordering::Relaxed),
            successful_reads: io.successful_reads,
            read_bytes: io.read_bytes,
            unknown_reads: io.unknown_reads,
            last_read: io.last_read,
        }
    }

    pub(super) fn invalidate_read_ahead(&self, state: &mut State) {
        state.read_epoch = state.read_epoch.saturating_add(1);
        self.read_ahead.clear();
    }

    pub(super) fn trim(&self, target_bytes: u64) -> u64 {
        let mut state = lock(&self.state);
        self.invalidate_read_ahead(&mut state);
        state.trim(target_bytes)
    }
}

impl State {
    pub(super) fn source(&self, id: SourceId) -> Option<&SourceRecord> {
        self.sources.iter().find(|source| source.id == id)
    }

    pub(super) fn index(&self, id: SourceId) -> Option<&Arc<Index>> {
        match &self.source(id)?.phase {
            OpenPhase::Ready(index) => Some(index),
            _ => None,
        }
    }

    pub(super) fn consumer(&self, id: ConsumerId) -> Option<&ConsumerRecord> {
        self.consumers.iter().find(|consumer| consumer.id == id)
    }

    pub(super) fn has_ready(&self, id: ConsumerId) -> bool {
        self.events
            .iter()
            .any(|delivery| delivery.consumer == id && delivery.event.is_some())
    }

    fn set_mixed_byte_wait(&mut self, id: ConsumerId, blocked: Option<u64>) {
        if let Some(consumer) = self.consumers.iter_mut().find(|item| item.id == id) {
            consumer.mixed_blocked_bytes = blocked;
        }
    }

    pub(super) fn wake_for_delivery(&mut self, id: ConsumerId, bytes: u64) -> Option<Weak<Wake>> {
        let empty = !self.has_ready(id);
        let consumer = self.consumers.iter_mut().find(|item| item.id == id)?;
        if empty
            || consumer
                .mixed_blocked_bytes
                .is_some_and(|grant| bytes <= grant)
        {
            consumer.mixed_blocked_bytes = None;
            Some(consumer.wake.clone())
        } else {
            None
        }
    }

    fn capacity_changed(&mut self) {
        self.capacity_epoch = self.capacity_epoch.saturating_add(1);
    }

    pub(super) fn remove_idle_jobs(&mut self) {
        let previous = self.jobs.len();
        self.jobs.retain(|job| {
            matches!(job.phase, JobPhase::Reading)
                || self
                    .subscriptions
                    .iter()
                    .any(|sub| sub.pending && sub.key == job.key)
        });
        if self.jobs.len() != previous {
            self.capacity_changed();
        }
    }

    pub(super) fn trim(&mut self, target_bytes: u64) -> u64 {
        let start = self.cached_bytes;
        while self.cached_bytes > target_bytes && self.evict_one() {}
        start - self.cached_bytes
    }

    pub(super) fn evict_one(&mut self) -> bool {
        let candidate = self
            .cache
            .iter()
            .enumerate()
            .filter(|(_, page)| Arc::strong_count(page) == 1)
            .min_by_key(|(_, page)| (page.last_used.load(Ordering::Relaxed), page.key));
        let Some((index, page)) = candidate else {
            return false;
        };
        self.cached_bytes -= page.entry.decoded;
        self.cache.swap_remove(index);
        true
    }

    pub(super) fn cache_page(&mut self, limits: StreamLimits, page: &Arc<Page>) {
        if limits.max_cached_pages == 0 || self.cache.iter().any(|cached| cached.key == page.key) {
            return;
        }
        if self.cache.len() == limits.max_cached_pages as usize && !self.evict_one() {
            return;
        }
        if let Some(total) = self.cached_bytes.checked_add(page.entry.decoded) {
            self.cached_bytes = total;
            self.cache.push(page.clone());
        }
    }

    fn permanent_cost(&self, fixed: Cost) -> Option<Cost> {
        self.sources
            .iter()
            .try_fold(fixed, |total, source| match &source.phase {
                OpenPhase::Ready(index) => total.checked_add(index._metadata.cost()),
                _ => Some(total),
            })
    }
}

impl Consumer {
    pub(crate) fn set_texture_retention_wait(
        &self,
        retained: &Budget,
        cost: Option<(Cost, Cost)>,
    ) -> Result<(), StreamError> {
        self.shared
            .set_texture_wait(self.id, retained, Some(RETAINED_TEXTURE_WAIT), cost)
    }

    /// CPU the broker may recover from its unpinned cache on the next capture.
    /// The subsequent reservation still verifies and performs any eviction.
    pub(crate) fn capture_cpu_credit(&self) -> u64 {
        let state = lock(&self.shared.state);
        state
            .cache
            .iter()
            .filter(|page| Arc::strong_count(page) == 1)
            .fold(0u64, |bytes, page| {
                bytes.saturating_add(page._memory.cost().cpu)
            })
    }
}
