use std::io;
use std::panic::resume_unwind;
use std::sync::atomic::AtomicU64;
use std::thread;

use super::super::{Pack, Reservation};
use super::read_ahead::Window;
use super::state::{
    Address, Delivery, DeliveryPermit, Index, IoStats, JobPhase, OpenPhase, PAGE_OVERHEAD, State,
    Subscription,
};
use super::*;

type Notification = (ConsumerId, Weak<Wake>);

pub(super) fn start(shared: Arc<Shared>) -> Result<(), StreamError> {
    let mut notifications = Vec::new();
    notifications
        .try_reserve_exact(shared.limits.max_consumers as usize)
        .map_err(|_| StreamError::Allocation)?;
    thread::Builder::new()
        .name(String::from("w3d-stream"))
        .spawn(move || work_loop(&shared, &mut notifications))
        .map_err(|_| StreamError::WorkerUnavailable)?;
    Ok(())
}

fn work_loop(shared: &Shared, notifications: &mut Vec<Notification>) {
    loop {
        match decide(shared) {
            Action::Stop => return,
            Action::Wait(deadline) => {
                let deadline = match (deadline, shared.read_ahead.deadline()) {
                    (Some(retry), Some(expiration)) => Some(retry.min(expiration)),
                    (retry, expiration) => retry.or(expiration),
                };
                shared.signal.wait(deadline);
            }
            Action::Continue => {}
            Action::Open(work) => finish_open(shared, work, notifications),
            Action::Read(work) => {
                let ReadWork {
                    request,
                    entry,
                    pack,
                    memory,
                    permit,
                    attempts,
                    source_pin,
                    lookahead,
                } = work;
                let key = ResourceKey {
                    source: pack.pack.source_id(),
                    key: entry.key,
                };
                let mut window = None;
                let result = guarded(|| {
                    read_page(
                        shared,
                        key,
                        entry,
                        &pack,
                        memory,
                        source_pin,
                        lookahead,
                        &mut window,
                    )
                });
                if matches!(&result, Err(StreamError::Pack(error)) if matches!(&**error, PackError::PayloadChecksum(_)))
                {
                    let mut trace = lock(&shared.trace);
                    trace.read_ahead.checksum_failures =
                        trace.read_ahead.checksum_failures.saturating_add(1);
                }
                finish_read(
                    shared,
                    request,
                    key,
                    pack,
                    result,
                    permit,
                    attempts,
                    window,
                    notifications,
                );
            }
            Action::Ready(notify) => notifications.extend(notify),
            Action::RetryWake(wake) => {
                if let Some(wake) = wake.upgrade() {
                    wake.invoke();
                }
            }
        }
        for (consumer, wake) in notifications.drain(..) {
            let has_ready = lock(&shared.state).has_ready(consumer);
            if has_ready && let Some(wake) = wake.upgrade() {
                wake.invoke();
            }
        }
    }
}

enum Action {
    Stop,
    Wait(Option<Instant>),
    Continue,
    Open(OpenWork),
    Read(ReadWork),
    Ready(Option<Notification>),
    RetryWake(Weak<Wake>),
}

struct OpenWork {
    id: SourceId,
    len: u64,
    source: Arc<dyn Source>,
    external: u64,
    limits: PackLimits,
    memory: Reservation,
    attempts: u8,
}

struct ReadWork {
    request: RequestId,
    entry: Entry,
    pack: Arc<Index>,
    source_pin: Arc<()>,
    lookahead: Option<(u32, u64)>,
    memory: Reservation,
    permit: DeliveryPermit,
    attempts: u8,
}

struct Candidate {
    sub: Subscription,
    stored: u64,
    cost: Cost,
    headroom: Cost,
    plan: Plan,
}

enum Plan {
    Read { entry: Entry, attempts: u8 },
    Cached(usize),
    Failure(StreamError),
    Pressure,
    Resolved(usize),
}

impl Candidate {
    fn precedes(&self, other: &Self, oldest: bool) -> bool {
        let fifo = || self.sub.id.cmp(&other.sub.id);
        if oldest {
            fifo().is_lt()
        } else {
            self.sub
                .priority
                .order(other.sub.priority)
                .then_with(|| self.stored.cmp(&other.stored))
                .then_with(fifo)
                .is_lt()
        }
    }
}

fn decide(shared: &Shared) -> Action {
    let mut state = lock(&shared.state);
    if state.closed {
        return Action::Stop;
    }
    // Rotate a notified waiter to the back so several consumers can retry
    // even if one promptly re-arms itself after losing a reservation race.
    let capacity_epoch = state.capacity_epoch;
    let texture_room = shared.room_after_indexes(&state);
    for at in 0..state.consumers.len() {
        let consumer = &mut state.consumers[at];
        let capacity = consumer
            .capacity_wait
            .is_some_and(|wait| wait != capacity_epoch);
        let room = consumer.budget_wait.as_ref().is_some_and(|wait| {
            wait.relieve_optional_cpu(&shared.budget);
            wait.ready(&shared.budget)
        });
        let mut page_room = false;
        for wait in &mut consumer.page_budget_waits {
            if wait.as_ref().is_some_and(|wait| wait.ready(&shared.budget)) {
                *wait = None;
                page_room = true;
            }
        }
        for wait in &mut consumer.texture_budget_waits {
            // A freshly published index can make an earlier predicate permanently
            // impossible. Let the client retry once to classify that outcome.
            if wait.as_ref().is_some_and(|wait| {
                wait.relieve_optional_cpu(&shared.budget, texture_room);
                wait.should_wake(&shared.budget, texture_room)
            }) {
                *wait = None;
                page_room = true;
            }
        }
        let service = std::mem::take(&mut consumer.service_pending);
        if capacity || room || page_room || service {
            if capacity {
                consumer.capacity_wait = None;
            }
            if room {
                consumer.budget_wait = None;
            }
            let wake = consumer.wake.clone();
            let consumer = state.consumers.remove(at);
            state.consumers.push(consumer);
            return Action::RetryWake(wake);
        }
    }
    let now = Instant::now();
    let mut next = None;
    for source in &mut state.sources {
        let OpenPhase::Pending { retry, .. } = &source.phase else {
            continue;
        };
        if !has_elapsed(now, *retry, &mut next) {
            continue;
        }
        if let OpenPhase::Pending {
            limits,
            memory,
            attempts,
            ..
        } = std::mem::replace(&mut source.phase, OpenPhase::Reading)
        {
            return Action::Open(OpenWork {
                id: source.id,
                len: source.len,
                external: source.external,
                source: source.source.clone(),
                limits,
                memory,
                attempts,
            });
        }
    }
    let (available, optional) = shared.budget.room_and_optional_cpu();
    let mut best: Option<Candidate> = None;
    let mut rejection: Option<(Candidate, Cost)> = None;
    let mut cpu_pressure: Option<Cost> = None;
    let oldest = state.dispatched == 7;
    for sub in state.subscriptions.iter().filter(|sub| sub.pending) {
        let Some(consumer) = state.consumer(sub.consumer) else {
            continue;
        };
        let root = sub.priority.root();
        if !shared.has_delivery_room(consumer, root) {
            continue;
        }
        let Some((job_index, job)) = state
            .jobs
            .iter()
            .enumerate()
            .find(|(_, job)| job.key == sub.key)
        else {
            continue;
        };
        let Some(index) = state.index(sub.key.source) else {
            continue;
        };
        let Some(entry) = index.pack.entry(sub.key.key).copied() else {
            continue;
        };
        let Some((plan, cpu)) = choose_plan(
            &state, sub.key, &job.phase, job_index, index, entry, now, &mut next,
        ) else {
            continue;
        };
        let cost = Cost {
            cpu,
            slots: 1,
            ..Cost::default()
        };
        let Ok(mut headroom) = shared.headroom(root) else {
            continue;
        };
        if cpu == 0 {
            headroom.cpu = 0;
        }
        let Some(required) = cost.checked_add(headroom) else {
            continue;
        };
        if available.checked_sub(required).is_none() {
            let cpu_shortage =
                cpu != 0 && required.cpu > available.cpu && required.slots <= available.slots;
            if cpu_shortage && cpu_pressure.is_none_or(|cost| required.cpu < cost.cpu) {
                cpu_pressure = Some(required);
            }
            if cpu_shortage && sub.pressure_rejectable && required.cpu - available.cpu > optional {
                let candidate = Candidate {
                    sub: *sub,
                    stored: entry.stored,
                    cost: Cost { cpu: 0, ..cost },
                    headroom: Cost { cpu: 0, ..headroom },
                    plan: Plan::Pressure,
                };
                if rejection
                    .as_ref()
                    .is_none_or(|(other, _)| candidate.precedes(other, oldest))
                {
                    rejection = Some((candidate, required));
                }
            }
            continue;
        }
        let candidate = Candidate {
            sub: *sub,
            stored: entry.stored,
            cost,
            headroom,
            plan,
        };
        if best
            .as_ref()
            .is_none_or(|other| candidate.precedes(other, oldest))
        {
            best = Some(candidate);
        }
    }
    if let Some(candidate) = best {
        return dispatch(shared, &mut state, candidate);
    }
    if let Some(required) = cpu_pressure
        && (shared.budget.reclaim_optional_cpu(required)
            || state.trim(shared.limits.cache_low_water_bytes) > 0
            || state.evict_one())
    {
        return Action::Continue;
    }
    if let Some((candidate, required)) = rejection {
        let (available, optional) = shared.budget.room_and_optional_cpu();
        if available.checked_sub(required).is_some() {
            return Action::Continue;
        }
        if required.cpu.saturating_sub(available.cpu) > optional {
            return dispatch(shared, &mut state, candidate);
        }
    }
    Action::Wait(next)
}

fn has_elapsed(now: Instant, retry: Option<Instant>, next: &mut Option<Instant>) -> bool {
    if let Some(at) = retry.filter(|at| *at > now) {
        *next = Some(next.map_or(at, |latest| latest.min(at)));
        false
    } else {
        true
    }
}

#[allow(clippy::too_many_arguments)]
fn choose_plan(
    state: &State,
    key: ResourceKey,
    job: &JobPhase,
    job_index: usize,
    index: &Index,
    entry: Entry,
    now: Instant,
    next: &mut Option<Instant>,
) -> Option<(Plan, u64)> {
    let attempts = match job {
        JobPhase::Reading => return None,
        JobPhase::Resolved(_) => return Some((Plan::Resolved(job_index), 0)),
        JobPhase::Waiting { retry, attempts } if has_elapsed(now, *retry, next) => *attempts,
        JobPhase::Waiting { .. } => return None,
    };
    if let Some(at) = state.cache.iter().position(|page| page.key == key) {
        return Some((Plan::Cached(at), 0));
    }
    let entry_index = index.entry_index(key)?;
    if let Some(error) = lock(&index.failures).get(entry_index)?.clone() {
        return Some((Plan::Failure(error), 0));
    }
    let cpu = entry.decoded.checked_add(PAGE_OVERHEAD)?;
    Some((Plan::Read { entry, attempts }, cpu))
}

fn dispatch(shared: &Shared, state: &mut State, candidate: Candidate) -> Action {
    let Candidate {
        sub,
        cost,
        headroom,
        plan,
        ..
    } = candidate;
    let Ok(mut memory) = shared.budget.reserve_protecting(cost, headroom) else {
        // A concurrent caller of the public ledger won this reservation.
        return Action::Continue;
    };
    let Ok(slot) = memory.split(Cost {
        slots: 1,
        ..Cost::default()
    }) else {
        return Action::Continue;
    };
    let Some(consumer) = state.consumer(sub.consumer) else {
        return Action::Continue;
    };
    let permit = shared.delivery_permit(consumer, sub.priority.root(), slot);
    let Some(subscription) = state
        .subscriptions
        .iter_mut()
        .find(|item| item.id == sub.id)
    else {
        return Action::Continue;
    };
    subscription.pending = false;
    if !matches!(plan, Plan::Pressure) {
        state.dispatched = (state.dispatched + 1) % 8;
    }
    let address = Address::Page(sub.id);
    let result = match plan {
        Plan::Read { entry, attempts } => {
            let Some(source) = state.source(sub.key.source) else {
                return Action::Continue;
            };
            let OpenPhase::Ready(pack) = &source.phase else {
                return Action::Continue;
            };
            let pack = pack.clone();
            let source_pin = source.page_pins.clone();
            let Some(job) = state.jobs.iter_mut().find(|job| job.key == sub.key) else {
                return Action::Continue;
            };
            job.phase = JobPhase::Reading;
            state.events.push(Delivery {
                consumer: sub.consumer,
                address,
                event: None,
                permit: None,
            });
            return Action::Read(ReadWork {
                request: sub.id,
                entry,
                pack,
                source_pin,
                memory,
                permit,
                attempts,
                lookahead: sub.lookahead.filter(|&(_, epoch)| {
                    attempts == 0 && epoch == state.read_epoch && epoch != u64::MAX
                }),
            });
        }
        Plan::Cached(at) => Ok(state.cache[at].clone()),
        Plan::Failure(error) => Err(error),
        Plan::Pressure => Err(StreamError::Backpressure),
        Plan::Resolved(at) => match &state.jobs[at].phase {
            JobPhase::Resolved(outcome) => outcome.clone(),
            _ => return Action::Continue,
        },
    };
    let event = page_event(shared, sub, result, false);
    let wake = state.wake_for_delivery(sub.consumer, event.bytes());
    state.events.push(Delivery {
        consumer: sub.consumer,
        address,
        event: Some(event),
        permit: Some(permit),
    });
    state.remove_idle_jobs();
    Action::Ready(wake.map(|wake| (sub.consumer, wake)))
}

fn page_event(
    shared: &Shared,
    sub: Subscription,
    result: Result<Arc<Page>, StreamError>,
    fresh: bool,
) -> Event {
    Event::Page {
        request: sub.id,
        target: sub.target,
        key: sub.key,
        result: result.map(|page| PageLease {
            fresh,
            _notify: Unpin {
                signal: Arc::downgrade(&shared.signal),
                page: Arc::downgrade(&page),
            },
            page,
        }),
    }
}

fn guarded<T>(work: impl FnOnce() -> Result<T, StreamError>) -> Result<T, StreamError> {
    catch_unwind(AssertUnwindSafe(work)).unwrap_or(Err(StreamError::SourcePanicked))
}

fn open_pack(
    shared: &Shared,
    work: &OpenWork,
) -> Result<(Pack, Vec<Option<StreamError>>, bool), StreamError> {
    guarded(|| {
        if work.source.id() != work.id || work.source.len() != work.len {
            return Err(PackError::SourceChanged.into());
        }
        let observed = Arc::new(Observed {
            source: work.source.clone(),
            id: work.id,
            external: work.external,
            trace: shared.trace.clone(),
        });
        let pack = Pack::open(observed, work.limits).map_err(StreamError::from)?;
        if pack.source_id() != work.id || work.source.len() != work.len {
            return Err(PackError::SourceChanged.into());
        }
        let count = pack.entries().len();
        let mut failures = Vec::new();
        failures
            .try_reserve_exact(count)
            .map_err(|_| StreamError::Allocation)?;
        failures.resize_with(count, || None);
        let read_ahead = pack.supports_read_ahead();
        Ok((pack, failures, read_ahead))
    })
}

fn retry_at(attempts: u8, error: &StreamError) -> Option<Instant> {
    let transient = matches!(error, StreamError::Pack(pack) if matches!(&**pack, PackError::Io(_)));
    (transient && attempts < MAX_RETRIES)
        .then(|| Instant::now().checked_add(RETRY_DELAY * u32::from(attempts + 1)))
        .flatten()
}

fn finish_open(shared: &Shared, work: OpenWork, notifications: &mut Vec<Notification>) {
    let result = open_pack(shared, &work).and_then(|(pack, failures, read_ahead)| {
        let cpu = Index::failure_bytes(failures.capacity() as u64)
            .and_then(|bytes| pack.metadata_bytes().checked_add(bytes))
            .ok_or(StreamError::TooLarge)?;
        Ok((pack, failures, read_ahead, cpu))
    });
    let OpenWork {
        id,
        limits,
        mut memory,
        attempts,
        source,
        ..
    } = work;
    // Use this local to keep custom-source destruction after the state guard.
    let _original_source = source;
    let retained = result.and_then(|(pack, failures, read_ahead, cpu)| {
        let retained = memory.split(Cost {
            cpu,
            ..Cost::default()
        })?;
        Ok(Arc::new(Index {
            pack,
            read_ahead,
            failures: Mutex::new(failures),
            _metadata: retained,
        }))
    });
    let mut state = lock(&shared.state);
    let Some(record) = state.sources.iter_mut().find(|source| source.id == id) else {
        return;
    };
    if let Err(error) = &retained
        && let Some(at) = retry_at(attempts, error)
    {
        record.phase = OpenPhase::Pending {
            limits,
            memory,
            retry: Some(at),
            attempts: attempts + 1,
        };
        return;
    }
    let published = retained.as_ref().map(|_| ()).map_err(Clone::clone);
    record.phase = match retained {
        Ok(index) => OpenPhase::Ready(index),
        Err(error) => OpenPhase::Failed(error),
    };
    for consumer in &mut state.consumers {
        if let Some(at) = consumer
            .source_watches
            .iter()
            .position(|source| *source == id)
        {
            consumer.source_watches.swap_remove(at);
            consumer.service_pending = true;
        }
    }
    // Retained metadata is now charged to the index. Return scratch before wake.
    drop(memory);
    while let Some(at) = state
        .events
        .iter()
        .position(|item| item.address == Address::Open(id) && item.event.is_none())
    {
        let mut delivery = state.events.remove(at);
        if let Some(wake) = state.wake_for_delivery(delivery.consumer, 0) {
            notifications.push((delivery.consumer, wake));
        }
        delivery.event = Some(Event::Open {
            source: id,
            result: published.clone(),
        });
        state.events.push(delivery);
    }
}

#[allow(clippy::too_many_arguments)]
fn read_page(
    shared: &Shared,
    key: ResourceKey,
    entry: Entry,
    pack: &Arc<Index>,
    memory: Reservation,
    source_pin: Arc<()>,
    lookahead: Option<(u32, u64)>,
    window: &mut Option<(u64, Window)>,
) -> Result<Arc<Page>, StreamError> {
    let len = usize::try_from(entry.decoded).map_err(|_| StreamError::TooLarge)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| StreamError::Allocation)?;
    if bytes.capacity() as u64 > memory.cost().cpu - PAGE_OVERHEAD {
        return Err(StreamError::Allocation);
    }
    bytes.resize(len, 0);
    if let Some((end, epoch)) = lookahead.filter(|_| pack.read_ahead) {
        if shared.read_ahead.copy(pack, entry, &mut bytes) {
            match guarded(|| Ok(pack.pack.validate_read_ahead()?)) {
                Ok(()) => {
                    if let Err(error) = entry.verify(&bytes) {
                        shared.read_ahead.clear();
                        return Err(error.into());
                    }
                    record_window_page(shared);
                }
                Err(error) => {
                    shared.read_ahead.clear();
                    if matches!(&error, StreamError::Pack(error) if matches!(&**error, PackError::SourceChanged))
                    {
                        return Err(error);
                    }
                    pack.pack.read_into(key.key, &mut bytes)?;
                }
            }
        } else {
            shared.read_ahead.clear();
            let reserve = shared.headroom(false).ok().and_then(|root| {
                root.checked_add(Cost {
                    cpu: memory.cost().cpu,
                    ..Cost::default()
                })
            });
            let next = match reserve {
                Some(reserve) => Window::read(shared, pack, entry, end, reserve)?,
                None => None,
            };
            if let Some(mut next) = next
                && next.copy(entry, &mut bytes)
            {
                entry.verify(&bytes)?;
                record_window_page(shared);
                *window = Some((epoch, next));
            } else {
                pack.pack.read_into(key.key, &mut bytes)?;
            }
        }
    } else {
        pack.pack.read_into(key.key, &mut bytes)?;
    }
    let page = Arc::new(Page {
        key,
        entry,
        bytes,
        clock: shared.clock.clone(),
        last_used: AtomicU64::new(0),
        _source_pin: source_pin,
        _memory: memory,
    });
    page.mark_used();
    Ok(page)
}

fn record_window_page(shared: &Shared) {
    let mut trace = lock(&shared.trace);
    trace.read_ahead.window_pages = trace.read_ahead.window_pages.saturating_add(1);
}

#[allow(clippy::too_many_arguments)]
fn finish_read(
    shared: &Shared,
    request: RequestId,
    key: ResourceKey,
    pack: Arc<Index>,
    result: Result<Arc<Page>, StreamError>,
    permit: DeliveryPermit,
    attempts: u8,
    window: Option<(u64, Window)>,
    notifications: &mut Vec<Notification>,
) {
    let mut state = lock(&shared.state);
    if state.closed {
        return;
    }
    let Some(at) = state
        .events
        .iter()
        .position(|item| item.address == Address::Page(request))
    else {
        return;
    };
    let existing = state
        .subscriptions
        .iter()
        .position(|item| item.id == request);
    if let Err(error) = &result {
        if let Some(retry) = retry_at(attempts, error) {
            state.events.remove(at);
            if let Some(i) = existing {
                state.subscriptions[i].pending = true;
            }
            if let Some(job) = state.jobs.iter_mut().find(|job| job.key == key) {
                job.phase = JobPhase::Waiting {
                    retry: Some(retry),
                    attempts: attempts + 1,
                };
            }
            state.remove_idle_jobs();
            return;
        }
        let permanent = matches!(error, StreamError::SourcePanicked)
            || matches!(error, StreamError::Pack(error) if !matches!(&**error, PackError::Io(_) | PackError::Allocation));
        if permanent
            && let Some(index) = pack.entry_index(key)
            && let Some(failure) = lock(&pack.failures).get_mut(index)
        {
            *failure = Some(error.clone());
        }
    }
    // The registered source still owns the index while this job is active.
    drop(pack);
    let still_requested = existing.is_some()
        || state
            .subscriptions
            .iter()
            .any(|item| item.key == key && item.pending);
    if still_requested && let Ok(page) = &result {
        if let Some((epoch, window)) = window
            && epoch == state.read_epoch
        {
            shared.read_ahead.install(window);
            shared.budget.notify_optional_cpu_published();
        }
        state.cache_page(shared.limits, page);
    }
    let for_job = result.clone();
    if let Some(at_sub) = existing {
        let sub = state.subscriptions[at_sub];
        let event = page_event(shared, sub, result, true);
        if let Some(wake) = state.wake_for_delivery(sub.consumer, event.bytes()) {
            notifications.push((sub.consumer, wake));
        }
        let mut delivery = state.events.remove(at);
        delivery.event = Some(event);
        delivery.permit = Some(permit);
        state.events.push(delivery);
    } else {
        state.events.remove(at);
    }
    if let Some(job) = state.jobs.iter_mut().find(|job| job.key == key) {
        job.phase = JobPhase::Resolved(for_job);
    }
    state.remove_idle_jobs();
}

struct Observed {
    source: Arc<dyn Source>,
    id: SourceId,
    external: u64,
    trace: Arc<Mutex<IoStats>>,
}

impl Source for Observed {
    fn id(&self) -> SourceId {
        self.source.id()
    }

    fn len(&self) -> u64 {
        self.source.len()
    }

    fn external_bytes(&self) -> u64 {
        self.external
    }

    fn supports_read_ahead(&self) -> bool {
        self.source.supports_read_ahead()
    }

    fn validate_read_ahead(&self) -> io::Result<()> {
        self.source.validate_read_ahead()
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        let bytes = dst.len() as u64;
        let result = catch_unwind(AssertUnwindSafe(|| self.source.read_exact_at(offset, dst)));
        {
            let mut trace = lock(&self.trace);
            if matches!(result, Ok(Ok(()))) {
                trace.successful_reads = trace.successful_reads.saturating_add(1);
                trace.read_bytes = trace.read_bytes.saturating_add(bytes);
                trace.last_read = Some(ReadRange {
                    source: self.id,
                    offset,
                    bytes,
                });
            } else {
                trace.unknown_reads = trace.unknown_reads.saturating_add(1);
            }
        }
        match result {
            Ok(result) => result,
            Err(panic) => resume_unwind(panic),
        }
    }
}
