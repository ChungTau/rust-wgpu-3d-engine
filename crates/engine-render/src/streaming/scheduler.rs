//! Bounded, asynchronous source opening, page reads, and consumer delivery.

use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

use super::budget::lock;
use super::{
    Budget, Cost, Entry, LimitError, PackError, PackLimits, ResourceKey, Source, SourceId,
};

mod read_ahead;
mod state;
mod worker;

use state::{Owner, Page, Shared};

/// Per-hub bounds on work, notifications, and retained CPU pages.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamLimits {
    /// Number of distinct immutable sources, including opens and failures.
    pub max_sources: u32,
    /// Number of active consumers.
    pub max_consumers: u32,
    /// Number of unique pending or active page reads.
    pub max_jobs: u32,
    /// Total number of outstanding subscriptions.
    pub max_subscriptions: u32,
    /// Per-consumer limit on outstanding subscriptions.
    pub max_subscriptions_per_consumer: u32,
    /// Total ready and reserved delivery slots, including callbacks in progress.
    pub max_deliveries: u32,
    /// Ready and reserved delivery slots that any one consumer can hold.
    pub max_deliveries_per_consumer: u32,
    /// Maximum number of evictable index entries in the CPU page cache.
    pub max_cached_pages: u32,
    /// Maximum delivered size of any page.
    pub max_page_bytes: u64,
    /// Largest root payload. Non-root work leaves space for a root this size.
    pub max_root_bytes: u64,
    /// Target cache payload bytes when a CPU reservation hits pressure.
    pub cache_low_water_bytes: u64,
}

impl Default for StreamLimits {
    fn default() -> Self {
        Self {
            max_sources: 4,
            max_consumers: 8,
            max_jobs: 64,
            max_subscriptions: 128,
            max_subscriptions_per_consumer: 32,
            max_deliveries: 32,
            max_deliveries_per_consumer: 4,
            max_cached_pages: 128,
            max_page_bytes: 64 << 20,
            max_root_bytes: 8 << 20,
            cache_low_water_bytes: 16 << 20,
        }
    }
}

/// Terminal or temporary failure while scheduling streaming work.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum StreamError {
    /// This hub or consumer has closed.
    Closed,
    /// The work fits the configured limits in isolation but is temporarily full.
    Backpressure,
    /// A single operation exceeds a configured permanent limit.
    TooLarge,
    /// The source ID is already associated with a different immutable source object.
    SourceConflict(SourceId),
    /// The source has no published index.
    SourceNotReady(SourceId),
    /// Validation, source I/O, or page checksum failure.
    Pack(Arc<PackError>),
    /// A source accessor or read unwound.
    SourcePanicked,
    /// A heap allocation could not be reserved.
    Allocation,
    /// The native I/O worker could not be started on this target.
    WorkerUnavailable,
    /// A monotonic identifier has been exhausted.
    IdExhausted,
    /// The limits cannot support a hub and its protected root capacity.
    InvalidLimits,
}

impl fmt::Display for StreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Closed => f.write_str("streaming endpoint closed"),
            Self::Backpressure => f.write_str("streaming resources are busy"),
            Self::TooLarge => f.write_str("streaming operation exceeds a configured limit"),
            Self::SourceConflict(id) => write!(f, "conflicting immutable sources for {id:?}"),
            Self::SourceNotReady(id) => write!(f, "no published stream index for {id:?}"),
            Self::Pack(err) => err.fmt(f),
            Self::SourcePanicked => f.write_str("streaming source panicked"),
            Self::Allocation => f.write_str("could not allocate streaming memory"),
            Self::WorkerUnavailable => f.write_str("could not start streaming worker"),
            Self::IdExhausted => f.write_str("streaming identifiers exhausted"),
            Self::InvalidLimits => f.write_str("invalid streaming limits"),
        }
    }
}

impl std::error::Error for StreamError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Pack(error) => Some(&**error),
            _ => None,
        }
    }
}

impl From<PackError> for StreamError {
    fn from(error: PackError) -> Self {
        // Retain the typed I/O category and kind. A custom source error can own
        // arbitrary data and destructors that we must release on the worker.
        let error = match error {
            PackError::Io(error) => PackError::Io(error.kind().into()),
            PackError::ShortRead(error) => PackError::ShortRead(error.kind().into()),
            error => error,
        };
        Self::Pack(Arc::new(error))
    }
}

impl From<LimitError> for StreamError {
    fn from(error: LimitError) -> Self {
        match error {
            LimitError::Exceeded => Self::Backpressure,
            _ => Self::TooLarge,
        }
    }
}

/// Identity of one hub consumer, unique for the process lifetime.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ConsumerId(u64);

/// Identity of one accepted request, unique within its hub.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct RequestId(u64);

/// Version of the renderer target to which a page may be delivered.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct TargetStamp {
    /// Identity of the owning scene.
    pub scene_id: u64,
    /// Logical handle slot.
    pub slot: u32,
    /// Generation of that logical slot.
    pub generation: u32,
    /// Revision of the logical resource in the slot.
    pub logical_revision: u64,
    /// Generation of the owning render device.
    pub device_generation: u64,
    /// Version of this specific streaming intent.
    pub request_epoch: u64,
}

/// Relative importance of a page to a frame.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
pub enum PriorityClass {
    /// Required root or a complete mip tail.
    Root,
    /// Visible content needed for the first complete view.
    VisibleMissing,
    /// Finer visible detail.
    Detail,
    /// Speculative work.
    Prefetch,
}

/// Scheduler order within a priority class.
///
/// Larger error is more urgent. Earlier deadlines, smaller stored lengths and
/// earlier requests break ties. Periodic service of the oldest feasible work
/// prevents a steady stream of urgent requests from starving other work.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Priority {
    class: PriorityClass,
    error: u32,
    deadline: Option<Instant>,
}

impl Priority {
    /// Required first usable page.
    pub const ROOT: Self = Self::new(PriorityClass::Root, 0, None);
    /// Visible missing content.
    pub const VISIBLE_MISSING: Self = Self::new(PriorityClass::VisibleMissing, 0, None);
    /// Finer visible content.
    pub const DETAIL: Self = Self::new(PriorityClass::Detail, 0, None);
    /// Speculative content.
    pub const PREFETCH: Self = Self::new(PriorityClass::Prefetch, 0, None);

    /// Define priority with a caller-selected screen-error scale and deadline.
    pub const fn new(class: PriorityClass, screen_error: u32, deadline: Option<Instant>) -> Self {
        Self {
            class,
            error: screen_error,
            deadline,
        }
    }

    fn root(self) -> bool {
        self.class == PriorityClass::Root
    }

    fn order(self, other: Self) -> std::cmp::Ordering {
        self.class
            .cmp(&other.class)
            .then_with(|| other.error.cmp(&self.error))
            .then_with(|| match (self.deadline, other.deadline) {
                (Some(a), Some(b)) => a.cmp(&b),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => std::cmp::Ordering::Equal,
            })
    }
}

/// Current status of one admitted source in a hub.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum SourceStatus {
    /// The worker will open or is opening the source.
    Opening,
    /// The validated index is available.
    Ready,
    /// Opening failed permanently for this source registration.
    Failed(StreamError),
}

/// Versioned notification delivered to a consumer.
#[derive(Debug)]
#[non_exhaustive]
pub enum Event {
    /// A source requested while this consumer was subscribed finished opening.
    Open {
        /// Source revision that finished opening.
        source: SourceId,
        /// Whether a validated index was published.
        result: Result<(), StreamError>,
    },
    /// The outcome of an accepted page request.
    Page {
        /// Unique request identity within its hub.
        request: RequestId,
        /// Exact target supplied when the request was made.
        target: TargetStamp,
        /// Versioned content address.
        key: ResourceKey,
        /// Verified page or a typed failure.
        result: Result<PageLease, StreamError>,
    },
}

impl Event {
    fn bytes(&self) -> u64 {
        match self {
            Self::Page {
                result: Ok(page), ..
            } => page.entry().decoded,
            _ => 0,
        }
    }
}

/// Outcome of a bounded consumer drain.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DrainReport {
    /// Events delivered.
    pub count: u32,
    /// Sum of the successful page payload lengths delivered.
    pub bytes: u64,
    /// Size of the next event, if the remaining byte allowance blocked it.
    pub next_required: Option<u64>,
    /// More deliverable events are available to this consumer.
    pub more: bool,
}

/// One successful source read, including pack header and index reads.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReadRange {
    /// Source revision read by the worker.
    pub source: SourceId,
    /// Byte offset in the source.
    pub offset: u64,
    /// Exactly this many bytes were supplied by the source.
    pub bytes: u64,
}

/// Snapshot of streaming memory, control-table occupancy, and source I/O.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct StreamStats {
    /// All currently charged categories on the shared ledger.
    pub used: Cost,
    /// Highest observed charge per category on the shared ledger.
    pub peak: Cost,
    /// Registered consumer-owned backing bytes, outside the budget.
    pub external_source_bytes: u64,
    /// Resident entries in the evictable CPU cache.
    pub cached_pages: u32,
    /// Payload bytes kept by entries in the CPU cache.
    pub cached_bytes: u64,
    /// Distinct outstanding page jobs, including a read in progress.
    pub jobs: u32,
    /// Pending or ready subscriptions.
    pub subscriptions: u32,
    /// Reserved, ready, or in-progress delivery slots.
    pub deliveries: u32,
    /// Successful source reads since the hub opened.
    pub successful_reads: u64,
    /// Sum of bytes returned by successful exact source reads.
    pub read_bytes: u64,
    /// Failed or panicked exact reads, which may have partially filled a buffer.
    pub unknown_reads: u64,
    /// Most recent successful source read.
    pub last_read: Option<ReadRange>,
}

/// Read-ahead counters independent of logical delivery and physical source I/O.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct ReadAheadStats {
    /// Successful wider source reads, included in [`StreamStats::successful_reads`].
    pub window_reads: u64,
    /// Successful wider-read bytes, included in [`StreamStats::read_bytes`].
    pub window_bytes: u64,
    /// Pages verified from a window before normal delivery or caching.
    pub window_pages: u64,
    /// Unused bytes in retired windows, including alignment padding.
    pub window_waste_bytes: u64,
    /// Failed window attempts. Exact reads still determine page errors.
    pub window_failures: u64,
    /// Requested payloads rejected by the pack checksum.
    pub checksum_failures: u64,
}

/// A verified page pin. Clones keep the same allocation and budget charge alive.
#[derive(Debug)]
pub struct PageLease {
    page: Arc<Page>,
    fresh: bool,
    // Drop the strong page reference before notifying the worker about a possible unpin.
    _notify: Unpin,
}

#[derive(Clone, Debug)]
struct Unpin {
    signal: Weak<Signal>,
    page: Weak<Page>,
}

impl Drop for Unpin {
    fn drop(&mut self) {
        if self.page.strong_count() == 1
            && let Some(signal) = self.signal.upgrade()
        {
            signal.notify();
        }
    }
}

impl Clone for PageLease {
    fn clone(&self) -> Self {
        Self {
            page: self.page.clone(),
            fresh: false,
            _notify: self._notify.clone(),
        }
    }
}

impl PageLease {
    /// Verified I/O attributed only to the original delivery of the read.
    pub(crate) fn fresh_read_bytes(&self) -> u64 {
        if self.fresh {
            self.page.bytes.len() as u64
        } else {
            0
        }
    }

    /// Versioned content address of the bytes.
    pub fn key(&self) -> ResourceKey {
        self.page.key
    }

    /// Validated immutable bytes, without a separate allocation or charge.
    pub fn bytes(&self) -> &[u8] {
        &self.page.bytes
    }

    /// Pack metadata describing the payload, including its versioned type.
    pub fn entry(&self) -> Entry {
        self.page.entry
    }

    /// Advance cache recency to reflect an actual consumer use.
    pub fn mark_used(&self) {
        self.page.mark_used();
    }
}

/// Owner of the asynchronous CPU worker and one immutable-source cache.
///
/// The last hub handle closes the worker without joining it. Consumer handles
/// can still drain or close safely after that transition.
#[derive(Clone)]
pub struct StreamHub(Arc<Owner>);

impl StreamHub {
    /// Start a worker and reserve its bounded CPU control storage.
    pub fn new(budget: Budget, limits: StreamLimits) -> Result<Self, StreamError> {
        let shared = Shared::new(budget, limits)?;
        worker::start(shared.clone())?;
        Ok(Self(Arc::new(Owner { shared })))
    }

    /// Register and asynchronously open one immutable source revision.
    ///
    /// Every existing consumer reserves one notification until it drains, closes,
    /// or receives the result. Later consumers can query [`Self::source_status`].
    /// Use a new source version for replacement content or failed registrations.
    pub fn open(
        &self,
        source: Arc<dyn Source>,
        limits: PackLimits,
    ) -> Result<SourceId, StreamError> {
        let (id, len, external) = catch_unwind(AssertUnwindSafe(|| {
            (source.id(), source.len(), source.external_bytes())
        }))
        .map_err(|_| StreamError::SourcePanicked)?;
        self.0.shared.open(source, limits, id, len, external)?;
        Ok(id)
    }

    /// Release a source registration and its cache after all of its work ends.
    ///
    /// Returns false if the source is absent. An open, pending or active request,
    /// undrained event, or delivered page pin keeps the source registered and
    /// returns backpressure. Publish replacement content under a new version.
    pub fn forget_source(&self, source: SourceId) -> Result<bool, StreamError> {
        self.0.shared.forget_source(source)
    }

    /// Subscribe to results and register an edge-triggered wake callback.
    ///
    /// The callback runs outside internal locks on the worker. It must return
    /// promptly and only capture independently safe host state. One already
    /// claimed callback can race consumer or hub closure.
    pub fn subscribe(&self, wake: Arc<dyn Fn() + Send + Sync>) -> Result<Consumer, StreamError> {
        self.0.shared.subscribe(wake)
    }

    /// Reject new work and revoke undelivered events without waiting for active reads.
    pub fn close(&self) {
        self.0.shared.close();
    }

    /// Current status of a known source revision.
    pub fn source_status(&self, source: SourceId) -> Option<SourceStatus> {
        self.0.shared.source_status(source)
    }

    /// Read a copy of the indexed metadata without accessing source bytes.
    pub fn entry(&self, key: ResourceKey) -> Option<Entry> {
        self.0.shared.entry(key)
    }

    /// Resolve a page's parent from the published index.
    pub fn parent(&self, key: ResourceKey) -> Option<ResourceKey> {
        self.0.shared.related(key, None)
    }

    /// Resolve one explicit dependency by its zero-based ordinal.
    pub fn dependency(&self, key: ResourceKey, index: usize) -> Option<ResourceKey> {
        self.0.shared.related(key, Some(index))
    }

    /// Get an accounting and I/O snapshot.
    pub fn stats(&self) -> StreamStats {
        self.0.shared.stats()
    }

    /// Get the optional worker read-ahead counters.
    pub fn read_ahead_stats(&self) -> ReadAheadStats {
        lock(&self.0.shared.trace).read_ahead
    }

    /// Drop unpinned, rereadable cache entries down to the target payload bytes.
    /// Returns the number of payload bytes evicted.
    pub fn trim(&self, target_bytes: u64) -> u64 {
        self.0.shared.trim(target_bytes)
    }
}

struct Wake {
    active: AtomicBool,
    callback: Arc<dyn Fn() + Send + Sync>,
}

impl Wake {
    fn invoke(&self) {
        if self.active.load(Ordering::Acquire) {
            let _ = catch_unwind(AssertUnwindSafe(|| (self.callback)()));
        }
    }
}

/// Single renderer or other consumer of versioned page events.
pub struct Consumer {
    shared: Arc<Shared>,
    id: ConsumerId,
    wake: Arc<Wake>,
}

impl Consumer {
    /// Unique identity of the consumer within the process.
    pub fn id(&self) -> ConsumerId {
        self.id
    }

    /// Clone the hub's global ledger for resource admission.
    pub fn budget(&self) -> Budget {
        self.shared.budget.clone()
    }

    /// Request a page without source I/O on this thread.
    ///
    /// Repeating an outstanding request with an identical key and target
    /// returns its ID and only improves its priority.
    pub fn request(
        &self,
        key: ResourceKey,
        target: TargetStamp,
        priority: Priority,
    ) -> Result<RequestId, StreamError> {
        self.shared
            .request(self.id, key, target, priority, false, None)
    }

    /// Request a cooked page that may be released to retry after late CPU pressure.
    pub(crate) fn request_cooked(
        &self,
        key: ResourceKey,
        target: TargetStamp,
        priority: Priority,
    ) -> Result<RequestId, StreamError> {
        self.shared
            .request(self.id, key, target, priority, true, None)
    }

    pub(crate) fn request_geometry(
        &self,
        key: ResourceKey,
        target: TargetStamp,
        priority: Priority,
        lookahead: Option<u32>,
    ) -> Result<RequestId, StreamError> {
        self.shared
            .request(self.id, key, target, priority, true, lookahead)
    }

    pub(crate) fn invalidate_read_ahead(&self) {
        let mut state = lock(&self.shared.state);
        self.shared.invalidate_read_ahead(&mut state);
    }

    pub(crate) fn supports_read_ahead(&self, source: SourceId) -> bool {
        lock(&self.shared.state)
            .index(source)
            .is_some_and(|index| index.read_ahead)
    }

    pub(crate) fn can_coalesce_geometry(&self, key: ResourceKey, last_part: u32) -> bool {
        let state = lock(&self.shared.state);
        let Some(index) = state.index(key.source).filter(|index| index.read_ahead) else {
            return false;
        };
        let Some(entry) = index.pack.entry(key.key) else {
            return false;
        };
        index
            .pack
            .read_ahead_range(*entry, last_part, read_ahead::MAX_WINDOW_BYTES)
            .is_some()
    }

    pub(crate) fn limits(&self) -> StreamLimits {
        self.shared.limits
    }

    pub(crate) fn reserve_capture(
        &self,
        cpu: u64,
        largest_page: u64,
        root: bool,
    ) -> Result<super::Reservation, StreamError> {
        self.shared
            .reserve_capture(self.id, cpu, largest_page, root)
    }

    pub(crate) fn permanent_budget_room(&self) -> Cost {
        self.shared.permanent_budget_room()
    }

    pub(crate) fn capture_headroom(
        &self,
        largest_page: u64,
        root: bool,
    ) -> Result<Cost, StreamError> {
        self.shared.capture_headroom(largest_page, root)
    }

    /// Snapshot the version of the hub's scheduler capacity.
    ///
    /// Read this before making a request if the host needs to wake again after
    /// a backpressure failure.
    pub fn capacity_epoch(&self) -> u64 {
        self.shared.capacity_epoch()
    }

    /// Wake once after a job or subscription slot is freed.
    ///
    /// Pass the version observed before the request that hit backpressure.
    /// The worker also wakes if a slot was already freed before this call.
    pub fn wake_on_capacity_change(&self, observed: u64) -> Result<(), StreamError> {
        self.shared.wake_on_capacity_change(self.id, observed)
    }

    /// Wake once when both global and device charges appear available.
    ///
    /// This is a readiness notification. The next reservation still checks
    /// both ledgers, since another consumer may have reserved the capacity.
    pub fn wake_on_budget_available(
        &self,
        cost: Cost,
        device: &Budget,
        device_cost: Cost,
    ) -> Result<(), StreamError> {
        self.shared
            .wake_on_budget_available(self.id, cost, device, device_cost)
    }

    /// Withdraw this consumer's active interest in one request.
    ///
    /// An event already claimed by a concurrent drain is in delivery.
    pub fn cancel(&self, request: RequestId) -> bool {
        self.shared.cancel(self.id, request)
    }

    /// Claim and deliver events in readiness order within both allowances.
    ///
    /// Only a claimed event can race cancellation or closure. Application code
    /// must validate the full stamp against its current target before staging
    /// the result. Call again when `more` is true and the host can admit work.
    pub fn drain(
        &self,
        max_count: u32,
        max_bytes: u64,
        mut deliver: impl FnMut(Event),
    ) -> DrainReport {
        self.shared
            .drain(self.id, max_count, max_bytes, false, &mut deliver)
    }

    pub(crate) fn drain_mixed(
        &self,
        max_count: u32,
        max_bytes: u64,
        mut deliver: impl FnMut(Event),
    ) -> DrainReport {
        self.shared
            .drain(self.id, max_count, max_bytes, true, &mut deliver)
    }

    /// Withdraw all requests and revoke future worker wakeups for this consumer.
    pub fn close(&self) {
        self.wake.active.store(false, Ordering::Release);
        self.shared.unsubscribe(self.id);
    }

    /// Current status of a known source revision.
    pub fn source_status(&self, source: SourceId) -> Option<SourceStatus> {
        self.shared.source_status(source)
    }

    pub(crate) fn pin_source(&self, source: SourceId) -> Result<Arc<()>, StreamError> {
        self.shared.pin_source(self.id, source)
    }

    /// Query a source and, while it is opening, arm a one-shot service wake.
    pub(crate) fn watch_source_status(&self, source: SourceId) -> Option<SourceStatus> {
        self.shared.watch_source_status(self.id, source)
    }

    /// A weak, coalesced request to service this consumer on the hub worker.
    pub(crate) fn service_notifier(&self) -> impl Fn() + Send + Sync + 'static + use<> {
        let shared = Arc::downgrade(&self.shared);
        let id = self.id;
        move || {
            if let Some(shared) = shared.upgrade() {
                shared.notify_service(id);
            }
        }
    }

    /// Optional renderer retention must yield to a parked mandatory budget wait.
    pub(crate) fn has_blocked_budget_wait(&self) -> bool {
        let state = lock(&self.shared.state);
        let Some(consumer) = state.consumer(self.id) else {
            return false;
        };
        let budget = &self.shared.budget;
        let texture_room = self.shared.room_after_indexes(&state);
        consumer
            .budget_wait
            .iter()
            .chain(consumer.page_budget_waits.iter().flatten())
            .any(|wait| !wait.ready(budget))
            || consumer
                .texture_budget_waits
                .iter()
                .flatten()
                .any(|wait| !wait.should_wake(budget, texture_room))
    }

    /// Independently watch admission for buffer page uploads.
    pub(crate) fn set_page_budget_wait(
        &self,
        device: &Budget,
        cost: Option<Cost>,
    ) -> Result<(), StreamError> {
        self.shared.set_page_budget_wait(self.id, device, cost)
    }

    pub(crate) fn set_texture_budget_wait(
        &self,
        device: &Budget,
        slot: Option<super::session::TextureWait>,
        costs: Option<(Cost, Cost)>,
    ) -> Result<(), StreamError> {
        self.shared
            .set_texture_budget_wait(self.id, device, slot, costs)
    }

    /// Read a copy of the indexed metadata without accessing source bytes.
    pub fn entry(&self, key: ResourceKey) -> Option<Entry> {
        self.shared.entry(key)
    }

    /// Resolve a page's parent from the published index.
    pub fn parent(&self, key: ResourceKey) -> Option<ResourceKey> {
        self.shared.related(key, None)
    }

    /// Resolve one explicit dependency by its zero-based ordinal.
    pub fn dependency(&self, key: ResourceKey, index: usize) -> Option<ResourceKey> {
        self.shared.related(key, Some(index))
    }

    /// Get an accounting and I/O snapshot.
    pub fn stats(&self) -> StreamStats {
        self.shared.stats()
    }

    /// Drop unpinned, rereadable cache entries down to the target payload bytes.
    /// Returns the number of payload bytes evicted.
    pub fn trim(&self, target_bytes: u64) -> u64 {
        self.shared.trim(target_bytes)
    }
}

impl Drop for Consumer {
    fn drop(&mut self) {
        self.close();
    }
}

// The worker never holds this lock while looking at its work or budget. A
// producer can record a change while the worker is between deciding to sleep
// and actually waiting.
#[derive(Debug, Default)]
pub(super) struct Signal {
    pending: Mutex<bool>,
    changed: Condvar,
}

impl Signal {
    pub(super) fn notify(&self) {
        let mut pending = lock(&self.pending);
        if !*pending {
            *pending = true;
            self.changed.notify_one();
        }
    }

    fn wait(&self, deadline: Option<Instant>) {
        let pending = lock(&self.pending);
        let mut pending = match deadline {
            Some(deadline) => {
                let duration = deadline.saturating_duration_since(Instant::now());
                self.changed
                    .wait_timeout_while(pending, duration, |pending| !*pending)
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .0
            }
            None => self
                .changed
                .wait_while(pending, |pending| !*pending)
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        };
        *pending = false;
    }
}

pub(crate) const GEOMETRY_READ_AHEAD_PAGES: usize = 16;

const RETRY_DELAY: Duration = Duration::from_millis(10);
const MAX_RETRIES: u8 = 2;

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "scheduler/read_ahead_tests.rs"]
mod read_ahead_tests;
