//! Checked, shared accounting for the lifetimes of streamed resources.

use std::fmt;
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use super::scheduler::Signal;

/// Independent limits or charges for resources involved in streaming.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Cost {
    /// Owned CPU memory, including retained metadata and active reads.
    pub cpu: u64,
    /// CPU/GPU upload staging memory.
    pub staging: u64,
    /// Logical device resource bytes.
    pub gpu: u64,
    /// Bounded in-flight delivery or submission entries.
    pub slots: u32,
}

impl Cost {
    /// Add independent charges, returning `None` if any category overflows.
    pub const fn checked_add(self, other: Self) -> Option<Self> {
        let (Some(cpu), Some(staging), Some(gpu), Some(slots)) = (
            self.cpu.checked_add(other.cpu),
            self.staging.checked_add(other.staging),
            self.gpu.checked_add(other.gpu),
            self.slots.checked_add(other.slots),
        ) else {
            return None;
        };
        Some(Self {
            cpu,
            staging,
            gpu,
            slots,
        })
    }

    /// Subtract independent charges, returning `None` if any category underflows.
    pub const fn checked_sub(self, other: Self) -> Option<Self> {
        let (Some(cpu), Some(staging), Some(gpu), Some(slots)) = (
            self.cpu.checked_sub(other.cpu),
            self.staging.checked_sub(other.staging),
            self.gpu.checked_sub(other.gpu),
            self.slots.checked_sub(other.slots),
        ) else {
            return None;
        };
        Some(Self {
            cpu,
            staging,
            gpu,
            slots,
        })
    }
}

/// Failure to admit a reservation or split an existing one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum LimitError {
    /// A category could not represent the sum.
    Overflow,
    /// The requested charge (and any protected headroom) exceeds available resources.
    Exceeded,
    /// A split attempted to move more than the parent reservation owns.
    ExceedsReservation,
}

impl fmt::Display for LimitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Overflow => "streaming resource arithmetic overflow",
            Self::Exceeded => "streaming resource limit exceeded",
            Self::ExceedsReservation => "streaming split exceeds reservation",
        })
    }
}

impl std::error::Error for LimitError {}

// Implementations detach optional retained memory, including proof and I/O caches.
// CPU reservations without invoking an application or acquiring a worker lock.
pub(crate) trait OptionalCpuRetention: Send + Sync {
    fn detach(&self) -> bool;
}

const OPTIONAL_CPU_STORES: usize = 8;
type OptionalCpu = Weak<dyn OptionalCpuRetention>;
pub(crate) const OPTIONAL_CPU_REGISTRY_BYTES: u64 =
    (OPTIONAL_CPU_STORES * size_of::<OptionalCpu>()) as u64;

#[derive(Debug)]
struct Ledger {
    cap: Cost,
    state: Mutex<LedgerState>,
    has_optional_cpu: AtomicBool,
}

#[derive(Debug, Default)]
struct LedgerState {
    used: Cost,
    peak: Cost,
    optional_bytes: u64,
    listeners: Vec<Weak<Signal>>,
    optional_cpu: Vec<OptionalCpu>,
}

/// One ledger's consistent current and high-water charges.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LedgerAccounting {
    /// Hard limits, one per category.
    pub cap: Cost,
    /// Current charges, including active leases and work awaiting retirement.
    pub used: Cost,
    /// Per-category high water. Category peaks can occur at different times.
    pub peak: Cost,
}

/// Shared accounting ledger for streaming work and retained allocations.
#[derive(Clone, Debug)]
pub struct Budget(Arc<Ledger>);

impl Budget {
    /// Create an independent ledger with a hard limit in each category.
    pub fn new(cap: Cost) -> Self {
        Self(Arc::new(Ledger {
            cap,
            state: Mutex::new(LedgerState::default()),
            has_optional_cpu: AtomicBool::new(false),
        }))
    }

    /// Hard limit in each category.
    pub fn cap(&self) -> Cost {
        self.0.cap
    }

    /// One consistent snapshot of all currently held charges.
    pub fn used(&self) -> Cost {
        lock(&self.0.state).used
    }

    /// Highest observed charge in each category over this ledger's lifetime.
    ///
    /// The categories may peak at different times.
    pub fn peak(&self) -> Cost {
        lock(&self.0.state).peak
    }

    /// Captures current usage and per-category peaks under the same lock.
    pub fn accounting(&self) -> LedgerAccounting {
        let (used, peak) = self.snapshot();
        LedgerAccounting {
            cap: self.0.cap,
            used,
            peak,
        }
    }

    pub(super) fn snapshot(&self) -> (Cost, Cost) {
        let state = lock(&self.0.state);
        (state.used, state.peak)
    }

    /// Whether two handles account to the same ledger.
    pub fn same_ledger(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// Reserve every category atomically, or leave every category untouched.
    pub fn reserve(&self, cost: Cost) -> Result<Reservation, LimitError> {
        self.reserve_protecting(cost, Cost::default())
    }

    pub(super) fn reserve_protecting(
        &self,
        cost: Cost,
        headroom: Cost,
    ) -> Result<Reservation, LimitError> {
        let mut state = lock(&self.0.state);
        let next = state.used.checked_add(cost).ok_or(LimitError::Overflow)?;
        let peak = next.checked_add(headroom).ok_or(LimitError::Overflow)?;
        self.0.cap.checked_sub(peak).ok_or(LimitError::Exceeded)?;
        state.used = next;
        state.peak = Cost {
            cpu: next.cpu.max(state.peak.cpu),
            staging: next.staging.max(state.peak.staging),
            gpu: next.gpu.max(state.peak.gpu),
            slots: next.slots.max(state.peak.slots),
        };
        Ok(Reservation {
            budget: self.clone(),
            cost,
        })
    }

    /// Admit mandatory CPU work through the same protected predicate after bounded relief.
    pub(super) fn reserve_mandatory(
        &self,
        cost: Cost,
        headroom: Cost,
    ) -> Result<Reservation, LimitError> {
        match self.reserve_protecting(cost, headroom) {
            Err(LimitError::Exceeded)
                if cost
                    .checked_add(headroom)
                    .is_some_and(|required| self.reclaim_optional_cpu(required)) =>
            {
                self.reserve_protecting(cost, headroom)
            }
            result => result,
        }
    }

    /// Optional proof bytes are visible to waiting reads from reserve through release.
    pub(crate) fn reserve_optional_cpu(
        &self,
        bytes: u64,
    ) -> Result<OptionalCpuReservation, LimitError> {
        self.reserve_optional_cpu_protecting(bytes, Cost::default())
    }

    pub(super) fn reserve_optional_cpu_protecting(
        &self,
        bytes: u64,
        headroom: Cost,
    ) -> Result<OptionalCpuReservation, LimitError> {
        let mut state = lock(&self.0.state);
        let used = state
            .used
            .checked_add(Cost {
                cpu: bytes,
                ..Cost::default()
            })
            .ok_or(LimitError::Overflow)?;
        let protected = used.checked_add(headroom).ok_or(LimitError::Overflow)?;
        self.0
            .cap
            .checked_sub(protected)
            .ok_or(LimitError::Exceeded)?;
        let used = used.cpu;
        state.used.cpu = used;
        state.optional_bytes += bytes;
        state.peak.cpu = state.peak.cpu.max(used);
        Ok(OptionalCpuReservation {
            budget: self.clone(),
            bytes,
        })
    }

    pub(super) fn room_and_optional_cpu(&self) -> (Cost, u64) {
        let state = lock(&self.0.state);
        (
            self.0.cap.checked_sub(state.used).unwrap_or_default(),
            state.optional_bytes,
        )
    }

    pub(super) fn listen(
        &self,
        listener: &Arc<Signal>,
    ) -> Result<(), std::collections::TryReserveError> {
        let mut state = lock(&self.0.state);
        let listener = Arc::downgrade(listener);
        state.listeners.retain(|entry| entry.strong_count() != 0);
        if !state
            .listeners
            .iter()
            .any(|entry| Weak::ptr_eq(entry, &listener))
        {
            state.listeners.try_reserve(1)?;
            state.listeners.push(listener);
        }
        Ok(())
    }

    pub(crate) fn register_optional_cpu(&self, retention: &Arc<dyn OptionalCpuRetention>) -> bool {
        let mut state = lock(&self.0.state);
        let weak = Arc::downgrade(retention);
        state.optional_cpu.retain(|entry| entry.strong_count() != 0);
        if state.optional_cpu.iter().any(|entry| entry.ptr_eq(&weak)) {
            return true;
        }
        if state.optional_cpu.len() == OPTIONAL_CPU_STORES {
            return false;
        }
        if state.optional_cpu.capacity() == 0 {
            let mut slots = Vec::new();
            let Some(used) = state.used.cpu.checked_add(OPTIONAL_CPU_REGISTRY_BYTES) else {
                return false;
            };
            if used > self.0.cap.cpu
                || slots.try_reserve_exact(OPTIONAL_CPU_STORES).is_err()
                || slots.capacity() != OPTIONAL_CPU_STORES
            {
                return false;
            }
            state.used.cpu = used;
            state.optional_bytes += OPTIONAL_CPU_REGISTRY_BYTES;
            state.peak.cpu = state.peak.cpu.max(used);
            state.optional_cpu = slots;
        }
        state.optional_cpu.push(weak);
        self.0.has_optional_cpu.store(true, Ordering::Release);
        true
    }

    pub(crate) fn unregister_optional_cpu(&self, retention: &dyn OptionalCpuRetention) {
        if !self.0.has_optional_cpu.load(Ordering::Acquire) {
            return;
        }
        let identity = std::ptr::from_ref(retention).cast::<()>();
        let old = {
            let mut state = lock(&self.0.state);
            state.optional_cpu.retain(|entry| {
                entry.strong_count() != 0 && entry.as_ptr().cast::<()>() != identity
            });
            if !state.optional_cpu.is_empty() || state.optional_cpu.capacity() == 0 {
                return;
            }
            let old = std::mem::take(&mut state.optional_cpu);
            state.used.cpu -= OPTIONAL_CPU_REGISTRY_BYTES;
            state.optional_bytes -= OPTIONAL_CPU_REGISTRY_BYTES;
            self.0.has_optional_cpu.store(false, Ordering::Release);
            notify_listeners(&mut state);
            old
        };
        drop(old);
    }

    /// A parked worker may have encountered a registered, not-yet-published store.
    pub(crate) fn notify_optional_cpu_published(&self) {
        notify_listeners(&mut lock(&self.0.state));
    }

    pub(super) fn reclaim_optional_cpu(&self, required: Cost) -> bool {
        if !self.0.has_optional_cpu.load(Ordering::Acquire) || required.cpu == 0 {
            return false;
        }
        let snapshot: [Option<OptionalCpu>; OPTIONAL_CPU_STORES] = {
            let state = lock(&self.0.state);
            let room = self.0.cap.checked_sub(state.used).unwrap_or_default();
            if room.cpu >= required.cpu || room.checked_sub(Cost { cpu: 0, ..required }).is_none() {
                return false;
            }
            std::array::from_fn(|index| state.optional_cpu.get(index).cloned())
        };
        let mut detached = false;
        for item in snapshot.into_iter().flatten() {
            let Some(retention) = item.upgrade() else {
                continue;
            };
            if retention.detach() {
                detached = true;
                if self
                    .0
                    .cap
                    .checked_sub(self.used())
                    .is_some_and(|room| room.checked_sub(required).is_some())
                {
                    break;
                }
            }
        }
        detached
    }

    fn release(&self, cost: Cost) {
        if cost == Cost::default() {
            return;
        }
        let mut state = lock(&self.0.state);
        let Some(new_used) = state.used.checked_sub(cost) else {
            debug_assert!(false, "a reservation was charged to this ledger");
            return;
        };
        state.used = new_used;
        notify_listeners(&mut state);
    }
}

pub(crate) struct OptionalCpuReservation {
    budget: Budget,
    bytes: u64,
}

impl OptionalCpuReservation {
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn split(&mut self, bytes: u64) -> Self {
        // The proof's initial combined charge covers its controls and entry.
        self.bytes -= bytes;
        Self {
            budget: self.budget.clone(),
            bytes,
        }
    }
}

impl Drop for OptionalCpuReservation {
    fn drop(&mut self) {
        let mut state = lock(&self.budget.0.state);
        state.used.cpu -= self.bytes;
        state.optional_bytes -= self.bytes;
        notify_listeners(&mut state);
    }
}

fn notify_listeners(state: &mut LedgerState) {
    state.listeners.retain(|listener| {
        if let Some(listener) = listener.upgrade() {
            listener.notify();
            true
        } else {
            false
        }
    });
}

/// Unique ownership of resource charges, returned to the ledger on drop.
#[derive(Debug)]
pub struct Reservation {
    budget: Budget,
    cost: Cost,
}

impl Reservation {
    /// Charges this reservation still holds.
    pub fn cost(&self) -> Cost {
        self.cost
    }

    /// Move charges to a new token without changing aggregate use.
    pub fn split(&mut self, cost: Cost) -> Result<Self, LimitError> {
        self.cost = self
            .cost
            .checked_sub(cost)
            .ok_or(LimitError::ExceedsReservation)?;
        Ok(Self {
            budget: self.budget.clone(),
            cost,
        })
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.budget.release(self.cost);
    }
}

pub(super) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(test)]
mod optional_cpu_tests {
    use super::*;

    struct Pause;

    impl OptionalCpuRetention for Pause {
        fn detach(&self) -> bool {
            panic!("a slot-only or unrelated request cannot detach this store");
        }
    }

    #[test]
    fn optional_registry_is_lazy_shared_bounded_and_sweeps_dead_handles() {
        let cap = Cost {
            cpu: 4096,
            slots: 1,
            ..Cost::default()
        };
        let global = Budget::new(cap);
        let device = Budget::new(cap);
        let unrelated = Budget::new(cap);
        let first: Arc<dyn OptionalCpuRetention> = Arc::new(Pause);
        assert_eq!(global.used(), Cost::default());
        for budget in [&global, &device] {
            assert!(budget.register_optional_cpu(&first));
            assert!(budget.register_optional_cpu(&first));
            assert_eq!(budget.used().cpu, OPTIONAL_CPU_REGISTRY_BYTES);
        }
        let mut others: Vec<Arc<dyn OptionalCpuRetention>> = (0..OPTIONAL_CPU_STORES)
            .map(|_| Arc::new(Pause) as Arc<dyn OptionalCpuRetention>)
            .collect();
        for item in &others[..OPTIONAL_CPU_STORES - 1] {
            assert!(device.register_optional_cpu(item));
        }
        assert!(!device.register_optional_cpu(others.last().unwrap()));
        assert!(global.register_optional_cpu(others.last().unwrap()));
        global.unregister_optional_cpu(others.last().unwrap().as_ref());
        assert_eq!(global.used().cpu, OPTIONAL_CPU_REGISTRY_BYTES);
        let slots = device
            .reserve(Cost {
                slots: 1,
                ..Cost::default()
            })
            .unwrap();
        assert!(!device.reclaim_optional_cpu(Cost {
            cpu: cap.cpu,
            slots: 1,
            ..Cost::default()
        }));
        assert!(!device.reclaim_optional_cpu(Cost {
            slots: 1,
            ..Cost::default()
        }));
        assert!(!unrelated.reclaim_optional_cpu(cap));
        drop(slots);

        drop(others.remove(0));
        assert!(device.register_optional_cpu(others.last().unwrap()));
        for item in others {
            device.unregister_optional_cpu(item.as_ref());
        }
        device.unregister_optional_cpu(first.as_ref());
        global.unregister_optional_cpu(first.as_ref());
        assert_eq!(global.used(), Cost::default());
        assert_eq!(device.used(), Cost::default());
        assert_eq!(unrelated.used(), Cost::default());
    }
}
