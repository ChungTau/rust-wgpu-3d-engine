//! Checked, shared accounting for the lifetimes of streamed resources.

use std::fmt;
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

#[derive(Debug)]
struct Ledger {
    cap: Cost,
    state: Mutex<LedgerState>,
}

#[derive(Debug, Default)]
struct LedgerState {
    used: Cost,
    peak: Cost,
    listeners: Vec<Weak<Signal>>,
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
        state.listeners.retain(|listener| {
            if let Some(listener) = listener.upgrade() {
                listener.notify();
                true
            } else {
                false
            }
        });
    }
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
