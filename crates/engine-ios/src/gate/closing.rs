//! Why and when an epoch was closed: [`CloseReason`], [`Closing`], and the one closing record
//! that the UI thread writes after each close and the render thread reads to acknowledge it.
use std::sync::atomic::{AtomicU64, Ordering, fence};

use crate::time::{AtomicNanos, Nanos};

/// Why the UI thread closed admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum CloseReason {
    /// The app is about to stop being active (for example: an incoming call, the app switcher, a
    /// system overlay, or the first step of locking the device).
    Resign = 1,
    /// The app entered the background. The process may be suspended right after the handler
    /// returns, and GPU work submitted from then on may get the process terminated or its work
    /// errored by the system.
    Background = 2,
    /// The view is leaving its window, or the surface is being torn down, in any app phase.
    Detach = 3,
}

impl CloseReason {
    /// The reason with this numeric value, if any.
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            1 => Some(Self::Resign),
            2 => Some(Self::Background),
            3 => Some(Self::Detach),
            _ => None,
        }
    }

    /// The numeric value, stable across releases.
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// What the UI thread recorded about the close of one epoch, as the render thread reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Closing {
    /// The epoch that was closed.
    pub epoch: u64,
    /// The close that ended it. Later closes of the same epoch do not change it.
    pub reason: CloseReason,
    /// Read just after the word was cleared: an upper bound of the moment admission ended.
    pub closed_at: Nanos,
    /// The first background entry after that close, if one happened while this was readable.
    pub background_at: Option<Nanos>,
}

/// The closing record of the last closed epoch.
///
/// There is one record, written only by the UI thread and read by the render thread with a
/// sequence check (`ready`). This is race-free for one writer and one reader because of the
/// open/close protocol:
///
/// 1. The record of epoch `e` is written only by the close of `e`, after the word was cleared.
/// 2. Epoch `e + 1` is opened only once the render thread closed out `e` (see
///    [`may_open`](crate::barrier::may_open)), and the render thread reads the record of `e` to
///    acknowledge `e` before it can close it out. So the close of `e + 1`, the only write that
///    replaces the record, comes after the last read that the protocol needs.
/// 3. Any read is still checked: `ready` is cleared before the record is rewritten and set to the
///    new epoch after it, and the reader checks it before and after reading, so a reader that is
///    late gets nothing rather than a mixture of two closes (see the tests).
///
/// The only cost against keeping one record per epoch parity is diagnostic: once a later epoch
/// has closed, the background entry of the earlier one can no longer be read. Nothing decides by
/// it.
pub(super) struct Record {
    /// The epoch described, stored last; 0 while being written.
    pub(super) ready: AtomicU64,
    reason: AtomicU64,
    closed_at: AtomicNanos,
    pub(super) background_at: AtomicNanos,
}

impl Record {
    pub(super) const fn new() -> Self {
        Self {
            ready: AtomicU64::new(0),
            reason: AtomicU64::new(0),
            closed_at: AtomicNanos::new(),
            background_at: AtomicNanos::new(),
        }
    }

    /// UI thread. Followed by `make_ready`.
    pub(super) fn fill(&self, reason: CloseReason, closed_at: Nanos) {
        self.ready.store(0, Ordering::Relaxed);
        // A reader that sees any of what follows sees `ready == 0` when it looks again.
        fence(Ordering::Release);
        self.reason
            .store(u64::from(reason.as_u32()), Ordering::Relaxed);
        self.closed_at.store(closed_at);
        self.background_at.store(Nanos::UNSET);
    }

    pub(super) fn make_ready(&self, epoch: u64) {
        self.ready.store(epoch, Ordering::Release);
    }

    /// Render thread. `None` while being written, and once a later epoch's close began.
    pub(super) fn read(&self, epoch: u64) -> Option<Closing> {
        if epoch == 0 || self.ready.load(Ordering::Acquire) != epoch {
            return None;
        }
        let reason = CloseReason::from_u32(self.reason.load(Ordering::Relaxed) as u32);
        let closed_at = self.closed_at.load();
        let background_at = self.background_at.load();
        // Pairs with the release fence in `fill`: if any load above saw a value of a later write,
        // `ready` reads 0 or a later epoch below.
        fence(Ordering::Acquire);
        if self.ready.load(Ordering::Relaxed) != epoch {
            return None;
        }
        Some(Closing {
            epoch,
            reason: reason?,
            closed_at: closed_at?,
            background_at,
        })
    }
}
