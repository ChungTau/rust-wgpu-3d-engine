//! The admission gate itself: [`Gate`], which the UI thread opens and closes and the render
//! thread enters, and [`Section`], the RAII witness of an admitted section.
use std::sync::atomic::{AtomicU64, Ordering};

use super::closing::Record;
use super::word::{EPOCH, IN_SECTION, OPEN};
use super::{CloseReason, Closing, Word};
use crate::time::Nanos;

/// The admission gate: one atomic word and the record of the last close.
pub struct Gate {
    word: AtomicU64,
    record: Record,
}

impl Default for Gate {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for Gate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gate").field("word", &self.word()).finish()
    }
}

impl Gate {
    /// Closed, never opened.
    pub const fn new() -> Self {
        Self {
            word: AtomicU64::new(0),
            record: Record::new(),
        }
    }

    /// The word now. Any thread.
    pub fn word(&self) -> Word {
        Word(self.word.load(Ordering::Acquire))
    }

    /// UI thread, as the very first effect of every event that must stop GPU submission. Returns
    /// the word as it was just before.
    ///
    /// The first operation is one `fetch_and` that clears `OPEN`, and nothing before it can panic:
    /// from the moment it returns no new section is admitted, whatever happens later in this call
    /// or in the caller. Only then is `now` read and the closing record written; if that panics,
    /// the gate stays closed and the record stays unready, so the render thread never acknowledges
    /// the epoch and it is never opened again.
    ///
    /// Closing an epoch that is already closed changes nothing but the first background entry.
    pub fn close(&self, reason: CloseReason, now: impl FnOnce() -> Nanos) -> Word {
        let before = self.clear();
        let epoch = before.epoch();
        let was_open = before.is_open();
        // Only the record of this epoch takes a background entry: one of an earlier epoch would
        // say the wrong thing, and an unready one (a close that panicked) is never read.
        let entry = reason == CloseReason::Background
            && epoch > 0
            && (was_open || self.record.ready.load(Ordering::Relaxed) == epoch);
        if !was_open && !entry {
            return before;
        }
        let at = now().stamp();
        if was_open {
            self.record.fill(reason, at);
        }
        if entry {
            self.record.background_at.store_first(at);
        }
        if was_open {
            self.record.make_ready(epoch);
        }
        before
    }

    fn clear(&self) -> Word {
        // AcqRel: the acquire half orders everything the render thread did in a section that
        // ended before this; the release half publishes the close to its next `admit`.
        Word(self.word.fetch_and(!OPEN, Ordering::AcqRel))
    }

    /// UI thread, once every condition of [`may_open`](crate::barrier::may_open) holds. Returns
    /// the new epoch, or `None` if the gate is open already.
    pub fn open(&self) -> Option<u64> {
        // Only this thread sets OPEN, so it cannot be set between the check and the add. The add
        // cannot carry into the epoch bits: OPEN is clear, and IN_SECTION is not touched.
        if self.word().is_open() {
            return None;
        }
        let before = Word(self.word.fetch_add(EPOCH | OPEN, Ordering::AcqRel));
        Some(before.epoch() + 1)
    }

    /// Render thread, as the last step before a call that may commit GPU work.
    ///
    /// Succeeds only if the gate is open in `epoch` and no section runs, and then marks the
    /// section in the same atomic step. Ordered before the close of the epoch, which then sees
    /// the section, or after it, and refused. The section ends when the returned guard is
    /// dropped, also during a panic.
    pub fn admit(&self, epoch: u64) -> Option<Section<'_>> {
        let open = epoch.checked_mul(EPOCH)? | OPEN;
        let entered = open | IN_SECTION;
        self.word
            .compare_exchange(open, entered, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| Section { gate: self, epoch })
    }

    fn leave(&self) {
        // Release: everything the section did is ordered before a close that sees it ended.
        self.word.fetch_and(!IN_SECTION, Ordering::AcqRel);
    }

    /// Render thread. The record of the close of `epoch`: `None` until the UI thread has finished
    /// writing it, and once it has begun writing that of a later epoch.
    pub fn closing(&self, epoch: u64) -> Option<Closing> {
        self.record.read(epoch)
    }
}

/// An admitted section: the witness that commit-capable calls may be made now.
///
/// While it exists the word has `IN_SECTION` set; dropping it clears that, also during a panic.
#[derive(Debug)]
#[must_use = "a section ends as soon as it is dropped"]
pub struct Section<'a> {
    gate: &'a Gate,
    epoch: u64,
}

impl Section<'_> {
    /// The epoch the section was admitted in.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
}

impl Drop for Section<'_> {
    fn drop(&mut self) {
        self.gate.leave();
    }
}

#[cfg(test)]
#[path = "admission_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "model_tests.rs"]
mod model;
