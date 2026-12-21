//! Coherent profile snapshots without blocking either side of the scene inbox.

use std::sync::{
    Mutex,
    atomic::{AtomicU64, Ordering},
};

use engine_render::RenderDiagnostics;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ProfileUpdate {
    pub(crate) covered: u64,
    pub(crate) epoch: u64,
    pub(crate) report: RenderDiagnostics,
}

#[derive(Debug, Default)]
pub(crate) struct ProfileChannel {
    min_covered: AtomicU64,
    epoch: AtomicU64,
    report: Mutex<Option<ProfileUpdate>>,
}

impl ProfileChannel {
    pub(super) fn requested(&self, covered: u64) {
        self.min_covered.store(covered, Ordering::Release);
    }

    #[cfg(target_vendor = "apple")]
    pub(crate) fn invalidate(&self) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
    }

    #[cfg(target_vendor = "apple")]
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    #[cfg(target_vendor = "apple")]
    pub(crate) fn publish(&self, update: ProfileUpdate) -> bool {
        if let Ok(mut report) = self.report.try_lock() {
            *report = Some(update);
            true
        } else {
            false
        }
    }

    pub(super) fn read(&self, revision: u64) -> Option<RenderDiagnostics> {
        let update = (*self.report.try_lock().ok()?)?;
        (update.report.requested_revision == revision
            && update.covered >= self.min_covered.load(Ordering::Acquire)
            && update.epoch == self.epoch.load(Ordering::Acquire))
        .then_some(update.report)
    }
}
