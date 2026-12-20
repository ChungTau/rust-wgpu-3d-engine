//! The admitted stream receipt and its trusted Metal ledger handoff.
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::{self, Thread};

use engine_render::StreamFrameReceipt;
use engine_render::streaming::session::{
    CompletionSource, CompletionToken, OwnerId, Retirement, SessionError, SubmittedFrame,
};
use engine_render::visibility::FrameObserver;

use crate::ledger::{Ledger, Present, SectionId, Swept};
use crate::render::PaintService;
use crate::time::Nanos;

thread_local! {
    // Only the real backend establishes this context. A painter driven directly by an
    // application cannot accidentally point its worker notification at the UI thread.
    static SERVICE_CONTEXT: Cell<Option<(bool, bool)>> = const { Cell::new(None) };
}

pub(crate) fn service_painter(drawable: bool, service: impl FnOnce() -> bool) -> PaintService {
    struct Restore(Option<(bool, bool)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SERVICE_CONTEXT.set(self.0);
        }
    }

    let restore = Restore(SERVICE_CONTEXT.replace(Some((drawable, false))));
    let more = service();
    let changed = SERVICE_CONTEXT.get().is_some_and(|(_, changed)| changed);
    drop(restore);
    if changed {
        note_change();
    }
    PaintService { more, changed }
}

pub(crate) fn register_waker(waker: &OnceLock<Thread>) {
    if SERVICE_CONTEXT.get().is_some() {
        waker.get_or_init(thread::current);
    }
}

pub(crate) fn note_change() {
    if let Some((drawable, _)) = SERVICE_CONTEXT.get() {
        SERVICE_CONTEXT.set(Some((drawable, true)));
    }
}

/// Whether the real host can currently draw this painter, when inside its CPU service.
pub(crate) fn service_drawable() -> Option<bool> {
    SERVICE_CONTEXT.get().map(|(drawable, _)| drawable)
}

#[derive(Default)]
enum Publication {
    #[default]
    Empty,
    Reserved,
    Submitted(SubmittedFrame),
}

/// One CPU-only result per painter. The painter services this before encoding another frame.
/// Reserving it before flushing prevents a successfully submitted frame from losing publication.
#[derive(Clone, Default)]
pub(crate) struct StreamPublication(Arc<Mutex<Publication>>);

impl StreamPublication {
    fn lock(&self) -> MutexGuard<'_, Publication> {
        // Both sides live on the render thread. The worker owns only its wake token.
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn reserve(&self) -> Result<PublishClaim, SessionError> {
        let mut state = self.lock();
        if !matches!(*state, Publication::Empty) {
            return Err(SessionError::FrameState);
        }
        *state = Publication::Reserved;
        Ok(PublishClaim(Some(self.clone())))
    }

    pub(crate) fn take(&self) -> Option<SubmittedFrame> {
        let mut state = self.lock();
        if matches!(*state, Publication::Submitted(_))
            && let Publication::Submitted(frame) = std::mem::take(&mut *state)
        {
            return Some(frame);
        }
        None
    }
}

pub(crate) struct PublishClaim(Option<StreamPublication>);

impl PublishClaim {
    fn send(mut self, frame: SubmittedFrame) {
        let publication = self.0.take().expect("claim has its publication slot");
        *publication.lock() = Publication::Submitted(frame);
    }
}

impl Drop for PublishClaim {
    fn drop(&mut self) {
        if let Some(publication) = &self.0 {
            *publication.lock() = Publication::Empty;
        }
    }
}

/// CPU ownership transferred through the section's sink before the first physical write.
pub(crate) struct StreamUpload {
    pub(crate) receipt: StreamFrameReceipt,
    pub(crate) retirement: Retirement,
    pub(crate) publish: PublishClaim,
    pub(crate) timing: Option<FrameObserver>,
}

#[derive(Default)]
pub(crate) struct FrameStreamUploads {
    streams: RefCell<Vec<StreamUpload>>,
    refused: Cell<bool>,
    timed: Cell<bool>,
    submitted_at: Cell<Option<Nanos>>,
}

impl FrameStreamUploads {
    pub(crate) fn admit(&self, mut stream: StreamUpload) -> Result<(), SessionError> {
        stream.receipt.mark_flushed()?;
        self.timed.set(self.timed.get() || stream.timing.is_some());
        self.streams.borrow_mut().push(stream);
        Ok(())
    }

    pub(crate) fn note_submission(&self) {
        if self.timed.get() {
            self.submitted_at.set(Some(crate::sys::now()));
        }
    }

    pub(crate) fn refuse(&self) {
        self.refused.set(true);
    }

    pub(crate) fn refused(&self) -> bool {
        self.refused.get()
    }
}

/// Administrative ownership stays with the host, even when it drops a painter or parks a device.
#[derive(Default)]
pub(crate) struct StreamRetirements {
    running: Vec<(CompletionToken, Retirement, Option<FrameObserver>)>,
    quarantined: BTreeMap<OwnerId, Retirement>,
}

impl StreamRetirements {
    pub(crate) fn section_ended(
        &mut self,
        uploads: &mut FrameStreamUploads,
        swept: Swept,
        submitted: bool,
        present: Present,
        ledger: &impl Ledger,
    ) {
        uploads.refused.set(false);
        uploads.timed.set(false);
        let submitted_at = uploads.submitted_at.take();
        let streams = uploads.streams.get_mut();
        if streams.is_empty() {
            return;
        }
        // A native submit and an observed non-present buffer are both necessary. A present
        // buffer alone cannot establish that the stream upload and draw were ever submitted.
        let observed =
            submitted && swept.committed > swept.presents_seen && ledger.missing().is_none();
        for mut stream in streams.drain(..) {
            let token = stream
                .receipt
                .id()
                .completion(CompletionSource::WGPU, swept.section.0);
            if observed && let Ok(frame) = stream.receipt.mark_submitted(&[token]) {
                if let (Some(timing), Some(nanos)) = (&stream.timing, submitted_at) {
                    timing.observe_submission(&frame, nanos.0);
                }
                self.running.push((token, stream.retirement, stream.timing));
                if present == Present::Ok {
                    // The painter publishes on its next bounded CPU pass. Retirement
                    // proceeds independently if it is removed before that pass.
                    stream.publish.send(frame);
                }
                continue;
            }
            stream.receipt.quarantine();
            self.quarantine(stream.retirement);
        }
    }

    pub(crate) fn section_finished(
        &mut self,
        section: SectionId,
        completed: Nanos,
        ledger: &impl Ledger,
    ) {
        let mut index = 0;
        while index < self.running.len() {
            if self.running[index].0.value != section.0 {
                index += 1;
                continue;
            }
            let (token, retirement, timing) = self.running.swap_remove(index);
            if ledger.missing().is_some() || !retirement.complete(token) {
                self.quarantine(retirement);
            } else if let Some(timing) = timing {
                timing.observe_completion(completed.0);
            }
        }
    }

    fn quarantine(&mut self, retirement: Retirement) {
        self.quarantined.insert(retirement.owner(), retirement);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserving_a_publication_slot_refuses_an_overlap_until_the_owner_releases_it() {
        let publication = StreamPublication::default();
        let claim = publication.reserve().unwrap();
        assert!(matches!(
            publication.reserve(),
            Err(SessionError::FrameState)
        ));
        assert!(publication.take().is_none());
        drop(claim);
        assert!(publication.reserve().is_ok());
    }

    #[test]
    fn missing_ledger_evidence_keeps_a_detached_sessions_charge() {
        use crate::ledger::{MissingReason, fake::Fake};
        use engine_render::streaming::session::{SessionLimits, StreamSession};
        use engine_render::streaming::{Budget, Cost, StreamHub, StreamLimits};

        let cap = Cost {
            cpu: 32 << 20,
            staging: 1024,
            gpu: 1024,
            slots: 128,
        };
        let hub = StreamHub::new(Budget::new(cap), StreamLimits::default()).unwrap();
        let budget = Budget::new(cap);
        let mut session = StreamSession::new(
            hub.subscribe(Arc::new(|| {})).unwrap(),
            budget.clone(),
            SessionLimits::default(),
        )
        .unwrap();
        session.activate_device(1).unwrap();
        let retirement = session.attach_host().unwrap();
        let mut receipt = session.begin_frame(1).unwrap().seal().unwrap();
        receipt.mark_flushed().unwrap();
        let token = receipt.id().completion(CompletionSource::WGPU, 19);
        drop(receipt.mark_submitted(&[token]).unwrap());
        let mut host = StreamRetirements::default();
        host.running.push((token, retirement, None));
        drop(receipt);
        drop(session);
        let mut observer = Fake::default();
        host.section_finished(SectionId(18), Nanos(0), &observer);
        assert_eq!(host.running.len(), 1);
        assert_eq!(budget.used().slots, 1);
        observer.missing = Some(MissingReason::Unseen);
        host.section_finished(SectionId(19), Nanos(0), &observer);
        assert!(host.running.is_empty());
        assert_eq!(budget.used().slots, 1);
        assert_eq!(host.quarantined.len(), 1);
        host.section_finished(SectionId(19), Nanos(0), &observer);
        assert_eq!(budget.used().slots, 1);
        // This fixture never creates a physical device or submits work.
        assert_eq!(host.quarantined[&token.frame.owner].retire_device(1), 1);
        assert_eq!(budget.used().slots, 0);
    }

    #[test]
    fn the_trusted_service_context_restores_its_outer_state_and_unwinds() {
        let outer = service_painter(true, || {
            assert_eq!(service_drawable(), Some(true));
            let before = OnceLock::new();
            register_waker(&before);
            assert!(before.get().is_some());
            let inner = service_painter(false, || {
                assert_eq!(service_drawable(), Some(false));
                note_change();
                true
            });
            assert!(inner.more && inner.changed);
            assert_eq!(service_drawable(), Some(true));
            false
        });
        assert!(!outer.more && outer.changed);
        let caught = std::panic::catch_unwind(|| service_painter(true, || panic!("test unwind")));
        assert!(caught.is_err());
        let outside = OnceLock::new();
        register_waker(&outside);
        assert!(outside.get().is_none());
        assert_eq!(service_drawable(), None);
    }
}
