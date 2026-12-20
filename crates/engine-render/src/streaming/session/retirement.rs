use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use crate::streaming::{Budget, budget::lock};

use super::receipts::Timeline;
use super::{CompletionToken, OwnerId, SessionError};

/// Count of archived renderer owners and outstanding frames after authority loss.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct OrphanedRetirementStats {
    /// Owners that have pending or unproven GPU work without a normal retirement authority.
    pub owners: usize,
    /// Receipts still holding their original frame slots.
    pub frames: usize,
}

struct Domain {
    global: Budget,
    timelines: Mutex<BTreeMap<OwnerId, Arc<Timeline>>>,
}

/// App-owned recovery authority scoped to the specific attached renderer sessions.
///
/// Keep a clone at the application or device root if it may receive completion or teardown
/// evidence after the regular host authority is gone. A domain created with the same Budget is
/// independent and gains no access to other domains. Every archived receipt keeps its original
/// byte and slot charges, bounding the archive by the common ledger.
#[derive(Clone)]
pub struct RetirementDomain(Arc<Domain>);

impl RetirementDomain {
    /// Creates a recovery domain for sessions with the exact consumer-global ledger.
    pub fn new(global: Budget) -> Self {
        Self(Arc::new(Domain {
            global,
            timelines: Mutex::new(BTreeMap::new()),
        }))
    }

    pub(super) fn matches(&self, global: &Budget) -> bool {
        self.0.global.same_ledger(global)
    }

    /// Reports archived work whose ordinary host authority was lost.
    pub fn orphaned_stats(&self) -> OrphanedRetirementStats {
        let timelines = lock(&self.0.timelines);
        OrphanedRetirementStats {
            owners: timelines.len(),
            frames: timelines
                .values()
                .map(|timeline| timeline.pending_count())
                .sum(),
        }
    }

    /// Consumes real late completion evidence for exactly one archived frame and observer.
    ///
    /// Returns true when the completed token finishes the whole frame. Normal active work is
    /// accessible through its own host's [`Retirement`] authority.
    pub fn complete_orphaned(&self, token: CompletionToken) -> bool {
        let Some(timeline) = self.timeline(token.frame.owner) else {
            return false;
        };
        let completed = timeline.complete(token);
        self.remove_if_recovered(&timeline);
        completed
    }

    /// Retires archived work for an owner and generation proven quiescent by the real backend.
    ///
    /// The application must have affirmative device teardown or quiescence evidence.
    /// CPU-owned recording and deferred receipts stay with their holders.
    pub fn retire_orphaned_device(&self, owner: OwnerId, generation: u64) -> usize {
        let Some(timeline) = self.timeline(owner) else {
            return 0;
        };
        let retired = timeline.retire_device(generation);
        self.remove_if_recovered(&timeline);
        retired
    }

    fn archive(&self, timeline: &Arc<Timeline>) {
        let mut timelines = lock(&self.0.timelines);
        if timeline.orphan(self.clone()) {
            timelines.insert(timeline.owner, timeline.clone());
        }
    }

    fn timeline(&self, owner: OwnerId) -> Option<Arc<Timeline>> {
        lock(&self.0.timelines).get(&owner).cloned()
    }

    fn remove_if_recovered(&self, timeline: &Timeline) {
        let mut timelines = lock(&self.0.timelines);
        if timeline.pending_count() == 0 {
            let removed = timelines.remove(&timeline.owner);
            drop(timelines);
            if removed.is_some() {
                timeline.clear_orphan_anchor();
            }
        }
    }
}

struct Authority {
    timeline: Arc<Timeline>,
    recovery: RetirementDomain,
}

impl Drop for Authority {
    fn drop(&mut self) {
        self.recovery.archive(&self.timeline);
    }
}

/// Completion authority delivered only to the attaching host.
///
/// Retain this independently of the painter or renderer, and keep each clone within trusted
/// backend state. Only actual backend evidence authorizes completion or device teardown.
#[derive(Clone)]
pub struct Retirement(Arc<Authority>);

impl Retirement {
    pub(super) fn new(
        timeline: Arc<Timeline>,
        recovery: RetirementDomain,
    ) -> Result<Self, SessionError> {
        timeline.attach_host()?;
        Ok(Self(Arc::new(Authority { timeline, recovery })))
    }

    /// Renderer owner that this capability can retire.
    pub fn owner(&self) -> OwnerId {
        self.0.timeline.owner
    }

    /// Gets the trusted application-root recovery capability for this attachment.
    ///
    /// The recovery domain can retire archived work after the final clone of this ordinary
    /// authority is gone. Retain it through the last possible backend observation.
    pub fn recovery_domain(&self) -> RetirementDomain {
        self.0.recovery.clone()
    }

    /// Indicates whether the host still tracks relevant work for this renderer.
    pub fn has_pending_work(&self) -> bool {
        self.0.timeline.pending_count() != 0
    }

    /// Whether a registered submission in any device generation is awaiting completion.
    pub fn has_in_flight(&self) -> bool {
        self.0.timeline.has_in_flight()
    }

    /// Whether the host should pump completion for a specific device generation.
    pub(crate) fn has_in_flight_for(&self, generation: u64) -> bool {
        self.0.timeline.has_in_flight_for(generation)
    }

    /// Creates a weak backend callback for confirmed teardown of this device generation.
    ///
    /// The host invokes it only after the backend confirms quiescence. A callback registered
    /// with the device keeps neither the host authority nor the retained device work alive.
    pub(crate) fn device_teardown_observer(
        &self,
        generation: u64,
    ) -> impl FnOnce() + Send + 'static + use<> {
        let timeline = Arc::downgrade(&self.0.timeline);
        let recovery = Arc::downgrade(&self.0.recovery.0);
        move || {
            let Some(timeline) = timeline.upgrade() else {
                return;
            };
            timeline.retire_device(generation);
            if let Some(recovery) = recovery.upgrade() {
                // Archive registration holds this same domain lock while it observes the
                // timeline and inserts it. A racing insertion is therefore either cleared
                // here or observes the retired timeline and never becomes necessary.
                RetirementDomain(recovery).remove_if_recovered(&timeline);
            }
        }
    }

    /// Applies actual completion evidence for exactly one observer token.
    ///
    /// Returns true only when the exact frame's final outstanding token retired. A partial,
    /// stale, duplicated or mismatched completion returns false.
    pub fn complete(&self, token: CompletionToken) -> bool {
        self.0.timeline.complete(token)
    }

    /// Retires a generation positively known to be quiescent or destroyed by the real backend.
    ///
    /// Timeout, reset, suspension and unknown submission results are not teardown evidence.
    /// This operation disables future recording against that same active generation.
    /// The return value counts frames that may have reached the device. CPU-owned frames
    /// and their charges remain until their holders discard or drop them.
    pub fn retire_device(&self, generation: u64) -> usize {
        self.0.timeline.retire_device(generation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streaming::session::{
        CompletionSource, ExecutionLane, Phase, Receipt, ResourceDescriptor, ResourceRange,
        SessionLimits, StreamSession, Usage,
    };
    use crate::streaming::{Cost, Key, ResourceKey, SourceId, StreamHub, StreamLimits};

    fn budgets() -> (Budget, Budget) {
        let limits = Cost {
            cpu: 16 << 20,
            staging: 128,
            gpu: 64,
            slots: 64,
        };
        (Budget::new(limits), Budget::new(limits))
    }

    fn flushed(session: &mut StreamSession, generation: u64) -> Receipt {
        let key = ResourceKey {
            source: SourceId {
                namespace: 1,
                version: 1,
            },
            key: Key {
                asset: 1,
                revision: 1,
                variant: 0,
                kind: 1,
                part: 0,
            },
        };
        let mut frame = session.begin_frame(generation).unwrap();
        let upload = frame
            .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
            .unwrap();
        let pending = session
            .reserve_resource(
                key,
                1,
                generation,
                ResourceDescriptor::buffer(16, Usage::COPY_DST),
                32,
            )
            .unwrap();
        frame
            .stage_resource(
                upload,
                pending,
                (),
                ResourceRange::Buffer {
                    offset: 0,
                    size: 16,
                },
            )
            .unwrap();
        let mut receipt = frame.seal().unwrap();
        receipt.mark_flushed().unwrap();
        receipt
    }

    fn quarantined(session: &mut StreamSession, generation: u64) {
        flushed(session, generation).quarantine();
    }

    fn session(hub: &StreamHub, device: &Budget) -> (StreamSession, Retirement) {
        let consumer = hub.subscribe(Arc::new(|| {})).unwrap();
        let mut session =
            StreamSession::new(consumer, device.clone(), SessionLimits::default()).unwrap();
        let retirement = session.attach_host().unwrap();
        session.activate_device(1).unwrap();
        (session, retirement)
    }

    #[test]
    fn weak_observer_reclaims_an_archive_after_ordinary_authority_is_gone() {
        let (global, device) = budgets();
        let hub = StreamHub::new(global, StreamLimits::default()).unwrap();
        let (mut session, authority) = session(&hub, &device);
        let recovery = authority.recovery_domain();
        quarantined(&mut session, 1);

        let timeline_holders = Arc::strong_count(&authority.0.timeline);
        let recovery_holders = Arc::strong_count(&recovery.0);
        let observer = authority.device_teardown_observer(1);
        assert_eq!(Arc::strong_count(&authority.0.timeline), timeline_holders);
        assert_eq!(Arc::strong_count(&recovery.0), recovery_holders);
        drop(session);
        drop(authority);
        assert_eq!(recovery.orphaned_stats().frames, 1);
        assert_eq!(device.used().gpu, 16);
        assert_eq!(device.used().staging, 32);

        observer();
        assert_eq!(
            recovery.orphaned_stats(),
            OrphanedRetirementStats::default()
        );
        assert_eq!(device.used(), Cost::default());
    }

    #[test]
    fn old_device_observer_preserves_new_generation_work() {
        let (global, device) = budgets();
        let hub = StreamHub::new(global, StreamLimits::default()).unwrap();
        let (mut session, authority) = session(&hub, &device);
        let root = authority.recovery_domain();
        quarantined(&mut session, 1);
        let observer = authority.device_teardown_observer(1);

        let (_, replacement) = budgets();
        session.replace_device(2, replacement.clone()).unwrap();
        quarantined(&mut session, 2);
        observer();
        assert_eq!(session.device_generation(), Some(2));
        assert_eq!(device.used(), Cost::default());
        assert_eq!(replacement.used().gpu, 16);
        assert!(authority.has_pending_work());
        assert_eq!(authority.retire_device(2), 1);
        drop(authority);
        assert_eq!(root.orphaned_stats(), OrphanedRetirementStats::default());
        assert_eq!(replacement.used(), Cost::default());
    }

    #[test]
    fn polling_is_scoped_to_submitted_work_on_the_requested_device() {
        let (global, device) = budgets();
        let hub = StreamHub::new(global, StreamLimits::default()).unwrap();
        let (mut session, authority) = session(&hub, &device);

        let mut old = flushed(&mut session, 1);
        assert!(!authority.has_in_flight_for(1));
        let old_token = old.id().completion(CompletionSource::WGPU, 1);
        let _old_submitted = old.mark_submitted(&[old_token]).unwrap();

        let (_, replacement) = budgets();
        session.replace_device(2, replacement.clone()).unwrap();
        assert!(authority.has_in_flight());
        assert!(authority.has_in_flight_for(1));
        assert!(!authority.has_in_flight_for(2));
        assert_eq!(device.used().gpu, 16);
        assert_eq!(device.used().staging, 32);

        quarantined(&mut session, 2);
        assert!(!authority.has_in_flight_for(2));
        let mut new = flushed(&mut session, 2);
        let new_token = new.id().completion(CompletionSource::WGPU, 1);
        let _new_submitted = new.mark_submitted(&[new_token]).unwrap();
        assert!(authority.has_in_flight_for(2));
        assert!(authority.complete(new_token));
        assert!(!authority.has_in_flight_for(2));
        assert!(authority.has_in_flight_for(1));
        assert_eq!(replacement.used().gpu, 16);

        assert!(authority.complete(old_token));
        assert!(!authority.has_in_flight());
        assert!(authority.has_pending_work());
        assert_eq!(device.used(), Cost::default());
        assert_eq!(authority.retire_device(2), 1);
        assert_eq!(replacement.used(), Cost::default());
    }

    #[test]
    fn confirmed_teardown_racing_authority_drop_cannot_leave_an_empty_archive() {
        let (global, device) = budgets();
        let hub = StreamHub::new(global, StreamLimits::default()).unwrap();
        for _ in 0..24 {
            let (mut session, authority) = session(&hub, &device);
            let recovery = authority.recovery_domain();
            let observer = authority.device_teardown_observer(1);
            quarantined(&mut session, 1);
            drop(session);

            let starting = std::sync::Barrier::new(2);
            std::thread::scope(|scope| {
                let start = &starting;
                scope.spawn(move || {
                    start.wait();
                    observer();
                });
                starting.wait();
                drop(authority);
            });
            assert_eq!(
                recovery.orphaned_stats(),
                OrphanedRetirementStats::default()
            );
            assert_eq!(device.used(), Cost::default());
        }
    }
}
