#![cfg(test)]

use std::cell::RefCell;

use super::{AuditScope, Family, Fixture, Report, Rig, WAIT, camera, exact, near_reference};
use crate::streaming::cluster::{
    ClusterFeedback, ClusterMode, ClusterOptions, DispatchOrigin, FeedbackId,
};

#[derive(Clone, Copy, Debug)]
enum Fault {
    InvalidHeader,
    MappedDataUnavailable,
}

struct Injection {
    fault: Fault,
    injections: Vec<FeedbackId>,
}

thread_local! { static INJECTION: RefCell<Option<Injection>> = const { RefCell::new(None) }; }

struct FaultScope;

impl FaultScope {
    fn enter(fault: Fault) -> Self {
        assert!(
            INJECTION
                .replace(Some(Injection {
                    fault,
                    injections: Vec::new()
                }))
                .is_none()
        );
        Self
    }

    fn injected(&self) -> Vec<FeedbackId> {
        INJECTION.with_borrow(|injection| injection.as_ref().unwrap().injections.clone())
    }
}

impl Drop for FaultScope {
    fn drop(&mut self) {
        INJECTION.take();
    }
}

pub(super) fn after_raw_report(id: FeedbackId, mut words: Box<[u32]>) -> Option<Box<[u32]>> {
    INJECTION.with_borrow_mut(|injection| {
        if let Some(injection) = injection {
            injection.injections.push(id);
            match injection.fault {
                Fault::InvalidHeader => words[3] = 1,
                Fault::MappedDataUnavailable => return None,
            }
        }
        Some(words)
    })
}

fn mode(feedback: ClusterFeedback) -> ClusterOptions {
    ClusterOptions::new(ClusterMode::Indirect).with_feedback(feedback)
}

fn wait_native_mapping(rig: &Rig) {
    rig.engine
        .device()
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(WAIT),
        })
        .unwrap();
}

#[test]
fn genuine_report_faults_do_not_dispatch_and_cpu_recovers_in_a_fresh_session() {
    let fixture = Fixture::new(Family::Texture);
    let Some(tail) = near_reference(&fixture, false) else {
        return;
    };
    let fine = near_reference(&fixture, true).unwrap();
    assert_ne!(tail.pixels, fine.pixels);

    for fault in [Fault::InvalidHeader, Fault::MappedDataUnavailable] {
        let mut rig = Rig::new(&fixture).unwrap();
        let audit = AuditScope::new(fixture.key, false);
        let injection = FaultScope::enter(fault);
        rig.engine
            .set_cluster_options(mode(ClusterFeedback::Desktop))
            .unwrap();
        rig.engine.scene_mut().set_camera(camera(2.5));
        rig.draw();
        wait_native_mapping(&rig);
        rig.until("genuine report then injected fault", |_| {
            audit.reports().iter().any(Report::bit_set)
        });
        rig.idle();

        let reports = audit.reports();
        let report = reports.iter().find(|report| report.bit_set()).unwrap();
        assert_eq!(report.words[3], 0, "the original Metal header is intact");
        assert!(injection.injected().contains(&report.id));
        let counts = rig.engine.cluster_stats().unwrap().feedback;
        match fault {
            Fault::InvalidHeader => assert!(counts.overflow > 0 && counts.failed == 0),
            Fault::MappedDataUnavailable => assert!(counts.failed > 0 && counts.overflow == 0),
        }
        assert_eq!(
            (counts.matching_reads, counts.delivered, counts.published),
            (0, 0, 0)
        );
        assert!(audit.dispatches().is_empty());
        assert_eq!(rig.reads.reads(), 0);
        rig.assert_locked(&fixture);
        exact(&rig.image(), &tail);
        println!(
            "fault_control\tfault={fault:?}\tframe={:?}\twords={:?}\tcounts={counts:?}\treads=0",
            report.id.frame, report.words
        );
        rig.finish();
    }

    let mut cpu = Rig::with_cpu_lock(&fixture, false).unwrap();
    let audit = AuditScope::new(fixture.key, false);
    cpu.engine
        .set_cluster_options(mode(ClusterFeedback::Cpu))
        .unwrap();
    cpu.engine.scene_mut().set_camera(camera(2.5));
    cpu.until("CPU fallback publishes the same fine mip", |rig| {
        rig.fine_resident(&fixture)
    });
    cpu.draw();
    exact(&cpu.image(), &fine);
    assert_eq!(cpu.reads.reads(), 1);
    assert!(audit.reports().is_empty());
    let requests = audit.dispatches();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].origin, DispatchOrigin::Cpu);
    println!(
        "fault_recovery\tmode=Cpu\trequest={:?}\trange={:?}\treads=1",
        requests[0].request, fixture.range
    );
    cpu.finish();
}

#[derive(Default)]
struct Retention {
    hold: bool,
    held_ready: Vec<FeedbackId>,
    rejected: Vec<FeedbackId>,
}

thread_local! { static RETENTION: RefCell<Option<Retention>> = const { RefCell::new(None) }; }

struct MapHold;

impl MapHold {
    fn enter() -> Self {
        assert!(
            RETENTION
                .replace(Some(Retention {
                    hold: true,
                    ..Retention::default()
                }))
                .is_none()
        );
        Self
    }

    fn release(&self) {
        RETENTION.with_borrow_mut(|state| state.as_mut().unwrap().hold = false);
    }

    fn saw_ready(&self) -> bool {
        RETENTION.with_borrow(|state| !state.as_ref().unwrap().held_ready.is_empty())
    }

    fn rejected(&self) -> Vec<FeedbackId> {
        RETENTION.with_borrow(|state| state.as_ref().unwrap().rejected.clone())
    }
}

impl Drop for MapHold {
    fn drop(&mut self) {
        RETENTION.take();
    }
}

pub(in crate::engine::cluster) fn hold_mapping(id: FeedbackId) -> bool {
    RETENTION.with_borrow_mut(|state| {
        if let Some(state) = state
            && state.hold
        {
            if !state.held_ready.contains(&id) {
                state.held_ready.push(id);
            }
            true
        } else {
            false
        }
    })
}

pub(in crate::engine::cluster) fn rejected_report(id: FeedbackId) {
    RETENTION.with_borrow_mut(|state| {
        if let Some(state) = state {
            state.rejected.push(id);
        }
    });
}

#[test]
fn live_ring_saturates_and_retired_maps_cannot_cross_a_view_change_or_pause() {
    use crate::streaming::cluster::ClusterReason;
    let fixture = Fixture::new(Family::Texture);
    for pause in [false, true] {
        let Some(mut rig) = Rig::new(&fixture) else {
            return;
        };
        let audit = AuditScope::new(fixture.key, false);
        let hold = MapHold::enter();
        rig.engine
            .set_cluster_options(mode(ClusterFeedback::Desktop))
            .unwrap();
        for height in [2.5, 2.4, 2.3] {
            rig.engine.scene_mut().set_camera(camera(height));
            rig.draw();
            wait_native_mapping(&rig);
        }
        rig.engine.scene_mut().set_camera(camera(2.2));
        rig.draw();
        let busy = rig.engine.cluster_stats().unwrap();
        assert_eq!(busy.effective, ClusterMode::Indirect);
        assert_eq!(busy.feedback_reason, ClusterReason::FeedbackBusy);
        assert_eq!(busy.feedback.copies, 3);
        assert!(busy.feedback.busy > 0 && busy.indirect_calls > 0);
        assert!(hold.saw_ready());
        assert!(audit.reports().is_empty());
        assert!(audit.dispatches().is_empty());
        let latest_frame = busy.frame.unwrap();

        // All sampled frames precede a new accepted view, or are canceled by
        // the real host's hidden-state path before their owner can consume them.
        rig.engine.scene_mut().set_camera(camera(12.0));
        if pause {
            rig.engine.pause();
            rig.engine.service_streaming(8, 1 << 20);
            hold.release();
            rig.engine.resume();
            rig.draw();
            rig.idle();
            let counts = rig.engine.cluster_stats().unwrap().feedback;
            assert_eq!(counts.canceled, 3);
            assert!(audit.reports().iter().all(|report| !report.bit_set()));
            println!(
                "ring_cancel\tprior={latest_frame:?}\taccepted_copies={}\tcanceled={}",
                busy.feedback.copies, counts.canceled
            );
        } else {
            // Publish the far view first, while preserving the delayed slots.
            rig.draw();
            hold.release();
            rig.until("stale real reports drain", |_| hold.rejected().len() == 3);
            let rejected = hold.rejected();
            assert!(rejected.windows(2).all(|ids| ids[0] < ids[1]));
            let reports = audit.reports();
            assert_eq!(reports.len(), 3);
            assert!(
                reports
                    .iter()
                    .all(|report| report.bit_set() && report.id.frame < latest_frame)
            );
            assert_eq!(
                reports.iter().map(|report| report.id).collect::<Vec<_>>(),
                rejected
            );
            println!(
                "ring_stale\tprior={latest_frame:?}\taccepted_copies={}\trejected_ids={rejected:?}",
                busy.feedback.copies
            );
            rig.idle();
        }
        assert!(audit.dispatches().is_empty());
        assert_eq!(rig.reads.reads(), 0);
        assert!(rig.baseline_resident(fixture.family));
        rig.assert_locked(&fixture);
        rig.finish();
    }
}
