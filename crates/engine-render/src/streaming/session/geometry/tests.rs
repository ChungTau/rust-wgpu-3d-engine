#![cfg(test)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

use super::*;
use crate::streaming::session::{
    CompletionSource, CompletionToken, ExecutionLane, FrameUses, PassId, Phase, Receipt,
    ResourceRange, Retirement, SessionLimits, SubmittedFrame,
};
use crate::streaming::{Budget, Key, SourceId, StreamHub, StreamLimits};

const TARGET: GeometryTarget = GeometryTarget {
    scene_id: 2,
    slot: 3,
    generation: 4,
    logical_revision: 5,
    device_generation: 1,
    binding_epoch: 6,
};
const KEY: ResourceKey = ResourceKey {
    source: SourceId {
        namespace: 7,
        version: 8,
    },
    key: Key {
        asset: 9,
        revision: 10,
        variant: 0,
        kind: GEOMETRY_KIND,
        part: 1,
    },
};
const VERTEX_BYTES: u64 = 64;
const STRIDE: u32 = 16;
const INDICES: u32 = 6;
const BYTES: u64 = VERTEX_BYTES + 4 * INDICES as u64;
const CAP: Cost = Cost {
    cpu: 16 << 20,
    gpu: 1024,
    staging: 1024,
    slots: 64,
};

fn intent(part: u32, epoch: u64) -> Arc<GeometryIntent> {
    let mut key = KEY;
    key.key.part = part;
    GeometryIntent::new(TARGET, epoch, key, STRIDE, VERTEX_BYTES, INDICES, false).unwrap()
}

struct Rig {
    _hub: StreamHub,
    session: StreamSession,
    retirement: Retirement,
    global: Budget,
    device: Budget,
    wake: Receiver<()>,
}

fn rig(max_uses: usize, max_frames: usize, device_cap: Cost) -> Rig {
    let global = Budget::new(CAP);
    let device = Budget::new(device_cap);
    let hub = StreamHub::new(global.clone(), StreamLimits::default()).unwrap();
    let (send, wake) = mpsc::channel();
    let consumer = hub
        .subscribe(Arc::new(move || {
            let _ = send.send(());
        }))
        .unwrap();
    let limits = SessionLimits {
        max_uses,
        max_frames,
        ..SessionLimits::default()
    };
    let mut session = StreamSession::new(consumer, device.clone(), limits).unwrap();
    let retirement = session.attach_host().unwrap();
    session.activate_device(TARGET.device_generation).unwrap();
    Rig {
        _hub: hub,
        session,
        retirement,
        global,
        device,
        wake,
    }
}

fn start(session: &mut StreamSession) -> (FrameUses, PassId) {
    let mut frame = session.begin_frame(TARGET.device_generation).unwrap();
    let pass = frame
        .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
        .unwrap();
    (frame, pass)
}

fn prepare(session: &mut StreamSession, intent: &Arc<GeometryIntent>) -> PendingGeometry {
    session.prepare_geometry(intent.clone()).unwrap().unwrap()
}

fn submit(receipt: &mut Receipt) -> (SubmittedFrame, CompletionToken) {
    receipt.mark_flushed().unwrap();
    let token = receipt.id().completion(CompletionSource::WGPU, 1);
    (receipt.mark_submitted(&[token]).unwrap(), token)
}

fn publish(rig: &mut Rig, intent: &Arc<GeometryIntent>) -> (GeometryCandidate, CompletionToken) {
    let (mut frame, pass) = start(&mut rig.session);
    let pending = prepare(&mut rig.session, intent);
    frame.stage_geometry(pass, pending, ()).unwrap();
    let (mut submitted, token) = submit(&mut frame.seal().unwrap());
    let mut candidates = submitted.take_geometry(rig.session.owner()).unwrap();
    assert_eq!(candidates.len(), 1);
    let candidate = candidates.pop().unwrap();
    candidate.finish_publication().unwrap();
    (candidate, token)
}

struct Physical(Arc<AtomicUsize>);

impl Drop for Physical {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn geometry_intent_validates_layout_and_translates_disjoint_ranges() {
    let proposal =
        GeometryIntent::new(TARGET, 1, KEY, STRIDE, VERTEX_BYTES, INDICES, true).unwrap();
    assert_eq!(proposal.target(), TARGET);
    assert_eq!(proposal.epoch(), 1);
    assert_eq!(proposal.key(), KEY);
    assert_eq!(proposal.bytes(), BYTES);
    assert_eq!(
        proposal.descriptor(),
        ResourceDescriptor::buffer(
            BYTES,
            Usage::COPY_DST | Usage::VERTEX | Usage::INDEX | Usage::STORAGE,
        )
    );
    let reads = proposal.reads(1..4, 3..6).unwrap();
    assert_eq!(
        reads,
        [
            ResourceUse::buffer(16, 48, Usage::VERTEX, Access::Read),
            ResourceUse::buffer(76, 12, Usage::INDEX, Access::Read),
        ]
    );
    for (vertices, indices) in [
        (0..0, 0..6),
        (0..4, 2..2),
        (0..5, 0..6),
        (0..4, 0..7),
        (Range { start: 2, end: 1 }, 0..3),
        (0..4, Range { start: 6, end: 3 }),
    ] {
        assert!(matches!(
            proposal.reads(vertices, indices),
            Err(SessionError::InvalidUse)
        ));
    }
    for (stride, bytes, indices) in [(0, 64, 6), (2, 64, 6), (16, 0, 6), (16, 68, 6), (16, 64, 0)] {
        assert!(matches!(
            GeometryIntent::new(TARGET, 1, KEY, stride, bytes, indices, false),
            Err(SessionError::InvalidResource)
        ));
    }
    let mut wrong = KEY;
    for (kind, variant, part) in [(2, 0, 1), (GEOMETRY_KIND, 1, 1), (GEOMETRY_KIND, 0, 0)] {
        (wrong.key.kind, wrong.key.variant, wrong.key.part) = (kind, variant, part);
        assert!(matches!(
            GeometryIntent::new(TARGET, 1, wrong, STRIDE, VERTEX_BYTES, INDICES, false),
            Err(SessionError::InvalidResource)
        ));
    }
    assert!(matches!(
        GeometryIntent::new(TARGET, 0, KEY, STRIDE, VERTEX_BYTES, INDICES, false),
        Err(SessionError::InvalidResource)
    ));
    assert!(matches!(
        GeometryIntent::new(TARGET, 1, KEY, 4, 4 * (u64::from(u32::MAX) + 1), 6, false),
        Err(SessionError::TooLarge)
    ));
    assert_eq!(
        reads[0].range,
        ResourceRange::Buffer {
            offset: 16,
            size: 48
        }
    );
}

#[test]
fn geometry_pending_and_deferred_writes_keep_one_allocation_per_part() {
    let mut rig = rig(6, 2, CAP);
    let first = intent(1, 1);
    let impostor = intent(1, 1);
    let second = intent(2, 1);
    let newer = intent(1, 2);
    let (mut frame, upload) = start(&mut rig.session);
    let pending = prepare(&mut rig.session, &first);
    let witness = pending.proposal_witness();
    let staging = pending.staging_hold();
    assert!(!rig.session.geometry_may_prepare(&impostor));
    assert!(
        rig.session
            .prepare_geometry(impostor.clone())
            .unwrap()
            .is_none()
    );
    let resource_drops = Arc::new(AtomicUsize::new(0));
    let candidate = frame
        .stage_geometry(upload, pending, Physical(resource_drops.clone()))
        .unwrap();
    assert_eq!(rig.device.used().gpu, BYTES);
    assert_eq!(rig.device.used().staging, BYTES);
    assert_eq!(rig.device.used().slots, 2);
    assert!(frame.geometry_candidate(&impostor).is_none());
    assert_eq!(
        frame.geometry_candidate(&first).unwrap().lease().id(),
        candidate.lease().id()
    );
    assert!(rig.session.geometry_may_prepare(&second));
    assert!(rig.session.geometry_may_prepare(&newer));
    let pending = prepare(&mut rig.session, &second);
    let fallback = frame.stage_geometry(upload, pending, ()).unwrap();
    assert_ne!(fallback.lease().id(), candidate.lease().id());
    let draw = frame
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[upload])
        .unwrap();
    assert!(matches!(
        frame.record_geometry(draw, &candidate, 0..4, 0..6, true),
        Err(SessionError::FrameState)
    ));
    let deferred = frame.seal().unwrap().defer().unwrap();
    let mut frame = deferred.reopen().unwrap();
    assert_eq!(frame.deferred_passes().len(), 1);
    let pass = frame.deferred_passes()[0];
    assert!(matches!(
        frame.add_pass(Phase::Draw, ExecutionLane::WGPU, &[upload]),
        Err(SessionError::InvalidUse)
    ));
    assert!(
        frame
            .add_pass(Phase::Draw, ExecutionLane::WGPU, &[pass])
            .is_ok()
    );
    assert_eq!(witness.state(), Some(GeometryProposalState::Recording));
    let (mut proof, token) = submit(&mut frame.seal().unwrap());
    assert!(
        proof
            .take_geometry_draws(rig.session.owner())
            .unwrap()
            .is_empty()
    );
    assert_eq!(witness.state(), Some(GeometryProposalState::Submitted));
    let mut candidates = proof.take_geometry(rig.session.owner()).unwrap();
    assert_eq!(candidates.len(), 2);
    let first_candidate = candidates.remove(0);
    assert!(witness.matches(&first_candidate));
    assert!(!witness.matches(&candidates[0]));
    first_candidate.finish_publication().unwrap();
    assert_eq!(witness.state(), Some(GeometryProposalState::Published));
    assert!(matches!(
        first_candidate.finish_publication(),
        Err(SessionError::FrameState)
    ));
    drop(candidate);
    drop(first_candidate);
    drop(candidates);
    drop(fallback);
    assert_eq!(resource_drops.load(Ordering::Relaxed), 0);
    assert!(rig.retirement.complete(token));
    assert_eq!(resource_drops.load(Ordering::Relaxed), 1);
    assert_eq!(rig.device.used().gpu, 0);
    assert_eq!(rig.device.used().staging, BYTES);
    drop(staging);
    assert_eq!(rig.device.used(), Cost::default());
}

#[test]
fn visibility_storage_draws_require_exact_descriptor_order_and_retirement() {
    let mut rig = rig(2, 5, CAP);
    let storage = GeometryIntent::new(TARGET, 1, KEY, STRIDE, VERTEX_BYTES, INDICES, true).unwrap();
    let ordinary = intent(2, 1);
    let (page, uploaded) = publish(&mut rig, &storage);
    let (forward_only, other_upload) = publish(&mut rig, &ordinary);
    assert!(rig.retirement.complete(other_upload));
    let owner = rig.session.owner();
    let mut blocked = rig.session.begin_frame(1).unwrap();
    let lane = ExecutionLane::new(1);
    let draw = blocked.add_pass(Phase::Draw, lane, &[]).unwrap();
    assert!(matches!(
        blocked.record_geometry_storage(draw, &page, true),
        Err(SessionError::UnorderedUse)
    ));
    blocked.check_capacity(0, 1).unwrap();
    drop(blocked);
    assert!(rig.retirement.complete(uploaded));

    let mut frames = Vec::new();
    for lane in [ExecutionLane::WGPU, lane] {
        let mut frame = rig.session.begin_frame(1).unwrap();
        let draw = frame.add_pass(Phase::Draw, lane, &[]).unwrap();
        assert!(matches!(
            frame.record_geometry_storage(draw, &forward_only, true),
            Err(SessionError::InvalidUse)
        ));
        frame.record_geometry_storage(draw, &page, true).unwrap();
        frame
            .record_use(
                draw,
                forward_only.lease(),
                ResourceUse::buffer(0, VERTEX_BYTES, Usage::VERTEX, Access::Read),
            )
            .unwrap();
        assert!(matches!(
            frame.record_geometry_storage(draw, &page, true),
            Err(SessionError::Capacity)
        ));
        frame.record_geometry_cut(1).unwrap();
        let (mut proof, token) = submit(&mut frame.seal().unwrap());
        assert_eq!(proof.take_geometry_cut(owner).unwrap(), Some(1));
        assert_eq!(
            proof.take_geometry_draws(owner).unwrap(),
            [(page.lease().id(), true)]
        );
        frames.push(token);
    }
    let mut other = self::rig(1, 1, CAP);
    let mut foreign = other.session.begin_frame(1).unwrap();
    let draw = foreign
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[])
        .unwrap();
    assert!(matches!(
        foreign.record_geometry_storage(draw, &page, true),
        Err(SessionError::WrongOwner)
    ));
    let id = page.lease().id();
    drop(page);
    drop(forward_only);
    assert!(rig.retirement.complete(frames[1]));
    assert!(rig.session.geometry_in_use(id));
    assert!(rig.retirement.complete(frames[0]));
    assert!(!rig.session.geometry_in_use(id));
    assert_eq!(rig.device.used(), Cost::default());
}

#[test]
fn geometry_draws_are_atomic_range_checked_and_pass_local() {
    let mut rig = rig(5, 4, CAP);
    let (candidate, uploaded) = publish(&mut rig, &intent(1, 1));
    let mut frame = rig.session.begin_frame(1).unwrap();
    let depth = frame
        .add_pass(Phase::Depth, ExecutionLane::WGPU, &[])
        .unwrap();
    let color = frame
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[depth])
        .unwrap();
    assert!(matches!(
        frame.record_geometry(depth, &candidate, 0..4, 0..6, true),
        Err(SessionError::InvalidUse)
    ));
    assert!(matches!(
        frame.record_geometry(color, &candidate, 0..4, 0..7, true),
        Err(SessionError::InvalidUse)
    ));
    frame.check_capacity(0, 5).unwrap();
    frame
        .record_geometry(depth, &candidate, 0..4, 0..6, false)
        .unwrap();
    frame
        .record_geometry(color, &candidate, 0..4, 0..6, true)
        .unwrap();
    assert!(matches!(
        frame.record_geometry(color, &candidate, 1..4, 3..6, true),
        Err(SessionError::Capacity)
    ));
    frame.check_capacity(0, 1).unwrap();
    let (mut proof, drawn) = submit(&mut frame.seal().unwrap());
    assert!(
        proof
            .take_visible_textures(rig.session.owner())
            .unwrap()
            .is_empty()
    );
    assert!(proof.take_geometry(rig.session.owner()).unwrap().is_empty());
    let mut other = self::rig(2, 1, CAP);
    assert!(matches!(
        proof.take_geometry_draws(other.session.owner()),
        Err(SessionError::WrongOwner)
    ));
    assert_eq!(
        proof.take_geometry_draws(rig.session.owner()).unwrap(),
        [
            (candidate.lease().id(), false),
            (candidate.lease().id(), true)
        ]
    );
    assert!(
        proof
            .take_geometry_draws(rig.session.owner())
            .unwrap()
            .is_empty()
    );
    let mut foreign = other.session.begin_frame(1).unwrap();
    let draw = foreign
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[])
        .unwrap();
    assert!(matches!(
        foreign.record_geometry(draw, &candidate, 0..4, 0..6, true),
        Err(SessionError::WrongOwner)
    ));
    assert!(rig.retirement.complete(uploaded));
    let id = candidate.lease().id();
    drop(candidate);
    assert!(rig.session.geometry_in_use(id));
    assert!(rig.retirement.complete(drawn));
    assert_eq!(rig.device.used(), Cost::default());
}

#[test]
fn submitted_draw_visitor_preserves_intents_order_filtering_and_single_consumption() {
    let mut rig = rig(8, 4, CAP);
    let current = intent(1, 1);
    let stale = intent(2, 1);
    let (page, first) = publish(&mut rig, &current);
    let (replaced, second) = publish(&mut rig, &stale);
    assert!(rig.retirement.complete(first));
    assert!(rig.retirement.complete(second));

    let owner = rig.session.owner();
    let other = self::rig(2, 1, CAP).session.owner();
    for epoch in 1..=2 {
        let mut frame = rig.session.begin_frame(1).unwrap();
        let depth = frame
            .add_pass(Phase::Depth, ExecutionLane::WGPU, &[])
            .unwrap();
        let main = frame
            .add_pass(Phase::Draw, ExecutionLane::WGPU, &[depth])
            .unwrap();
        frame
            .record_geometry(depth, &page, 0..4, 0..6, false)
            .unwrap();
        frame
            .record_geometry(main, &replaced, 0..4, 0..6, true)
            .unwrap();
        frame
            .record_geometry(main, &page, 0..4, 0..6, true)
            .unwrap();
        frame.record_geometry_cut(epoch).unwrap();
        let work = [[2, 4], [1, 2], [0, 0], [0, 0]];
        frame
            .record_geometry_paint(TARGET.scene_id, 1, epoch, work)
            .unwrap();
        let (mut proof, token) = submit(&mut frame.seal().unwrap());
        let mut visited = Vec::new();
        assert!(matches!(
            proof.visit_geometry_draws(other, |_, _, color| visited.push(color)),
            Err(SessionError::WrongOwner),
        ));
        assert!(visited.is_empty());

        if epoch == 2 {
            stale.revoke();
        }
        let paint = proof
            .take_geometry_paint(owner, TARGET.scene_id, 1)
            .unwrap();
        let cut = proof.take_geometry_cut(owner).unwrap();
        if epoch == 1 {
            assert_eq!(
                paint.map(|paint| (paint.epoch, paint.work)),
                Some((epoch, work))
            );
            assert_eq!(cut, Some(epoch));
        } else {
            assert!(paint.is_none());
            assert!(cut.is_none());
        }
        let mut actual = Vec::new();
        proof
            .visit_geometry_draws(owner, |intent, id, color| {
                let candidate = if id == page.lease().id() {
                    &page
                } else {
                    &replaced
                };
                assert_eq!(candidate.lease().id(), id);
                assert!(Arc::ptr_eq(candidate.intent(), intent));
                actual.push((id, color));
            })
            .unwrap();
        let mut expected = vec![(page.lease().id(), false)];
        if epoch == 1 {
            expected.push((replaced.lease().id(), true));
        }
        expected.push((page.lease().id(), true));
        assert_eq!(actual, expected);
        assert!(proof.take_geometry_draws(owner).unwrap().is_empty());
        assert!(rig.retirement.complete(token));
    }
}

#[test]
fn geometry_dropped_proof_releases_retry_before_physical_retirement() {
    let mut rig = rig(5, 3, CAP);
    let owner = rig.session.owner();
    let other = self::rig(2, 1, CAP).session.owner();
    let proposal = intent(1, 1);
    let resource_drops = Arc::new(AtomicUsize::new(0));
    let (mut frame, upload) = start(&mut rig.session);
    let pending = prepare(&mut rig.session, &proposal);
    let witness = pending.proposal_witness();
    let candidate = frame
        .stage_geometry(upload, pending, Physical(resource_drops.clone()))
        .unwrap();
    let (mut proof, completion) = submit(&mut frame.seal().unwrap());
    assert!(matches!(
        proof.take_geometry(other),
        Err(SessionError::WrongOwner)
    ));
    assert_eq!(witness.state(), Some(GeometryProposalState::Submitted));
    assert!(!rig.session.geometry_may_prepare(&proposal));
    drop(proof);
    assert_eq!(witness.state(), None);
    rig.wake.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(rig.session.geometry_may_prepare(&proposal));
    let id = candidate.lease().id();
    drop(candidate);
    assert!(rig.session.geometry_in_use(id));
    assert_eq!(resource_drops.load(Ordering::Relaxed), 0);
    assert!(rig.retirement.complete(completion));
    assert_eq!(resource_drops.load(Ordering::Relaxed), 1);
    assert!(!rig.retirement.complete(completion));

    let (mut frame, upload) = start(&mut rig.session);
    let pending = prepare(&mut rig.session, &proposal);
    let witness = pending.proposal_witness();
    let candidate = frame.stage_geometry(upload, pending, ()).unwrap();
    let (mut proof, completion) = submit(&mut frame.seal().unwrap());
    assert!(rig.retirement.complete(completion));
    assert_eq!(witness.state(), Some(GeometryProposalState::Submitted));
    let candidates = proof.take_geometry(owner).unwrap();
    assert_eq!(candidates[0].lease().id(), candidate.lease().id());
    assert!(witness.matches(&candidates[0]));
    assert!(proof.take_geometry(owner).unwrap().is_empty());
    drop(candidates);
    assert_eq!(witness.state(), None);
    assert!(rig.session.geometry_may_prepare(&proposal));
}

#[test]
fn geometry_revocation_reopen_loss_and_quarantine_preserve_lifetime() {
    let mut rig = rig(8, 4, CAP);
    let owner = rig.session.owner();
    let first = intent(1, 1);
    let (candidate, token) = publish(&mut rig, &first);
    assert!(rig.retirement.complete(token));
    let second = intent(2, 1);
    let (mut frame, upload) = start(&mut rig.session);
    let pending = prepare(&mut rig.session, &second);
    frame.stage_geometry(upload, pending, ()).unwrap();
    let depth = frame
        .add_pass(Phase::Depth, ExecutionLane::WGPU, &[upload])
        .unwrap();
    frame
        .record_geometry(depth, &candidate, 0..4, 0..6, false)
        .unwrap();
    let deferred = frame.seal().unwrap().defer().unwrap();
    first.revoke();
    let frame = deferred.reopen().unwrap();
    let (mut proof, token) = submit(&mut frame.seal().unwrap());
    assert!(proof.take_geometry_draws(owner).unwrap().is_empty());
    assert_eq!(rig.retirement.retire_device(1), 1);
    assert!(!rig.retirement.complete(token));
    assert!(proof.take_geometry(owner).unwrap().is_empty());
    assert!(proof.take_geometry(owner).unwrap().is_empty());
    drop(candidate);
    assert_eq!(rig.device.used(), Cost::default());

    let mut rig = self::rig(8, 4, CAP);
    let first = intent(1, 1);
    let (mut frame, upload) = start(&mut rig.session);
    let pending = prepare(&mut rig.session, &first);
    frame.stage_geometry(upload, pending, ()).unwrap();
    let deferred = frame.seal().unwrap().defer().unwrap();
    first.revoke();
    assert!(matches!(deferred.reopen(), Err(SessionError::StaleTarget)));
    assert_eq!(rig.device.used(), Cost::default());

    let (mut frame, upload) = start(&mut rig.session);
    let current = intent(1, 2);
    let pending = prepare(&mut rig.session, &current);
    let witness = pending.proposal_witness();
    frame.stage_geometry(upload, pending, ()).unwrap();
    let mut receipt = frame.seal().unwrap();
    receipt.mark_flushed().unwrap();
    assert!(matches!(
        receipt.mark_submitted(&[]),
        Err(SessionError::InvalidCompletion)
    ));
    receipt.quarantine();
    assert_eq!(witness.state(), None);
    assert_eq!(rig.session.stats().quarantined_frames, 1);
    assert_eq!(rig.device.used().gpu, BYTES);
    assert_eq!(rig.device.used().staging, BYTES);
    assert_eq!(rig.retirement.retire_device(1), 1);
    assert_eq!(rig.device.used(), Cost::default());
}

#[test]
fn geometry_device_and_recording_caps_distinguish_transient_pressure() {
    let proposal = intent(1, 1);
    let mut impossible = rig(
        4,
        2,
        Cost {
            staging: BYTES - 1,
            ..CAP
        },
    );
    assert!(!impossible.session.geometry_cost_fits(&proposal));
    let (frame, _) = start(&mut impossible.session);
    assert!(matches!(
        impossible.session.prepare_geometry(proposal.clone()),
        Err(SessionError::TooLarge)
    ));
    drop(frame);
    let mut pressured = rig(4, 2, Cost { gpu: BYTES, ..CAP });
    let pressure = pressured
        .device
        .reserve(Cost {
            gpu: 1,
            ..Cost::default()
        })
        .unwrap();
    assert!(pressured.session.geometry_cost_fits(&proposal));
    assert!(!pressured.session.geometry_may_prepare(&proposal));
    let (mut frame, upload) = start(&mut pressured.session);
    assert!(matches!(
        pressured.session.prepare_geometry(proposal.clone()),
        Err(SessionError::Budget(LimitError::Exceeded))
    ));
    drop(pressure);
    pressured.wake.recv_timeout(Duration::from_secs(5)).unwrap();
    let pending = prepare(&mut pressured.session, &proposal);
    let witness = pending.proposal_witness();
    frame.stage_geometry(upload, pending, ()).unwrap();
    let mut receipt = frame.seal().unwrap();
    proposal.revoke();
    assert!(matches!(
        receipt.mark_flushed(),
        Err(SessionError::StaleTarget)
    ));
    assert!(receipt.discard());
    assert_eq!(witness.state(), None);
    assert_eq!(pressured.device.used(), Cost::default());
}

fn geometry_gpu() -> Option<crate::GpuContext> {
    let mut config = crate::GpuConfig::default();
    if cfg!(target_os = "macos") {
        config.backends = wgpu::Backends::METAL;
    }
    match crate::GpuContext::new_headless(&config) {
        Ok(context) => Some(context),
        Err(error @ (crate::GpuError::NoAdapter(_) | crate::GpuError::RequestDevice(_)))
            if std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") =>
        {
            eprintln!("SKIPPED (no GPU adapter): {error}");
            None
        }
        Err(error) => panic!("GPU test context creation failed: {error}"),
    }
}

#[test]
fn geometry_gpu_guard_moves_charged_bytes_once_and_retires_separately() {
    let Some(context) = geometry_gpu() else {
        return;
    };
    let mut rig = rig(4, 2, CAP);
    let base_cpu = rig.global.used().cpu;
    for flush in [false, true] {
        let proposal = intent(1, 1);
        let (mut frame, upload) = start(&mut rig.session);
        let pending = prepare(&mut rig.session, &proposal);
        let charge = rig
            .global
            .reserve(Cost {
                cpu: BYTES,
                ..Cost::default()
            })
            .unwrap();
        let hold = pending.staging_hold().with_payload_reservation(charge);
        let buffer = context.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("geometry page receipt buffer"),
            size: BYTES,
            usage: wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::INDEX,
            mapped_at_creation: false,
        });
        let candidate = frame
            .stage_geometry(upload, pending, buffer.clone())
            .unwrap();
        let mut uploads = crate::upload::UploadQueue::new();
        let mut carried = crate::upload::UploadQueue::new();
        let guard = uploads.stage_stream_buffer(
            &buffer,
            vec![0_u8; BYTES as usize],
            candidate.lease().clone(),
            hold,
        );
        assert_eq!(rig.global.used().cpu, base_cpu + BYTES);
        assert_eq!(rig.device.used().staging, BYTES);
        let deferred = frame.seal().unwrap().defer().unwrap();
        uploads.defer_into(&mut carried);
        assert_eq!(uploads.pending_bytes(), 0);
        assert_eq!(carried.pending_bytes(), BYTES);
        if !flush {
            drop(guard);
            assert_eq!(rig.global.used().cpu, base_cpu);
            assert_eq!(rig.device.used().staging, BYTES);
            deferred.discard();
        } else {
            let mut receipt = deferred.reopen().unwrap().seal().unwrap();
            receipt.mark_flushed().unwrap();
            guard.arm();
            let stats = carried.flush(context.queue());
            assert_eq!((stats.buffer_writes, stats.bytes), (1, BYTES));
            assert!(guard.consumed());
            assert_eq!(carried.flush(context.queue()).bytes, 0);
            assert_eq!(rig.global.used().cpu, base_cpu);
            assert_eq!(rig.device.used().staging, BYTES);
            let index = context
                .queue()
                .submit([])
                .expect("geometry write submission");
            let token = receipt.id().completion(CompletionSource::WGPU, 1);
            let mut proof = receipt.mark_submitted(&[token]).unwrap();
            assert_eq!(proof.take_geometry(rig.session.owner()).unwrap().len(), 1);
            context
                .device()
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(index),
                    timeout: Some(Duration::from_secs(10)),
                })
                .unwrap();
            assert!(context.errors().take().is_empty());
            assert!(rig.retirement.complete(token));
        }
        drop(buffer);
        drop(candidate);
        assert_eq!(rig.device.used(), Cost::default());
    }
}

#[test]
fn geometry_slab_charges_cold_slots_and_keeps_ranges_exclusive_until_retirement() {
    let Some(context) = geometry_gpu() else {
        return;
    };
    let create = |size| {
        context.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("test geometry slab"),
            size,
            usage: wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::INDEX,
            mapped_at_creation: false,
        })
    };
    let slab_bytes = 3 * BYTES;
    let mut tight = rig(
        8,
        3,
        Cost {
            gpu: slab_bytes - 1,
            ..CAP
        },
    );
    let plan = || {
        GeometrySlabPlan::new(
            TARGET,
            KEY,
            STRIDE,
            [(VERTEX_BYTES, INDICES); 3].into_iter(),
        )
        .unwrap()
    };
    assert!(tight.session.create_geometry_slab(plan(), create).is_none());
    assert_eq!(tight.device.used(), Cost::default());
    let (frame, _) = start(&mut tight.session);
    assert!(
        tight
            .session
            .prepare_geometry(intent(1, 1))
            .unwrap()
            .is_some()
    );
    drop(frame);
    assert_eq!(tight.device.used(), Cost::default());

    let mut rig = rig(
        8,
        3,
        Cost {
            gpu: slab_bytes,
            ..CAP
        },
    );
    let slab = rig.session.create_geometry_slab(plan(), create).unwrap();
    let weak = Arc::downgrade(&slab);
    let first = intent(1, 1);
    let second = intent(2, 1);
    let mut tokens = Vec::new();
    for page in [&first, &second] {
        let (mut frame, pass) = start(&mut rig.session);
        let pending = rig
            .session
            .prepare_geometry_in_slab(page.clone(), &slab)
            .unwrap()
            .unwrap();
        let hold = pending.staging_hold();
        let view = pending.slab_binding().unwrap();
        let slot = u64::from(page.key().key.part - 1);
        assert_eq!(
            view.vertices,
            slot * VERTEX_BYTES..(slot + 1) * VERTEX_BYTES
        );
        assert_eq!(
            view.page_indices,
            3 * VERTEX_BYTES + slot * 24..3 * VERTEX_BYTES + (slot + 1) * 24
        );
        let candidate = frame.stage_geometry(pass, pending, ()).unwrap();
        let binding = candidate.gpu_binding().unwrap();
        let mut writes = crate::upload::UploadQueue::new();
        let guard = writes.stage_slab_geometry(
            binding.buffer,
            vec![0; BYTES as usize],
            binding.vertices,
            binding.page_indices,
            candidate.lease().clone(),
            hold,
        );
        let deferred = frame.seal().unwrap().defer().unwrap();
        let mut receipt = deferred.reopen().unwrap().seal().unwrap();
        receipt.mark_flushed().unwrap();
        guard.arm();
        let stats = writes.flush(context.queue());
        assert_eq!((stats.bytes, stats.buffer_writes), (BYTES, 2));
        assert!(guard.consumed());
        let submission = context.queue().submit([]).unwrap();
        let token = receipt.id().completion(CompletionSource::WGPU, 1);
        let mut proof = receipt.mark_submitted(&[token]).unwrap();
        assert_eq!(proof.take_geometry(rig.session.owner()).unwrap().len(), 1);
        tokens.push((submission, token));
        assert_eq!(rig.device.used().gpu, slab_bytes);
    }
    assert_eq!(rig.device.used().staging, 2 * BYTES);
    assert_eq!(rig.device.used().slots, 4);
    assert!(slab.available(3), "the cold slot still costs GPU bytes");
    first.revoke();
    let retry = intent(1, 2);
    let (mut frame, pass) = start(&mut rig.session);
    assert!(
        rig.session
            .prepare_geometry_in_slab(retry.clone(), &slab)
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        rig.session.prepare_geometry(retry.clone()),
        Err(SessionError::Budget(LimitError::Exceeded)),
    ));

    let (submission, done) = tokens.remove(0);
    context
        .device()
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(Duration::from_secs(10)),
        })
        .unwrap();
    assert!(rig.retirement.complete(done));
    assert!(slab.available(1));
    let pending = rig
        .session
        .prepare_geometry_in_slab(retry.clone(), &slab)
        .unwrap()
        .unwrap();
    drop(frame.stage_geometry(pass, pending, ()).unwrap());
    let mut receipt = frame.seal().unwrap();
    retry.revoke();
    assert!(matches!(
        receipt.mark_flushed(),
        Err(SessionError::StaleTarget)
    ));
    assert!(receipt.discard());
    assert!(slab.available(1));
    drop(slab);
    assert_eq!(rig.device.used().gpu, slab_bytes);
    assert!(matches!(
        rig.session.set_geometry_slab_batching(true),
        Err(SessionError::HostAlreadyAttached),
    ));
    let rebuilt = Budget::new(CAP);
    rig.session.replace_device(2, rebuilt.clone()).unwrap();
    assert!(rig.session.create_geometry_slab(plan(), create).is_none());
    assert_eq!(rig.device.used().gpu, slab_bytes);
    assert_eq!(rebuilt.used(), Cost::default());

    let (submission, done) = tokens.remove(0);
    context
        .device()
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(Duration::from_secs(10)),
        })
        .unwrap();
    assert!(rig.retirement.complete(done));
    assert!(weak.upgrade().is_none());
    assert_eq!(rig.device.used(), Cost::default());
    assert!(context.errors().take().is_empty());
}
