#![cfg(test)]

use std::cell::Cell;

use super::*;
use crate::streaming::manifest::GEOMETRY_KIND;
use crate::streaming::session::{
    GeometryTarget, ResourceDescriptor, ResourceRange, Retirement, StreamSession,
};
use crate::streaming::{Budget, Cost, Key, ResourceKey, SourceId, StreamHub, StreamLimits};

const NATIVE: ExecutionLane = ExecutionLane::new(1);

thread_local! {
    static COMPARISONS: Cell<usize> = const { Cell::new(0) };
}

pub(super) fn count_comparison() {
    COMPARISONS.set(COMPARISONS.get() + 1);
}

fn key(part: u32) -> ResourceKey {
    ResourceKey {
        source: SourceId {
            namespace: 1,
            version: 1,
        },
        key: Key {
            asset: 1,
            revision: 1,
            variant: 0,
            part,
            kind: GEOMETRY_KIND,
        },
    }
}

fn session(max_uses: usize) -> (StreamHub, StreamSession, Retirement) {
    let cap = Cost {
        cpu: 32 << 20,
        gpu: 1 << 20,
        staging: 1 << 20,
        slots: 4096,
    };
    let hub = StreamHub::new(Budget::new(cap), StreamLimits::default()).unwrap();
    let mut session = StreamSession::new(
        hub.subscribe(Arc::new(|| {})).unwrap(),
        Budget::new(cap),
        SessionLimits {
            max_uses,
            ..Default::default()
        },
    )
    .unwrap();
    let retirement = session.attach_host().unwrap();
    session.activate_device(1).unwrap();
    (hub, session, retirement)
}

fn submit(mut receipt: Receipt) -> (SubmittedFrame, CompletionToken) {
    receipt.mark_flushed().unwrap();
    let token = receipt.id().completion(CompletionSource::WGPU, 1);
    (receipt.mark_submitted(&[token]).unwrap(), token)
}

// Full scalar scan used before tracking the write prefix.
fn scalar_check(
    state: &TimelineState,
    id: FrameId,
    pass: PassId,
    pass_details: &Pass,
    allocation: AllocationId,
    usage: ResourceUse,
) -> (bool, usize) {
    let mut comparisons = 0;
    for (other_id, other) in &state.frames {
        for prior in &other.uses {
            comparisons += 1;
            if prior.lease.id() != allocation || !usage.conflicts(prior.usage) {
                continue;
            }
            let ordered = if *other_id == id {
                pass_details.ancestors & pass_bit(prior.pass) != 0
                    || other.passes[prior.pass].ancestors & pass_bit(pass.index) != 0
            } else {
                other.state == State::Submitted
                    && other.passes[prior.pass].lane == pass_details.lane
            };
            if !ordered {
                return (false, comparisons);
            }
        }
    }
    (true, comparisons)
}

fn compare_orders(frame: &FrameUses, passes: &[PassId], leases: &[&ResidentLease]) {
    let id = frame.0.id;
    let state = lock(&frame.0.timeline.state);
    for frame in state.frames.values() {
        assert_eq!(
            frame.write_prefix_len,
            frame
                .uses
                .iter()
                .enumerate()
                .rfind(|(_, usage)| usage.usage.access != Access::Read)
                .map_or(0, |(index, _)| index + 1),
        );
    }
    for &pass in passes {
        let details = checked_pass(id, &state.frames[&id], pass).unwrap();
        for lease in leases {
            for (offset, size) in [(0, 4), (4, 4), (8, 4), (0, 16), (16, 8)] {
                for access in [Access::Read, Access::Write, Access::ReadWrite] {
                    let usage = ResourceUse::buffer(offset, size, Usage::STORAGE, access);
                    let (ordered, scalar_count) =
                        scalar_check(&state, id, pass, details, lease.id(), usage);
                    COMPARISONS.set(0);
                    let actual = check_order(&state, id, pass, details, lease.id(), usage);
                    let count = COMPARISONS.get();
                    if ordered {
                        assert!(actual.is_ok(), "{pass:?}, {usage:?}");
                    } else {
                        assert!(
                            matches!(actual, Err(SessionError::UnorderedUse)),
                            "{pass:?}, {usage:?}"
                        );
                    }
                    if access == Access::Read {
                        assert!(count <= scalar_count);
                    } else {
                        assert_eq!(count, scalar_count);
                    }
                }
            }
        }
    }
}

fn geometry(session: &mut StreamSession, count: u32) -> (Vec<GeometryCandidate>, CompletionToken) {
    let mut frame = session.begin_frame(1).unwrap();
    let upload = frame
        .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
        .unwrap();
    let target = GeometryTarget {
        scene_id: 1,
        slot: 1,
        generation: 1,
        logical_revision: 1,
        device_generation: 1,
        binding_epoch: 1,
    };
    for part in 1..=count {
        let intent = GeometryIntent::new(target, 1, key(part), 4, 12, 3, true).unwrap();
        let pending = session.prepare_geometry(intent).unwrap().unwrap();
        frame.stage_geometry(upload, pending, ()).unwrap();
    }
    let (mut submission, token) = submit(frame.seal().unwrap());
    let pages = submission.take_geometry(session.owner()).unwrap();
    assert_eq!(pages.len(), count as usize);
    for page in &pages {
        page.finish_publication().unwrap();
    }
    (pages, token)
}

#[test]
fn geometry_reservation_checks_budget_and_keeps_draw_leases_in_receipt() {
    let (_hub, mut session, retirement) = session(10);
    let (pages, uploaded) = geometry(&mut session, 4);
    assert!(retirement.complete(uploaded));

    let mut frame = session.begin_frame(1).unwrap();
    assert!(matches!(
        frame.prepare_geometry_reads(3, pages.len()),
        Err(SessionError::Capacity)
    ));
    assert_eq!(
        lock(&frame.0.timeline.state).frames[&frame.id()]
            .uses
            .capacity(),
        0
    );

    frame.prepare_geometry_reads(0, pages.len()).unwrap();
    let capacity = {
        let state = lock(&frame.0.timeline.state);
        let record = &state.frames[&frame.id()];
        assert!(record.uses.is_empty() && record.geometry.draws.is_empty());
        assert!(record.uses.capacity() >= 8 && record.geometry.draws.capacity() >= 4);
        (record.uses.capacity(), record.geometry.draws.capacity())
    };
    let pass = frame
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[])
        .unwrap();
    for page in &pages {
        frame.record_geometry(pass, page, 0..3, 0..3, true).unwrap();
    }
    {
        let state = lock(&frame.0.timeline.state);
        let record = &state.frames[&frame.id()];
        assert_eq!(
            (record.uses.capacity(), record.geometry.draws.capacity()),
            capacity
        );
    }
    // A later pass can fit, but does not exact-reserve the two additional reads.
    frame.prepare_geometry_reads(0, 1).unwrap();
    {
        let state = lock(&frame.0.timeline.state);
        let record = &state.frames[&frame.id()];
        assert_eq!(
            (record.uses.capacity(), record.geometry.draws.capacity()),
            capacity
        );
    }
    let (mut proof, drawn) = submit(frame.seal().unwrap());
    assert_eq!(
        proof.take_geometry_draws(session.owner()).unwrap().len(),
        pages.len()
    );
    let allocation = pages[0].lease().id();
    drop(pages);
    assert!(session.timeline.is_referenced(allocation));
    assert!(retirement.complete(drawn));
    assert!(!session.timeline.is_referenced(allocation));
}

#[test]
fn geometry_read_only_cost_excludes_all_prior_reads() {
    let (_hub, mut session, retirement) = session(2048);
    let (pages, uploaded) = geometry(&mut session, 1024);
    assert!(retirement.complete(uploaded));

    for count in [512, 1024] {
        let mut frame = session.begin_frame(1).unwrap();
        let draw = frame
            .add_pass(Phase::Draw, ExecutionLane::WGPU, &[])
            .unwrap();
        let id = frame.0.id;
        let mut scalar_count = 0;
        COMPARISONS.set(0);
        for page in &pages[..count] {
            {
                let state = lock(&frame.0.timeline.state);
                let details = checked_pass(id, &state.frames[&id], draw).unwrap();
                for usage in page.intent().reads(0..3, 0..3).unwrap() {
                    let (ordered, examined) =
                        scalar_check(&state, id, draw, details, page.lease().id(), usage);
                    assert!(ordered);
                    scalar_count += examined;
                }
            }
            frame.record_geometry(draw, page, 0..3, 0..3, true).unwrap();
        }
        assert_eq!(scalar_count, count * (count - 1) * 2);
        assert_eq!(COMPARISONS.get(), 0);
        frame.check_capacity(0, 2048 - count * 2).unwrap();
        assert!(matches!(
            frame.check_capacity(0, 2049 - count * 2),
            Err(SessionError::Capacity)
        ));
        let (mut proof, painted) = submit(frame.seal().unwrap());
        assert_eq!(
            proof.take_geometry_draws(session.owner()).unwrap().len(),
            count
        );

        let mut overlap = session.begin_frame(1).unwrap();
        let draw = overlap.add_pass(Phase::Depth, NATIVE, &[]).unwrap();
        overlap
            .record_geometry(draw, &pages[0], 0..3, 0..3, false)
            .unwrap();
        assert_eq!(COMPARISONS.get(), 0);
        assert!(retirement.complete(painted));
        drop(overlap);
        println!("{count} geometry pages: scalar={scalar_count}, prefix=0");
    }
}

#[test]
fn mixed_geometry_and_generic_hazards_match_the_scalar_order() {
    let (_hub, mut session, retirement) = session(12);
    let (pages, uploaded) = geometry(&mut session, 2);
    let page = &pages[0];
    let lease = page.lease();
    let leases = [lease, pages[1].lease()];
    let other_lane = NATIVE;
    let write_overlap = ResourceUse::buffer(12, 4, Usage::STORAGE, Access::ReadWrite);
    let read_overlap = ResourceUse::buffer(12, 4, Usage::STORAGE, Access::Read);
    let mut frame = session.begin_frame(1).unwrap();
    let draw = frame
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[])
        .unwrap();
    let native = frame.add_pass(Phase::Native, other_lane, &[]).unwrap();
    let native_draw = frame.add_pass(Phase::Draw, other_lane, &[native]).unwrap();
    compare_orders(&frame, &[draw, native, native_draw], &leases);
    assert!(matches!(
        frame.record_geometry(native_draw, page, 0..3, 0..3, true),
        Err(SessionError::UnorderedUse)
    ));
    assert!(retirement.complete(uploaded));
    frame.record_geometry(draw, page, 0..3, 0..3, true).unwrap();
    compare_orders(&frame, &[draw, native, native_draw], &leases);
    assert!(matches!(
        frame.record_use(native, lease, write_overlap),
        Err(SessionError::UnorderedUse)
    ));

    let ordered_write = frame.add_pass(Phase::Compute, other_lane, &[draw]).unwrap();
    frame
        .record_use(ordered_write, lease, write_overlap)
        .unwrap();
    assert!(matches!(
        frame.record_use(native, lease, read_overlap),
        Err(SessionError::UnorderedUse)
    ));
    frame
        .record_geometry(native_draw, &pages[1], 0..3, 0..3, true)
        .unwrap();
    let later = frame
        .add_pass(Phase::Depth, other_lane, &[ordered_write])
        .unwrap();
    compare_orders(
        &frame,
        &[draw, native, native_draw, ordered_write, later],
        &leases,
    );
    frame.check_capacity(0, 7).unwrap();
    assert!(matches!(
        frame.record_geometry(native_draw, page, 0..3, 0..3, true),
        Err(SessionError::UnorderedUse)
    ));
    frame.check_capacity(0, 7).unwrap(); // The vertex read passed, the index read failed.
    frame
        .record_geometry(later, page, 0..3, 0..3, false)
        .unwrap();

    let mut younger = session.begin_frame(1).unwrap();
    let wgpu = younger
        .add_pass(Phase::Compute, ExecutionLane::WGPU, &[])
        .unwrap();
    let native = younger.add_pass(Phase::Compute, other_lane, &[]).unwrap();
    let mut receipt = frame.seal().unwrap();
    compare_orders(&younger, &[wgpu, native], &leases);
    receipt.mark_flushed().unwrap();
    receipt.quarantine();
    compare_orders(&younger, &[wgpu, native], &leases);
    assert!(matches!(
        younger.record_use(native, lease, read_overlap),
        Err(SessionError::UnorderedUse)
    ));
    assert_eq!(retirement.retire_device(1), 1);
    compare_orders(&younger, &[wgpu, native], &leases);
    assert!(matches!(
        younger.record_use(wgpu, lease, read_overlap),
        Err(SessionError::WrongDevice)
    ));
}

fn stage_generic(
    session: &mut StreamSession,
    frame: &mut FrameUses,
    pass: PassId,
    part: u32,
) -> ResidentLease {
    let pending = session
        .reserve_resource(
            key(part),
            1,
            1,
            ResourceDescriptor::buffer(32, Usage::COPY_DST | Usage::STORAGE),
            32,
        )
        .unwrap();
    frame
        .stage_resource(
            pass,
            pending,
            (),
            ResourceRange::Buffer {
                offset: 0,
                size: 32,
            },
        )
        .unwrap()
}

#[test]
fn deferred_discard_remaps_writes_and_drops_transient_and_command_uses() {
    let (_hub, mut session, retirement) = session(5);
    let mut frame = session.begin_frame(1).unwrap();
    let empty = frame
        .add_pass(Phase::Copy, ExecutionLane::WGPU, &[])
        .unwrap();
    let upload = frame
        .add_pass(Phase::Upload, ExecutionLane::WGPU, &[empty])
        .unwrap();
    let compute = frame
        .add_pass(Phase::Compute, ExecutionLane::WGPU, &[upload])
        .unwrap();
    let kept = stage_generic(&mut session, &mut frame, upload, 1);
    let read = ResourceUse::buffer(0, 4, Usage::STORAGE, Access::Read);
    let write = ResourceUse::buffer(8, 4, Usage::STORAGE, Access::Write);
    frame.record_use(compute, &kept, read).unwrap();
    frame.record_use(compute, &kept, write).unwrap();
    let transient = stage_generic(&mut session, &mut frame, upload, 2);
    let uses = [&kept, &transient];
    compare_orders(&frame, &[empty, upload, compute], &uses);

    let deferred = frame.seal().unwrap().defer_many(&[transient.id()]).unwrap();
    let mut probe = session.begin_frame(1).unwrap();
    let probe_pass = probe
        .add_pass(Phase::Compute, ExecutionLane::WGPU, &[])
        .unwrap();
    compare_orders(&probe, &[probe_pass], &uses);
    assert!(matches!(
        probe.record_use(probe_pass, &kept, read),
        Err(SessionError::UnorderedUse)
    ));
    probe.record_use(probe_pass, &transient, read).unwrap();
    assert!(probe.seal().unwrap().discard());

    let mut reopened = deferred.reopen().unwrap();
    let remapped = reopened.deferred_passes();
    assert_eq!(remapped.len(), 1);
    assert_eq!(remapped[0].index, 0);
    assert!(matches!(
        reopened.record_use(upload, &kept, read),
        Err(SessionError::InvalidUse)
    ));
    let same = reopened
        .add_pass(Phase::Compute, ExecutionLane::WGPU, &[remapped[0]])
        .unwrap();
    compare_orders(&reopened, &[same], &uses);
    reopened.record_use(same, &kept, read).unwrap();
    let (_proof, token) = submit(reopened.seal().unwrap());

    let mut probe = session.begin_frame(1).unwrap();
    let same = probe
        .add_pass(Phase::Compute, ExecutionLane::WGPU, &[])
        .unwrap();
    let other = probe.add_pass(Phase::Compute, NATIVE, &[]).unwrap();
    compare_orders(&probe, &[same, other], &uses);
    probe.record_use(same, &kept, read).unwrap();
    assert!(matches!(
        probe.record_use(other, &kept, read),
        Err(SessionError::UnorderedUse)
    ));
    assert!(retirement.complete(token));
    probe.record_use(other, &kept, read).unwrap();
    assert!(probe.seal().unwrap().discard());
}

#[test]
fn compact_scratch_reuses_only_ordered_submissions_and_retires_once() {
    let (_hub, mut session, retirement) = session(12);
    let scratch = session
        .reserve_resource(
            key(1),
            1,
            1,
            ResourceDescriptor::buffer(64, Usage::STORAGE | Usage::INDEX | Usage::INDIRECT),
            0,
        )
        .unwrap()
        .retain_unstaged(())
        .unwrap();
    session.cache_cluster_scratch(&scratch);
    let record = |session: &mut StreamSession, lease: &ResidentLease, lane| {
        let mut frame = session.begin_frame(1).unwrap();
        let compute = frame.add_pass(Phase::Compute, lane, &[]).unwrap();
        frame
            .record_use(
                compute,
                lease,
                ResourceUse::buffer(0, 64, Usage::STORAGE, Access::Write),
            )
            .unwrap();
        frame
    };

    let frame = record(&mut session, &scratch, ExecutionLane::WGPU);
    assert!(matches!(
        session.cluster_scratch(1, 64),
        Err(SessionError::UnorderedUse)
    ));
    assert!(matches!(
        session.cluster_scratch(1, 128),
        Err(SessionError::Capacity)
    ));
    assert!(session.cluster_scratch(2, 64).unwrap().is_none());
    let (_, first) = submit(frame.seal().unwrap());
    let reused = session.cluster_scratch(1, 64).unwrap().unwrap();
    assert_eq!(reused.id(), scratch.id());
    let frame = record(&mut session, &reused, ExecutionLane::WGPU);
    let (_, second) = submit(frame.seal().unwrap());
    drop(scratch);
    drop(reused);
    assert!(retirement.complete(first));
    assert_eq!(session.stats().device.gpu, 64);
    assert!(retirement.complete(second));
    assert_eq!(session.stats().device.gpu, 0);
    assert!(session.cluster_scratch(1, 64).unwrap().is_none());

    let scratch = session
        .reserve_resource(
            key(2),
            1,
            1,
            ResourceDescriptor::buffer(64, Usage::STORAGE),
            0,
        )
        .unwrap()
        .retain_unstaged(())
        .unwrap();
    session.cache_cluster_scratch(&scratch);
    let frame = record(&mut session, &scratch, NATIVE);
    let mut receipt = frame.seal().unwrap();
    receipt.mark_flushed().unwrap();
    let native_source = CompletionSource::new(1);
    let token = receipt.id().completion(native_source, 1);
    let _ = receipt.mark_submitted(&[token]).unwrap();
    assert!(matches!(
        session.cluster_scratch(1, 64),
        Err(SessionError::UnorderedUse)
    ));
    drop(scratch);
    session.activate_device(2).unwrap();
    assert_eq!(session.device_generation(), Some(2));
    assert!(session.cluster_scratch(1, 64).unwrap().is_none());
    assert!(session.cluster_scratch(2, 64).unwrap().is_none());
    assert_eq!(session.stats().device.gpu, 64);
    assert!(retirement.complete(token));
    assert_eq!(session.stats().device.gpu, 0);
}
