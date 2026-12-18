//! Buffer demand, reservation ownership, pass hazards, and exact host evidence.

use std::fs;
use std::io;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use engine_render::streaming::session::{
    Access, AspectMask, BufferStatus, BufferTarget, CompletionSource, ExecutionLane, FrameUses,
    Phase, Receipt, ResidentLease, ResourceDescriptor, ResourceRange, ResourceShape, ResourceUse,
    Retirement, RetirementDomain, SessionError, SessionLimits, StreamSession, Usage,
};
use engine_render::streaming::{
    Budget, Cost, Key, MemorySource, PackLimits, PackWriter, PageSpec, ResourceKey, Source,
    SourceId, StreamHub, StreamLimits,
};

const GEN: u64 = 4;
const BYTES: u64 = 16;
const LIMITS: PackLimits = PackLimits {
    max_directory_bytes: 4096,
    max_entries: 8,
    max_dependencies: 8,
    max_page_bytes: 256,
    max_decoded_bytes: 1024,
    max_dependency_depth: 8,
};
const SOURCE: SourceId = SourceId {
    namespace: 33,
    version: 5,
};

fn key(part: u32) -> ResourceKey {
    ResourceKey {
        source: SOURCE,
        key: Key {
            asset: 1,
            revision: 2,
            variant: 0,
            kind: 1,
            part,
        },
    }
}

fn target(slot: u32) -> BufferTarget {
    BufferTarget {
        scene_id: 17,
        slot,
        generation: 1,
        logical_revision: 9,
        size: BYTES,
        device_generation: GEN,
    }
}

fn budget(gpu: u64, staging: u64, slots: u32) -> Budget {
    Budget::new(Cost {
        gpu,
        staging,
        slots,
        cpu: 32 << 20,
    })
}

fn gpu_usage(budget: &Budget) -> Cost {
    Cost {
        cpu: 0,
        ..budget.used()
    }
}

fn hub(global: &Budget) -> StreamHub {
    StreamHub::new(global.clone(), StreamLimits::default()).unwrap()
}

fn session(hub: &StreamHub, device: &Budget) -> (StreamSession, Retirement, Receiver<()>) {
    let (sender, receiver) = mpsc::channel();
    let consumer = hub
        .subscribe(Arc::new(move || {
            let _ = sender.send(());
        }))
        .unwrap();
    let mut session =
        StreamSession::new(consumer, device.clone(), SessionLimits::default()).unwrap();
    let retirement = session.attach_host().unwrap();
    session.activate_device(GEN).unwrap();
    (session, retirement, receiver)
}

fn wait_for_wake(wake: &Receiver<()>) {
    wake.recv_timeout(Duration::from_secs(3)).unwrap();
}

fn wait_for_ready(session: &mut StreamSession, wake: &Receiver<()>, target: BufferTarget) {
    for _ in 0..8 {
        session.service(16, 1024);
        match session.buffer_status(target) {
            Some(BufferStatus::Ready) => return,
            Some(BufferStatus::Failed) => panic!("{:?}", session.buffer_error(target)),
            _ => wait_for_wake(wake),
        }
    }
    panic!("target {target:?} was not made ready");
}

fn make_pack() -> Arc<[u8]> {
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    let serial = SERIAL.fetch_add(1, Ordering::Relaxed);
    let path =
        std::env::temp_dir().join(format!("w3d-session-{}-{serial}.w3d", std::process::id()));
    let mut pack = PackWriter::new(LIMITS);
    let pages = [
        [PageSpec::whole(key(0).key, 16)],
        [PageSpec::whole(key(1).key, 16)],
        [PageSpec::whole(key(2).key, 20)],
    ];
    pack.push_blob(&[17; 16], &pages[0]).unwrap();
    pack.push_blob(&[29; 16], &pages[1]).unwrap();
    pack.push_blob(&[43; 20], &pages[2]).unwrap();
    pack.finish(&path).unwrap();
    let bytes = fs::read(&path).unwrap();
    fs::remove_file(path).unwrap();
    bytes.into()
}

fn open(hub: &StreamHub) {
    hub.open(Arc::new(MemorySource::new(SOURCE, make_pack())), LIMITS)
        .unwrap();
}

struct Tracked(Arc<AtomicUsize>);

impl Drop for Tracked {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

fn unstaged(session: &mut StreamSession, resource: Tracked) -> ResidentLease {
    session
        .reserve_resource(
            key(0),
            9,
            GEN,
            ResourceDescriptor::buffer(16, Usage::STORAGE | Usage::COPY_SRC),
            0,
        )
        .unwrap()
        .retain_unstaged(resource)
        .unwrap()
}

fn draw(frame: &mut FrameUses, lease: &ResidentLease, lane: ExecutionLane) {
    let pass = frame.add_pass(Phase::Draw, lane, &[]).unwrap();
    frame
        .record_use(
            pass,
            lease,
            ResourceUse::buffer(0, 16, Usage::STORAGE, Access::Read),
        )
        .unwrap();
}

fn publish(
    session: &mut StreamSession,
    retirement: &Retirement,
    target: BufferTarget,
    content: u8,
) -> ResidentLease {
    let mut frame = session.begin_frame(GEN).unwrap();
    let upload = frame
        .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
        .unwrap();
    let pending = session.prepare_buffer(target).unwrap().unwrap();
    assert_eq!(pending.bytes(), [content; 16]);
    let candidate = frame.stage_buffer(upload, pending, ()).unwrap();
    let draw = frame
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[upload])
        .unwrap();
    frame
        .record_use(
            draw,
            candidate.lease(),
            ResourceUse::buffer(0, 16, Usage::STORAGE, Access::Read),
        )
        .unwrap();
    let mut receipt = frame.seal().unwrap();
    let token = receipt
        .id()
        .completion(CompletionSource::WGPU, receipt.id().serial);
    assert!(session.buffer_resident(target).is_none());
    receipt.mark_flushed().unwrap();
    let mut submitted = receipt.mark_submitted(&[token]).unwrap();
    assert_eq!(
        session
            .publish_buffers(&mut submitted, |actual| actual == target)
            .unwrap(),
        1
    );
    assert_eq!(
        session.publish_buffers(&mut submitted, |_| true).unwrap(),
        0
    );
    assert!(retirement.complete(token));
    session.buffer_resident(target).unwrap()
}

#[test]
fn authority_is_exclusive_and_closed_recording_cannot_flush() {
    let global = budget(1024, 1024, 64);
    let hub = hub(&global);
    let device = budget(1024, 1024, 64);
    let (mut session, owner, _) = session(&hub, &device);
    assert!(matches!(
        session.attach_host(),
        Err(SessionError::HostAlreadyAttached)
    ));
    assert_eq!(session.owner(), owner.owner());
    let mut receipt = session.begin_frame(GEN).unwrap().seal().unwrap();
    assert_eq!(device.used().slots, 1);
    drop(session);
    assert!(matches!(
        receipt.mark_flushed(),
        Err(SessionError::WrongDevice)
    ));
    assert!(receipt.discard());
    assert_eq!(device.used(), Cost::default());
}

#[test]
fn buffer_ranges_enforce_usage_bounds_and_raw_war_waw_dependencies() {
    let global = budget(1024, 1024, 64);
    let hub = hub(&global);
    let device = budget(1024, 1024, 64);
    let (mut session, _host, _) = session(&hub, &device);
    let lease = unstaged(&mut session, Tracked(Arc::default()));
    let mut frame = session.begin_frame(GEN).unwrap();
    let first = frame
        .add_pass(Phase::Compute, ExecutionLane::WGPU, &[])
        .unwrap();
    let unordered = frame
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[])
        .unwrap();
    let bridge = frame
        .add_pass(Phase::Copy, ExecutionLane::WGPU, &[first])
        .unwrap();
    let ordered = frame
        .add_pass(Phase::Draw, ExecutionLane::new(2), &[bridge])
        .unwrap();
    let write = |offset, size| ResourceUse::buffer(offset, size, Usage::STORAGE, Access::Write);
    let read = |offset, size| ResourceUse::buffer(offset, size, Usage::STORAGE, Access::Read);

    frame.record_use(first, &lease, write(0, 4)).unwrap();
    assert!(matches!(
        frame.record_use(unordered, &lease, read(1, 1)),
        Err(SessionError::UnorderedUse)
    ));
    assert!(matches!(
        frame.record_use(unordered, &lease, write(3, 2)),
        Err(SessionError::UnorderedUse)
    ));
    frame.record_use(unordered, &lease, read(4, 4)).unwrap();
    assert!(matches!(
        frame.record_use(first, &lease, write(4, 1)),
        Err(SessionError::UnorderedUse)
    ));
    frame.record_use(ordered, &lease, read(0, 4)).unwrap();
    frame.record_use(ordered, &lease, read(0, 4)).unwrap();
    for invalid in [
        read(u64::MAX, 2),
        read(15, 2),
        read(0, 0),
        ResourceUse::buffer(0, 4, Usage::COPY_DST, Access::Write),
        ResourceUse::buffer(0, 4, Usage::COPY_SRC, Access::Write),
        ResourceUse::buffer(0, 4, Usage::COPY_SRC | Usage::STORAGE, Access::Read),
    ] {
        assert!(matches!(
            frame.record_use(first, &lease, invalid),
            Err(SessionError::InvalidUse)
        ));
    }
    assert!(frame.seal().unwrap().discard());
}

#[test]
fn textures_distinguish_planes_mips_layers_owners_and_generations() {
    let global = budget(1024, 1024, 64);
    let hub = hub(&global);
    let device = budget(1024, 1024, 64);
    let (mut renderer, _renderer_host, _) = session(&hub, &device);
    let (mut other, _other_host, _) = session(&hub, &device);
    let lease = renderer
        .reserve_resource(
            key(1),
            3,
            GEN,
            ResourceDescriptor {
                shape: ResourceShape::Texture {
                    mips: 4,
                    layers: 2,
                    aspects: AspectMask::DEPTH | AspectMask::STENCIL,
                },
                gpu_bytes: 96,
                usages: Usage::ATTACHMENT | Usage::SAMPLED,
            },
            0,
        )
        .unwrap()
        .retain_unstaged(())
        .unwrap();
    let mut frame = renderer.begin_frame(GEN).unwrap();
    let depth = frame
        .add_pass(Phase::Depth, ExecutionLane::WGPU, &[])
        .unwrap();
    let read = frame
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[])
        .unwrap();
    let range = |base_mip, mip_count, base_layer, aspects| ResourceRange::Texture {
        base_mip,
        mip_count,
        base_layer,
        layer_count: 1,
        aspects,
    };
    frame
        .record_use(
            depth,
            &lease,
            ResourceUse {
                range: range(1, 2, 0, AspectMask::DEPTH),
                usage: Usage::ATTACHMENT,
                access: Access::ReadWrite,
            },
        )
        .unwrap();
    let sample = |range| ResourceUse {
        range,
        usage: Usage::SAMPLED,
        access: Access::Read,
    };
    for valid in [
        range(1, 1, 0, AspectMask::STENCIL),
        range(3, 1, 0, AspectMask::DEPTH),
        range(1, 2, 1, AspectMask::DEPTH),
    ] {
        frame.record_use(read, &lease, sample(valid)).unwrap();
    }
    let overlapping = sample(range(2, 1, 0, AspectMask::DEPTH | AspectMask::STENCIL));
    assert!(matches!(
        frame.record_use(read, &lease, overlapping),
        Err(SessionError::UnorderedUse)
    ));
    for invalid in [
        range(u32::MAX, 2, 0, AspectMask::DEPTH),
        range(0, 0, 0, AspectMask::DEPTH),
        range(0, 1, 2, AspectMask::DEPTH),
        range(0, 1, 0, AspectMask::COLOR),
    ] {
        assert!(matches!(
            frame.record_use(read, &lease, sample(invalid)),
            Err(SessionError::InvalidUse)
        ));
    }
    let mut foreign = other.begin_frame(GEN).unwrap();
    let pass = foreign
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[])
        .unwrap();
    assert!(matches!(
        foreign.record_use(pass, &lease, overlapping),
        Err(SessionError::WrongOwner)
    ));
    renderer.activate_device(GEN + 1).unwrap();
    let mut new = renderer.begin_frame(GEN + 1).unwrap();
    let pass = new.add_pass(Phase::Draw, ExecutionLane::WGPU, &[]).unwrap();
    assert!(matches!(
        new.record_use(pass, &lease, overlapping),
        Err(SessionError::WrongDevice)
    ));
    assert!(matches!(frame.seal(), Err(SessionError::WrongDevice)));
}

#[test]
fn exact_multisource_completions_retire_out_of_order_after_renderer_detach() {
    let global = budget(1024, 1024, 64);
    let hub = hub(&global);
    let device = budget(1024, 1024, 64);
    let (mut session, host, _) = session(&hub, &device);
    let drops = Arc::new(AtomicUsize::new(0));
    let lease = unstaged(&mut session, Tracked(drops.clone()));
    let mut frames = Vec::new();
    for _ in 0..2 {
        let mut frame = session.begin_frame(GEN).unwrap();
        draw(&mut frame, &lease, ExecutionLane::WGPU);
        let mut receipt = frame.seal().unwrap();
        let first = receipt.id().completion(CompletionSource::WGPU, 10);
        let second = receipt.id().completion(CompletionSource::METAL, 2);
        receipt.mark_flushed().unwrap();
        assert!(matches!(
            receipt.mark_submitted(&[]),
            Err(SessionError::InvalidCompletion)
        ));
        assert!(matches!(
            receipt.mark_submitted(&[first, first]),
            Err(SessionError::InvalidCompletion)
        ));
        let submitted = receipt.mark_submitted(&[first, second]).unwrap();
        assert_eq!(submitted.id(), receipt.id());
        frames.push((first, second));
    }
    drop(lease);
    drop(session);
    let (old_a, old_b) = frames[0];
    let (new_a, new_b) = frames[1];
    assert!(host.has_in_flight());
    assert_eq!(device.used().gpu, 16);
    assert_eq!(device.used().slots, 3);
    assert!(!host.complete(old_a.frame.completion(CompletionSource::WGPU, 11)));
    assert!(!host.complete(new_b));
    assert!(!host.complete(new_b));
    assert!(host.complete(new_a));
    assert_eq!(device.used().slots, 2);
    assert_eq!(drops.load(Ordering::Relaxed), 0);
    assert!(!host.complete(old_a));
    assert!(host.complete(old_b));
    assert!(!host.complete(old_b));
    assert!(!host.has_pending_work());
    assert_eq!(drops.load(Ordering::Relaxed), 1);
    assert_eq!(device.used(), Cost::default());
    assert_eq!(gpu_usage(&global), Cost::default());
}

#[test]
fn only_positive_same_lane_submission_orders_work_across_frames() {
    let global = budget(1024, 1024, 64);
    let hub = hub(&global);
    let device = budget(1024, 1024, 64);
    let (mut session, host, _) = session(&hub, &device);
    let lease = unstaged(&mut session, Tracked(Arc::default()));
    let mut frame = session.begin_frame(GEN).unwrap();
    let compute = frame
        .add_pass(Phase::Compute, ExecutionLane::WGPU, &[])
        .unwrap();
    frame
        .record_use(
            compute,
            &lease,
            ResourceUse::buffer(0, 16, Usage::STORAGE, Access::Write),
        )
        .unwrap();
    let mut first = frame.seal().unwrap();
    let mut second = session.begin_frame(GEN).unwrap();
    let fifo = second
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[])
        .unwrap();
    let other_lane = second
        .add_pass(Phase::Draw, ExecutionLane::new(3), &[])
        .unwrap();
    let read = ResourceUse::buffer(0, 16, Usage::STORAGE, Access::Read);
    assert!(matches!(
        second.record_use(fifo, &lease, read),
        Err(SessionError::UnorderedUse)
    ));
    first.mark_flushed().unwrap();
    assert!(matches!(
        second.record_use(fifo, &lease, read),
        Err(SessionError::UnorderedUse)
    ));
    let token = first.id().completion(CompletionSource::WGPU, 37);
    let _submitted = first.mark_submitted(&[token]).unwrap();
    second.record_use(fifo, &lease, read).unwrap();
    assert!(matches!(
        second.record_use(other_lane, &lease, read),
        Err(SessionError::UnorderedUse)
    ));
    assert!(host.complete(token));
    second.record_use(other_lane, &lease, read).unwrap();
}

#[test]
fn deferred_receipts_keep_only_real_uploads_and_reissue_pass_identifiers() {
    let global = budget(1024, 1024, 64);
    let hub = hub(&global);
    let device = budget(1024, 1024, 64);
    let (mut session, host, _) = session(&hub, &device);
    let wanted = Arc::new(AtomicUsize::new(0));
    let unexecuted = Arc::new(AtomicUsize::new(0));
    let transient = unstaged(&mut session, Tracked(unexecuted.clone()));
    let pending = session
        .reserve_resource(
            key(1),
            9,
            GEN,
            ResourceDescriptor::buffer(16, Usage::COPY_DST | Usage::STORAGE),
            32,
        )
        .unwrap();
    let mut frame = session.begin_frame(GEN).unwrap();
    draw(&mut frame, &transient, ExecutionLane::WGPU);
    let upload = frame
        .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
        .unwrap();
    let lease = frame
        .stage_resource(
            upload,
            pending,
            Tracked(wanted.clone()),
            ResourceRange::Buffer {
                offset: 0,
                size: 16,
            },
        )
        .unwrap();
    drop(transient);
    assert_eq!(device.used().gpu, 32);
    let mut frame = frame.seal().unwrap().defer().unwrap().reopen().unwrap();
    assert_eq!(device.used().gpu, 16);
    assert_eq!(device.used().staging, 32);
    assert_eq!(unexecuted.load(Ordering::Relaxed), 1);
    assert_eq!(frame.deferred_passes().len(), 1);
    assert!(matches!(
        frame.add_pass(Phase::Draw, ExecutionLane::WGPU, &[upload]),
        Err(SessionError::InvalidUse)
    ));

    let mut receipt: Receipt;
    for _ in 0..130 {
        frame
            .add_pass(Phase::Draw, ExecutionLane::WGPU, &[])
            .unwrap();
        receipt = frame.seal().unwrap();
        frame = receipt.defer().unwrap().reopen().unwrap();
    }
    let draw = frame
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &frame.deferred_passes())
        .unwrap();
    frame
        .record_use(
            draw,
            &lease,
            ResourceUse::buffer(0, 16, Usage::STORAGE, Access::Read),
        )
        .unwrap();
    drop(lease);
    receipt = frame.seal().unwrap();
    let token = receipt.id().completion(CompletionSource::WGPU, 2);
    receipt.mark_flushed().unwrap();
    let _submitted = receipt.mark_submitted(&[token]).unwrap();
    assert!(host.complete(token));
    assert_eq!(wanted.load(Ordering::Relaxed), 1);
    assert_eq!(device.used(), Cost::default());
}

#[test]
fn flushed_failure_remains_charged_across_reset_and_detach_until_device_proof() {
    let global = budget(1024, 1024, 64);
    let hub = hub(&global);
    let device = budget(1024, 1024, 64);
    let (mut session, host, _) = session(&hub, &device);
    let tracked = Arc::new(AtomicUsize::new(0));
    let lease = unstaged(&mut session, Tracked(tracked.clone()));
    let mut frame = session.begin_frame(GEN).unwrap();
    draw(&mut frame, &lease, ExecutionLane::WGPU);
    let mut receipt = frame.seal().unwrap();
    let false_proof = receipt.id().completion(CompletionSource::WGPU, 2);
    receipt.mark_flushed().unwrap();
    assert!(!receipt.discard());
    assert!(host.has_pending_work());
    assert!(!host.has_in_flight());
    assert_eq!(session.stats().quarantined_frames, 1);
    let fresh_device = budget(1024, 1024, 64);
    session
        .replace_device(GEN + 1, fresh_device.clone())
        .unwrap();
    assert_eq!(fresh_device.used(), Cost::default());
    assert_eq!(device.used().gpu, 16);
    assert_eq!(device.used().slots, 2);
    assert!(!host.complete(false_proof));
    assert_eq!(host.retire_device(GEN + 1), 0);
    assert!(matches!(
        session.begin_frame(GEN + 1),
        Err(SessionError::WrongDevice)
    ));
    drop(lease);
    drop(session);
    assert_eq!(tracked.load(Ordering::Relaxed), 0);
    assert_eq!(host.retire_device(GEN), 1);
    assert_eq!(tracked.load(Ordering::Relaxed), 1);
    assert_eq!(host.retire_device(GEN), 0);
    assert_eq!(device.used(), Cost::default());
    assert_eq!(gpu_usage(&global), Cost::default());
}

#[test]
fn both_ledgers_reserve_before_allocation_and_device_rejection_rolls_back() {
    let global = budget(32, 32, 64);
    let hub = hub(&global);
    let device = budget(16, 32, 64);
    let (mut first, _first_host, _) = session(&hub, &device);
    let (mut second, _second_host, _) = session(&hub, &device);
    let desc = ResourceDescriptor::buffer(16, Usage::COPY_DST);
    let pending = first.reserve_resource(key(0), 1, GEN, desc, 16).unwrap();
    assert_eq!(
        gpu_usage(&global),
        Cost {
            staging: 16,
            gpu: 16,
            slots: 1,
            cpu: 0
        }
    );
    assert_eq!(device.used(), gpu_usage(&global));
    assert!(matches!(
        second.reserve_resource(key(0), 1, GEN, desc, 16),
        Err(SessionError::Budget(_))
    ));
    assert_eq!(device.used(), gpu_usage(&global));
    assert!(matches!(
        second.reserve_resource(key(0), 1, GEN, desc, 48),
        Err(SessionError::TooLarge)
    ));
    drop(pending);
    assert_eq!(gpu_usage(&global), Cost::default());
    let independent = budget(32, 32, 64);
    second.replace_device(GEN + 1, independent.clone()).unwrap();
    let second_resource = second
        .reserve_resource(key(0), 1, GEN + 1, desc, 32)
        .unwrap();
    assert!(matches!(
        first.reserve_resource(key(0), 1, GEN, desc, 1),
        Err(SessionError::Budget(_))
    ));
    drop(second_resource);
    assert_eq!(independent.used(), Cost::default());
    assert_eq!(device.used(), Cost::default());
    assert_eq!(gpu_usage(&global), Cost::default());
}

#[test]
fn ready_target_receives_one_budget_wake_when_another_session_releases_capacity() {
    let global = budget(16, 64, 64);
    let hub = hub(&global);
    let device = budget(32, 64, 64);
    let (mut stalled, host, wake) = session(&hub, &device);
    let (mut first, _first_host, _) = session(&hub, &device);
    let hold = first
        .reserve_resource(
            key(0),
            9,
            GEN,
            ResourceDescriptor::buffer(16, Usage::STORAGE),
            0,
        )
        .unwrap();
    open(&hub);
    let target = target(3);
    assert!(stalled.bind_buffer(target, key(0)).unwrap());
    wait_for_ready(&mut stalled, &wake, target);
    assert!(matches!(
        stalled.prepare_buffer(target),
        Err(SessionError::Budget(_))
    ));
    assert!(!stalled.buffer_may_prepare(target));
    wake.try_iter().for_each(drop);
    drop(hold);
    wait_for_wake(&wake);
    assert!(stalled.buffer_may_prepare(target));
    let lease = publish(&mut stalled, &host, target, 17);
    assert_eq!(lease.revision(), target.logical_revision);
    assert_eq!(device.used().staging, 0);
    assert_eq!(stalled.stats().resident_bytes, 16);
}

#[test]
fn stale_prepared_or_submitted_candidates_cannot_replace_new_scene_bytes() {
    let global = budget(128, 128, 64);
    let hub = hub(&global);
    let device = budget(128, 128, 64);
    let (mut session, host, wake) = session(&hub, &device);
    open(&hub);
    let before_write = target(3);
    session.bind_buffer(before_write, key(0)).unwrap();
    wait_for_ready(&mut session, &wake, before_write);
    let pending = session.prepare_buffer(before_write).unwrap().unwrap();

    let after_write = BufferTarget {
        logical_revision: before_write.logical_revision + 1,
        ..before_write
    };
    session.bind_buffer(after_write, key(1)).unwrap();
    let mut frame = session.begin_frame(GEN).unwrap();
    let pass = frame
        .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
        .unwrap();
    assert!(matches!(
        frame.stage_buffer(pass, pending, ()),
        Err(SessionError::StaleTarget)
    ));
    wait_for_ready(&mut session, &wake, after_write);
    let pending = session.prepare_buffer(after_write).unwrap().unwrap();
    let candidate = frame.stage_buffer(pass, pending, ()).unwrap();
    assert!(session.prepare_buffer(after_write).unwrap().is_none());

    let mut receipt = frame.seal().unwrap();
    let token = receipt.id().completion(CompletionSource::WGPU, 42);
    receipt.mark_flushed().unwrap();
    let recycled = BufferTarget {
        generation: 2,
        ..after_write
    };
    session.bind_buffer(recycled, key(0)).unwrap();
    let mut submitted = receipt.mark_submitted(&[token]).unwrap();
    assert_eq!(
        session.publish_buffers(&mut submitted, |_| true).unwrap(),
        0
    );
    assert!(session.buffer_resident(after_write).is_none());
    assert!(session.buffer_resident(recycled).is_none());
    assert_eq!(candidate.lease().key(), key(1));
    drop(candidate);
    assert!(host.complete(token));
    assert_eq!(device.used().gpu, 0);
    assert!(matches!(
        session.bind_buffer(recycled, key(2)),
        Err(SessionError::InvalidBufferPage)
    ));
    wait_for_ready(&mut session, &wake, recycled);
    let resident = publish(&mut session, &host, recycled, 17);
    assert_eq!(resident.revision(), recycled.logical_revision);
}

#[test]
fn trim_is_lru_skips_referenced_allocations_and_allows_explicit_rerequest() {
    let global = budget(128, 128, 64);
    let hub = hub(&global);
    let device = budget(128, 128, 64);
    let (mut session, host, wake) = session(&hub, &device);
    open(&hub);
    let oldest = target(1);
    let newest = target(2);
    session.bind_buffer(oldest, key(0)).unwrap();
    wait_for_ready(&mut session, &wake, oldest);
    let first = publish(&mut session, &host, oldest, 17);
    session.bind_buffer(newest, key(1)).unwrap();
    wait_for_ready(&mut session, &wake, newest);
    let second = publish(&mut session, &host, newest, 29);

    let mut frame = session.begin_frame(GEN).unwrap();
    draw(&mut frame, &first, ExecutionLane::WGPU);
    let mut receipt = frame.seal().unwrap();
    let token = receipt.id().completion(CompletionSource::WGPU, 3);
    receipt.mark_flushed().unwrap();
    let _submitted = receipt.mark_submitted(&[token]).unwrap();
    let epoch = session.resident_epoch();
    assert_eq!(session.trim_gpu(16), 16);
    assert!(session.resident_epoch() > epoch);
    assert_eq!(session.buffer_status(oldest), Some(BufferStatus::Resident));
    assert_eq!(session.buffer_status(newest), Some(BufferStatus::Evicted));
    assert_eq!(session.trim_gpu(0), 0);
    assert_eq!(device.used().gpu, 32); // external mirrors and active GPU use
    drop(second);
    assert_eq!(device.used().gpu, 16);
    assert!(host.complete(token));
    assert!(session.bind_buffer(newest, key(1)).unwrap());
    wait_for_ready(&mut session, &wake, newest);
    let _second = publish(&mut session, &host, newest, 29);
    drop(first);

    assert_eq!(session.trim_gpu(16), 16);
    assert_eq!(session.buffer_status(oldest), Some(BufferStatus::Evicted));
    assert_eq!(session.buffer_status(newest), Some(BufferStatus::Resident));
}

struct GatedSource {
    bytes: Arc<[u8]>,
    blocked: Mutex<Option<(Sender<()>, Receiver<()>)>>,
    gate_at: u64,
}

impl Source for GatedSource {
    fn id(&self) -> SourceId {
        SOURCE
    }

    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        if offset == self.gate_at {
            let gate = self.blocked.lock().unwrap().take();
            if let Some((entered, continue_reading)) = gate {
                let _ = entered.send(());
                continue_reading
                    .recv_timeout(Duration::from_secs(3))
                    .map_err(|_| io::Error::other("test read did not receive release"))?;
            }
        }
        let start = offset as usize;
        dst.copy_from_slice(
            self.bytes
                .get(start..start + dst.len())
                .ok_or(io::ErrorKind::UnexpectedEof)?,
        );
        Ok(())
    }
}

#[test]
fn cancellation_and_slot_reuse_while_worker_reads_cannot_deliver_old_payload() {
    let global = budget(128, 128, 64);
    let hub = hub(&global);
    let device = budget(128, 128, 64);
    let (mut session, host, wake) = session(&hub, &device);
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let source = Arc::new(GatedSource {
        bytes: make_pack(),
        blocked: Mutex::new(Some((entered_tx, release_rx))),
        gate_at: 64 + 3 * 80,
    });
    hub.open(source, LIMITS).unwrap();
    let old = target(2);
    session.bind_buffer(old, key(0)).unwrap();
    for _ in 0..4 {
        session.service(16, 1024);
        if session.buffer_status(old) == Some(BufferStatus::Requested) {
            break;
        }
        wait_for_wake(&wake);
    }
    wait_for_wake(&entered_rx);
    assert_eq!(session.retain_buffers(|_| false), 1);
    let replaced = BufferTarget {
        generation: old.generation + 1,
        ..old
    };
    session.bind_buffer(replaced, key(1)).unwrap();
    session.service(16, 1024);
    release_tx.send(()).unwrap();
    wait_for_ready(&mut session, &wake, replaced);
    assert!(matches!(
        session.prepare_buffer(old),
        Err(SessionError::StaleTarget)
    ));
    let lease = publish(&mut session, &host, replaced, 29);
    assert_eq!(lease.key(), key(1));
}

#[test]
fn app_root_recovers_exact_orphaned_tokens_and_generation_after_last_host_handle() {
    let global = budget(128, 128, 64);
    let hub = hub(&global);
    let device = budget(128, 128, 64);
    let root = RetirementDomain::new(global.clone());
    let unrelated = RetirementDomain::new(global.clone());
    let drops = Arc::new(AtomicUsize::new(0));
    let make_renderer = || {
        let consumer = hub.subscribe(Arc::new(|| {})).unwrap();
        let mut session =
            StreamSession::new(consumer, device.clone(), SessionLimits::default()).unwrap();
        let host = session.attach_host_in(&root).unwrap();
        session.activate_device(GEN).unwrap();
        let lease = unstaged(&mut session, Tracked(drops.clone()));
        let mut frame = session.begin_frame(GEN).unwrap();
        draw(&mut frame, &lease, ExecutionLane::WGPU);
        (session, host, frame.seal().unwrap())
    };
    let (first, first_host, mut first_receipt) = make_renderer();
    let (mut second, second_host, mut second_receipt) = make_renderer();
    let first_owner = first.owner();
    let second_owner = second.owner();
    assert_ne!(first_owner, second_owner);
    first_receipt.mark_flushed().unwrap();
    second_receipt.mark_flushed().unwrap();
    let exact = first_receipt.id().completion(CompletionSource::WGPU, 1);
    let extra = first_receipt.id().completion(CompletionSource::METAL, 1);
    let _submitted = first_receipt.mark_submitted(&[exact, extra]).unwrap();
    second_receipt.quarantine();
    let retained_root = first_host.recovery_domain();
    drop(first);
    drop(first_host);
    assert_eq!(root.orphaned_stats().owners, 1);
    assert_eq!(root.orphaned_stats().frames, 1);
    drop(second_host);
    assert_eq!(root.orphaned_stats().owners, 2);
    assert_eq!(root.orphaned_stats().frames, 2);
    assert_eq!(device.used().gpu, 32);
    assert_eq!(device.used().slots, 4);
    assert!(matches!(
        second.begin_frame(GEN),
        Err(SessionError::HostNotAttached)
    ));
    drop(second);

    assert!(!unrelated.complete_orphaned(exact));
    assert_eq!(unrelated.retire_orphaned_device(second_owner, GEN), 0);
    assert_eq!(unrelated.orphaned_stats().owners, 0);
    assert_eq!(root.retire_orphaned_device(first_owner, GEN + 1), 0);
    assert!(!root.complete_orphaned(exact));
    assert!(!root.complete_orphaned(exact));
    assert!(retained_root.complete_orphaned(extra));
    assert_eq!(root.orphaned_stats().owners, 1);
    assert_eq!(drops.load(Ordering::Relaxed), 1);
    assert_eq!(retained_root.retire_orphaned_device(second_owner, GEN), 1);
    assert_eq!(root.orphaned_stats().owners, 0);
    assert_eq!(drops.load(Ordering::Relaxed), 2);
    assert_eq!(device.used(), Cost::default());
    assert_eq!(gpu_usage(&global), Cost::default());
}

#[test]
fn idle_attachments_are_limited_by_the_configured_hub_not_a_process_registry() {
    let global = budget(0, 0, 64);
    let limits = StreamLimits {
        max_consumers: 272,
        ..StreamLimits::default()
    };
    let hub = StreamHub::new(global.clone(), limits).unwrap();
    let recovery = RetirementDomain::new(global.clone());
    let distinct_budget_domain = RetirementDomain::new(budget(0, 0, 64));
    let mut renderers = Vec::new();
    for _ in 0..272 {
        let consumer = hub.subscribe(Arc::new(|| {})).unwrap();
        let mut session =
            StreamSession::new(consumer, budget(0, 0, 64), SessionLimits::default()).unwrap();
        assert!(matches!(
            session.attach_host_in(&distinct_budget_domain),
            Err(SessionError::InvalidLimits)
        ));
        let host = session.attach_host_in(&recovery).unwrap();
        renderers.push((session, host));
    }
    let mut ids = renderers
        .iter()
        .map(|(session, _)| session.owner())
        .collect::<Vec<_>>();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), 272);
    drop(renderers);
    assert_eq!(recovery.orphaned_stats().frames, 0);
    assert_eq!(gpu_usage(&global), Cost::default());
}

#[test]
fn frame_capacity_blocks_ondemand_eligibility_until_real_retirement() {
    let global = budget(128, 128, 64);
    let hub = hub(&global);
    let device = budget(128, 128, 64);
    let (sender, wake) = mpsc::channel();
    let consumer = hub
        .subscribe(Arc::new(move || {
            let _ = sender.send(());
        }))
        .unwrap();
    let mut limits = SessionLimits::default();
    limits.max_frames = 1;
    let mut session = StreamSession::new(consumer, device.clone(), limits).unwrap();
    let host = session.attach_host().unwrap();
    session.activate_device(GEN).unwrap();
    open(&hub);
    wait_for_wake(&wake);
    let target = target(3);
    session.bind_buffer(target, key(0)).unwrap();
    session.service(8, 1024);
    wait_for_wake(&wake);
    assert!(session.service(8, 1024).changed);

    let mut first = session.begin_frame(GEN).unwrap().seal().unwrap();
    first.mark_flushed().unwrap();
    let first_token = first.id().completion(CompletionSource::WGPU, 1);
    let final_token = first.id().completion(CompletionSource::METAL, 2);
    let _submitted = first.mark_submitted(&[first_token, final_token]).unwrap();
    for _ in 0..4 {
        assert!(!session.buffer_may_prepare(target));
    }
    assert!(matches!(
        session.begin_frame(GEN),
        Err(SessionError::Capacity)
    ));
    assert_eq!(device.used().slots, 1);
    assert!(!host.complete(first.id().completion(CompletionSource::WGPU, 99)));
    assert!(!host.complete(first_token));
    assert!(!host.complete(first_token));
    assert_eq!(
        wake.recv_timeout(Duration::from_millis(60)),
        Err(mpsc::RecvTimeoutError::Timeout)
    );
    assert!(host.complete(final_token));
    wait_for_wake(&wake);
    assert!(session.buffer_may_prepare(target));
    assert!(!host.complete(final_token));
    assert_eq!(
        wake.recv_timeout(Duration::from_millis(60)),
        Err(mpsc::RecvTimeoutError::Timeout)
    );
}

#[test]
fn a_larger_ready_buffer_does_not_replace_a_cheaper_waiters_headroom_wake() {
    let global = budget(64, 128, 64);
    let hub = hub(&global);
    let device = budget(64, 128, 64);
    let (mut renderer, _host, wake) = session(&hub, &device);
    let (mut keeper, _keeper_host, _) = session(&hub, &device);
    let hold = |keeper: &mut StreamSession, bytes| {
        keeper
            .reserve_resource(
                key(0),
                9,
                GEN,
                ResourceDescriptor::buffer(bytes, Usage::STORAGE),
                0,
            )
            .unwrap()
    };
    let large_hold = hold(&mut keeper, 48);
    let small_hold = hold(&mut keeper, 16);
    open(&hub);
    let small = target(1);
    let large = BufferTarget {
        size: 20,
        ..target(2)
    };
    renderer.bind_buffer(small, key(0)).unwrap();
    renderer.bind_buffer(large, key(2)).unwrap();
    wait_for_ready(&mut renderer, &wake, small);
    wait_for_ready(&mut renderer, &wake, large);
    assert!(!renderer.buffer_may_prepare(small));
    assert!(!renderer.buffer_may_prepare(large));
    wake.try_iter().for_each(drop);

    drop(small_hold);
    wait_for_wake(&wake);
    assert!(renderer.buffer_may_prepare(small));
    assert!(!renderer.buffer_may_prepare(large));
    drop(large_hold);
    wait_for_wake(&wake);
    assert!(renderer.buffer_may_prepare(large));
}

#[test]
fn a_bad_replacement_keeps_the_previous_submitted_buffer_and_epoch() {
    let global = budget(128, 128, 64);
    let hub = hub(&global);
    let device = budget(128, 128, 64);
    let (mut renderer, host, wake) = session(&hub, &device);
    let bytes = make_pack();
    let indexed = engine_render::streaming::Pack::open(
        Arc::new(MemorySource::new(SOURCE, bytes.clone())),
        LIMITS,
    )
    .unwrap();
    let mut bad = bytes.to_vec();
    let bad_offset = indexed.entry(key(1).key).unwrap().offset as usize;
    bad[bad_offset] ^= 0x80;
    hub.open(Arc::new(MemorySource::new(SOURCE, bad.into())), LIMITS)
        .unwrap();

    let target = target(2);
    renderer.bind_buffer(target, key(0)).unwrap();
    wait_for_ready(&mut renderer, &wake, target);
    let first = publish(&mut renderer, &host, target, 17);
    let epoch = renderer.resident_epoch();
    renderer.bind_buffer(target, key(1)).unwrap();
    for _ in 0..8 {
        renderer.service(16, 1024);
        if renderer.buffer_status(target) == Some(BufferStatus::Failed) {
            break;
        }
        wait_for_wake(&wake);
    }
    assert!(matches!(
        renderer.buffer_error(target),
        Some(SessionError::Scheduler(_))
    ));
    assert_eq!(renderer.resident_epoch(), epoch);
    assert_eq!(renderer.buffer_resident(target).unwrap().id(), first.id());
    assert_eq!(device.used().gpu, 16);
    assert_eq!(device.used().staging, 0);
}

struct ReentrantDrop {
    observer: Retirement,
    dropped: Sender<bool>,
}

impl Drop for ReentrantDrop {
    fn drop(&mut self) {
        let _ = self.dropped.send(self.observer.has_in_flight());
    }
}

#[test]
fn completion_releases_backend_objects_after_unlocking_the_timeline() {
    let global = budget(128, 128, 64);
    let hub = hub(&global);
    let device = budget(128, 128, 64);
    let (mut renderer, host, _) = session(&hub, &device);
    let (dropped, observed) = mpsc::channel();
    let lease = renderer
        .reserve_resource(
            key(0),
            9,
            GEN,
            ResourceDescriptor::buffer(16, Usage::STORAGE),
            0,
        )
        .unwrap()
        .retain_unstaged(ReentrantDrop {
            observer: host.clone(),
            dropped,
        })
        .unwrap();
    let mut frame = renderer.begin_frame(GEN).unwrap();
    draw(&mut frame, &lease, ExecutionLane::WGPU);
    drop(lease);
    let mut receipt = frame.seal().unwrap();
    receipt.mark_flushed().unwrap();
    let token = receipt.id().completion(CompletionSource::WGPU, 9);
    let _submitted = receipt.mark_submitted(&[token]).unwrap();
    let completer = std::thread::spawn(move || host.complete(token));
    assert!(!observed.recv_timeout(Duration::from_secs(3)).unwrap());
    assert!(completer.join().unwrap());
    assert_eq!(device.used(), Cost::default());
}

#[test]
fn a_generic_budget_wait_keeps_the_page_wait_independent() {
    for (pressure_global, release_gpu_first) in
        [(false, false), (false, true), (true, false), (true, true)]
    {
        let global = budget(8192, 128, 64);
        let hub = hub(&global);
        let device = budget(8192, 128, 64);
        let (mut session, host, wake) = session(&hub, &device);
        open(&hub);
        wait_for_wake(&wake);
        let small = target(1);
        let large = BufferTarget {
            size: 20,
            ..target(2)
        };
        for (target, key) in [(small, key(0)), (large, key(2))] {
            session.bind_buffer(target, key).unwrap();
            session.service(8, 1024);
            wait_for_wake(&wake);
            assert!(session.service(8, 1024).changed);
        }

        let ledger = if pressure_global { &global } else { &device };
        let large_gpu = ledger
            .reserve(Cost {
                gpu: 8192 - 16,
                ..Cost::default()
            })
            .unwrap();
        let small_gpu = ledger
            .reserve(Cost {
                gpu: 16,
                ..Cost::default()
            })
            .unwrap();
        let staging = ledger
            .reserve(Cost {
                staging: 128,
                ..Cost::default()
            })
            .unwrap();
        assert!(!session.buffer_may_prepare(small));
        assert!(!session.buffer_may_prepare(large));
        assert!(matches!(
            session.reserve_resource(
                key(0),
                1,
                GEN,
                ResourceDescriptor::buffer(8192, Usage::COPY_DST),
                0,
            ),
            Err(SessionError::Budget(_))
        ));
        let (first, last) = if release_gpu_first {
            (small_gpu, staging)
        } else {
            (staging, small_gpu)
        };
        drop(first);
        assert_eq!(
            wake.recv_timeout(Duration::from_millis(60)),
            Err(mpsc::RecvTimeoutError::Timeout)
        );
        drop(last);
        wait_for_wake(&wake);
        assert!(session.buffer_may_prepare(small));
        assert!(!session.buffer_may_prepare(large));
        let resident = publish(&mut session, &host, small, 17);
        drop(large_gpu);
        wait_for_wake(&wake);
        assert!(session.buffer_may_prepare(large));
        drop(resident);
    }
}

#[test]
fn late_session_waiting_for_open_status_gets_a_service_wake_without_open_event() {
    let global = budget(128, 128, 64);
    let hub = hub(&global);
    let device = budget(128, 128, 64);
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    hub.open(
        Arc::new(GatedSource {
            bytes: make_pack(),
            blocked: Mutex::new(Some((entered_tx, release_rx))),
            gate_at: 0,
        }),
        LIMITS,
    )
    .unwrap();
    wait_for_wake(&entered_rx);
    let (mut session, _host, wake) = session(&hub, &device);
    let target = target(1);
    session.bind_buffer(target, key(0)).unwrap();
    for _ in 0..4 {
        let service = session.service(8, 1024);
        assert!(!service.changed && !service.more);
        assert_eq!(service.count, 0);
    }
    release_tx.send(()).unwrap();
    wait_for_wake(&wake);
    let status = session.service(8, 1024);
    assert_eq!(status.count, 0);
    assert_eq!(session.buffer_status(target), Some(BufferStatus::Requested));
    wait_for_wake(&wake);
    assert!(session.service(8, 1024).changed);
}

#[test]
fn proven_teardown_leaves_cpu_frames_owned_and_retires_only_backend_work() {
    let global = budget(128, 128, 64);
    let hub = hub(&global);
    let device = budget(128, 128, 64);
    let (mut session, host, _) = session(&hub, &device);
    let recovery = host.recovery_domain();
    let owner = session.owner();
    let recording = session.begin_frame(GEN).unwrap();
    let sealed = session.begin_frame(GEN).unwrap().seal().unwrap();
    let deferred = session
        .begin_frame(GEN)
        .unwrap()
        .seal()
        .unwrap()
        .defer()
        .unwrap();
    let mut flushed = session.begin_frame(GEN).unwrap().seal().unwrap();
    flushed.mark_flushed().unwrap();
    flushed.quarantine();
    assert_eq!(host.retire_device(GEN), 1);
    assert_eq!(device.used().slots, 3);
    assert_eq!(host.retire_device(GEN), 0);
    assert_eq!(session.device_generation(), None);
    drop(host);
    assert_eq!(recovery.retire_orphaned_device(owner, GEN), 0);
    assert_eq!(recovery.orphaned_stats().frames, 0);
    assert!(matches!(
        recording.seal(),
        Err(SessionError::HostNotAttached)
    ));
    assert!(sealed.discard());
    deferred.discard();
    assert_eq!(device.used(), Cost::default());
}

#[test]
fn frame_waits_wake_on_abandon_deferred_discard_and_old_device_retirement() {
    let global = budget(128, 128, 64);
    let hub = hub(&global);
    let device = budget(128, 128, 64);
    let (send, wake) = mpsc::channel();
    let consumer = hub
        .subscribe(Arc::new(move || {
            let _ = send.send(());
        }))
        .unwrap();
    let mut limits = SessionLimits::default();
    limits.max_frames = 1;
    let mut session = StreamSession::new(consumer, device.clone(), limits).unwrap();
    let host = session.attach_host().unwrap();
    session.activate_device(GEN).unwrap();

    let recording = session.begin_frame(GEN).unwrap();
    assert!(matches!(
        session.begin_frame(GEN),
        Err(SessionError::Capacity)
    ));
    drop(recording);
    wait_for_wake(&wake);
    assert_eq!(device.used().slots, 0);

    let deferred = session
        .begin_frame(GEN)
        .unwrap()
        .seal()
        .unwrap()
        .defer()
        .unwrap();
    assert!(matches!(
        session.begin_frame(GEN),
        Err(SessionError::Capacity)
    ));
    deferred.discard();
    wait_for_wake(&wake);
    assert_eq!(device.used().slots, 0);

    let mut old = session.begin_frame(GEN).unwrap().seal().unwrap();
    old.mark_flushed().unwrap();
    old.quarantine();
    let new_device = budget(128, 128, 64);
    session.replace_device(GEN + 1, new_device.clone()).unwrap();
    assert!(matches!(
        session.begin_frame(GEN + 1),
        Err(SessionError::Capacity)
    ));
    assert_eq!(host.retire_device(GEN), 1);
    wait_for_wake(&wake);
    assert_eq!(device.used().slots, 0);
    assert!(session.begin_frame(GEN + 1).is_ok());
    assert_eq!(new_device.used().slots, 0);
    assert_eq!(
        wake.recv_timeout(Duration::from_millis(60)),
        Err(mpsc::RecvTimeoutError::Timeout)
    );
}

#[test]
fn mixed_orphan_archive_clears_while_cpu_frame_holders_remain_live() {
    let global = budget(128, 128, 64);
    let hub = hub(&global);
    let old_device = budget(128, 128, 64);
    let (mut session, host, _) = session(&hub, &old_device);
    let domain = host.recovery_domain();
    let owner = session.owner();
    let sealed = session.begin_frame(GEN).unwrap().seal().unwrap();
    let mut backend = session.begin_frame(GEN).unwrap().seal().unwrap();
    backend.mark_flushed().unwrap();
    backend.quarantine();

    let new_device = budget(128, 128, 64);
    session.replace_device(GEN + 1, new_device.clone()).unwrap();
    let new_recording = session.begin_frame(GEN + 1).unwrap();
    drop(session);
    drop(host);
    assert_eq!(domain.orphaned_stats().frames, 1);
    assert_eq!(old_device.used().slots, 2);
    assert_eq!(new_device.used().slots, 1);
    assert_eq!(domain.retire_orphaned_device(owner, GEN), 1);
    assert_eq!(domain.orphaned_stats().owners, 0);
    assert_eq!(old_device.used().slots, 1);
    assert_eq!(new_device.used().slots, 1);
    assert!(sealed.discard());
    drop(new_recording);
    assert_eq!(gpu_usage(&global), Cost::default());
}
