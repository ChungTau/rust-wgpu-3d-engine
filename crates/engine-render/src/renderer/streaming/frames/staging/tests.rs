#![cfg(test)]

use std::sync::atomic::Ordering;
use std::time::Duration;

use super::super::UploadTotals;
use super::*;
use crate::streaming::manifest::GEOMETRY_KIND;
use crate::streaming::session::{
    Access, BufferTarget, CompletionSource, GeometryProposalState, GeometryTarget,
    ResourceDescriptor, ResourceUse, SessionLimits,
};
use crate::streaming::{Budget, Cost, Key, ResourceKey, SourceId, StreamHub, StreamLimits};
use crate::{GpuConfig, GpuContext, GpuError, RenderSettings, Renderer};

const BYTES: u64 = 88;
const BUDGET: Cost = Cost {
    cpu: 32 << 20,
    gpu: 4096,
    staging: 4096,
    slots: 64,
};

fn intent(storage: bool, device_generation: u64) -> Arc<GeometryIntent> {
    batch_intent(storage, device_generation, 1, 64)
}

fn batch_intent(
    storage: bool,
    device_generation: u64,
    part: u32,
    vertex_bytes: u64,
) -> Arc<GeometryIntent> {
    GeometryIntent::new(
        GeometryTarget {
            scene_id: 1,
            slot: 2,
            generation: 3,
            logical_revision: 4,
            device_generation,
            binding_epoch: 5,
        },
        1,
        ResourceKey {
            source: SourceId {
                namespace: 1,
                version: 1,
            },
            key: Key {
                asset: 1,
                revision: 1,
                variant: 0,
                kind: GEOMETRY_KIND,
                part,
            },
        },
        16,
        vertex_bytes,
        6,
        storage,
    )
    .unwrap()
}

#[test]
fn geometry_usage_requires_a_whole_buffer_fit_for_storage() {
    let mut limits = wgpu::Limits {
        max_buffer_size: BYTES,
        max_storage_buffer_binding_size: BYTES - 1,
        ..Default::default()
    };
    assert_eq!(
        geometry_usage(&intent(false, 1), &limits).unwrap(),
        wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::INDEX
    );
    assert!(matches!(
        geometry_usage(&intent(true, 1), &limits),
        Err(SessionError::TooLarge)
    ));
    limits.max_storage_buffer_binding_size = BYTES;
    assert_eq!(
        geometry_usage(&intent(true, 1), &limits).unwrap(),
        wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::INDEX | wgpu::BufferUsages::STORAGE
    );
    limits.max_buffer_size = BYTES - 1;
    assert!(matches!(
        geometry_usage(&intent(false, 1), &limits),
        Err(SessionError::TooLarge)
    ));
}

#[test]
fn geometry_guard_reopens_exactly_once_and_releases_revoked_payloads() {
    let mut config = GpuConfig::default();
    if cfg!(target_os = "macos") {
        config.backends = wgpu::Backends::METAL;
    }
    let context = match GpuContext::new_headless(&config) {
        Ok(context) => context,
        Err(error @ (GpuError::NoAdapter(_) | GpuError::RequestDevice(_)))
            if std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") =>
        {
            eprintln!("SKIPPED (no GPU adapter): {error}");
            return;
        }
        Err(error) => panic!("GPU test context creation failed: {error}"),
    };
    let device = context.device();
    let global = Budget::new(BUDGET);
    let ledger = Budget::new(BUDGET);
    let hub = StreamHub::new(global.clone(), StreamLimits::default()).unwrap();
    let mut renderer = Renderer::new(device, RenderSettings::default());
    let retirement = renderer
        .attach_streaming(
            StreamSession::new(
                hub.subscribe(Arc::new(|| {})).unwrap(),
                ledger.clone(),
                SessionLimits::default(),
            )
            .unwrap(),
        )
        .unwrap();
    let generation = renderer.device_generation();
    let stream = renderer.streaming.as_mut().unwrap();
    let baseline_cpu = global.used().cpu;

    let totals = Arc::new(UploadTotals::default());
    let total_bytes = BYTES * MAX_GEOMETRY_BATCH as u64;
    for revoke in [true, false] {
        let intents: [_; MAX_GEOMETRY_BATCH] =
            std::array::from_fn(|i| batch_intent(false, generation, i as u32 + 1, 64));
        let first = &intents[0];
        let mut uploads = UploadQueue::new();
        let batch = uploads.observe(&mut None);
        let frame = stream.session.begin_frame(generation).unwrap();
        let mut recording = stream
            .begin(
                device,
                &mut uploads,
                &batch,
                generation,
                Some(frame),
                false,
                false,
            )
            .unwrap()
            .unwrap();
        let mut staging = Staging {
            device,
            uploads: &mut uploads,
            batch: &batch,
            session: &mut stream.session,
            remaining: BYTES - 1,
        };
        assert!(
            recording
                .stage_geometry(&mut staging, first, false, None, |_| panic!(
                    "short grant took the payload"
                ))
                .unwrap()
                .is_none()
        );
        staging.remaining = total_bytes;
        let charge = |cpu| {
            global
                .reserve(Cost {
                    cpu,
                    ..Cost::default()
                })
                .unwrap()
        };
        assert!(matches!(
            recording.stage_geometry(&mut staging, first, false, None, |_| Ok(GeometryPayload {
                bytes: vec![0_u8; BYTES as usize],
                reservation: charge(BYTES - 1),
            })),
            Err(SessionError::InvalidResource)
        ));
        assert_eq!(ledger.used().gpu, 0);
        assert_eq!(global.used().cpu, baseline_cpu);
        assert_eq!(staging.remaining, total_bytes);
        let witnesses = intents
            .iter()
            .map(|intent| {
                recording
                    .stage_geometry(&mut staging, intent, false, None, |witness| {
                        assert_eq!(witness.state(), Some(GeometryProposalState::Recording));
                        Ok(GeometryPayload {
                            bytes: vec![0_u8; BYTES as usize],
                            reservation: charge(BYTES),
                        })
                    })
                    .unwrap()
                    .unwrap()
            })
            .collect::<Vec<_>>();
        assert_eq!(staging.remaining, 0);
        assert_eq!(recording.geometry_upload_count(), MAX_GEOMETRY_BATCH);
        let allocations = intents.each_ref().map(|intent| {
            recording
                .frame
                .geometry_candidate(intent)
                .unwrap()
                .lease()
                .id()
        });
        let encoded = recording
            .seal(batch, Some(totals.clone()))
            .unwrap()
            .unwrap();
        assert!(encoded.can_admit(stream));
        assert_eq!(global.used().cpu, baseline_cpu + total_bytes);
        assert_eq!(ledger.used().gpu, total_bytes);
        assert_eq!(ledger.used().staging, total_bytes);
        let mut deferred = UploadQueue::new();
        uploads.defer_into(&mut deferred);
        assert_eq!(deferred.pending_bytes(), total_bytes);
        stream.pending = Some(encoded);
        assert!(stream.has_deferred_uploads());
        if revoke {
            intents[1].revoke();
            stream.cancel_stale_uploads();
            assert!(!stream.has_deferred_uploads());
            assert_eq!(global.used().cpu, baseline_cpu);
            assert_eq!(deferred.pending_bytes(), 0);
            stream.discard_resolved_uploads();
            assert!(witnesses.iter().all(|witness| witness.state().is_none()));
            assert_eq!(totals.geometry_flushed.pages.load(Ordering::Relaxed), 0);
            assert_eq!(totals.geometry_submitted.pages.load(Ordering::Relaxed), 0);
            assert_eq!(ledger.used(), Cost::default());
            continue;
        }

        let batch = uploads.observe(&mut None);
        stream.caller_upload_allowance = Some(0);
        let recording = stream
            .begin(device, &mut uploads, &batch, generation, None, false, false)
            .unwrap()
            .unwrap();
        assert_eq!(recording.upload_remaining, 0);
        assert_eq!(recording.geometry_upload_count(), MAX_GEOMETRY_BATCH);
        for (intent, allocation) in intents.iter().zip(allocations) {
            assert_eq!(
                recording
                    .frame
                    .geometry_candidate(intent)
                    .unwrap()
                    .lease()
                    .id(),
                allocation
            );
        }
        let encoded = recording
            .seal(batch, Some(totals.clone()))
            .unwrap()
            .unwrap();
        assert!(encoded.can_admit(stream));
        let mut receipt = encoded.into_receipt().unwrap();
        receipt.mark_flushed().unwrap();
        let result = deferred.flush(context.queue());
        assert_eq!(
            (result.buffer_writes, result.bytes),
            (MAX_GEOMETRY_BATCH.try_into().unwrap(), total_bytes)
        );
        assert_eq!(deferred.flush(context.queue()).bytes, 0);
        assert_eq!(global.used().cpu, baseline_cpu);
        assert_eq!(ledger.used().staging, total_bytes);
        let index = context.queue().submit([]).unwrap();
        let token = receipt.id().completion(CompletionSource::WGPU, 1);
        let mut proof = receipt.mark_submitted(&[token]).unwrap();
        for counts in [&totals.geometry_flushed, &totals.geometry_submitted] {
            assert_eq!(
                counts.pages.load(Ordering::Relaxed),
                MAX_GEOMETRY_BATCH as u64
            );
            assert_eq!(counts.bytes.load(Ordering::Relaxed), total_bytes);
        }
        assert_eq!(totals.flushed.load(Ordering::Relaxed), 0);
        assert_eq!(totals.submitted.load(Ordering::Relaxed), 0);
        let candidates = proof.take_geometry(stream.session.owner()).unwrap();
        assert_eq!(candidates.len(), MAX_GEOMETRY_BATCH);
        for (witness, candidate) in witnesses.iter().zip(&candidates) {
            assert!(witness.matches(candidate));
        }
        assert!(
            proof
                .take_geometry_draws(stream.session.owner())
                .unwrap()
                .is_empty()
        );
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: Some(Duration::from_secs(10)),
            })
            .unwrap();
        assert!(context.errors().take().is_empty());
        drop(candidates);
        assert!(retirement.complete(token));
        assert_eq!(ledger.used(), Cost::default());
    }
}

#[test]
fn geometry_cut_requires_a_current_submitted_draw_and_is_consumed_once() {
    let global = Budget::new(BUDGET);
    let ledger = Budget::new(BUDGET);
    let hub = StreamHub::new(global, StreamLimits::default()).unwrap();
    let mut session = StreamSession::new(
        hub.subscribe(Arc::new(|| {})).unwrap(),
        ledger,
        SessionLimits::default(),
    )
    .unwrap();
    let retirement = session.attach_host().unwrap();
    session.activate_device(1).unwrap();
    let owner = session.owner();
    let intent = intent(false, 1);
    let mut frame = session.begin_frame(1).unwrap();
    let pass = frame
        .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
        .unwrap();
    let pending = session.prepare_geometry(intent.clone()).unwrap().unwrap();
    frame.stage_geometry(pass, pending, ()).unwrap();
    assert!(matches!(
        frame.record_geometry_cut(7),
        Err(SessionError::InvalidUse)
    ));
    let mut receipt = frame.seal().unwrap();
    receipt.mark_flushed().unwrap();
    let token = receipt.id().completion(CompletionSource::WGPU, 1);
    let mut proof = receipt.mark_submitted(&[token]).unwrap();
    assert_eq!(proof.take_geometry_cut(owner).unwrap(), None);
    let resident = proof.take_geometry(owner).unwrap().pop().unwrap();
    resident.finish_publication().unwrap();
    assert!(retirement.complete(token));

    let target = BufferTarget {
        scene_id: 1,
        slot: 2,
        generation: 3,
        logical_revision: 1,
        device_generation: 1,
        size: 4,
    };
    let buffer = session
        .reserve_resource(
            intent.key(),
            1,
            1,
            ResourceDescriptor::buffer(4, Usage::STORAGE),
            0,
        )
        .unwrap()
        .retain_unstaged(())
        .unwrap();
    let mut depth = session.begin_frame(1).unwrap();
    let pass = depth
        .add_pass(Phase::Depth, ExecutionLane::WGPU, &[])
        .unwrap();
    depth
        .record_use(
            pass,
            &buffer,
            ResourceUse::buffer(0, 4, Usage::STORAGE, Access::Read),
        )
        .unwrap();
    depth.mark_buffer_draw(pass, target, &buffer).unwrap();
    depth
        .record_geometry(pass, &resident, 0..4, 0..6, false)
        .unwrap();
    depth.record_geometry_cut(6).unwrap();
    let mut receipt = depth.seal().unwrap();
    receipt.mark_flushed().unwrap();
    let token = receipt.id().completion(CompletionSource::WGPU, 1);
    let mut proof = receipt.mark_submitted(&[token]).unwrap();
    assert_eq!(
        proof.take_visible_buffers(owner).unwrap(),
        [(target, buffer.id())]
    );
    assert_eq!(proof.take_geometry_cut(owner).unwrap(), Some(6));
    assert_eq!(
        proof.take_geometry_draws(owner).unwrap(),
        [(resident.lease().id(), false)]
    );
    assert!(retirement.complete(token));

    for (mode, expected) in [(0, Some(7)), (1, None), (2, None)] {
        let mut frame = session.begin_frame(1).unwrap();
        let pass = frame
            .add_pass(Phase::Draw, ExecutionLane::WGPU, &[])
            .unwrap();
        frame
            .record_geometry(pass, &resident, 0..4, 0..6, true)
            .unwrap();
        frame.record_geometry_cut(7).unwrap();
        frame.record_geometry_cut(7).unwrap();
        assert!(matches!(
            frame.record_geometry_cut(8),
            Err(SessionError::StaleTarget)
        ));
        let mut receipt = frame.seal().unwrap();
        if mode == 1 {
            receipt = receipt.defer().unwrap().reopen().unwrap().seal().unwrap();
        }
        receipt.mark_flushed().unwrap();
        if mode == 2 {
            intent.revoke();
        }
        let token = receipt.id().completion(CompletionSource::WGPU, 1);
        let mut proof = receipt.mark_submitted(&[token]).unwrap();
        assert_eq!(proof.take_geometry_cut(owner).unwrap(), expected);
        assert_eq!(proof.take_geometry_cut(owner).unwrap(), None);
        assert_eq!(
            proof.take_geometry_draws(owner).unwrap().len(),
            usize::from(expected.is_some())
        );
        assert!(retirement.complete(token));
    }
}

#[test]
fn geometry_batch_rotates_and_an_owed_large_page_waits_for_a_fitting_grant() {
    let pages: [_; MAX_GEOMETRY_BATCH] = std::array::from_fn(|i| {
        batch_intent(false, 1, i as u32 + 1, if i == 1 { 192 } else { 64 })
    });
    let last = Arc::downgrade(&pages[1]);
    let mut owed = Some(last.clone());
    let mut batch = pages.clone().map(Some);
    assert!(!order_geometry_batch(
        &mut batch,
        &mut owed,
        Some(&last),
        BYTES
    ));
    assert!(owed.is_some());
    assert_eq!(batch.map(|page| page.unwrap().key().key.part), [3, 4, 1, 2]);

    let mut batch = pages.clone().map(Some);
    assert!(order_geometry_batch(
        &mut batch,
        &mut owed,
        Some(&last),
        pages[1].bytes()
    ));
    assert_eq!(batch.map(|page| page.unwrap().key().key.part), [2, 3, 4, 1]);

    // Same key, different intent. A new revision or proposal never inherits the turn.
    let mut batch = [Some(batch_intent(false, 1, 2, 192)), None, None, None];
    assert!(!order_geometry_batch(
        &mut batch,
        &mut owed,
        Some(&last),
        u64::MAX
    ));
    assert!(owed.is_none());
}

#[test]
fn visibility_proof_yields_once_to_an_existing_root_budget_wait() {
    use std::sync::mpsc;
    use std::time::Duration;

    let global = Budget::new(BUDGET);
    let ledger = Budget::new(BUDGET);
    let hub = StreamHub::new(global.clone(), StreamLimits::default()).unwrap();
    let (send, wake) = mpsc::channel();
    let consumer = hub
        .subscribe(Arc::new(move || {
            let _ = send.send(());
        }))
        .unwrap();
    let mut session =
        StreamSession::new(consumer, ledger.clone(), SessionLimits::default()).unwrap();
    let _retire = session.attach_host().unwrap();
    session.activate_device(1).unwrap();
    let prior = intent(true, 1);
    let proposal = GeometryIntent::new(prior.target(), 1, prior.key(), 48, 144, 3, true).unwrap();
    let mut frame = session.begin_frame(1).unwrap();
    let upload = frame
        .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
        .unwrap();
    let prepared = session.prepare_geometry(proposal).unwrap().unwrap();
    let page = frame.stage_geometry(upload, prepared, ()).unwrap();
    let mut bytes = vec![0; 144];
    for index in 0_u32..3 {
        bytes.extend_from_slice(&index.to_le_bytes());
    }

    let baseline = global.used();
    session.capture_visibility_proof(&page, &bytes);
    assert_eq!(
        session.visibility_positions(&page).as_deref(),
        Some(&[[0.0; 3]; 3][..])
    );
    assert!(global.used().cpu > baseline.cpu);
    let hope = Cost {
        cpu: global.cap().cpu - baseline.cpu,
        ..Cost::default()
    };
    assert!(global.reserve(hope).is_err());
    assert!(session.visibility_proof_room(0));
    session
        .texture_wait(TextureWait::GeometryRoots, Some((hope, Cost::default())))
        .unwrap();
    session.prune_visibility_proof();
    wake.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(session.visibility_positions(&page).is_none());
    let available = global.reserve(hope).unwrap();
    drop(available);
    assert_eq!(
        wake.recv_timeout(Duration::from_millis(40)),
        Err(mpsc::RecvTimeoutError::Timeout)
    );
    assert_eq!(global.used(), baseline);
    drop(frame);
    drop(page);
    assert_eq!(ledger.used(), Cost::default());
}

#[derive(Clone, Copy, Debug)]
enum WaitTopology {
    SameHub,
    SharedGlobal,
    SharedDevice,
}

fn assert_shared_proof_yields(topology: WaitTopology, slot: TextureWait, full: bool, pinned: bool) {
    use std::sync::mpsc;

    let global = Budget::new(BUDGET);
    let ledger = Budget::new(BUDGET);
    let mut device_only = false;
    let (other_global, other_device) = match topology {
        WaitTopology::SameHub | WaitTopology::SharedGlobal => (global.clone(), Budget::new(BUDGET)),
        WaitTopology::SharedDevice => {
            device_only = true;
            (Budget::new(BUDGET), ledger.clone())
        }
    };
    let hub = StreamHub::new(global.clone(), StreamLimits::default()).unwrap();
    let other_hub = match topology {
        WaitTopology::SameHub => None,
        _ => Some(StreamHub::new(other_global.clone(), StreamLimits::default()).unwrap()),
    };
    let (send, wake) = mpsc::channel();
    let consumer = hub
        .subscribe(Arc::new(move || {
            let _ = send.send(());
        }))
        .unwrap();
    let mut session =
        StreamSession::new(consumer, ledger.clone(), SessionLimits::default()).unwrap();
    let _retire = session.attach_host().unwrap();
    session.activate_device(1).unwrap();
    let (other_send, other_wake) = mpsc::channel();
    let other_consumer = other_hub
        .as_ref()
        .unwrap_or(&hub)
        .subscribe(Arc::new(move || {
            let _ = other_send.send(());
        }))
        .unwrap();
    let mut other = StreamSession::new(
        other_consumer,
        other_device.clone(),
        SessionLimits::default(),
    )
    .unwrap();
    let _other_retire = other.attach_host().unwrap();
    other.activate_device(1).unwrap();

    let prior = intent(true, 1);
    let proposal = GeometryIntent::new(prior.target(), 1, prior.key(), 48, 144, 3, true).unwrap();
    let mut frame = session.begin_frame(1).unwrap();
    let upload = frame
        .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
        .unwrap();
    let prepared = session.prepare_geometry(proposal).unwrap().unwrap();
    let page = frame.stage_geometry(upload, prepared, ()).unwrap();
    let mut bytes = vec![0; 144];
    for index in 0_u32..3 {
        bytes.extend_from_slice(&index.to_le_bytes());
    }

    let global_baseline = global.used();
    let device_baseline = ledger.used();
    let (needed, baseline) = if device_only {
        (&other_device, device_baseline)
    } else {
        (&other_global, global_baseline)
    };
    session.capture_visibility_proof(&page, &bytes);
    assert_eq!(
        session.visibility_positions(&page).as_deref(),
        Some(&[[0.0; 3]; 3][..])
    );
    let available = needed.cap().cpu - needed.used().cpu;
    let proof = needed.used().cpu - baseline.cpu;
    assert!(available >= 256 << 10);
    assert!(proof > 1);
    let desired = available + if full { proof } else { 1 };
    let cpu = |cpu| Cost {
        cpu,
        ..Cost::default()
    };
    let none = Cost::default();
    let (cost, device_cost) = if device_only {
        (none, cpu(desired))
    } else {
        (cpu(desired), none)
    };
    assert!(needed.reserve(cpu(desired)).is_err());
    assert!(session.visibility_proof_room(0));
    let pin = pinned.then(|| session.visibility_positions(&page).unwrap());
    other.texture_wait(slot, Some((cost, device_cost))).unwrap();
    // Registration has already attempted relief with the exact predicate.
    assert!(session.visibility_positions(&page).is_none());
    if let Some(pin) = pin {
        assert_eq!(&*pin, &[[0.0; 3]; 3]);
        assert!(needed.used().cpu > baseline.cpu);
        assert!(needed.reserve(cpu(desired)).is_err());
        assert!(other_wake.try_recv().is_err());
        drop(pin);
    }
    other_wake
        .recv_timeout(Duration::from_secs(2))
        .expect("waiting consumer wakes without servicing the idle proof owner");
    assert!(wake.try_recv().is_err());
    let global_reserved = other_global.reserve(cost).unwrap();
    let device_reserved = other_device.reserve(device_cost).unwrap();
    drop((global_reserved, device_reserved));
    assert_eq!(
        other_wake.recv_timeout(Duration::from_millis(40)),
        Err(mpsc::RecvTimeoutError::Timeout)
    );
    assert_eq!(global.used(), global_baseline, "{topology:?}");
    assert_eq!(ledger.used(), device_baseline, "{topology:?}");
}

#[test]
fn idle_visibility_owner_yields_to_a_different_consumer() {
    for topology in [
        WaitTopology::SameHub,
        WaitTopology::SharedGlobal,
        WaitTopology::SharedDevice,
    ] {
        for slot in [TextureWait::GeometryRoots, TextureWait::Capture] {
            for full in [false, true] {
                assert_shared_proof_yields(topology, slot, full, false);
            }
        }
    }
}

#[test]
fn visibility_proof_pin_remains_charged_until_its_last_reader_releases() {
    for topology in [WaitTopology::SharedGlobal, WaitTopology::SharedDevice] {
        assert_shared_proof_yields(topology, TextureWait::GeometryRoots, true, true);
    }
}

#[test]
fn visibility_proof_rolls_back_if_the_second_ledger_registry_is_full() {
    use crate::streaming::budget::OptionalCpuRetention;

    struct Unavailable;
    impl OptionalCpuRetention for Unavailable {
        fn detach(&self) -> bool {
            false
        }
    }

    let global = Budget::new(BUDGET);
    let device = Budget::new(BUDGET);
    let hub = StreamHub::new(global.clone(), StreamLimits::default()).unwrap();
    let consumer = hub.subscribe(Arc::new(|| {})).unwrap();
    let mut session =
        StreamSession::new(consumer, device.clone(), SessionLimits::default()).unwrap();
    let _retire = session.attach_host().unwrap();
    session.activate_device(1).unwrap();
    let prior = intent(true, 1);
    let proposal = GeometryIntent::new(prior.target(), 1, prior.key(), 48, 144, 3, true).unwrap();
    let mut frame = session.begin_frame(1).unwrap();
    let upload = frame
        .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
        .unwrap();
    let prepared = session.prepare_geometry(proposal).unwrap().unwrap();
    let page = frame.stage_geometry(upload, prepared, ()).unwrap();
    let mut bytes = vec![0; 144];
    for index in 0_u32..3 {
        bytes.extend_from_slice(&index.to_le_bytes());
    }
    let global_baseline = global.used();
    let device_baseline = device.used();
    let full: [Arc<dyn OptionalCpuRetention>; 8] =
        std::array::from_fn(|_| Arc::new(Unavailable) as Arc<dyn OptionalCpuRetention>);
    for item in &full {
        assert!(device.register_optional_cpu(item));
    }
    let full_baseline = device.used();
    session.capture_visibility_proof(&page, &bytes);
    assert!(session.visibility_positions(&page).is_none());
    assert_eq!(global.used(), global_baseline);
    assert_eq!(device.used(), full_baseline);

    for item in full {
        device.unregister_optional_cpu(item.as_ref());
    }
    session.capture_visibility_proof(&page, &bytes);
    assert!(session.visibility_positions(&page).is_some());
    session.discard_visibility_proof();
    assert_eq!(global.used(), global_baseline);
    assert_eq!(device.used(), device_baseline);
}
