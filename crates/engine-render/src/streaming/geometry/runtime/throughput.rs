#![cfg(test)]

use super::*;
use crate::streaming::Event;
use crate::streaming::session::PageClient;
use std::sync::atomic::AtomicUsize;

pub(super) fn deliver_window(rig: &mut Rig, count: usize) {
    let consumer = rig.session.texture_consumer();
    let deadline = Instant::now() + TIMEOUT;
    let mut delivered = Vec::new();
    while delivered.len() < count {
        consumer.drain_mixed(count as u32, CEILING * count as u64, |event| {
            if let Event::Page {
                request,
                target,
                key,
                result,
            } = event
            {
                delivered.push((request, target, key, result));
            }
        });
        if delivered.len() < count {
            rig.wake
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .unwrap();
        }
    }
    assert_eq!(delivered.len(), count);
    delivered.sort_unstable_by_key(|event| event.2.key.part);
    let depth = rig.geometry.window_depth();
    for (request, target, key, result) in delivered.into_iter().rev() {
        assert!(rig.geometry.accepts(request));
        // A mismatched callback never consumes a valid outstanding slot.
        let mut wrong = target;
        wrong.request_epoch = wrong.request_epoch.wrapping_add(1);
        rig.geometry
            .deliver(consumer, request, wrong, key, Err(StreamError::Closed));
        assert!(rig.geometry.accepts(request));
        rig.geometry.deliver(consumer, request, target, key, result);
        assert!(!rig.geometry.accepts(request));
        assert_eq!(rig.geometry.window_depth(), depth);
    }
}

#[test]
fn dense_file_window_is_opt_in_bounded_and_cancelable() {
    use crate::streaming::{FileSource, Source};
    use engine_core::mesh::StandardVertex;
    use engine_core::{Indices, MeshData};

    let mut vertices = Vec::new();
    for triangle in 0..12 {
        let x = triangle as f32 * 2.0;
        for [x, y] in [[x, 0.0], [x + 1.0, 0.0], [x, 1.0]] {
            vertices.push(StandardVertex::new(
                [x, y, 0.0],
                [0.0, 0.0, 1.0],
                [x, y],
                [1.0; 4],
            ));
        }
    }
    let mesh =
        MeshData::from_standard_vertices(vertices, Some(Indices::U32((0..36).collect()))).unwrap();
    let model = ModelData {
        primitives: vec![ModelPrimitive {
            mesh: Arc::new(mesh),
            material: None,
            transform: Mat4::IDENTITY,
            name: None,
        }],
        ..ModelData::default()
    };
    let geometry = GeometryCompiler::compile(
        ASSET,
        &model,
        &[],
        GeometryLimits {
            max_page_bytes: 400,
            ..GeometryLimits::default()
        },
    )
    .unwrap();
    let file = pack_file(&geometry);

    for (policy, file_backed, delivery_cap, depth, status) in [
        (
            GeometryScheduling::Standard,
            true,
            12,
            4,
            GeometrySchedulingStatus::Standard,
        ),
        (
            GeometryScheduling::DenseFile,
            false,
            12,
            4,
            GeometrySchedulingStatus::DenseFile,
        ),
        (
            GeometryScheduling::DenseFile,
            true,
            4,
            4,
            GeometrySchedulingStatus::HubCapacity,
        ),
        (
            GeometryScheduling::DenseFile,
            true,
            12,
            11,
            GeometrySchedulingStatus::DenseFile,
        ),
    ] {
        let source: Arc<dyn Source> = if file_backed {
            Arc::new(FileSource::open(SOURCE, &file.0).unwrap())
        } else {
            Arc::new(MemorySource::new(
                SOURCE,
                std::fs::read(&file.0).unwrap().into(),
            ))
        };
        let Some(mut rig) = Rig::with_source(source, 4096, 32, policy, delivery_cap) else {
            return;
        };
        assert!(matches!(
            rig.session.set_geometry_scheduling(policy),
            Err(SessionError::HostAlreadyAttached)
        ));
        rig.bind().unwrap();
        let consumer = rig.session.texture_consumer();
        assert!(!rig.geometry.advance(consumer, 32));
        assert_eq!(rig.geometry.window_depth(), depth);
        let stats = rig.geometry.stats();
        assert_eq!(stats.requested_pages, depth as u64);
        assert_eq!(stats.scheduling_peak_window, depth as u32);
        assert_eq!(stats.scheduling_status, status);
        deliver_window(&mut rig, depth);
        assert_eq!(rig.geometry.ready().count(), depth);
        assert_eq!(rig.geometry.upload_page_limit(0), depth.min(8));
        assert!(rig.geometry.cut().is_empty());

        let stale = rig.geometry.ready().next().unwrap().clone();
        assert!(rig.geometry.unbind(&rig.session, &rig.scene, &rig.instance));
        assert!(!stale.current());
        assert_eq!(rig.geometry.window_depth(), 0);
        assert_eq!(rig.global.used().gpu, 0);
        assert_eq!(rig.device.used().staging, 0);
        rig.prior_wakes();
        rig.quiet();

        rig.bind().unwrap();
        for completed in 0..12 {
            assert!(
                rig.geometry.cut().is_empty(),
                "cut activated at {completed}"
            );
            rig.upload();
        }
        assert_eq!(rig.geometry.cut().draw_page_count(), 12);
        assert_eq!(rig.geometry.stats().published_pages, 12);
        rig.draw(true, true);
        // Manual receipt submission bypasses the host's normal callback pump.
        rig.prior_wakes();
        rig.quiet();
    }
}

#[test]
fn four_requested_pages_decode_in_reverse_order_and_publish_as_one_cut() {
    let Some(mut rig) = Rig::new(packed(&roots(4), None), 4096, 32) else {
        return;
    };
    rig.bind().unwrap();
    let consumer = rig.session.texture_consumer();
    assert!(!rig.geometry.advance(consumer, 4));
    assert_eq!(rig.geometry.window_depth(), 4);
    assert_eq!(rig.geometry.stats().requested_pages, 4);
    assert_eq!(rig.geometry.ready().count(), 0);
    assert!(!rig.geometry.advance(consumer, 8));
    assert_eq!(rig.geometry.stats().requested_pages, 4);
    deliver_window(&mut rig, 4);
    let intents = rig.geometry.ready().cloned().collect::<Vec<_>>();
    assert_eq!(
        intents
            .iter()
            .map(|intent| intent.key().key.part)
            .collect::<Vec<_>>(),
        [4, 3, 2, 1]
    );
    let signals = Arc::new(AtomicUsize::new(0));
    let original = std::mem::replace(&mut rig.geometry.notify_service, Box::new(|| {}));
    let counted = signals.clone();
    rig.geometry.notify_service = Box::new(move || {
        counted.fetch_add(1, Ordering::Relaxed);
        original();
    });
    let mut frame = rig.session.begin_frame(GENERATION).unwrap();
    let pass = frame
        .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
        .unwrap();
    for intent in intents {
        rig.stage_into(&mut frame, pass, intent);
        assert!(rig.geometry.cut().is_empty());
    }
    assert_eq!(rig.geometry.window_depth(), 0);
    assert_eq!(signals.load(Ordering::Relaxed), 1);
    let revision = rig.geometry.selection_revision;
    rig.submit(frame, true);
    assert_eq!(rig.geometry.selection_revision - revision, 2);
    let cut = rig.geometry.cut_snapshot();
    assert_eq!(cut.epoch(), 1);
    assert_eq!(cut.draw_page_count(), 4);
    for mesh in 0..4 {
        let (slot, pages) = cut.draw_pages(rig.mesh(mesh)).unwrap();
        assert_eq!(slot, mesh);
        assert_eq!(pages.len(), 1);
    }
    let counts = rig.geometry.stats();
    assert_eq!(counts.requested_pages, 4);
    assert_eq!(counts.published_pages, 4);
    assert_eq!(counts.requested_bytes, counts.fresh_read_bytes);
    assert_eq!(counts.delivered_bytes, counts.fresh_read_bytes);
    assert_eq!(counts.late_bytes + counts.rejected_bytes, 0);
    rig.quiet();
}

#[test]
fn optional_window_drains_under_retained_pressure_and_wakes_when_upload_opens_room() {
    let Some(mut rig) = Rig::new(packed(&roots(6), None), 4096, 32) else {
        return;
    };
    rig.bind().unwrap();
    let consumer = rig.session.texture_consumer();
    let need = rig.geometry.root_room(consumer).unwrap().unwrap();
    let ledger = rig.geometry.retained.clone();
    let hold = ledger
        .reserve(pages::cpu(
            ledger.cap().cpu - ledger.used().cpu - need.retained.cpu,
        ))
        .unwrap();
    rig.geometry.advance(consumer, 8);
    assert_eq!(rig.geometry.window_depth(), 1);
    assert_eq!(rig.geometry.stats().canceled_pages, 0);
    deliver_window(&mut rig, 1);
    assert_eq!(rig.geometry.stats().requested_pages, 1);
    while rig.wake.try_recv().is_ok() {}
    assert!(!rig.geometry.window_wake);
    let frame = rig.next_upload();
    assert!(rig.geometry.window_wake);
    rig.wake
        .recv_timeout(TIMEOUT)
        .expect("positive service opportunity after opening capture room");
    rig.submit(frame, true);
    assert_eq!(rig.geometry.stats().canceled_pages, 0);
    assert_eq!(rig.geometry.stats().published_pages, 1);
    assert!(rig.geometry.cut().is_empty());
    drop(hold);
    rig.until(|rig| rig.geometry.ready().count() == 4);
    for _ in 0..5 {
        rig.upload();
    }
    let counts = rig.geometry.stats();
    assert_eq!(counts.requested_pages, 6);
    assert_eq!(counts.published_pages, 6);
    assert_eq!(counts.canceled_pages, 0);
    rig.quiet();
}

#[test]
fn per_mesh_cursor_charges_only_matching_nodes_with_one_visit_per_step() {
    let Some(mut rig) = Rig::new(packed(&roots(6), None), 4096, 32) else {
        return;
    };
    rig.bind().unwrap();
    rig.geometry.policy.max_view_samples = 1;
    let view = 12;
    let sample = GeometrySample {
        view,
        mesh: rig.mesh(4),
        node: rig.scene.resolve(rig.instance.nodes()[4]).unwrap(),
        instance: 0,
        placement: None,
        population_revision: None,
        model: Mat4::IDENTITY,
        view_matrix: Mat4::IDENTITY,
        projection: Mat4::IDENTITY,
        extent: [100, 100],
        perspective: false,
        near: 0.1,
        bias: 1.0,
        color: true,
    };
    for _ in 0..6 {
        rig.geometry.begin_view(view, true).unwrap();
        assert!(rig.geometry.observe(sample));
        assert!(!rig.geometry.spend_view_scan(view));
        rig.geometry.finish_view(&rig.session, view, true);
    }
    assert_eq!(rig.geometry.stats().placement_node_visits, 6);
}

#[test]
fn duplicate_bindings_charge_independent_pages_and_retire_out_of_order() {
    let Some(mut rig) = Rig::new(packed(&roots(2), None), 4096, 32) else {
        return;
    };
    rig.bind().unwrap();
    let asset = rig.scene.cooked_install(&rig.instance).unwrap().clone();
    let second = rig.scene.add_cooked(&asset).unwrap();
    rig.geometry
        .bind(&rig.session, &rig.scene, &second)
        .unwrap();
    let local_before = rig.geometry.retained.used().cpu;
    let global_before = rig.global.used().cpu;
    rig.geometry.advance(rig.session.texture_consumer(), 4);
    assert_eq!(rig.geometry.window_depth(), 4);
    let capture_cpu = rig
        .geometry
        .captures
        .iter()
        .flatten()
        .map(|capture| capture.charge.bytes())
        .sum::<u64>();
    assert_eq!(rig.geometry.retained.used().cpu - local_before, capture_cpu);
    assert!(rig.global.used().cpu >= global_before + capture_cpu);
    deliver_window(&mut rig, 4);
    let mut intents = rig.geometry.ready().cloned().collect::<Vec<_>>();
    intents.sort_unstable_by_key(|intent| intent.target().binding_epoch);
    for first in &intents[..2] {
        let second = intents[2..]
            .iter()
            .find(|second| second.key() == first.key())
            .unwrap();
        assert_ne!(first.target().slot, second.target().slot);
        assert!(!Arc::ptr_eq(first, second));
    }
    let payload_cpu = rig
        .geometry
        .ready_ids
        .iter()
        .flatten()
        .map(|&id| {
            let (install, page) = rig.geometry.locate(id).unwrap();
            let PageState::Ready(ready) = &rig.geometry.installs[install].pages[page].state else {
                panic!("valid ready slot is missing its reservation");
            };
            assert_eq!(ready.bytes_charge.bytes(), ready.bytes.capacity() as u64);
            ready.bytes_charge.bytes()
        })
        .sum::<u64>();
    let cpu_before_staging = rig.geometry.retained.used().cpu;
    let all_gpu = intents.iter().map(|intent| intent.bytes()).sum::<u64>();
    let mut receipts = Vec::new();
    let (batches, remainder) = intents.as_chunks::<2>();
    assert!(remainder.is_empty());
    for batch in batches {
        let mut frame = rig.session.begin_frame(GENERATION).unwrap();
        let pass = frame
            .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
            .unwrap();
        for intent in batch {
            rig.stage_into(&mut frame, pass, intent.clone());
        }
        let mut receipt = frame.seal().unwrap();
        receipt.mark_flushed().unwrap();
        let token = receipt.id().completion(CompletionSource::WGPU, 1);
        rig.gpu.queue().submit([]);
        let submitted = receipt.mark_submitted(&[token]).unwrap();
        receipts.push((token, submitted));
    }
    assert_eq!(
        cpu_before_staging - rig.geometry.retained.used().cpu,
        payload_cpu
    );
    assert_eq!(rig.device.used().gpu, all_gpu);
    assert_eq!(rig.global.used().gpu, all_gpu);
    assert!(rig.geometry.cut().is_empty());
    rig.gpu
        .device()
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let owner = rig.session.owner();
    let (second_done, mut second_proof) = receipts.pop().unwrap();
    assert!(rig.retirement.complete(second_done));
    let clock = rig.session.tick_use_clock();
    assert_eq!(
        rig.geometry.publish_batch(
            second_proof.take_geometry(owner).unwrap(),
            clock,
            &rig.session,
            false,
        ),
        2
    );
    assert_eq!(rig.geometry.cut().draw_page_count(), 2);
    assert!(rig.geometry.cut().pages(rig.mesh(0)).is_none());
    let (first_done, mut first_proof) = receipts.pop().unwrap();
    assert!(rig.geometry.unbind(&rig.session, &rig.scene, &rig.instance));
    assert!(first_proof.take_geometry(owner).unwrap().is_empty());
    assert_eq!(rig.device.used().gpu, all_gpu);
    assert!(rig.retirement.complete(first_done));
    assert_eq!(rig.device.used().gpu, rig.geometry.logical_bytes());
    let counts = rig.geometry.stats();
    assert_eq!(counts.requested_pages, 4);
    assert_eq!(counts.published_pages, 2);
    assert_eq!(
        counts.delivered_bytes,
        counts.fresh_read_bytes + counts.cache_hit_bytes
    );
    rig.quiet();
}

#[test]
fn a_revoked_sibling_in_a_submitted_window_does_not_block_another_complete_group() {
    let Some(mut rig) = Rig::new(packed(&compile(), None), 4096, 32) else {
        return;
    };
    rig.bind().unwrap();
    let asset = rig.scene.cooked_install(&rig.instance).unwrap().clone();
    let second = rig.scene.add_cooked(&asset).unwrap();
    rig.geometry
        .bind(&rig.session, &rig.scene, &second)
        .unwrap();
    let first_mesh = rig.mesh(0);
    let second_mesh = rig.scene.resolve(second.meshes()[0]).unwrap();
    rig.upload();
    rig.upload();

    let roots = rig.geometry.cut_snapshot();
    let mut draw = rig.session.begin_frame(GENERATION).unwrap();
    let pass = draw
        .add_pass(Phase::Draw, ExecutionLane::WGPU, &[])
        .unwrap();
    for mesh in [first_mesh, second_mesh] {
        for page in roots.pages(mesh).unwrap() {
            let last = page.meshlets.last().unwrap();
            draw.record_geometry(
                pass,
                &page.candidate,
                0..last.first_vertex + last.vertex_count,
                0..last.first_index + last.index_count,
                true,
            )
            .unwrap();
        }
    }
    draw.record_geometry_cut(roots.epoch()).unwrap();
    rig.submit(draw, true);
    rig.geometry.policy.max_view_samples = 8;
    rig.geometry.begin_view(1, true).unwrap();
    for (mesh, instance) in [(first_mesh, &rig.instance), (second_mesh, &second)] {
        assert!(rig.geometry.observe(GeometrySample {
            view: 1,
            mesh,
            node: rig.scene.resolve(instance.nodes()[0]).unwrap(),
            instance: 0,
            placement: None,
            population_revision: None,
            model: Mat4::IDENTITY,
            view_matrix: Mat4::IDENTITY,
            projection: Mat4::IDENTITY,
            extent: [640, 480],
            perspective: false,
            near: 0.1,
            bias: 1.0,
            color: true,
        }));
    }
    rig.geometry.finish_view(&rig.session, 1, true);
    rig.geometry.advance(rig.session.texture_consumer(), 4);
    assert_eq!(rig.geometry.window_depth(), 4);
    deliver_window(&mut rig, 4);
    let intents = rig.geometry.ready().cloned().collect::<Vec<_>>();
    let invalid = intents
        .iter()
        .find(|intent| intent.target().slot == first_mesh.index())
        .unwrap()
        .clone();
    let mut frame = rig.session.begin_frame(GENERATION).unwrap();
    let pass = frame
        .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
        .unwrap();
    for intent in intents {
        rig.stage_into(&mut frame, pass, intent);
    }
    let mut receipt = frame.seal().unwrap();
    receipt.mark_flushed().unwrap();
    rig.gpu.queue().submit([]);
    rig.gpu
        .device()
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let token = receipt.id().completion(CompletionSource::WGPU, 1);
    let mut proof = receipt.mark_submitted(&[token]).unwrap();
    assert!(rig.retirement.complete(token));
    rig.geometry
        .reject(&invalid, GeometryFailure::InvalidMetadata);
    let accepted = proof.take_geometry(rig.session.owner()).unwrap();
    assert_eq!(accepted.len(), 3);
    let clock = rig.session.tick_use_clock();
    assert_eq!(
        rig.geometry
            .publish_batch(accepted, clock, &rig.session, false),
        2
    );
    assert_eq!(rig.info().fallback, Some(GeometryFailure::InvalidMetadata));
    assert_eq!(rig.info().resident_pages, 1);
    assert_eq!(rig.geometry.cut().pages(first_mesh).unwrap().len(), 1);
    assert_eq!(rig.geometry.cut().pages(second_mesh).unwrap().len(), 2);
    assert_eq!(rig.geometry.cut().epoch(), roots.epoch() + 1);
    let stats = rig.geometry.stats();
    assert_eq!(stats.requested_pages, 6);
    assert_eq!(stats.published_pages, 4);
    // Prior root uploads, the draw, four manual broker deliveries and retirement
    // each could have caused a wake before reaching the settled observation.
    // Drain only callbacks already queued, without invoking service or rearming waits.
    let historical_wakes = rig.prior_wakes();
    eprintln!("multi-window settled check after draining {historical_wakes} earlier callbacks");
    rig.quiet();
}

#[test]
fn abandoned_upload_pressure_waits_for_that_receipt_and_preserves_other_roots() {
    let Some(mut rig) = Rig::new(packed(&roots(2), None), 624, 32) else {
        return;
    };
    rig.bind().unwrap();
    rig.upload();
    rig.upload();
    let old_cut = rig.geometry.cut_snapshot();
    let asset = rig.scene.cooked_install(&rig.instance).unwrap().clone();
    let second = rig.scene.add_cooked(&asset).unwrap();
    rig.geometry
        .bind(&rig.session, &rig.scene, &second)
        .unwrap();
    let second_mesh = rig.scene.resolve(second.meshes()[0]).unwrap();

    let mut receipt = rig.next_upload().seal().unwrap();
    receipt.mark_flushed().unwrap();
    rig.gpu.queue().submit([]);
    rig.gpu
        .device()
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let frame = receipt.id();
    let token = frame.completion(CompletionSource::WGPU, 1);
    let abandoned = receipt.mark_submitted(&[token]).unwrap();
    drop(abandoned);
    assert_eq!(rig.device.used().gpu, 468);

    rig.until(|rig| {
        rig.geometry
            .pressure_cohort
            .is_some_and(|cohort| cohort.held)
    });
    assert_eq!(rig.geometry.pressure_cohort.unwrap().through, frame.serial);
    assert_eq!(rig.geometry.stats().canceled_pages, 0);
    assert_eq!(rig.geometry.stats().retried_pages, 1);
    assert_eq!(
        rig.geometry.info(second_mesh).unwrap().state,
        GeometryState::PendingRoots
    );
    assert_eq!(rig.geometry.cut().epoch(), old_cut.epoch());
    assert_eq!(rig.geometry.cut().draw_page_count(), 2);
    rig.until(|rig| rig.geometry.ready().count() == 1);
    let mut newer = rig.next_upload().seal().unwrap();
    newer.mark_flushed().unwrap();
    rig.gpu.queue().submit([]);
    rig.gpu
        .device()
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let newer_token = newer.id().completion(CompletionSource::WGPU, 1);
    let mut newer_proof = newer.mark_submitted(&[newer_token]).unwrap();
    assert!(newer.id().serial > frame.serial);
    assert_eq!(rig.device.used().gpu, 624);
    let requests = rig.geometry.stats().requested_pages;
    rig.wake.try_iter().for_each(drop);
    // With the foreign frame held, a service grant cannot consume the next root
    // request or manufacture a budget notification.
    let report = rig
        .session
        .service_with_pages(8, CEILING, &mut rig.geometry);
    assert_eq!(report.count, 0);
    assert!(!report.more);
    assert_eq!(rig.geometry.stats().requested_pages, requests);
    assert!(rig.wake.recv_timeout(Duration::from_millis(40)).is_err());

    assert!(rig.retirement.complete(token));
    rig.wake
        .recv_timeout(TIMEOUT)
        .expect("physical GPU retirement wake");
    assert_eq!(rig.device.used().gpu, 468);
    rig.upload();
    assert_eq!(rig.geometry.cut().draw_page_count(), 2);
    assert_eq!(rig.session.stats().held_frames, 1);
    let candidates = newer_proof.take_geometry(rig.session.owner()).unwrap();
    let clock = rig.session.tick_use_clock();
    assert_eq!(
        rig.geometry
            .publish_batch(candidates, clock, &rig.session, false),
        1
    );
    assert!(rig.retirement.complete(newer_token));
    assert_eq!(rig.geometry.cut().draw_page_count(), 4);
    assert_eq!(
        rig.geometry.info(second_mesh).unwrap().state,
        GeometryState::Resident
    );
    assert_eq!(rig.geometry.stats().requested_pages, 5);
    assert_eq!(rig.geometry.stats().published_pages, 4);
    assert_eq!(rig.geometry.stats().canceled_pages, 0);
    assert!(
        rig.geometry
            .pressure_cohort
            .is_none_or(|cohort| !cohort.held)
    );
    drop(old_cut);
    rig.quiet();
}
