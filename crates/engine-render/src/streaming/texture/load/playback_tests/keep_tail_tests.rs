#![cfg(test)]

use super::*;
use crate::streaming::Event;

fn goal(host: &mut Harness, handle: TextureHandle, pixels: f32, expected: u32) {
    host.visible(handle, [pixels; 2], 0);
    assert_eq!(
        host.runtime.resident_info(handle).unwrap().requested_base,
        Some(expected)
    );
}

fn source_gate(host: &Harness, key: Key) -> (Receiver<()>, mpsc::Sender<()>) {
    let (entered, read) = mpsc::channel();
    let (release, proceed) = mpsc::channel();
    *host.source.gate.lock().unwrap() = Some(ReadGate {
        key,
        entered,
        release: proceed,
    });
    (read, release)
}

fn wait_for_ticket(host: &mut Harness, key: Key) -> (RequestId, TargetStamp, ResourceKey) {
    host.progress(|host| {
        let ticket = host.runtime.demand.probe_view_build()?.ticket?;
        (ticket.2.key == key).then_some(ticket)
    })
}

fn wait_for_worker(host: &Harness) {
    let deadline = Instant::now() + TIMEOUT;
    while host._hub.stats().jobs != 0 {
        host.wake
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .unwrap();
    }
}

fn claim_page(host: &Harness, expected: (RequestId, TargetStamp, ResourceKey)) -> PageLease {
    let mut page = None;
    let report = host
        .session
        .texture_consumer()
        .drain_mixed(1, CEILING, |event| {
            let Event::Page {
                request,
                target,
                key,
                result,
            } = event
            else {
                panic!("expected a cooked page");
            };
            assert_eq!((request, target, key), expected);
            page = Some(result.unwrap());
        });
    assert_eq!(report.count, 1);
    page.unwrap()
}

fn deliver(
    host: &mut Harness,
    (request, target, key): (RequestId, TargetStamp, ResourceKey),
    page: PageLease,
) {
    host.runtime.deliver(
        host.session.texture_consumer(),
        request,
        target,
        key,
        Ok(page),
    );
}

#[test]
fn equivalent_goals_keep_the_original_tail_through_delivery_and_publication() {
    let mut host = Harness::new(
        playback_pack_with_target(Fault::None, None, [160; 2]),
        ASTC,
        GPU_CAP,
    );
    let (scene, instance) = host.install();
    let handle = instance.textures()[0].handle();
    let first = TEST_ASSET.variant(0).mip_key(6);
    let (entered, release) = source_gate(&host, first);

    goal(&mut host, handle, 40.0, 2);
    let original_ticket = wait_for_ticket(&mut host, first);
    entered.recv_timeout(TIMEOUT).unwrap();
    let original = host
        .runtime
        .demand
        .probe_view_build()
        .unwrap()
        .intent
        .unwrap();
    let retained = host.runtime.stats().retained_cpu_bytes;
    let faults = host.runtime.stats().faults;

    goal(&mut host, handle, 40.0, 1);
    assert_eq!(
        host.runtime.demand.probe_view_build().unwrap().ticket,
        Some(original_ticket)
    );
    assert_eq!(host.runtime.stats().retained_cpu_bytes, retained);
    release.send(()).unwrap();

    wait_for_worker(&host);
    goal(&mut host, handle, 20.0, 2);
    assert_eq!(
        host.runtime.demand.probe_view_build().unwrap().ticket,
        Some(original_ticket)
    );
    let page = claim_page(&host, original_ticket);
    deliver(&mut host, original_ticket, page);
    goal(&mut host, handle, 40.0, 1);
    let partial = host.runtime.demand.probe_view_build().unwrap();
    assert!(partial.ticket.is_none());
    assert_eq!(partial.accepted, 1);
    assert!(Arc::ptr_eq(&partial.intent.unwrap(), &original));

    let tail = host.ready_for(handle);
    assert!(Arc::ptr_eq(&tail, &original));
    let mut frame = host.session.begin_frame(8).unwrap();
    let pass = frame
        .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
        .unwrap();
    let pending = host.session.prepare_texture(tail.clone()).unwrap().unwrap();
    frame.stage_texture(pass, pending, ()).unwrap();
    goal(&mut host, handle, 20.0, 2);
    assert!(Arc::ptr_eq(&host.ready_for(handle), &original));
    assert!(host.runtime.proposal_current(&original));

    let epoch = host.runtime.allocate_view_epoch().unwrap();
    let mut receipt = frame.seal().unwrap();
    receipt.mark_flushed().unwrap();
    let token = receipt.id().completion(CompletionSource::WGPU, 1);
    let mut submitted = receipt.mark_submitted(&[token]).unwrap();
    let candidate = submitted
        .take_textures(host.session.owner())
        .unwrap()
        .pop()
        .unwrap();
    assert!(Arc::ptr_eq(candidate.intent(), &original));
    assert!(host.runtime.publish(candidate, epoch, 1));
    assert!(host.retirement.complete(token));
    host.clock = 1;
    host.settle();
    let info = host.runtime.resident_info(handle).unwrap().image.unwrap();
    assert_eq!(
        (info.source_base, info.last_level, info.mip_count),
        (4, 6, 3)
    );
    assert!(!info.visible_use);
    assert_eq!(
        host.content_reads()
            .into_iter()
            .filter(|key| key.kind == ktx2::KTX2_MIP_KIND)
            .map(|key| key.part)
            .collect::<Vec<_>>(),
        [6, 5, 4]
    );
    let stats = host.runtime.stats();
    assert_eq!(
        (
            stats.fresh_mip_bytes,
            stats.delivered_mip_bytes,
            stats.shared_mip_bytes
        ),
        (48, 48, 0)
    );
    assert_eq!(stats.discarded_late_bytes, 0);
    assert_eq!(stats.faults, faults);

    while host.wake.try_recv().is_ok() {}
    assert!(matches!(
        host.wake.recv_timeout(Duration::from_millis(20)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
    host.accept_frame(None, &[handle]);
    let detail = host.ready_for(handle);
    assert_eq!(detail.key().key.part, 3);
    assert!(host.runtime.unbind_cooked(&host.session, &scene, &instance));
    drop(instance);
    drop(scene);
    host._hub.trim(0);
    assert_eq!(host.runtime.stats().retained_cpu_bytes, 0);
    assert_eq!(host.runtime.stats().device_used, Cost::default());
    assert!(host._hub.forget_source(TEST_SOURCE).unwrap());
}

#[test]
fn equivalent_goal_keeps_the_original_prefix_ticket() {
    let mut host = Harness::new(playback_pack(Fault::None, false), ASTC, GPU_CAP);
    let (_, instance) = host.install();
    let handle = instance.textures()[0].handle();
    let prefix = TEST_ASSET.variant(0).prefix_key();
    let (entered, release) = source_gate(&host, prefix);
    goal(&mut host, handle, 20.0, 2);
    let original = wait_for_ticket(&mut host, prefix);
    entered.recv_timeout(TIMEOUT).unwrap();
    goal(&mut host, handle, 40.0, 1);
    assert_eq!(
        host.runtime.demand.probe_view_build().unwrap().ticket,
        Some(original)
    );
    release.send(()).unwrap();
    assert_eq!(host.ready_for(handle).key().key.part, 4);
    assert_eq!(
        host.content_reads()
            .iter()
            .filter(|&&key| key == prefix)
            .count(),
        1
    );
}

#[test]
fn real_invalidations_reject_a_claimed_old_mip_ticket() {
    for reason in [
        "hidden",
        "explicit",
        "environment",
        "ceiling",
        "rebind",
        "device",
    ] {
        let mut host = Harness::new(playback_pack(Fault::None, false), ASTC, GPU_CAP);
        let (scene, instance) = host.install();
        let texture = instance.textures()[0];
        let handle = texture.handle();
        goal(&mut host, handle, 40.0, 1);
        let ticket = wait_for_ticket(&mut host, TEST_ASSET.variant(0).mip_key(6));
        let original = host
            .runtime
            .demand
            .probe_view_build()
            .unwrap()
            .intent
            .unwrap();
        wait_for_worker(&host);
        let page = claim_page(&host, ticket);
        match reason {
            "hidden" => assert!(host.runtime.clear_view(&host.session, 0)),
            "explicit" => host
                .runtime
                .request_texture_base(&host.session, &scene, texture, Some(2))
                .unwrap(),
            "environment" => assert!(
                host.runtime
                    .set_environment(&host.session, Some((handle, 2)))
            ),
            "ceiling" => host.runtime.set_service_ceiling(&host.session, 32).unwrap(),
            "rebind" => {
                assert!(host.runtime.unbind_cooked(&host.session, &scene, &instance));
                host.runtime
                    .bind_cooked(&host.session, &scene, &instance)
                    .unwrap();
            }
            "device" => {
                host.runtime.validate(&host.session, &scene, 9);
            }
            _ => panic!("unrecognized invalidation"),
        }
        assert!(!original.current(), "{reason}");
        assert!(host.runtime.demand.probe_view_build().is_none(), "{reason}");
        let late = page.bytes().len() as u64;
        deliver(&mut host, ticket, page);
        assert!(host.runtime.ready().next().is_none(), "{reason}");
        assert!(host.runtime.resident(handle).is_none(), "{reason}");
        let stats = host.runtime.stats();
        assert_eq!(stats.discarded_late_bytes, late, "{reason}");
        assert_eq!(stats.delivered_mip_bytes, 0, "{reason}");
        assert_eq!(stats.staged_bytes, 0, "{reason}");
        assert_eq!(stats.published_bytes, 0, "{reason}");
    }
}

#[test]
fn detail_goal_change_keeps_the_published_allocation_until_replacement() {
    let mut host = Harness::new(playback_pack(Fault::None, false), ASTC, GPU_CAP);
    let (_, instance) = host.install();
    let handle = instance.textures()[0].handle();
    goal(&mut host, handle, 40.0, 1);
    let tail = host.ready_for(handle);
    host.accept_frame(Some(tail), &[handle]);
    let allocation = host.runtime.resident(handle).unwrap().lease.id();

    let ticket = wait_for_ticket(&mut host, TEST_ASSET.variant(0).mip_key(3));
    let obsolete = host
        .runtime
        .demand
        .probe_view_build()
        .unwrap()
        .intent
        .unwrap();
    wait_for_worker(&host);
    let page = claim_page(&host, ticket);
    goal(&mut host, handle, 5.0, 4);
    assert!(!obsolete.current());
    let delivered = host.runtime.stats().delivered_mip_bytes;
    let late = page.bytes().len() as u64;
    deliver(&mut host, ticket, page);
    assert_eq!(host.runtime.stats().discarded_late_bytes, late);
    assert_eq!(host.runtime.stats().delivered_mip_bytes, delivered);
    host.settle();
    assert!(host.runtime.ready().next().is_none());
    assert_eq!(
        host.runtime.resident(handle).unwrap().lease.id(),
        allocation
    );

    goal(&mut host, handle, 40.0, 1);
    let replacement = host.ready_for(handle);
    assert!(!Arc::ptr_eq(&replacement, &obsolete));
    assert_eq!(
        host.runtime.resident(handle).unwrap().lease.id(),
        allocation
    );
    host.accept_frame(Some(replacement), &[handle]);
    assert_ne!(
        host.runtime.resident(handle).unwrap().lease.id(),
        allocation
    );
}

#[test]
fn equivalent_goal_keeps_the_original_capture_wait_parked() {
    let mut host = Harness::new(
        playback_pack_with_target(Fault::None, None, [160; 2]),
        ASTC,
        GPU_CAP,
    );
    let (_, instance) = host.install();
    let handle = instance.textures()[0].handle();
    let (_, device) = host.session.texture_ledgers();
    let pressure = device
        .reserve(Cost {
            gpu: GPU_CAP.gpu - 47,
            ..Cost::default()
        })
        .unwrap();
    goal(&mut host, handle, 40.0, 2);
    host.progress(|host| {
        let failure = host.runtime.resident_info(handle)?.last_failure?;
        matches!(failure.reason, Rejection::Budget).then_some(())
    });
    assert!(host.runtime.demand.probe_view_build().is_none());
    let reads = host.content_reads();
    goal(&mut host, handle, 40.0, 1);
    assert_eq!(
        host.runtime.resident_info(handle).unwrap().state,
        crate::streaming::texture::TextureState::Reading
    );
    host.settle();
    assert_eq!(host.content_reads(), reads);
    drop(pressure);
    assert_eq!(host.ready_for(handle).key().key.part, 4);
}
