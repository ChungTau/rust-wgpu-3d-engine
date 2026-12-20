#![cfg(test)]

use super::*;

fn quiet_before_relief(host: &Harness) {
    while host.wake.try_recv().is_ok() {}
    assert!(host.wake.recv_timeout(Duration::from_millis(30)).is_err());
}

#[test]
fn recovery_single_gpu_byte_wakes_a_prefix_blocked_on_retention() {
    let mut host = Harness::new(playback_pack(Fault::None, true), ASTC, GPU_CAP);
    let (scene, [first, _], [older, younger]) = two_ready(&mut host);
    let (_, device) = host.session.texture_ledgers();
    let mut gpu = device
        .reserve(Cost {
            gpu: GPU_CAP.gpu - 2,
            ..Cost::default()
        })
        .unwrap();
    let retained = host.runtime.loads.retained.clone();
    let _hold = retained
        .reserve(cpu(retained.cap().cpu - retained.used().cpu))
        .unwrap();
    let small = first.textures()[1];
    host.runtime.set_upload_allowance(4);
    host.runtime
        .request_texture_base(&host.session, &scene, small, Some(2))
        .unwrap();
    let before = host.content_reads().len();
    host.settle();
    assert_eq!(host.content_reads().len(), before);
    quiet_before_relief(&host);
    let step = Cost {
        gpu: 1,
        ..Cost::default()
    };

    drop(gpu.split(step).unwrap());
    assert!(host.wake.recv_timeout(Duration::from_millis(30)).is_err());
    drop(gpu.split(step).unwrap());
    host.wake
        .recv_timeout(Duration::from_millis(150))
        .expect("4 B GPU relief should wake recovery");
    let ready = host.ready_for(small.handle());
    host.accept_frame(Some(ready), &[small.handle()]);
    assert_eq!(device.used().gpu, device.cap().gpu);
    assert!(!host.runtime.proposal_current(&older));
    assert!(host.runtime.proposal_current(&younger));
    assert_eq!(host.content_reads().len() - before, 2);
    host.settle();
}

#[test]
fn recovery_reclaims_a_checked_cold_prefix_below_the_ready_limit() {
    let mut host = Harness::new(playback_pack(Fault::None, true), ASTC, GPU_CAP);
    let (scene, instance) = host.install();
    let (_, device) = host.session.texture_ledgers();
    let gpu = device
        .reserve(Cost {
            gpu: GPU_CAP.gpu - 4,
            ..Cost::default()
        })
        .unwrap();
    let [large, small] = [instance.textures()[0], instance.textures()[1]];
    host.runtime
        .request_texture_base(&host.session, &scene, large, Some(4))
        .unwrap();
    host.progress(|host| {
        host.runtime
            .resident_info(large.handle())
            .unwrap()
            .last_failure
            .filter(|failure| matches!(failure.reason, Rejection::Budget))
    });
    assert_eq!(host.runtime.ready().count(), 0);
    let retained = host.runtime.loads.retained.clone();
    let hold = retained
        .reserve(cpu(retained.cap().cpu - retained.used().cpu - 1500))
        .unwrap();
    let before = host.content_reads().len();
    host.runtime
        .request_texture_base(&host.session, &scene, small, Some(2))
        .unwrap();
    host.progress(|host| {
        let info = host.runtime.resident_info(small.handle()).unwrap();
        (matches!(info.state, crate::streaming::texture::TextureState::Ready)
            || info
                .last_failure
                .is_some_and(|failure| matches!(failure.reason, Rejection::Budget)))
        .then_some(info.state)
    });
    let ready = host
        .runtime
        .ready()
        .find(|chain| chain.intent.target().slot == small.handle().index())
        .expect("the blocked checked prefix is enough to admit the smaller tail")
        .intent
        .clone();
    host.accept_frame(Some(ready), &[small.handle()]);
    assert_eq!(host.content_reads().len() - before, 2);
    drop(hold);
    drop(gpu);
    let large = host.ready_for(large.handle());
    assert_eq!(large.key().key.part, 4);
    assert!(host.content_reads()[before + 2..].contains(&TEST_ASSET.variant(0).prefix_key()));
}

#[test]
fn recovery_partial_global_cpu_relief_wakes_a_feasible_reclaim() {
    let mut host = Harness::new(playback_pack(Fault::None, true), ASTC, GPU_CAP);
    let (mut scene, instance) = host.install();
    let calibration = host.peer(&mut scene);
    let [large, small] = [instance.textures()[0], instance.textures()[1]];
    let calibrated_tail = calibration.textures()[1];
    let (global, device) = host.session.texture_ledgers();
    let gpu = device
        .reserve(Cost {
            gpu: GPU_CAP.gpu - 3,
            ..Cost::default()
        })
        .unwrap();
    let retained = host.runtime.loads.retained.clone();
    let initial = retained.used().cpu;
    host.runtime
        .request_texture_base(&host.session, &scene, calibrated_tail, Some(2))
        .unwrap();
    host.progress(|host| {
        host.runtime
            .resident_info(calibrated_tail.handle())
            .unwrap()
            .last_failure
            .filter(|failure| matches!(failure.reason, Rejection::Budget))
    });
    let prefix_bytes = retained.used().cpu - initial;
    drop(gpu);
    host.ready_for(calibrated_tail.handle());
    let capture_bytes = retained.used().cpu - initial;
    assert!(
        host.runtime
            .unbind_cooked(&host.session, &scene, &calibration)
    );
    scene.remove_cooked(&calibration).unwrap();

    host.runtime
        .request_texture_base(&host.session, &scene, large, Some(4))
        .unwrap();
    let tail = host.ready_for(large.handle());
    host.accept_frame(Some(tail), &[large.handle()]);
    let before_large = retained.used().cpu;
    host.runtime
        .request_texture_base(&host.session, &scene, large, Some(3))
        .unwrap();
    let large_ready = host.ready_for(large.handle());
    let credit = retained.used().cpu - before_large;
    let consumer = host.session.texture_consumer();
    let prefix = consumer
        .entry(ResourceKey {
            source: TEST_SOURCE,
            key: TEST_ASSET.variant(2).prefix_key(),
        })
        .unwrap();
    let prefix_peak = prefix_bytes + consumer.capture_headroom(prefix.decoded, true).unwrap().cpu;
    let body_peak = capture_bytes + consumer.capture_headroom(4, true).unwrap().cpu;
    let residual = prefix_peak.max(body_peak) - credit;
    assert!(residual > 2);
    host._hub.trim(0);
    let mut hold = global
        .reserve(cpu(global.cap().cpu - global.used().cpu - residual + 2))
        .unwrap();
    let before = host.content_reads().len();
    host.runtime.set_upload_allowance(4);
    host.runtime
        .request_texture_base(&host.session, &scene, small, Some(2))
        .unwrap();
    host.settle();
    quiet_before_relief(&host);
    drop(hold.split(cpu(1)).unwrap());
    assert!(host.wake.recv_timeout(Duration::from_millis(30)).is_err());
    drop(hold.split(cpu(1)).unwrap());
    host.wake
        .recv_timeout(Duration::from_millis(150))
        .expect("residual CPU relief should wake recovery");
    let small_ready = host.ready_for(small.handle());
    assert!(!host.runtime.proposal_current(&large_ready));
    assert_eq!(host.content_reads().len() - before, 2);
    host.accept_frame(Some(small_ready), &[small.handle()]);
    assert!(global.peak().cpu <= global.cap().cpu);
}

#[test]
fn recovery_cache_credit_wakes_on_slot_relief_without_detached_victims() {
    let mut host = Harness::new(playback_pack(Fault::None, true), ASTC, GPU_CAP);
    let (mut scene, first) = host.install();
    let peer = host.peer(&mut scene);
    let [priming, target] = [first.textures()[1], peer.textures()[1]];
    let (global, device) = host.session.texture_ledgers();
    let gpu = device
        .reserve(Cost {
            gpu: GPU_CAP.gpu - 3,
            ..Cost::default()
        })
        .unwrap();
    let retained = host.runtime.loads.retained.clone();
    let initial = retained.used().cpu;
    host.runtime
        .request_texture_base(&host.session, &scene, priming, Some(2))
        .unwrap();
    host.progress(|host| {
        host.runtime
            .resident_info(priming.handle())
            .unwrap()
            .last_failure
            .filter(|failure| matches!(failure.reason, Rejection::Budget))
    });
    let prefix_bytes = retained.used().cpu - initial;
    host.runtime
        .request_texture_base(&host.session, &scene, priming, None)
        .unwrap();
    drop(gpu);
    let consumer = host.session.texture_consumer();
    let prefix = consumer
        .entry(ResourceKey {
            source: TEST_SOURCE,
            key: TEST_ASSET.variant(2).prefix_key(),
        })
        .unwrap();
    let headroom = consumer.capture_headroom(prefix.decoded, true).unwrap();
    let tight_cpu = global
        .reserve(cpu(global.cap().cpu
            - global.used().cpu
            - (prefix_bytes + headroom.cpu)
            + 1))
        .unwrap();
    let slots = global
        .reserve(Cost {
            slots: global.cap().slots - global.used().slots - headroom.slots + 1,
            ..Cost::default()
        })
        .unwrap();
    host.runtime
        .request_texture_base(&host.session, &scene, target, Some(2))
        .unwrap();
    let before = host.content_reads().len();
    host.settle();
    assert_eq!(host.content_reads().len(), before);
    quiet_before_relief(&host);

    drop(slots);
    host.wake
        .recv_timeout(Duration::from_millis(150))
        .expect("slot relief should wake cache-backed prefix capture");
    let first_prefix = host.runtime.stats().metadata_bytes;
    host.progress(|host| (host.runtime.stats().metadata_bytes > first_prefix).then_some(()));
    assert_eq!(host.runtime.ready().count(), 0);
    drop(tight_cpu);
    let ready = host.ready_for(target.handle());
    assert_eq!(ready.bytes(), 4);
    host.accept_frame(Some(ready), &[target.handle()]);
    assert!(global.peak().cpu <= global.cap().cpu);
}
#[test]
fn recovery_many_parked_requests_share_one_linear_candidate_scan() {
    let mut host = Harness::new(playback_pack(Fault::None, true), ASTC, GPU_CAP);
    let (mut scene, initial) = host.install();
    let mut instances = vec![initial];
    for _ in 0..7 {
        instances.push(host.peer(&mut scene));
    }
    let (_, device) = host.session.texture_ledgers();
    let _hold = device
        .reserve(Cost {
            gpu: GPU_CAP.gpu,
            ..Cost::default()
        })
        .unwrap();
    for texture in instances.iter().flat_map(|instance| instance.textures()) {
        host.runtime
            .request_texture_base(&host.session, &scene, *texture, Some(2))
            .unwrap();
    }
    host.progress(|host| {
        instances
            .iter()
            .flat_map(|instance| instance.textures())
            .all(|texture| {
                host.runtime
                    .resident_info(texture.handle())
                    .unwrap()
                    .last_failure
                    .is_some_and(|failure| matches!(failure.reason, Rejection::Budget))
            })
            .then_some(())
    });
    host.settle();
    let consumer = host.session.texture_consumer();
    let (aggregate, parked) = host.runtime.demand.recovery_scan_visits(consumer);
    assert_eq!((aggregate, parked), (16, 16));
    assert_eq!(host.runtime.ready().count(), 0);
    eprintln!("visited {aggregate} bindings once and probed {parked} parked requests");
}
