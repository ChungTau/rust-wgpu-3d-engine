use super::*;

#[test]
fn two_cooked_owners_share_read_and_wait_for_final_draw() {
    use engine_render::streaming::{Pack, Source, StreamError};
    use std::sync::{Mutex, mpsc};

    struct GatedManifest {
        file: Arc<FileSource>,
        manifest: u64,
        entered: mpsc::Sender<()>,
        release: Mutex<mpsc::Receiver<()>>,
        manifest_reads: AtomicU64,
    }
    impl Source for GatedManifest {
        fn id(&self) -> SourceId {
            self.file.id()
        }
        fn len(&self) -> u64 {
            self.file.len()
        }
        fn read_exact_at(&self, offset: u64, bytes: &mut [u8]) -> std::io::Result<()> {
            if offset == self.manifest && self.manifest_reads.fetch_add(1, Ordering::Relaxed) == 0 {
                self.entered.send(()).unwrap();
                self.release.lock().unwrap().recv_timeout(TIMEOUT).unwrap();
            }
            self.file.read_exact_at(offset, bytes)
        }
    }
    let context = context(wgpu::Features::empty()).unwrap();
    let cap = Cost {
        cpu: 8 << 20,
        gpu: 19_136,
        staging: 64 << 10,
        slots: 16,
    };
    let global = Budget::new(cap);
    let gpu = Budget::new(cap);
    let hub = StreamHub::new(
        global.clone(),
        StreamLimits {
            max_cached_pages: 1,
            max_deliveries: 2,
            max_deliveries_per_consumer: 1,
            max_root_bytes: 8 << 10,
            max_page_bytes: 1 << 20,
            ..StreamLimits::default()
        },
    )
    .unwrap();
    let baseline = global.used();
    let pack_limits = PackLimits {
        max_entries: 256,
        max_dependencies: 64,
        max_directory_bytes: 64 << 10,
        max_page_bytes: 1 << 20,
        max_decoded_bytes: 8 << 20,
        max_dependency_depth: 16,
    };
    let file = source(fixture::SOURCE, |path| fixture::write_pack(path).unwrap());
    let pack = Pack::open(file.clone(), pack_limits).unwrap();
    let (entered, blocked) = mpsc::channel();
    let (release, gate) = mpsc::channel();
    let source = Arc::new(GatedManifest {
        file,
        manifest: pack.entry(fixture::ASSET.manifest_key()).unwrap().offset,
        entered,
        release: Mutex::new(gate),
        manifest_reads: AtomicU64::new(0),
    });
    drop(pack);
    hub.open(source.clone(), pack_limits).unwrap();

    let (wakes_a, wake_a) = mpsc::channel();
    let (wakes_b, wake_b) = mpsc::channel();
    let setup = |sender: mpsc::Sender<()>| {
        let consumer = hub
            .subscribe(Arc::new(move || {
                let _ = sender.send(());
            }))
            .unwrap();
        let mut limits = SessionLimits::default();
        limits.max_frames = 1;
        let session = StreamSession::new(consumer, gpu.clone(), limits).unwrap();
        let mut renderer = Renderer::new(context.device(), RenderSettings::default());
        let retirement = renderer.attach_streaming(session).unwrap();
        renderer
            .enable_cooked(context.texture_capabilities(), TextureLimits::default())
            .unwrap();
        (renderer, retirement)
    };
    let (mut a, retire_a) = setup(wakes_a);
    let (mut b, retire_b) = setup(wakes_b);
    let mut scene = Scene::new();
    let a_first = a
        .request_cooked(&scene, fixture::SOURCE, fixture::ASSET)
        .unwrap();
    let b_ticket = b
        .request_cooked(&scene, fixture::SOURCE, fixture::ASSET)
        .unwrap();
    assert!(matches!(
        b.take_cooked(a_first),
        Err(engine_render::streaming::texture::CookedError::WrongOwner)
    ));
    let poll = |renderer: &mut Renderer,
                scene: &Scene,
                wake: &mpsc::Receiver<()>,
                attempt: fn(&Renderer, &Scene) -> bool| {
        let deadline = Instant::now() + TIMEOUT;
        loop {
            let report = renderer.service_streaming(scene, 1, CEILING);
            if attempt(renderer, scene) {
                break;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            assert!(!left.is_zero());
            if !report.more {
                wake.recv_timeout(left).unwrap();
            }
        }
    };
    let deadline = Instant::now() + TIMEOUT;
    loop {
        a.service_streaming(&scene, 1, CEILING);
        if blocked.try_recv().is_ok() {
            break;
        }
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }

    // Keep a current recipient while the first owner cancels its in-flight ticket.
    b.service_streaming(&scene, 1, CEILING);
    assert!(a.cancel_cooked(a_first));
    assert!(matches!(
        a.take_cooked(a_first),
        Err(engine_render::streaming::texture::CookedError::StaleTicket)
    ));
    assert!(matches!(
        hub.forget_source(fixture::SOURCE),
        Err(StreamError::Backpressure)
    ));
    let a_ticket = a
        .request_cooked(&scene, fixture::SOURCE, fixture::ASSET)
        .unwrap();
    a.service_streaming(&scene, 1, CEILING);
    release.send(()).unwrap();
    let take = |renderer: &mut Renderer, ticket, wake: &mpsc::Receiver<()>| {
        let until = Instant::now() + TIMEOUT;
        loop {
            let report = renderer.service_streaming(&scene, 1, CEILING);
            if let Some(asset) = renderer.take_cooked(ticket).unwrap() {
                break asset;
            }
            let left = until.saturating_duration_since(Instant::now());
            assert!(!left.is_zero());
            if !report.more {
                wake.recv_timeout(left).unwrap();
            }
        }
    };
    let asset = take(&mut a, a_ticket, &wake_a);
    let peer_asset = take(&mut b, b_ticket, &wake_b);
    assert_eq!(
        asset.geometry_upload_bytes(),
        peer_asset.geometry_upload_bytes()
    );
    assert_eq!(source.manifest_reads.load(Ordering::Relaxed), 1);
    drop(peer_asset);
    let instance = scene.add_cooked(&asset).unwrap();
    drop(asset);
    for node in instance.nodes() {
        scene.set_node_visible(node.handle(), false).unwrap();
    }
    a.bind_cooked(&scene, &instance).unwrap();
    b.bind_cooked(&scene, &instance).unwrap();
    let texture = instance.textures()[0];
    a.request_texture_base(&scene, texture, Some(2)).unwrap();
    poll(&mut a, &scene, &wake_a, |r, _| r.cooked_frame_ready());
    let target = OffscreenTarget::new(
        context.device(),
        32,
        32,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .unwrap();
    let mut serial = 0;
    let mut submit = |renderer: &mut Renderer, scene: &mut Scene| {
        let mut uploads = UploadQueue::new();
        let frame = renderer
            .encode(
                context.device(),
                scene,
                &target.frame_target(),
                &mut NoHooks,
                &mut uploads,
            )
            .unwrap();
        let mut receipt = renderer.take_stream_receipt(scene).unwrap().unwrap();
        assert!(receipt.mark_flushed().is_ok());
        let writes = uploads.flush(context.queue());
        let index = context.queue().submit([frame.commands]).unwrap();
        serial += 1;
        let token = receipt.id().completion(CompletionSource::WGPU, serial);
        let mut submitted = receipt.mark_submitted(&[token]).unwrap();
        let count = renderer
            .publish_stream_frame(scene, &mut submitted)
            .unwrap();
        context
            .device()
            .poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: Some(TIMEOUT),
            })
            .unwrap();
        assert!(context.errors().take().is_empty());
        (count, token, writes)
    };
    let (count, token, first_writes) = submit(&mut a, &mut scene);
    assert_eq!(count, 1);
    assert_eq!(first_writes.texture_writes, 12); // First frame includes ordinary renderer writes.
    assert_eq!(a.texture_stats().unwrap().submitted_bytes, 19_136);
    assert!(retire_a.complete(token));
    assert_eq!(gpu.used().gpu, cap.gpu);

    scene.set_camera(
        Camera::new(Projection::Orthographic {
            height: 3.0,
            near: 0.1,
            far: 20.0,
        })
        .looking_at(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y),
    );
    scene
        .set_node_visible(instance.nodes()[0].handle(), true)
        .unwrap();
    let (count, held_draw, draw_writes) = submit(&mut a, &mut scene);
    assert_eq!(count, 0);
    assert_eq!(draw_writes.texture_writes, 0);
    assert!(
        a.resident_info(&scene, texture)
            .unwrap()
            .image
            .unwrap()
            .visible_use
    );
    let a_reads = a.texture_stats().unwrap().fresh_mip_bytes;
    drop(a);
    assert_eq!(gpu.used().gpu, cap.gpu);
    b.request_texture_base(&scene, texture, Some(2)).unwrap();
    let idle_deadline = Instant::now() + Duration::from_millis(80);
    loop {
        let report = b.service_streaming(&scene, 1, CEILING);
        assert!(!report.changed);
        if !report.more
            && wake_b
                .recv_timeout(idle_deadline.saturating_duration_since(Instant::now()))
                .is_err()
        {
            break;
        }
        assert!(Instant::now() < idle_deadline);
    }
    assert!(b.resident_info(&scene, texture).unwrap().image.is_none());
    assert_eq!(b.texture_stats().unwrap().fresh_mip_bytes, 0);
    assert_eq!(gpu.used().gpu, cap.gpu);
    assert!(retire_a.complete(held_draw));
    wake_b.recv_timeout(TIMEOUT).unwrap();
    assert_eq!(gpu.used().gpu, 0);
    poll(&mut b, &scene, &wake_b, |r, _| r.cooked_frame_ready());
    let (count, token, peer_writes) = submit(&mut b, &mut scene);
    assert_eq!(count, 1);
    assert_eq!(peer_writes.texture_writes, 12);
    assert!(retire_b.complete(token));
    let stats = b.texture_stats().unwrap();
    assert_eq!(stats.submitted_bytes, 19_136);
    assert_eq!(stats.device_peak.gpu, cap.gpu);
    assert_eq!(stats.global_peak.gpu, cap.gpu);
    assert_eq!(stats.discarded_late_bytes, 0);
    eprintln!(
        "adapter={:?} manifest_reads={} hub_successful_reads={} A_mip_read={a_reads} B_mip_read={} B_mip_delivered={} B_staged={} B_flushed={} B_submitted={} gpu_peak={:?} global_peak={:?} B_retained={}",
        context.adapter_info(),
        source.manifest_reads.load(Ordering::Relaxed),
        hub.stats().successful_reads,
        stats.fresh_mip_bytes,
        stats.delivered_mip_bytes,
        stats.staged_bytes,
        stats.flushed_bytes,
        stats.submitted_bytes,
        stats.device_peak,
        stats.global_peak,
        stats.retained_cpu_bytes
    );
    assert!(b.unbind_cooked(&scene, &instance));
    scene.remove_cooked(&instance).unwrap();
    drop(instance);
    drop(scene);
    drop(b);
    assert!(hub.forget_source(fixture::SOURCE).unwrap());
    assert_eq!(gpu.used(), Cost::default());
    eprintln!(
        "cleanup global={:?} baseline={baseline:?} device={:?}",
        global.used(),
        gpu.used()
    );
    assert_eq!(global.used(), baseline);
}
