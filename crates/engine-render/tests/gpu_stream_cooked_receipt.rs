//! Renderer publication and cancellation with real cooked packs and native queue evidence.

#[path = "gpu_stream_cooked_receipt/capacity.rs"]
mod capacity;
#[path = "../examples/cooked_streaming/fixture.rs"]
mod fixture;
#[path = "gpu_stream_cooked_receipt/mip_reuse.rs"]
mod mip_reuse;
#[path = "gpu_stream_cooked_receipt/owners.rs"]
mod owners;
#[path = "gpu_stream_cooked_receipt/placements.rs"]
mod placements;
#[path = "../examples/cooked_streaming/trace.rs"]
mod trace;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use engine_core::glam::{Mat4, Vec3};
use engine_core::{Camera, Projection};
use engine_render::streaming::codec::TextureFormat as Format;
use engine_render::streaming::session::{
    CompletionSource, CompletionToken, Retirement, SessionLimits, StreamSession, SubmittedFrame,
};
use engine_render::streaming::texture::{
    CookedInstance, MipReuse, ResidentInfo, TextureLimits, TextureState,
};
use engine_render::streaming::{
    Budget, Cost, FileSource, Key, Pack, PackLimits, PackWriter, PageSpec, ResourceKey, SourceId,
    StreamHub, StreamLimits,
};
use engine_render::{
    BufferHandle, EncodedFrame, GpuConfig, GpuContext, GpuError, InstanceTransform, NoHooks,
    OffscreenTarget, RenderError, RenderSettings, Renderer, Scene, UploadQueue, UploadStats,
};

const TIMEOUT: Duration = Duration::from_secs(5);
const CEILING: u64 = 4 << 20;
const BUFFER: ResourceKey = ResourceKey {
    source: SourceId {
        namespace: 0x72656365,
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

fn context(features: wgpu::Features) -> Option<GpuContext> {
    match GpuContext::new_headless_with_textures(&GpuConfig::default(), features) {
        Ok(context) => Some(context),
        Err(GpuError::NoAdapter(_) | GpuError::RequestDevice(_))
            if std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") =>
        {
            None
        }
        Err(error) => panic!("cannot create GPU test device: {error}"),
    }
}

fn budgets() -> Budget {
    Budget::new(Cost {
        cpu: 32 << 20,
        gpu: 8 << 20,
        staging: 8 << 20,
        slots: 128,
    })
}

fn source(source: SourceId, write: impl FnOnce(&std::path::Path)) -> Arc<FileSource> {
    static SERIAL: AtomicU64 = AtomicU64::new(1);
    let path = std::env::temp_dir().join(format!(
        "w3d-r7-renderer-receipt-{}-{}.pack",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed),
    ));
    write(&path);
    let file = Arc::new(FileSource::open(source, &path).unwrap());
    std::fs::remove_file(path).unwrap();
    file
}

struct Fixture {
    context: GpuContext,
    scene: Scene,
    renderer: Renderer,
    target: OffscreenTarget,
    uploads: UploadQueue,
    deferred: UploadQueue,
    instance: CookedInstance,
    retirement: Retirement,
    device_budget: Budget,
    hub: StreamHub,
    reads: trace::ReadLog,
    mip_entries: Vec<(std::ops::Range<u64>, u32)>,
    wakes: Arc<AtomicU64>,
    buffer: BufferHandle,
    serial: u64,
    ordinary: UploadStats,
}

impl Fixture {
    fn new(context: GpuContext) -> Self {
        Self::with_view_budget(context, TextureLimits::default().max_view_samples)
    }

    fn with_view_budget(context: GpuContext, max_view_samples: u32) -> Self {
        Self::with_receipt_limits(context, max_view_samples, SessionLimits::default().max_uses)
    }

    fn with_receipt_limits(context: GpuContext, max_view_samples: u32, max_uses: usize) -> Self {
        Self::with_textures(
            context,
            max_view_samples,
            max_uses,
            MipReuse::FullUpload,
            None,
        )
    }

    fn with_textures(
        context: GpuContext,
        max_view_samples: u32,
        max_uses: usize,
        mip_reuse: MipReuse,
        dimensions: Option<[u32; 2]>,
    ) -> Self {
        let hub = StreamHub::new(budgets(), StreamLimits::default()).unwrap();
        let pack = source(fixture::SOURCE, |path| match dimensions {
            Some(dimensions) => fixture::write_pack_with_dimensions(path, dimensions).unwrap(),
            None => fixture::write_pack(path).unwrap(),
        });
        let buffer_pack = source(BUFFER.source, |path| {
            let mut writer = PackWriter::new(PackLimits::default());
            let pages = [PageSpec::whole(BUFFER.key, 16)];
            writer.push_blob(&[31; 16], &pages).unwrap();
            writer.finish(path).unwrap();
        });
        let pack_limits = PackLimits {
            max_entries: 256,
            max_dependencies: 64,
            max_directory_bytes: 64 << 10,
            max_page_bytes: 1 << 20,
            max_decoded_bytes: 8 << 20,
            max_dependency_depth: 16,
        };
        let mip_entries = Pack::open(pack.clone(), pack_limits)
            .unwrap()
            .entries()
            .iter()
            .filter(|entry| entry.key.kind == engine_render::streaming::ktx2::KTX2_MIP_KIND)
            .map(|entry| (entry.offset..entry.offset + entry.stored, entry.key.part))
            .collect();
        let (pack, reads) = trace::ObservedSource::new(
            Arc::into_inner(pack).expect("parsed pack released its backing"),
        );
        hub.open(Arc::new(pack), pack_limits).unwrap();
        hub.open(buffer_pack, pack_limits).unwrap();
        let thread = std::thread::current();
        let wakes = Arc::new(AtomicU64::new(0));
        let callback_count = Arc::clone(&wakes);
        let consumer = hub
            .subscribe(Arc::new(move || {
                callback_count.fetch_add(1, Ordering::Relaxed);
                thread.unpark();
            }))
            .unwrap();
        let mut limits = SessionLimits::default();
        limits.max_frames = 1;
        limits.max_uses = max_uses;
        let device_budget = budgets();
        let session = StreamSession::new(consumer, device_budget.clone(), limits).unwrap();
        let mut renderer = Renderer::new(context.device(), RenderSettings::default());
        let retirement = renderer.attach_streaming(session).unwrap();
        let mut textures = TextureLimits::default();
        textures.max_view_samples = max_view_samples;
        textures.mip_reuse = mip_reuse;
        renderer
            .enable_cooked(context.texture_capabilities(), textures)
            .unwrap();
        renderer.set_cooked_service_ceiling(CEILING).unwrap();
        assert_eq!(renderer.texture_stats().unwrap().max_page_bytes, CEILING);
        let mut scene = Scene::new();
        let ticket = renderer
            .request_cooked(&scene, fixture::SOURCE, fixture::ASSET)
            .unwrap();
        let deadline = Instant::now() + TIMEOUT;
        let asset = loop {
            renderer.service_streaming(&scene, 8, CEILING);
            if let Some(asset) = renderer.take_cooked(ticket).unwrap() {
                break asset;
            }
            assert!(Instant::now() < deadline, "asset did not become ready");
            std::thread::park_timeout(Duration::from_millis(1));
        };
        let instance = scene.add_cooked(&asset).unwrap();
        for node in instance.nodes() {
            scene.set_node_visible(node.handle(), false).unwrap();
        }
        renderer.bind_cooked(&scene, &instance).unwrap();
        let buffer = scene.add_buffer(vec![0; 16]);
        let target = OffscreenTarget::new(
            context.device(),
            32,
            32,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        )
        .unwrap();
        let mut fixture = Self {
            context,
            scene,
            renderer,
            target,
            uploads: UploadQueue::new(),
            deferred: UploadQueue::new(),
            instance,
            retirement,
            device_budget,
            hub,
            reads,
            mip_entries,
            wakes,
            buffer,
            serial: 0,
            ordinary: UploadStats::default(),
        };
        // The second warm frame captures the recurring uniform writes.
        for _ in 0..2 {
            let frame = fixture.encode();
            assert!(
                fixture
                    .renderer
                    .take_stream_receipt(&fixture.scene)
                    .unwrap()
                    .is_none()
            );
            fixture.ordinary = fixture.uploads.flush(fixture.context.queue());
            let index = fixture.context.queue().submit([frame.commands]).unwrap();
            fixture.wait(index);
        }
        assert_eq!(fixture.ordinary.texture_writes, 0);
        fixture
    }

    fn request(&mut self, index: usize, base: u32) {
        self.renderer
            .request_texture_base(&self.scene, self.instance.textures()[index], Some(base))
            .unwrap();
    }

    fn info(&self, index: usize) -> ResidentInfo {
        self.renderer
            .resident_info(&self.scene, self.instance.textures()[index])
            .unwrap()
    }

    fn bind_buffer(&mut self) {
        self.renderer
            .bind_stream_buffer(&self.scene, self.scene.scoped(self.buffer), BUFFER)
            .unwrap();
    }

    fn until_ready(&mut self, index: usize, mixed: bool) {
        let deadline = Instant::now() + TIMEOUT;
        loop {
            let report = self.renderer.service_streaming(&self.scene, 8, CEILING);
            let buffer_ready =
                !mixed || self.renderer.streaming_stats().unwrap().ready_buffers == 1;
            let info = self.info(index);
            if report.changed && buffer_ready && info.state == TextureState::Ready {
                return;
            }
            assert_ne!(info.state, TextureState::Failed, "{info:?}");
            assert!(
                Instant::now() < deadline,
                "texture acquisition did not become ready: {info:?}"
            );
            std::thread::park_timeout(Duration::from_millis(1));
        }
    }

    fn encode(&mut self) -> EncodedFrame {
        self.renderer
            .encode(
                self.context.device(),
                &mut self.scene,
                &self.target.frame_target(),
                &mut NoHooks,
                &mut self.uploads,
            )
            .unwrap()
    }

    fn draw_without_stream_receipt(&mut self) {
        let frame = self.encode();
        assert!(
            self.renderer
                .take_stream_receipt(&self.scene)
                .unwrap()
                .is_none()
        );
        self.uploads.flush(self.context.queue());
        self.wait(self.context.queue().submit([frame.commands]).unwrap());
    }

    fn wait(&self, submission: wgpu::SubmissionIndex) {
        self.context
            .device()
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(TIMEOUT),
            })
            .unwrap();
        assert!(self.context.errors().take().is_empty());
    }

    fn submit(&mut self, frame: EncodedFrame) -> (SubmittedFrame, CompletionToken, UploadStats) {
        let mut receipt = self
            .renderer
            .take_stream_receipt(&self.scene)
            .unwrap()
            .unwrap();
        receipt.mark_flushed().unwrap();
        let deferred = self.deferred.flush(self.context.queue());
        let current = self.uploads.flush(self.context.queue());
        let submission = self.context.queue().submit([frame.commands]).unwrap();
        self.serial += 1;
        let token = receipt.id().completion(CompletionSource::WGPU, self.serial);
        let submitted = receipt.mark_submitted(&[token]).unwrap();
        self.wait(submission);
        (
            submitted,
            token,
            UploadStats {
                bytes: deferred.bytes + current.bytes,
                buffer_writes: deferred.buffer_writes + current.buffer_writes,
                texture_writes: deferred.texture_writes + current.texture_writes,
            },
        )
    }
}

fn tight_bytes(format: Format, side: u32) -> u64 {
    let mips = u32::BITS - side.leading_zeros();
    (0..mips)
        .map(|mip| {
            let size = (side >> mip).max(1);
            format.block_layout(size, size).unwrap().bytes
        })
        .sum()
}

#[test]
fn raw_and_native_tail_are_published_only_after_positive_submission() {
    for wanted in [
        wgpu::Features::empty(),
        wgpu::Features::TEXTURE_COMPRESSION_ASTC,
    ] {
        let Some(context) = context(wanted) else {
            return;
        };
        let format = if context
            .device()
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC)
        {
            Format::Astc6x6UnormSrgb
        } else {
            Format::Rgba8UnormSrgb
        };
        let mut fixture = Fixture::new(context);
        fixture.request(0, 2);
        fixture.until_ready(0, false);
        let frame = fixture.encode();
        let bytes = tight_bytes(format, 60);
        let stream = fixture.renderer.streaming_stats().unwrap();
        assert_eq!((stream.held_frames, stream.device.gpu), (1, bytes));
        assert!(stream.device.staging >= bytes);
        let stats = fixture.renderer.texture_stats().unwrap();
        assert_eq!(
            (
                stats.staged_bytes,
                stats.flushed_bytes,
                stats.submitted_bytes
            ),
            (bytes, 0, 0)
        );
        assert!(fixture.info(0).image.is_none());

        let (mut submitted, token, upload) = fixture.submit(frame);
        assert_eq!(upload.texture_writes, 6);
        assert!(upload.bytes >= fixture.ordinary.bytes + bytes);
        assert!(fixture.info(0).image.is_none());
        assert!(fixture.retirement.complete(token));
        assert_eq!(fixture.renderer.streaming_stats().unwrap().held_frames, 0);
        assert_eq!(
            fixture
                .renderer
                .publish_stream_frame(&fixture.scene, &mut submitted)
                .unwrap(),
            1
        );
        assert_eq!(
            fixture
                .renderer
                .publish_stream_frame(&fixture.scene, &mut submitted)
                .unwrap(),
            0
        );
        let image = fixture.info(0).image.unwrap();
        assert_eq!(
            (image.extent, image.source_base, image.mip_count),
            ([60, 60], 2, 6)
        );
        assert_eq!(image.format, format.wgpu_format().unwrap());
        assert!(!image.visible_use);
        let stats = fixture.renderer.texture_stats().unwrap();
        assert_eq!(
            (
                stats.staged_bytes,
                stats.flushed_bytes,
                stats.submitted_bytes,
                stats.published_bytes
            ),
            (bytes, bytes, bytes, bytes)
        );
        assert_eq!(
            fixture.renderer.streaming_stats().unwrap().device.staging,
            0
        );
        assert_eq!(fixture.renderer.trim_streaming(0), bytes);
        assert!(fixture.info(0).image.is_none());
    }
}

#[test]
fn a_stale_texture_cancels_the_whole_mixed_batch_without_blocking_retry() {
    let Some(context) = context(wgpu::Features::empty()) else {
        return;
    };
    let mut fixture = Fixture::new(context);
    fixture.bind_buffer();
    fixture.request(0, 2);
    fixture.until_ready(0, true);
    let obsolete = fixture.encode();
    let bytes = tight_bytes(Format::Rgba8UnormSrgb, 60);
    let staged = fixture.uploads.pending_bytes();
    assert!(staged >= fixture.ordinary.bytes + 16 + bytes);

    fixture
        .renderer
        .request_texture_base(&fixture.scene, fixture.instance.textures()[0], None)
        .unwrap();
    assert!(matches!(
        fixture.renderer.take_stream_receipt(&fixture.scene),
        Err(RenderError::ResourceUnavailable(_))
    ));
    assert_eq!(fixture.uploads.pending_bytes(), staged - 16 - bytes);
    drop(obsolete);
    fixture.uploads.discard();

    fixture.request(0, 2);
    fixture.until_ready(0, true);
    let frame = fixture.encode();
    let (mut submitted, token, upload) = fixture.submit(frame);
    // Scene mirrors can replay after a discarded batch. Proof of the cooked bytes is independent.
    assert!(upload.bytes >= fixture.ordinary.bytes + bytes + 16);
    let metrics = fixture.renderer.texture_stats().unwrap();
    assert_eq!(
        (
            metrics.staged_bytes,
            metrics.flushed_bytes,
            metrics.submitted_bytes
        ),
        (2 * bytes, bytes, bytes)
    );
    assert_eq!(
        fixture
            .renderer
            .publish_stream_frame(&fixture.scene, &mut submitted)
            .unwrap(),
        2
    );
    assert_eq!(fixture.renderer.trim_streaming(0), 0);
    assert!(fixture.retirement.complete(token));
    assert_eq!(fixture.renderer.trim_streaming(0), bytes + 16);
}

#[test]
fn deferred_cooked_chain_keeps_its_epoch_and_charges_the_next_frame_once() {
    let Some(context) = context(wgpu::Features::empty()) else {
        return;
    };
    let mut fixture = Fixture::new(context);
    fixture.request(0, 2);
    fixture.until_ready(0, false);
    let frame = fixture.encode();
    let bytes = tight_bytes(Format::Rgba8UnormSrgb, 60);
    assert!(fixture.uploads.pending_bytes() >= fixture.ordinary.bytes + bytes);
    drop(frame);
    fixture.renderer.frame_dropped();
    fixture.uploads.defer_into(&mut fixture.deferred);
    assert!(
        fixture
            .renderer
            .service_streaming(&fixture.scene, 8, CEILING)
            .changed
    );
    fixture.renderer.set_stream_upload_allowance(Some(0));

    let frame = fixture.encode();
    assert_eq!(fixture.renderer.streaming_stats().unwrap().held_frames, 1);
    assert!(fixture.uploads.pending_bytes() < bytes);
    let (mut submitted, token, upload) = fixture.submit(frame);
    assert_eq!(upload.texture_writes, 6);
    assert_eq!(
        fixture.renderer.texture_stats().unwrap().flushed_bytes,
        bytes
    );
    assert_eq!(
        fixture
            .renderer
            .publish_stream_frame(&fixture.scene, &mut submitted)
            .unwrap(),
        1
    );
    assert!(fixture.retirement.complete(token));
    assert_eq!(
        fixture.renderer.texture_stats().unwrap().staged_bytes,
        bytes
    );
    assert_eq!(fixture.info(0).image.unwrap().view_epoch, 1);
}

#[test]
fn a_fresh_renderer_generation_rebinds_valid_scene_installs_on_the_supplied_device() {
    let Some(context) = context(wgpu::Features::empty()) else {
        return;
    };
    let mut fixture = Fixture::new(context);
    fixture.request(0, 2);
    fixture.until_ready(0, false);
    let frame = fixture.encode();
    let (mut submitted, token, _) = fixture.submit(frame);
    assert_eq!(
        fixture
            .renderer
            .publish_stream_frame(&fixture.scene, &mut submitted)
            .unwrap(),
        1
    );
    assert!(fixture.retirement.complete(token));
    let first = fixture.info(0).image.unwrap();

    fixture.renderer.invalidate_device();
    assert!(
        fixture
            .renderer
            .resident_info(&fixture.scene, fixture.instance.textures()[0])
            .is_none()
    );
    let caps = fixture.context.texture_capabilities();
    assert!(
        fixture
            .renderer
            .enable_cooked_for_device(
                fixture.context.device(),
                caps.clone(),
                TextureLimits::default(),
            )
            .is_err()
    );
    fixture
        .renderer
        .replace_streaming_device(budgets())
        .unwrap();
    fixture
        .renderer
        .enable_cooked_for_device(fixture.context.device(), caps, TextureLimits::default())
        .unwrap();
    fixture
        .renderer
        .service_streaming(&fixture.scene, 8, CEILING);
    assert_eq!(fixture.info(0).state, TextureState::Placeholder);

    fixture.request(0, 2);
    fixture.until_ready(0, false);
    let frame = fixture.encode();
    let (mut submitted, token, _) = fixture.submit(frame);
    assert_eq!(
        fixture
            .renderer
            .publish_stream_frame(&fixture.scene, &mut submitted)
            .unwrap(),
        1
    );
    assert!(fixture.retirement.complete(token));
    let rebuilt = fixture.info(0).image.unwrap();
    assert_ne!(
        first.allocation.device_generation,
        rebuilt.allocation.device_generation
    );
    assert_eq!(first.format, rebuilt.format);
    assert!(rebuilt.view_epoch > first.view_epoch);
}

#[test]
fn tiny_view_budget_reaches_later_draws_and_keeps_demand_through_incomplete_sweeps() {
    let Some(context) = context(wgpu::Features::empty()) else {
        return;
    };
    let mut fixture = Fixture::with_view_budget(context, 1);
    fixture.renderer.clear_cooked_view(0);
    fixture.scene.set_camera(
        Camera::new(Projection::Orthographic {
            height: 3.0,
            near: 0.1,
            far: 20.0,
        })
        .looking_at(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y),
    );
    let first = fixture.instance.nodes()[0].handle();
    let other = fixture.instance.nodes()[1].handle();
    fixture.scene.set_node_visible(first, true).unwrap();
    fixture.scene.set_node_visible(other, true).unwrap();
    fixture
        .scene
        .set_node_instances(first, Some(vec![InstanceTransform::new(Mat4::IDENTITY); 8]))
        .unwrap();

    fixture.draw_without_stream_receipt();
    let first_step = fixture
        .renderer
        .service_streaming(&fixture.scene, 8, CEILING);
    assert!(first_step.more);
    assert_ne!(
        fixture.info(0).requested_base.is_some(),
        fixture.info(4).requested_base.is_some()
    );
    for _ in 0..32 {
        fixture
            .renderer
            .service_streaming(&fixture.scene, 8, CEILING);
        if fixture.info(0).requested_base.is_some() && fixture.info(4).requested_base.is_some() {
            break;
        }
    }
    assert!(fixture.info(0).requested_base.is_some());
    assert!(fixture.info(4).requested_base.is_some());

    let deadline = Instant::now() + TIMEOUT;
    while ![0, 4].into_iter().all(|slot| {
        fixture
            .info(slot)
            .image
            .is_some_and(|image| image.visible_use)
    }) {
        assert!(
            Instant::now() < deadline,
            "both materials must sample real residents"
        );
        fixture
            .renderer
            .service_streaming(&fixture.scene, 8, CEILING);
        if fixture.renderer.cooked_frame_ready() {
            let frame = fixture.encode();
            let (mut submitted, token, _) = fixture.submit(frame);
            fixture
                .renderer
                .publish_stream_frame(&fixture.scene, &mut submitted)
                .unwrap();
            assert!(fixture.retirement.complete(token));
        } else {
            std::thread::park_timeout(Duration::from_millis(1));
        }
    }
    assert!(
        fixture
            .renderer
            .texture_stats()
            .unwrap()
            .newly_visible_images
            >= 2
    );

    // Hiding one material changes the draw list. An incomplete pass retains the
    // last complete demand until the other placements have been considered.
    fixture.scene.set_node_visible(other, false).unwrap();
    let frame = fixture.encode();
    let (mut submitted, token, _) = fixture.submit(frame);
    fixture
        .renderer
        .publish_stream_frame(&fixture.scene, &mut submitted)
        .unwrap();
    assert!(fixture.retirement.complete(token));
    let partial = fixture
        .renderer
        .service_streaming(&fixture.scene, 8, CEILING);
    assert!(partial.more);
    assert!(fixture.info(4).requested_base.is_some());
    let mut settled = false;
    for _ in 0..128 {
        let report = fixture
            .renderer
            .service_streaming(&fixture.scene, 8, CEILING);
        if !report.more && fixture.info(4).requested_base.is_none() {
            settled = true;
            break;
        }
    }
    assert!(
        settled,
        "bounded CPU continuations must settle without another GPU frame"
    );
    assert!(fixture.info(0).requested_base.is_some());
    assert!(fixture.renderer.clear_cooked_view(0));
    assert!(fixture.info(0).requested_base.is_none());

    // The last frame can hold the already-published views without staging any
    // writes. Unbinding after the host extracts its receipt still denies admission.
    let staged = fixture.renderer.texture_stats().unwrap().staged_bytes;
    let frame = fixture.encode();
    let mut receipt = fixture
        .renderer
        .take_stream_receipt(&fixture.scene)
        .unwrap()
        .unwrap();
    assert_eq!(
        fixture.renderer.texture_stats().unwrap().staged_bytes,
        staged
    );
    assert!(
        fixture
            .renderer
            .unbind_cooked(&fixture.scene, &fixture.instance)
    );
    assert!(matches!(
        receipt.mark_flushed(),
        Err(engine_render::streaming::session::SessionError::StaleTarget)
    ));
    drop(receipt);
    drop(frame);
    fixture.uploads.discard();
    assert_eq!(fixture.renderer.streaming_stats().unwrap().held_frames, 0);
}

#[test]
fn a_cooked_session_requires_room_for_a_producer_and_a_consumer() {
    let Some(context) = context(wgpu::Features::empty()) else {
        return;
    };
    let hub = StreamHub::new(budgets(), StreamLimits::default()).unwrap();
    for (passes, uses) in [(1, 8), (8, 1)] {
        let mut limits = SessionLimits::default();
        limits.max_passes = passes;
        limits.max_uses = uses;
        let consumer = hub.subscribe(Arc::new(|| {})).unwrap();
        let mut renderer = Renderer::new(context.device(), RenderSettings::default());
        let _host = renderer
            .attach_streaming(StreamSession::new(consumer, budgets(), limits).unwrap())
            .unwrap();
        assert!(matches!(
            renderer.enable_cooked(context.texture_capabilities(), TextureLimits::default()),
            Err(engine_render::streaming::texture::CookedError::InvalidLimits)
        ));
        assert!(renderer.texture_stats().is_none());
    }
}

#[test]
fn distant_repeated_placements_match_a_singleton() {
    let Some(context) = context(wgpu::Features::empty()) else {
        return;
    };
    let mut fixture = Fixture::with_view_budget(context, 1);
    let node = fixture.instance.nodes()[0].handle();
    fixture.scene.set_node_visible(node, true).unwrap();
    fixture.scene.set_camera(
        Camera::new(Projection::Orthographic {
            height: 16.0,
            near: 0.1,
            far: 20.0,
        })
        .looking_at(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y),
    );
    let mut baseline = None;
    for count in [1, 9, 1_000, 10_000] {
        fixture.renderer.clear_cooked_view(0);
        fixture
            .scene
            .set_node_instances(
                node,
                Some(vec![InstanceTransform::new(Mat4::IDENTITY); count]),
            )
            .unwrap();
        fixture.draw_without_stream_receipt();
        let report = fixture
            .renderer
            .service_streaming(&fixture.scene, 8, CEILING);
        let base = fixture.info(0).requested_base.unwrap();
        if let Some(baseline) = baseline {
            assert_eq!(base, baseline, "{count} distant instances");
            assert!(
                report.more,
                "an incomplete sweep still has placements to visit"
            );
        } else {
            assert!(base > 2, "the singleton may keep its tail");
            baseline = Some(base);
        }
    }
}
