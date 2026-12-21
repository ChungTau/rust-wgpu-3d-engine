//! GPU integration for exact streaming resources, admission and retirement.

mod common;

use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::{context, ortho_camera, px};
use engine_render::prelude::*;
use engine_render::streaming::{
    Budget, Cost, Key, PackLimits, PackWriter, PageSpec, ResourceKey, Source, SourceId, StreamHub,
    StreamLimits,
    session::{
        CompletionSource, CompletionToken, Retirement, SessionError, SessionLimits, StreamSession,
    },
};
use engine_render::{EncodedFrame, NoHooks, RenderError, UploadStats};

const WGSL: &str = r#"
struct Frame { view_proj: mat4x4<f32> };
@group(0) @binding(0) var<uniform> frame: Frame;
@group(2) @binding(0) var<storage, read> first: vec4<f32>;
@group(2) @binding(1) var<storage, read> second: vec4<f32>;

@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @location(11) m0: vec4<f32>,
    @location(12) m1: vec4<f32>,
    @location(13) m2: vec4<f32>,
    @location(14) m3: vec4<f32>,
) -> @builtin(position) vec4<f32> {
    return frame.view_proj * mat4x4<f32>(m0, m1, m2, m3) * vec4<f32>(position, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(max(first.rgb, second.rgb), 1.0);
}
"#;

const SOURCE: SourceId = SourceId {
    namespace: 6,
    version: 1,
};
const BYTES: u64 = 16;
const WAIT: Duration = Duration::from_secs(5);
const BLACK: [u8; 4] = [0, 0, 0, 255];
const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const CYAN: [u8; 4] = [0, 255, 255, 255];
const YELLOW: [u8; 4] = [255, 255, 0, 255];

fn bytes(color: [u8; 4]) -> Vec<u8> {
    bytemuck::cast_slice(&color.map(|channel| f32::from(channel) / 255.0)).to_vec()
}

fn key(part: u32) -> ResourceKey {
    ResourceKey {
        source: SOURCE,
        key: Key {
            asset: 1,
            revision: 1,
            variant: 0,
            kind: 1,
            part,
        },
    }
}

fn cap() -> Cost {
    Cost {
        cpu: 2 << 20,
        staging: 4096,
        gpu: 4096,
        slots: 128,
    }
}

struct TracedSource {
    data: Vec<u8>,
    ranges: Mutex<Vec<(u64, usize)>>,
}

impl Source for TracedSource {
    fn id(&self) -> SourceId {
        SOURCE
    }

    fn len(&self) -> u64 {
        self.data.len() as u64
    }

    fn external_bytes(&self) -> u64 {
        self.len()
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        let start = offset as usize;
        let data = self
            .data
            .get(start..start + dst.len())
            .ok_or(io::ErrorKind::UnexpectedEof)?;
        dst.copy_from_slice(data);
        self.ranges.lock().unwrap().push((offset, dst.len()));
        Ok(())
    }
}

fn source() -> Arc<TracedSource> {
    static NEXT_FILE: AtomicU64 = AtomicU64::new(0);
    let name = format!(
        "r6-renderer-{}-{}.w3d",
        std::process::id(),
        NEXT_FILE.fetch_add(1, Ordering::Relaxed)
    );
    let path = std::env::var_os("CARGO_TARGET_DIR")
        .map_or_else(std::env::temp_dir, std::path::PathBuf::from)
        .join(name);
    let mut writer = PackWriter::new(PackLimits::default());
    let pixels = [bytes(BLUE), bytes(GREEN), bytes(RED)].concat();
    let pages = [0, 1, 2].map(|part| PageSpec {
        offset: u64::from(part) * BYTES,
        ..PageSpec::whole(key(part).key, BYTES)
    });
    writer.push_blob(&pixels, &pages).unwrap();
    writer.finish(&path).unwrap();
    let data = std::fs::read(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    Arc::new(TracedSource {
        data,
        ranges: Mutex::new(Vec::new()),
    })
}

fn scene() -> (Scene, [BufferHandle; 2]) {
    let mut scene = Scene::new();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let mesh = scene.add_mesh(primitives::quad(Vec2::ONE)).unwrap();
    let first = scene.add_buffer(bytes(RED));
    let second = scene.add_buffer(bytes(BLACK));
    let shader = scene.add_shader("stream colours", WGSL).unwrap();
    let material = scene
        .add_material(
            Material::custom(shader)
                .with_buffer(first)
                .with_buffer(second),
        )
        .unwrap();
    scene.add_node(Node::new(mesh, material));
    (scene, [first, second])
}

fn make_session(hub: &StreamHub, device: Budget, limits: SessionLimits) -> StreamSession {
    let thread = std::thread::current();
    let consumer = hub.subscribe(Arc::new(move || thread.unpark())).unwrap();
    StreamSession::new(consumer, device, limits).unwrap()
}

struct Fixture {
    context: GpuContext,
    renderer: Renderer,
    retirement: Retirement,
    hub: StreamHub,
    source: Arc<TracedSource>,
    target: OffscreenTarget,
    scene: Scene,
    buffers: [BufferHandle; 2],
    uploads: UploadQueue,
    deferred: UploadQueue,
    next: u64,
}

impl Fixture {
    fn new() -> Option<Self> {
        Self::with_limits(SessionLimits::default())
    }

    fn with_limits(session_limits: SessionLimits) -> Option<Self> {
        Some(Self::with_gpu(context()?, session_limits))
    }

    fn with_gpu(context: GpuContext, session_limits: SessionLimits) -> Self {
        let source = source();
        let limits = StreamLimits {
            max_page_bytes: BYTES,
            max_root_bytes: BYTES,
            cache_low_water_bytes: 3 * BYTES,
            ..StreamLimits::default()
        };
        let pack = PackLimits {
            max_directory_bytes: 240,
            max_entries: 3,
            max_dependencies: 0,
            max_page_bytes: BYTES,
            max_decoded_bytes: 3 * BYTES,
            max_dependency_depth: 1,
        };
        let hub = StreamHub::new(Budget::new(cap()), limits).unwrap();
        hub.open(source.clone(), pack).unwrap();
        Self::with_context(context, hub, source, session_limits)
    }

    fn with_context(
        context: GpuContext,
        hub: StreamHub,
        source: Arc<TracedSource>,
        limits: SessionLimits,
    ) -> Self {
        let device = context.device();
        let mut renderer = Renderer::new(device, RenderSettings::default());
        let retirement = renderer
            .attach_streaming(make_session(&hub, Budget::new(cap()), limits))
            .unwrap();
        let target =
            OffscreenTarget::new(device, 32, 32, wgpu::TextureFormat::Rgba8UnormSrgb).unwrap();
        let (scene, buffers) = scene();
        Self {
            context,
            renderer,
            retirement,
            hub,
            source,
            target,
            scene,
            buffers,
            uploads: UploadQueue::new(),
            deferred: UploadQueue::new(),
            next: 0,
        }
    }

    fn bind(&mut self, slot: usize, part: u32) {
        self.renderer
            .bind_stream_buffer(
                &self.scene,
                self.scene.scoped(self.buffers[slot]),
                key(part),
            )
            .unwrap();
    }

    fn service(&mut self) -> bool {
        self.renderer
            .service_streaming(&self.scene, 8, 1024)
            .changed
    }

    fn ready(&mut self, count: usize) {
        let deadline = Instant::now() + WAIT;
        loop {
            self.service();
            if self.renderer.streaming_stats().unwrap().ready_buffers == count {
                return;
            }
            assert!(Instant::now() < deadline, "waiting for {count} ready pages");
            std::thread::park_timeout(Duration::from_millis(2));
        }
    }

    fn encode(&mut self) -> EncodedFrame {
        self.try_encode().unwrap()
    }

    fn try_encode(&mut self) -> Result<EncodedFrame, RenderError> {
        self.renderer.encode(
            self.context.device(),
            &mut self.scene,
            &self.target.frame_target(),
            &mut NoHooks,
            &mut self.uploads,
        )
    }

    fn defer(&mut self, frame: EncodedFrame) {
        drop(frame);
        self.renderer.frame_dropped();
        self.uploads.defer_into(&mut self.deferred);
    }

    fn submit(&mut self, frame: EncodedFrame) -> Submitted {
        let mut receipt = self.renderer.take_stream_receipt(&self.scene).unwrap();
        if let Some(receipt) = &mut receipt {
            receipt.mark_flushed().unwrap();
        }
        let q = self.context.queue();
        let deferred = self.deferred.flush(q);
        let current = self.uploads.flush(q);
        let submission = q.submit([frame.commands]).expect("native submit evidence");
        let mut published = 0;
        let token = receipt.map(|mut receipt| {
            self.next += 1;
            let token = receipt.id().completion(CompletionSource::WGPU, self.next);
            let mut submitted = receipt.mark_submitted(&[token]).unwrap();
            published = self
                .renderer
                .publish_stream_frame(&self.scene, &mut submitted)
                .unwrap();
            token
        });
        Submitted {
            submission,
            token,
            deferred,
            current,
            published,
        }
    }

    fn complete(&self, submitted: Submitted) {
        self.context
            .device()
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submitted.submission),
                timeout: Some(WAIT),
            })
            .unwrap();
        if let Some(token) = submitted.token {
            assert!(self.retirement.complete(token));
            assert!(!self.retirement.complete(token));
        }
    }

    fn draw(&mut self, color: [u8; 4]) {
        let frame = self.encode();
        let submitted = self.submit(frame);
        self.complete(submitted);
        self.pixel(color);
    }

    fn pixel(&self, color: [u8; 4]) {
        let image = self
            .target
            .read_pixels(self.context.device(), self.context.queue())
            .unwrap();
        assert_eq!(px(&image, 16, 16), color);
        assert_eq!(px(&image, 1, 1), BLACK);
        assert!(self.context.errors().take().is_empty());
    }
}

struct Submitted {
    submission: wgpu::SubmissionIndex,
    token: Option<CompletionToken>,
    deferred: UploadStats,
    current: UploadStats,
    published: usize,
}

#[test]
fn repeated_pins_count_once_per_pass_and_capacity_failure_can_retry() {
    for max_uses in [1, 2] {
        let mut limits = SessionLimits::default();
        limits.max_uses = max_uses;
        let Some(mut f) = Fixture::with_limits(limits) else {
            return;
        };
        f.scene = Scene::new();
        f.scene.set_camera(ortho_camera());
        f.scene.set_clear_color(Color::BLACK);
        f.buffers = [
            f.scene.add_buffer(bytes(BLUE)),
            f.scene.add_buffer(bytes(GREEN)),
        ];
        let material = f
            .scene
            .add_material(
                Material::unlit(Color::RED)
                    .with_buffer(f.buffers[0])
                    .with_buffer(f.buffers[1])
                    .with_buffer(f.buffers[0]),
            )
            .unwrap();
        // Different meshes guarantee distinct draw calls for a single material.
        let nodes = [0.75, 1.0].map(|size| {
            let mesh = f
                .scene
                .add_mesh(primitives::quad(Vec2::splat(size)))
                .unwrap();
            let mut node = Node::new(mesh, material);
            node.visible = false;
            f.scene.add_node(node)
        });
        let removed_mesh = f.scene.add_mesh(primitives::quad(Vec2::ONE)).unwrap();
        f.scene.add_node(Node::new(removed_mesh, material));
        f.scene.remove_mesh(removed_mesh).unwrap();

        let settings = |depth_prepass| RenderSettings {
            sample_count: 1,
            occlusion_culling: false,
            depth_prepass,
            ..RenderSettings::default()
        };
        f.renderer.set_settings(settings(false));
        f.bind(0, 0);
        f.ready(1);

        // The material has a realized streamed binding, but hidden and
        // invalid-mesh nodes contribute no draw use alongside this upload.
        let upload_only = f.encode();
        assert_eq!(upload_only.stats.draw_calls, 0);
        let submitted = f.submit(upload_only);
        assert_eq!(submitted.published, 1);
        f.complete(submitted);
        let skipped = f.encode();
        assert_eq!(skipped.stats.draw_calls, 0);
        let submitted = f.submit(skipped);
        assert!(submitted.token.is_none());
        f.complete(submitted);
        f.pixel(BLACK);

        for node in nodes {
            f.scene.set_node_visible(node, true).unwrap();
        }
        let main_only = f.encode();
        assert_eq!(main_only.stats.draw_calls, 2);
        assert_eq!(main_only.stats.prepass_draw_calls, 0);
        let submitted = f.submit(main_only);
        assert!(submitted.token.is_some());
        f.complete(submitted);

        f.renderer.set_settings(settings(true));
        let both_passes = if max_uses == 1 {
            assert!(matches!(
                f.try_encode(),
                Err(RenderError::ResourceUnavailable(message)) if message.contains("capacity")
            ));
            f.uploads.discard();
            let stats = f.renderer.streaming_stats().unwrap();
            assert_eq!(
                (stats.resident_buffers, stats.device.gpu, stats.held_frames),
                (1, BYTES, 0)
            );
            f.renderer.set_settings(settings(false));
            let retried = f.encode();
            assert_eq!(retried.stats.prepass_draw_calls, 0);
            retried
        } else {
            let frame = f.encode();
            assert_eq!(frame.stats.prepass_draw_calls, 2);
            frame
        };
        assert_eq!(both_passes.stats.draw_calls, 2);
        let submitted = f.submit(both_passes);
        assert!(submitted.token.is_some());
        f.pixel(RED);

        assert!(
            f.renderer
                .unbind_stream_buffer(&f.scene, f.scene.scoped(f.buffers[0]))
        );
        let stats = f.renderer.streaming_stats().unwrap();
        assert_eq!(
            (
                stats.resident_buffers,
                stats.device.gpu,
                stats.device.staging
            ),
            (0, BYTES, 0)
        );
        f.complete(submitted);
        assert_eq!(f.renderer.streaming_stats().unwrap().device.gpu, 0);
    }
}

#[test]
fn indirect_culling_uses_both_depth_phases_even_when_one_draw_emits_no_instances() {
    for max_uses in [2, 3] {
        let mut limits = SessionLimits::default();
        limits.max_uses = max_uses;
        let Some(mut f) = Fixture::with_limits(limits) else {
            return;
        };
        f.scene = Scene::new();
        f.scene.set_camera(ortho_camera());
        f.scene.set_clear_color(Color::BLACK);
        f.buffers[0] = f.scene.add_buffer(bytes(RED));
        let mesh = f.scene.add_mesh(primitives::cube(0.5)).unwrap();
        let material = f
            .scene
            .add_material(Material::unlit(Color::GREEN).with_buffer(f.buffers[0]))
            .unwrap();
        let mut node = Node::new(mesh, material);
        node.visible = false;
        let node = f.scene.add_node(node);
        let settings = |occlusion_culling| RenderSettings {
            sample_count: 1,
            depth_prepass: true,
            occlusion_culling,
            ..RenderSettings::default()
        };
        f.renderer.set_settings(settings(true));
        f.bind(0, 0);
        f.ready(1);
        let upload = f.encode();
        assert_eq!(upload.stats.prepass_draw_calls, 0);
        let submitted = f.submit(upload);
        assert_eq!(submitted.published, 1);
        f.complete(submitted);
        f.scene.set_node_visible(node, true).unwrap();

        let draw = if max_uses == 2 {
            // Both indirect depth commands count, even when one emits no instances.
            assert!(matches!(
                f.try_encode(),
                Err(RenderError::ResourceUnavailable(message)) if message.contains("capacity")
            ));
            f.uploads.discard();
            f.renderer.set_settings(settings(false));
            let draw = f.encode();
            assert_eq!(draw.stats.prepass_draw_calls, 1);
            draw
        } else {
            let draw = f.encode();
            assert_eq!(draw.stats.occlusion_culled_draws, 1);
            assert_eq!(draw.stats.prepass_draw_calls, 2);
            draw
        };
        assert_eq!(draw.stats.draw_calls, 1);
        let submitted = f.submit(draw);
        assert!(submitted.token.is_some());
        f.complete(submitted);
        f.pixel(GREEN);
    }
}

#[cfg(all(feature = "experimental-metal", target_vendor = "apple"))]
#[test]
fn transparency_stages_share_one_stream_selection_use() {
    let context = GpuContext::new_headless(&GpuConfig {
        passthrough_shaders: true,
        ..GpuConfig::default()
    })
    .expect("Metal with passthrough shaders");
    use engine_render::BlendMode;

    let mut limits = SessionLimits::default();
    limits.max_uses = 1;
    let mut f = Fixture::with_gpu(context, limits);
    f.scene = Scene::new();
    f.scene.set_camera(ortho_camera());
    f.scene.set_clear_color(Color::BLACK);
    f.buffers[0] = f.scene.add_buffer(bytes(RED));
    let shader = f
        .scene
        .add_shader("streamed sorted transparency", WGSL)
        .unwrap();
    let materials = [
        Material::unlit(Color::RED),
        Material::unlit(Color::new(0.0, 1.0, 0.0, 0.5)).with_blend(BlendMode::AlphaBlend),
        Material::custom(shader)
            .with_blend(BlendMode::AlphaBlend)
            .with_buffer(f.buffers[0]),
    ];
    let mesh = f.scene.add_mesh(primitives::quad(Vec2::ONE)).unwrap();
    let nodes: Vec<_> = materials
        .into_iter()
        .enumerate()
        .map(|(i, material)| {
            let material = f
                .scene
                .add_material(material.with_buffer(f.buffers[0]))
                .unwrap();
            let mut node = Node::new(mesh, material)
                .with_transform(Mat4::from_translation(Vec3::new(0.0, 0.0, i as f32 * 0.1)));
            node.visible = false;
            f.scene.add_node(node)
        })
        .collect();
    f.renderer.set_settings(RenderSettings {
        sample_count: 1,
        order_independent_transparency: true,
        ..RenderSettings::default()
    });
    f.bind(0, 0);
    f.ready(1);
    let upload = f.encode();
    let submitted = f.submit(upload);
    assert_eq!(submitted.published, 1);
    f.complete(submitted);
    for node in nodes {
        f.scene.set_node_visible(node, true).unwrap();
    }

    let draw = f.encode();
    assert_eq!(draw.stats.transparency_draw_calls, 1);
    // Opaque, accumulation, composite, and sorted stages in the same GPU pass.
    assert_eq!(draw.stats.draw_calls, 4);
    let submitted = f.submit(draw);
    assert!(submitted.token.is_some());
    f.complete(submitted);
    f.pixel(BLUE);
}

#[test]
fn multiple_bindings_obey_one_allowance_and_keep_independent_lifetimes() {
    let Some(mut f) = Fixture::new() else { return };
    f.draw(RED);
    f.bind(0, 0);
    f.bind(1, 1);
    f.renderer.set_stream_upload_allowance(Some(BYTES - 1));
    f.ready(2);
    for _ in 0..3 {
        assert!(!f.service(), "ready beyond the host limit must remain idle");
    }
    f.draw(RED);

    f.renderer.set_stream_upload_allowance(Some(BYTES));
    assert!(f.service());
    let first = f.encode();
    let stats = f.renderer.streaming_stats().unwrap();
    assert_eq!(
        (
            stats.resident_buffers,
            stats.device.gpu,
            stats.device.staging
        ),
        (0, BYTES, 2 * BYTES)
    );
    let first = f.submit(first);
    assert_eq!(first.published, 1);
    assert_eq!(first.deferred.bytes, 0);
    assert!(first.current.bytes >= BYTES);
    f.complete(first);
    f.pixel(BLUE);
    assert!(f.service(), "second ready page still fits the next frame");

    let second = f.encode();
    let second = f.submit(second);
    assert_eq!(second.published, 1);
    assert_eq!(f.renderer.streaming_stats().unwrap().device.gpu, 2 * BYTES);
    f.pixel(CYAN);
    assert_eq!(
        f.renderer.trim_streaming(0),
        0,
        "both draw uses still hold leases"
    );

    f.scene
        .update_buffer(f.buffers[0], 0, &bytes(BLACK))
        .unwrap();
    assert!(f.service());
    let newer = f.encode();
    let newer = f.submit(newer);
    assert_eq!(newer.published, 0);
    f.pixel(GREEN);
    f.complete(newer);
    assert_eq!(f.renderer.streaming_stats().unwrap().device.gpu, 2 * BYTES);
    f.complete(second);
    let stats = f.renderer.streaming_stats().unwrap();
    assert_eq!(
        (
            stats.bindings,
            stats.resident_buffers,
            stats.device.gpu,
            stats.device.staging
        ),
        (1, 1, BYTES, 0)
    );

    f.bind(0, 2);
    f.ready(1);
    f.draw(YELLOW);
    assert_eq!(f.renderer.trim_streaming(BYTES), BYTES);
    assert_eq!(f.renderer.streaming_stats().unwrap().device.gpu, BYTES);
    f.draw(RED);
    f.bind(1, 1);
    f.ready(1);
    f.draw(YELLOW);
    assert!(!f.service());
    assert!(f.renderer.take_errors().is_empty());
    let ranges = f.source.ranges.lock().unwrap();
    assert_eq!(
        &*ranges,
        &[(0, 64), (64, 240), (304, 16), (320, 16), (336, 16)]
    );
}

#[test]
fn deferred_uploads_are_only_flushed_after_admission_and_discard_retries() {
    let Some(mut f) = Fixture::new() else { return };
    f.draw(RED);
    f.bind(0, 0);
    f.ready(1);
    let abandoned = f.encode();
    drop(abandoned);
    f.uploads.discard();
    assert!(
        f.service(),
        "discard releases the candidate and preserves the ready page"
    );
    assert_eq!(f.renderer.streaming_stats().unwrap().device.gpu, 0);

    // Even a real upload flush cannot leak a streamed page before its matching receipt was armed.
    let abandoned = f.encode();
    drop(abandoned);
    let staged = f.uploads.pending_bytes();
    let premature = f.uploads.flush(f.context.queue());
    assert_eq!(premature.bytes + BYTES, staged);
    assert!(f.service());
    assert_eq!(f.renderer.streaming_stats().unwrap().resident_buffers, 0);
    f.pixel(RED);

    let frame = f.encode();
    let staged = f.uploads.pending_bytes();
    f.defer(frame);
    assert_eq!(f.deferred.pending_bytes(), staged);
    assert!(f.service());
    f.renderer.set_stream_upload_allowance(Some(0));
    let frame = f.encode();
    f.defer(frame);
    assert!(
        f.service(),
        "a real deferred upload needs no additional allowance"
    );
    assert_eq!(
        f.renderer.streaming_stats().unwrap().device.staging,
        2 * BYTES
    );
    assert_eq!(f.renderer.streaming_stats().unwrap().resident_buffers, 0);
    f.pixel(RED);

    let frame = f.encode();
    let carried = f.deferred.pending_bytes();
    let submitted = f.submit(frame);
    assert_eq!(submitted.deferred.bytes, carried);
    assert_eq!(submitted.published, 1);
    f.complete(submitted);
    assert_eq!(f.renderer.streaming_stats().unwrap().device.staging, 0);
    f.pixel(BLUE);
}

#[test]
fn stale_cpu_revisions_and_reused_slots_cannot_reach_admission() {
    let Some(mut f) = Fixture::new() else { return };
    f.draw(RED);
    f.bind(0, 0);
    f.bind(1, 1);
    f.ready(2);
    let stale = f.encode();
    f.defer(stale);
    let staged = f.deferred.pending_bytes();
    f.scene
        .update_buffer(f.buffers[0], 0, &bytes(BLACK))
        .unwrap();
    assert!(f.service());
    assert_eq!(
        f.deferred.pending_bytes() + 2 * BYTES,
        staged,
        "stale deferred candidates cannot escape"
    );
    f.draw(GREEN);

    f.bind(0, 0);
    f.ready(1);
    let frame = f.encode();
    let mut receipt = f.renderer.take_stream_receipt(&f.scene).unwrap().unwrap();
    receipt.mark_flushed().unwrap();
    f.uploads.flush(f.context.queue());
    let submission = f.context.queue().submit([frame.commands]).unwrap();
    let token = receipt.id().completion(CompletionSource::WGPU, u64::MAX);
    let mut submitted = receipt.mark_submitted(&[token]).unwrap();
    f.scene.update_buffer(f.buffers[0], 0, &bytes(RED)).unwrap();
    assert_eq!(
        f.renderer
            .publish_stream_frame(&f.scene, &mut submitted)
            .unwrap(),
        0
    );
    assert_eq!(f.renderer.streaming_stats().unwrap().device.gpu, 2 * BYTES);
    f.context
        .device()
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(WAIT),
        })
        .unwrap();
    assert!(f.retirement.complete(token));
    f.draw(YELLOW);

    f.bind(0, 0);
    f.ready(1);
    let stale = f.encode();
    let old = f.buffers[0];
    let scoped = f.scene.scoped(old);
    f.scene.remove_buffer(old).unwrap();
    let replacement = f.scene.add_buffer(bytes(RED));
    assert_eq!(old.index(), replacement.index());
    assert_ne!(old.generation(), replacement.generation());
    let one = f.renderer.take_stream_receipt(&f.scene);
    assert!(one.is_err());
    drop(stale);
    f.uploads.discard();
    assert!(matches!(
        f.renderer.bind_stream_buffer(&f.scene, scoped, key(0)),
        Err(SessionError::StaleTarget)
    ));
    let mut different = Scene::new();
    let foreign = different.add_buffer(bytes(RED));
    assert!(matches!(
        f.renderer
            .bind_stream_buffer(&f.scene, different.scoped(foreign), key(0)),
        Err(SessionError::StaleTarget)
    ));
    f.service();
    let stats = f.renderer.streaming_stats().unwrap();
    assert_eq!(
        (
            stats.bindings,
            stats.resident_buffers,
            stats.device.gpu,
            stats.device.staging
        ),
        (1, 1, BYTES, 0)
    );
}

#[test]
fn missing_submission_stays_charged_across_real_device_replacement() {
    let Some(mut f) = Fixture::new() else { return };
    f.draw(RED);
    let mut preclaimed = make_session(&f.hub, Budget::new(cap()), SessionLimits::default());
    let _owner = preclaimed.attach_host().unwrap();
    let mut unattached = Renderer::new(f.context.device(), RenderSettings::default());
    assert!(matches!(
        unattached.attach_streaming(preclaimed),
        Err(SessionError::HostAlreadyAttached)
    ));

    let replacement_budget = Budget::new(cap());
    let old_generation = f.renderer.device_generation();
    // The fixture owns the original ledger. Its observable usage after replacement is in the
    // shared hub ledger, independently of the newly installed device ledger below.
    f.bind(0, 0);
    f.ready(1);
    let abandoned = f.encode();
    let mut receipt = f.renderer.take_stream_receipt(&f.scene).unwrap().unwrap();
    receipt.mark_flushed().unwrap();
    f.uploads.flush(f.context.queue());
    drop(abandoned);
    receipt.quarantine();
    let stats = f.renderer.streaming_stats().unwrap();
    assert_eq!((stats.quarantined_frames, stats.resident_buffers), (1, 0));
    assert_eq!((stats.device.gpu, stats.device.staging), (BYTES, 2 * BYTES));
    assert!(!f.retirement.has_in_flight());

    let other_context = context().expect("another device");
    let mut other = Fixture::with_context(
        other_context,
        f.hub.clone(),
        f.source.clone(),
        SessionLimits::default(),
    );
    other.bind(0, 0);
    other.ready(1);
    other.draw(BLUE);
    assert_eq!(f.hub.stats().used.gpu, 2 * BYTES);

    // Finishing different real work on the old device proves quiescence when the host waits for
    // it. The test deliberately holds the old receipt beyond renderer replacement.
    f.renderer.invalidate_device();
    f.renderer
        .replace_streaming_device(replacement_budget.clone())
        .unwrap();
    assert_ne!(f.renderer.device_generation(), old_generation);
    assert_eq!(replacement_budget.used().gpu, 0);
    assert_eq!(f.hub.stats().used.gpu, 2 * BYTES);
    let mut encoder = f
        .context
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.insert_debug_marker("prove old device work drained");
    let done = f.context.queue().submit([encoder.finish()]).unwrap();
    f.context
        .device()
        .poll(wgpu::PollType::Wait {
            submission_index: Some(done),
            timeout: Some(WAIT),
        })
        .unwrap();
    assert_eq!(f.retirement.retire_device(old_generation), 1);
    assert_eq!(f.hub.stats().used.gpu, BYTES);

    f.target = OffscreenTarget::new(
        other.context.device(),
        32,
        32,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .unwrap();
    std::mem::swap(&mut f.context, &mut other.context);
    f.bind(0, 0);
    f.ready(1);
    f.draw(BLUE);
    assert_eq!(replacement_budget.used().gpu, BYTES);
    assert_eq!(f.hub.stats().used.gpu, 2 * BYTES);
    assert_eq!(
        f.source
            .ranges
            .lock()
            .unwrap()
            .iter()
            .filter(|range| range.1 == BYTES as usize)
            .count(),
        1
    );
}

#[derive(Clone, Copy)]
enum UploadState {
    Sealed,
    Deferred,
    Armed,
}

fn destroyed_device_keeps_owned_staging(state: UploadState) {
    let Some(mut old) = Fixture::new() else {
        return;
    };
    old.draw(RED);
    let global = old.hub.subscribe(Arc::new(|| {})).unwrap().budget();
    let filler = global
        .reserve(Cost {
            staging: global.cap().staging - 2 * BYTES,
            ..Cost::default()
        })
        .unwrap();
    old.bind(0, 0);
    old.ready(1);
    let mut commands = Some(old.encode());
    let mut receipt = None;
    match state {
        UploadState::Sealed => {}
        UploadState::Deferred => old.defer(commands.take().unwrap()),
        UploadState::Armed => {
            let mut armed = old
                .renderer
                .take_stream_receipt(&old.scene)
                .unwrap()
                .unwrap();
            armed.mark_flushed().unwrap();
            receipt = Some(armed);
        }
    }
    let pending = old.uploads.pending_bytes() + old.deferred.pending_bytes();
    assert!(pending >= BYTES);
    assert_eq!(
        old.renderer.streaming_stats().unwrap().device.staging,
        2 * BYTES
    );
    old.context.device().destroy();
    let _ = old
        .context
        .device()
        .poll(wgpu::PollType::wait_indefinitely());
    assert!(
        old.context
            .errors()
            .device_lost_reason()
            .unwrap()
            .starts_with("Destroyed")
    );
    let retired = old
        .retirement
        .retire_device(old.renderer.device_generation());
    assert_eq!(
        old.uploads.pending_bytes() + old.deferred.pending_bytes(),
        pending
    );
    assert_eq!(
        (
            retired,
            old.renderer.streaming_stats().unwrap().device.staging,
            global.used().staging
        ),
        (
            usize::from(matches!(state, UploadState::Armed)),
            2 * BYTES,
            global.cap().staging
        ),
        "an upload owner still holds the physical staged bytes",
    );
    assert_eq!(old.renderer.streaming_stats().unwrap().device.gpu, BYTES);
    if matches!(state, UploadState::Armed) {
        // The host has taken the receipt. Clearing its renderer must leave the GPU
        // allocation charged by the actual pending write, even with no timeline record.
        old.renderer.invalidate_device();
        let stats = old.renderer.streaming_stats().unwrap();
        assert_eq!((stats.device.gpu, stats.device.staging), (BYTES, 2 * BYTES));
        assert_eq!(old.uploads.pending_bytes(), pending);
    }
    let other_context = context().expect("replacement Metal device");
    let mut replacement = Fixture::with_context(
        other_context,
        old.hub.clone(),
        old.source.clone(),
        SessionLimits::default(),
    );
    replacement.bind(0, 0);
    replacement.ready(1);
    assert!(
        !replacement.service(),
        "old staging blocks overlapping replacement"
    );
    replacement.draw(RED);
    assert_eq!(
        replacement
            .renderer
            .streaming_stats()
            .unwrap()
            .device
            .staging,
        0
    );

    drop(commands);
    old.uploads.discard();
    old.deferred.discard();
    drop(receipt);
    old.service();
    old.renderer.invalidate_device();
    assert_eq!(old.renderer.streaming_stats().unwrap().device.staging, 0);
    assert_eq!(old.renderer.streaming_stats().unwrap().device.gpu, 0);
    assert_eq!(global.used().staging, global.cap().staging - 2 * BYTES);
    assert!(replacement.service());
    replacement.draw(BLUE);
    assert_eq!(global.used().gpu, BYTES);
    drop(filler);
    assert_eq!(global.used().staging, 0);
}

#[test]
fn destroyed_device_keeps_sealed_upload_staging() {
    destroyed_device_keeps_owned_staging(UploadState::Sealed);
}

#[test]
fn destroyed_device_keeps_deferred_upload_staging() {
    destroyed_device_keeps_owned_staging(UploadState::Deferred);
}

#[test]
fn destroyed_device_keeps_armed_upload_staging_until_actual_release() {
    destroyed_device_keeps_owned_staging(UploadState::Armed);
}

#[test]
fn resource_budget_limits_new_stream_payload_and_reports_overlapping_ledgers() {
    let Some(mut f) = Fixture::new() else { return };
    let peer = make_session(&f.hub, Budget::new(cap()), SessionLimits::default());
    // A normal scoped GPU budget leaves the separate stream ledgers in charge.
    let settings = engine_render::ResourceBudget {
        renderer_gpu_bytes: Some(2 * 1024 * 1024),
        stream_upload_bytes_per_frame: Some(BYTES - 1),
        ..engine_render::ResourceBudget::default()
    };
    f.renderer.set_resource_budget(settings);
    f.renderer.set_stream_upload_allowance(Some(BYTES));
    f.bind(0, 0);
    f.ready(1);
    f.draw(RED);
    assert_eq!(f.renderer.streaming_stats().unwrap().device.gpu, 0);

    f.renderer
        .set_resource_budget(engine_render::ResourceBudget {
            stream_upload_bytes_per_frame: Some(BYTES * 2),
            ..settings
        });
    f.renderer.set_stream_upload_allowance(Some(BYTES - 1));
    f.draw(RED);
    assert_eq!(f.renderer.streaming_stats().unwrap().device.gpu, 0);

    f.renderer.set_stream_upload_allowance(Some(BYTES));
    let frame = f.encode();
    let snapshot = f.renderer.sample_resource_inventory(&f.scene, &f.uploads);
    let accounting = snapshot.streaming.unwrap();
    assert_eq!(snapshot.uploads.pending_streamed_bytes, BYTES);
    assert_eq!(accounting.device.used.gpu, BYTES);
    assert_eq!(accounting.device.used.staging, 2 * BYTES);
    assert_eq!(accounting.global.used.gpu, BYTES);
    assert_eq!(peer.accounting().global.used, accounting.global.used);
    assert_eq!(peer.accounting().device.used.gpu, 0);
    assert_eq!(accounting.held_frames, 1);
    let submitted = f.submit(frame);
    assert_eq!(submitted.published, 1);
    f.complete(submitted);
    let settled = f.renderer.sample_resource_inventory(&f.scene, &f.uploads);
    let accounting = settled.streaming.unwrap();
    assert_eq!(accounting.device.used.staging, 0);
    assert_eq!(accounting.device.peak.staging, 2 * BYTES);
    assert_eq!(settled.uploads.pending_streamed_bytes, 0);
    f.pixel(BLUE);
}
