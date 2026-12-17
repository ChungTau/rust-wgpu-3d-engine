//! The whole host on this machine's GPU: a window-less `CAMetalLayer`, the real render thread,
//! wgpu on Metal and the observed command queue. One test function, in order, because the host is
//! process-wide and this thread becomes its UI thread.
//!
//! A window-less layer on macOS is not an iPhone: nothing here is evidence of what iOS does when
//! an app resigns or enters the background. It checks that the pieces work together on a real
//! Metal device, and that the observer sees every command buffer wgpu makes.
//!
//! The second half draws an `engine-render` scene through the host with the standard
//! [`ScenePainter`], edited from this thread by its [`SceneClient`], which also reports what the
//! frames ran ([`SceneClient::effective_features`]).
#![cfg(target_vendor = "apple")]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use engine_core::glam::{Mat4, Vec3};
use engine_core::{
    primitives, AmbientLight, Camera, Color, DirectionalLight, ImageData, LocalLight,
};
use engine_ios::painters::TrianglePainter;
use engine_ios::{
    app_phase, close, configure, destroy, detach, diagnostics, memory_warning, now,
    register_painter, request_frame, set_render_mode, simulate_device_loss, status, tick,
    unregister_painter, CloseReason, Destroyed, Diagnostics, HostConfig, LodLevelSpec, LodSpec,
    MaterialSpec, Nanos, PaintError, PaintFrame, Painter, PainterId, Phase, RenderMode,
    SceneClient, ScenePainter, ScenePainterConfig, SceneStats, State, Status, Ticked, UploadSink,
    View,
};
use engine_render::{
    ext, AmbientOcclusion, BlendMode, FeatureStatus, FrameHooks, MeshUsage, RenderFeatures,
    RenderSettings, RenderState, ResourceRetention, TextureOptions,
};
use objc2::msg_send;
use objc2::rc::Retained;
use objc2_quartz_core::CAMetalLayer;

const SETTLE_NS: u64 = 50_000_000;
const TICK: Duration = Duration::from_millis(16);
/// How long any one step may take.
const BOUND: Duration = Duration::from_secs(10);

/// What the counting painter saw.
#[derive(Default)]
struct Counts {
    ready: AtomicU64,
    encoded: AtomicU64,
    uploaded: AtomicU64,
    dropped: AtomicU64,
    trimmed: AtomicU64,
}

/// The built-in triangle, counted.
struct Counting {
    inner: TrianglePainter,
    counts: Arc<Counts>,
}

impl Painter for Counting {
    fn device_ready(&mut self, gpu: ext::Gpu<'_>, format: wgpu::TextureFormat) {
        self.counts.ready.fetch_add(1, Ordering::Relaxed);
        self.inner.device_ready(gpu, format);
    }

    fn device_lost(&mut self) {
        self.inner.device_lost();
    }

    fn wants_frame(&mut self) -> bool {
        self.inner.wants_frame()
    }

    fn encode(&mut self, frame: &mut PaintFrame<'_>) -> Result<(), PaintError> {
        self.counts.encoded.fetch_add(1, Ordering::Relaxed);
        self.inner.encode(frame)
    }

    fn upload(&mut self, sink: &UploadSink<'_>) {
        self.counts.uploaded.fetch_add(1, Ordering::Relaxed);
        self.inner.upload(sink);
    }

    fn frame_dropped(&mut self) {
        self.counts.dropped.fetch_add(1, Ordering::Relaxed);
        self.inner.frame_dropped();
    }

    fn trim(&mut self) {
        self.counts.trimmed.fetch_add(1, Ordering::Relaxed);
        self.inner.trim();
    }
}

/// The scene painter, counted, and able to hold one encoded frame until the UI thread says.
struct Held {
    inner: ScenePainter,
    ready: Arc<AtomicU64>,
    /// Hold the next encoded frame.
    armed: Arc<AtomicBool>,
    held: Sender<()>,
    release: Receiver<()>,
}

impl Painter for Held {
    fn device_ready(&mut self, gpu: ext::Gpu<'_>, format: wgpu::TextureFormat) {
        self.ready.fetch_add(1, Ordering::Relaxed);
        self.inner.device_ready(gpu, format);
    }

    fn device_lost(&mut self) {
        self.inner.device_lost();
    }

    fn wants_frame(&mut self) -> bool {
        self.inner.wants_frame()
    }

    fn encode(&mut self, frame: &mut PaintFrame<'_>) -> Result<(), PaintError> {
        let encoded = self.inner.encode(frame);
        if self.armed.swap(false, Ordering::AcqRel) {
            // Encoded and not yet admitted: the UI thread closes the gate meanwhile.
            let _ = self.held.send(());
            let _ = self.release.recv_timeout(BOUND);
        }
        encoded
    }

    fn upload(&mut self, sink: &UploadSink<'_>) {
        self.inner.upload(sink);
    }

    fn frame_dropped(&mut self) {
        self.inner.frame_dropped();
    }

    fn trim(&mut self) {
        self.inner.trim();
    }
}

/// What the stage hooks saw, from the render thread.
#[derive(Default)]
struct StageCounts {
    ready: AtomicU64,
    lost: AtomicU64,
    encoded: AtomicU64,
    dropped: AtomicU64,
}

/// Work in every frame stage: an empty compute pass before the main pass, a render pass that
/// loads and stores the scene after it, and an empty pass at the end. It draws nothing; what
/// matters is that the stages' command buffers go through the observer and the gate. With
/// `fail`, every stage fails. With the `experimental-metal` feature the stages are native Metal
/// (`NativeMetalHooks`); without it they are recorded with wgpu calls.
fn stage_hooks(counts: &Arc<StageCounts>, fail: bool) -> Box<dyn FrameHooks + Send> {
    stages::hooks(Arc::clone(counts), fail)
}

#[cfg(feature = "experimental-metal")]
mod stages {
    use super::*;
    use engine_ios::{NativeDevice, NativeMetal, NativeMetalHooks, NativePass};
    use engine_render::{FrameStage, FrameStages};
    use objc2_metal::{MTLLoadAction, MTLRenderPassDescriptor, MTLStoreAction};

    pub(super) const KIND: &str = "native Metal";

    struct Native {
        counts: Arc<StageCounts>,
        fail: bool,
    }

    pub(super) fn hooks(counts: Arc<StageCounts>, fail: bool) -> Box<dyn FrameHooks + Send> {
        Box::new(NativeMetalHooks::new(Native { counts, fail }))
    }

    // SAFETY: it encodes only into the encoders it is given and keeps nothing.
    unsafe impl NativeMetal for Native {
        fn stages(&mut self) -> FrameStages {
            FrameStages::ALL
        }

        fn device_ready(&mut self, _: &NativeDevice<'_>) {
            self.counts.ready.fetch_add(1, Ordering::Relaxed);
        }

        fn device_lost(&mut self) {
            self.counts.lost.fetch_add(1, Ordering::Relaxed);
        }

        fn encode(&mut self, stage: FrameStage, pass: &mut NativePass<'_>) -> Result<(), String> {
            self.counts.encoded.fetch_add(1, Ordering::Relaxed);
            if self.fail {
                return Err("a stage failed on purpose".into());
            }
            match stage {
                FrameStage::BeforeMainPass => {
                    pass.compute().ok_or("no compute encoder")?;
                }
                FrameStage::AfterMainPass => {
                    let descriptor = MTLRenderPassDescriptor::new();
                    // SAFETY: index 0 is a colour attachment of every render pass descriptor.
                    let attachment =
                        unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
                    attachment.setTexture(Some(pass.scene_color()));
                    attachment.setLoadAction(MTLLoadAction::Load);
                    attachment.setStoreAction(MTLStoreAction::Store);
                    pass.render(&descriptor).ok_or("no render encoder")?;
                }
                FrameStage::AfterFrame => {
                    pass.blit().ok_or("no blit encoder")?;
                }
            }
            Ok(())
        }

        fn frame_dropped(&mut self) {
            self.counts.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[cfg(not(feature = "experimental-metal"))]
mod stages {
    use super::*;
    use engine_render::{FrameContext, FrameStage, FrameStages};

    pub(super) const KIND: &str = "wgpu";

    /// Restricted hooks: they record through `ext` only, with no `unsafe`.
    struct Wgpu {
        counts: Arc<StageCounts>,
        fail: bool,
        /// The device generation last seen (`ext::Gpu::generation`).
        device: Option<u64>,
    }

    pub(super) fn hooks(counts: Arc<StageCounts>, fail: bool) -> Box<dyn FrameHooks + Send> {
        Box::new(Wgpu {
            counts,
            fail,
            device: None,
        })
    }

    impl FrameHooks for Wgpu {
        fn stages(&mut self) -> FrameStages {
            FrameStages::ALL
        }

        fn encode_stage(
            &mut self,
            stage: FrameStage,
            ctx: &mut FrameContext<'_>,
        ) -> Result<(), String> {
            let generation = ctx.gpu.generation();
            if self.device != Some(generation) {
                self.device = Some(generation);
                self.counts.ready.fetch_add(1, Ordering::Relaxed);
            }
            self.counts.encoded.fetch_add(1, Ordering::Relaxed);
            if self.fail {
                return Err("a stage failed on purpose".into());
            }
            match stage {
                FrameStage::AfterMainPass => {
                    let _pass = ctx.encoder.render_pass(&ext::RenderPassDesc {
                        label: Some("test stage"),
                        color: &[Some(ext::ColorAttachment {
                            view: ctx.scene_color,
                            resolve_target: None,
                            ops: engine_render::wgpu::Operations {
                                load: engine_render::wgpu::LoadOp::Load,
                                store: engine_render::wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil: None,
                    });
                }
                FrameStage::BeforeMainPass | FrameStage::AfterFrame => {
                    let _pass = ctx.encoder.compute_pass(None);
                }
            }
            Ok(())
        }

        fn frame_dropped(&mut self) {
            self.counts.dropped.fetch_add(1, Ordering::Relaxed);
        }

        fn device_lost(&mut self) {
            if self.device.take().is_some() {
                self.counts.lost.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// The scene's resource counts that must not grow under churn.
fn gpu_counts(stats: &SceneStats) -> [u32; 5] {
    [
        stats.gpu_meshes,
        stats.gpu_textures,
        stats.gpu_buffers,
        stats.gpu_materials,
        stats.gpu_mirror_slots,
    ]
}

/// One round of churn: every kind made, drawn by a node, and removed again.
fn churn(client: &mut SceneClient) {
    let mesh = client
        .create_mesh(primitives::uv_sphere(0.3, 12, 8), MeshUsage::Static)
        .unwrap();
    let texture = client
        .create_texture(
            ImageData::solid(Color::rgb(0.2, 0.8, 0.2), 8, 8).unwrap(),
            TextureOptions::default(),
        )
        .unwrap();
    let mut spec = MaterialSpec::unlit(Color::WHITE);
    spec.textures[0] = Some(texture);
    let material = client.create_material(spec).unwrap();
    let node = client
        .create_node(mesh, material, Mat4::from_translation(Vec3::X))
        .unwrap();
    client.destroy_node(node).unwrap();
    client.destroy_material(material).unwrap();
    client.destroy_texture(texture).unwrap();
    client.destroy_mesh(mesh).unwrap();
}

/// The ledger's command buffers per presented frame, over `frames` frames from now.
fn buffers_per_frame(app: &mut App, frames: u64) -> f64 {
    let (created, presented) = (app.diagnostics().ledger.created, status().presented);
    app.until("measured", |s| s.presented >= presented + frames);
    let (created_to, presented_to) = (app.diagnostics().ledger.created, status().presented);
    (created_to - created) as f64 / (presented_to - presented) as f64
}

/// The UI thread's side of a host application.
struct App {
    layer: Retained<CAMetalLayer>,
    size: (u32, u32),
    painter: PainterId,
    counts: Arc<Counts>,
    ticks: u64,
}

impl App {
    fn retains(&self) -> usize {
        // SAFETY: a method of NSObject, with its type, on a live object.
        unsafe { msg_send![&*self.layer, retainCount] }
    }

    /// One display-link tick.
    fn tick(&mut self) -> Ticked {
        let view = View {
            in_window: true,
            hidden: false,
            size: self.size,
        };
        let layer = Retained::as_ptr(&self.layer).cast_mut().cast();
        self.ticks += 1;
        // SAFETY: the layer is alive across the call; this struct holds it.
        unsafe { tick(layer, view, 2.0, self.painter, now()) }
    }

    /// Ticks until `done` holds, at most for the bound. Panics with what it saw otherwise.
    fn until(&mut self, what: &str, mut done: impl FnMut(&Status) -> bool) -> Status {
        let start = Instant::now();
        loop {
            let ticked = self.tick();
            let status = status();
            if done(&status) {
                return status;
            }
            assert!(
                start.elapsed() < BOUND,
                "{what}: not within {BOUND:?}: {ticked:?} {status:?} {:?}",
                diagnostics()
            );
            std::thread::sleep(TICK);
        }
    }

    /// Ticks `count` times, without a condition.
    fn idle(&mut self, count: u32) {
        for _ in 0..count {
            self.tick();
            std::thread::sleep(TICK);
        }
    }

    fn diagnostics(&self) -> Diagnostics {
        diagnostics().expect("published")
    }
}

/// A new scene painter, holding `retention`, whose first frame (more than its 1 KiB deferred
/// limit of writes) is dropped: the gate closes while it is encoded. Then submission opens again
/// and the next frame is drawn. Returns that frame's status, the errors the scene queued and its
/// statistics; the generation is left running.
fn drop_the_first_frame(
    app: &mut App,
    retention: ResourceRetention,
    previous: u64,
) -> (Status, Vec<String>, SceneStats) {
    let (mut painter, mut client) = ScenePainter::new(ScenePainterConfig {
        retention,
        ..ScenePainterConfig::default()
    });
    painter.set_deferred_limit(1024);
    let sphere = client
        .create_mesh(primitives::uv_sphere(0.5, 24, 16), MeshUsage::Static)
        .unwrap();
    let texture = client
        .create_texture(
            ImageData::solid(Color::rgb(0.3, 0.3, 0.9), 64, 64).unwrap(),
            TextureOptions::default(),
        )
        .unwrap();
    let mut spec = MaterialSpec::lit(Color::WHITE);
    spec.textures[0] = Some(texture);
    let material = client.create_material(spec).unwrap();
    client
        .create_node(sphere, material, Mat4::IDENTITY)
        .unwrap();
    let camera = Camera::default().looking_at(Vec3::new(2.0, 1.5, 3.0), Vec3::ZERO, Vec3::Y);
    client.set_camera(camera).unwrap();
    let (held_sender, held) = channel();
    let (release, release_receiver) = channel();
    app.painter = register_painter(Box::new(Held {
        inner: painter,
        ready: Arc::new(AtomicU64::new(0)),
        armed: Arc::new(AtomicBool::new(true)),
        held: held_sender,
        release: release_receiver,
    }));
    let start = Instant::now();
    loop {
        app.tick();
        if held.try_recv().is_ok() {
            break;
        }
        assert!(start.elapsed() < BOUND, "no first frame was encoded");
        std::thread::sleep(Duration::from_millis(1));
    }
    close(CloseReason::Resign);
    release.send(()).unwrap();
    app.until("first frame dropped", |_| {
        client.stats().frames_dropped == 1
    });
    app_phase(Phase::Active);
    let drawn = app.until("drawn after the drop", |s| {
        s.handle > previous && s.state == State::Running && client.is_idle()
    });
    let errors = std::iter::from_fn(|| client.poll_error()).collect();
    (drawn, errors, client.stats())
}

fn summary(label: &str, d: &Diagnostics) {
    let l = &d.ledger;
    println!(
        "[{label}] halt={:?} acknowledged={} closed_out={} epochs_closed_out={} in_flight={} \
         refused={} device_losses={} dropped={} dropped_with_error={} retained={} | ledger: \
         devices={} created={} committed={} scheduled={} completed={} errored={} \
         commits_after_close={} commits_outside_sections={} created_after_close={} \
         frames_dropped={} unseen={} forwarded={} handlers_after_let_go={} handler_failures={} \
         listed={} missing={:?}",
        d.halt,
        d.acknowledged,
        d.closed_out,
        d.epochs_closed_out,
        d.frames_in_flight,
        d.admissions_refused,
        d.device_losses,
        d.generations_dropped,
        d.generations_dropped_with_error,
        d.generations_retained,
        l.devices,
        l.created,
        l.committed,
        l.scheduled,
        l.completed,
        l.errored,
        l.commits_after_close,
        l.commits_outside_sections,
        l.created_after_close,
        l.frames_dropped,
        l.unseen,
        l.forwarded,
        l.handlers_after_let_go,
        l.handler_failures,
        l.listed,
        l.missing,
    );
    if let Some(e) = &d.last_closed {
        println!(
            "[{label}] last closed epoch {} (generation {:?}, {:?}): in flight at close {}, \
             committed {}, after close {}, finished {}, close -> all finished {:?} ns",
            e.epoch,
            e.generation,
            e.reason,
            e.in_flight_at_close,
            e.committed,
            e.committed_after_close,
            e.finished,
            e.close_to_all_finished_ns(),
        );
    }
}

#[test]
fn the_host_runs_on_metal_through_its_whole_lifecycle() {
    let config = HostConfig {
        settle_ns: SETTLE_NS,
        render_mode: RenderMode::Continuous,
        finish_timeout_ns: None,
        // Every Metal device supports immediate data: the observed device is opened with it.
        immediate_size: 16,
    };
    assert!(configure(config));
    app_phase(Phase::Active);
    let counts = Arc::new(Counts::default());
    let painter = register_painter(Box::new(Counting {
        inner: TrianglePainter::new(false),
        counts: Arc::clone(&counts),
    }));
    let mut app = App {
        layer: CAMetalLayer::new(),
        size: (256, 256),
        painter,
        counts,
        ticks: 0,
    };
    let initial_retains = app.retains();

    // 1-2. Opening, and ten frames.
    let first = app.until("ten frames", |s| s.presented >= 10);
    let handle = first.handle;
    assert_ne!(handle, 0);
    assert_eq!(first.state, State::Running);
    assert_eq!(app.counts.ready.load(Ordering::Relaxed), 1);
    assert!(
        app.retains() > initial_retains,
        "the host retains the layer"
    );
    println!("ten frames after {} ticks", app.ticks);
    summary("running", &app.diagnostics());

    // 3. A resize: reconfigured once the generation's work finished.
    app.size = (320, 200);
    let before = status().presented;
    let resized = app.until("resize", |s| {
        s.state == State::Running && s.presented >= before + 3
    });
    assert_eq!(resized.handle, handle);

    // 4. Resigning, then the background: nothing is committed after the close.
    close(CloseReason::Resign);
    app_phase(Phase::Inactive);
    close(CloseReason::Background);
    app_phase(Phase::Background);
    let closed_at = now();
    let closed = app.until("closed out", |s| {
        let d = diagnostics().unwrap();
        let epoch = d.last_closed.map_or(0, |e| e.epoch);
        epoch > 0 && d.acknowledged == epoch && d.closed_out == epoch && s.presented > 0
    });
    let background = app.diagnostics();
    app.idle(10);
    let still = app.diagnostics();
    summary("background", &still);
    assert_eq!(still.ledger.commits_after_close, 0);
    assert_eq!(still.ledger.committed, background.ledger.committed);
    assert_eq!(still.ledger.created, background.ledger.created);
    assert_eq!(status().presented, closed.presented);
    let epoch = still.last_closed.expect("a closed epoch");
    assert_eq!(epoch.committed_after_close, 0);
    assert!(epoch.closed_out_at.is_some());

    // 5. Active again: frames resume only after the settle interval.
    app_phase(Phase::Inactive);
    app_phase(Phase::Active);
    let activated = now();
    let before = status().presented;
    let resumed = app.until("resumed", |s| s.presented > before);
    let first_present = resumed.last_present.expect("presented");
    assert!(
        first_present >= Nanos(activated.get() + SETTLE_NS),
        "a frame {} ns after activation",
        first_present.get() - activated.get()
    );
    assert!(activated > closed_at);
    assert_eq!(resumed.handle, handle, "the same generation");

    // 6. On demand: an idle scene commits nothing; a request draws exactly one frame.
    set_render_mode(RenderMode::OnDemand);
    app.idle(15);
    let idle_from = (status().presented, app.diagnostics().ledger.committed);
    app.idle(20);
    let idle_to = (status().presented, app.diagnostics().ledger.committed);
    assert_eq!(idle_to, idle_from, "an idle scene commits nothing");
    request_frame();
    app.until("requested", |s| s.presented > idle_from.0);
    app.idle(15);
    assert_eq!(status().presented, idle_from.0 + 1, "exactly one frame");

    // 7. A memory warning: the painter trims and one frame follows.
    let presented = status().presented;
    memory_warning();
    app.until("trimmed", |s| s.presented > presented);
    app.idle(10);
    assert_eq!(app.counts.trimmed.load(Ordering::Relaxed), 1);
    assert_eq!(status().presented, presented + 1);

    // 8. Detach: dropped once its work finished, then retired; the retain is given back.
    detach(handle);
    let dropped = app.until("dropped", |s| s.state.is_dropped());
    assert_eq!(dropped.state, State::Dropped);
    assert_eq!(destroy(handle), Destroyed::Retired);
    assert_eq!(destroy(handle), Destroyed::Refused, "stale");
    assert_eq!(
        app.retains(),
        initial_retains,
        "the layer's retains are back"
    );

    // 9. The same layer again: a new generation, the same device and painter.
    set_render_mode(RenderMode::Continuous);
    let before = status().presented;
    let again = app.until("re-attached", |s| s.presented >= before + 5);
    let triangle_buffers = buffers_per_frame(&mut app, 30);
    assert!(again.handle > handle);
    assert_eq!(
        app.counts.ready.load(Ordering::Relaxed),
        1,
        "the same device"
    );

    // 10. The observer saw everything.
    let observed = app.diagnostics();
    assert_eq!(observed.ledger.unseen, 0);
    assert_eq!(observed.ledger.forwarded, 0);

    // 10b. The triangle's generation ends; the scene painter takes the layer.
    detach(again.handle);
    app.until("triangle dropped", |s| s.state.is_dropped());
    assert_eq!(destroy(again.handle), Destroyed::Retired);
    let triangle = app.painter;
    let triangle_handle = again.handle;

    // 12. A lit cube, drawn by the scene painter.
    let (painter, mut client) = ScenePainter::new(ScenePainterConfig::default());
    let (held_sender, held) = channel();
    let (release, release_receiver) = channel();
    let armed = Arc::new(AtomicBool::new(false));
    let scene_ready = Arc::new(AtomicU64::new(0));
    app.painter = register_painter(Box::new(Held {
        inner: painter,
        ready: Arc::clone(&scene_ready),
        armed: Arc::clone(&armed),
        held: held_sender,
        release: release_receiver,
    }));
    let cube = client
        .create_mesh(primitives::cube(1.0), MeshUsage::Static)
        .unwrap();
    let lit = client
        .create_material(MaterialSpec::lit(Color::rgb(0.8, 0.3, 0.2)))
        .unwrap();
    let node = client.create_node(cube, lit, Mat4::IDENTITY).unwrap();
    let camera = Camera::default().looking_at(Vec3::new(2.0, 1.5, 3.0), Vec3::ZERO, Vec3::Y);
    client.set_camera(camera).unwrap();
    client
        .set_directional_light(DirectionalLight::new(
            Vec3::new(-0.4, -1.0, -0.3),
            Color::WHITE,
            2.0,
        ))
        .unwrap();
    client
        .set_ambient_light(AmbientLight {
            color: Color::WHITE,
            intensity: 0.1,
        })
        .unwrap();
    client
        .set_clear_color(Color::rgb(0.05, 0.05, 0.08))
        .unwrap();
    let before = status().presented;
    let drawn = app.until("the scene", |s| {
        s.handle > triangle_handle && s.presented >= before + 5 && client.is_idle()
    });
    let scene_handle = drawn.handle;
    assert_eq!(drawn.state, State::Running);
    assert_eq!(scene_ready.load(Ordering::Relaxed), 1, "the same device");
    let stats = client.stats();
    assert_eq!(stats.draw_calls, 1, "{stats:?}");
    assert_eq!(stats.triangles, 12);
    assert_eq!(stats.gpu_meshes, 1);
    assert!(stats.upload_bytes_total > 0);
    assert_eq!(client.poll_error(), None);
    // What the frames ran, as the render thread published it: nothing optional, with the
    // default settings' sample count.
    let features = client.effective_features().expect("a frame was encoded");
    assert_eq!(features.requested(), RenderFeatures::NONE, "{features:?}");
    assert_eq!(features.effective(), RenderFeatures::NONE, "{features:?}");
    assert_eq!(
        features.requested_sample_count,
        ScenePainterConfig::default().render.sample_count
    );
    assert_eq!(features.sample_count, stats.sample_count, "{features:?}");

    // 12a. The optional passes, switched on through the client while the scene runs, then off:
    // a coarser level of detail for the cube, ambient occlusion, the depth prepass, occlusion
    // culling, tiled lighting with three local lights (two point, one spot) and
    // order-independent transparency (for a translucent pane).
    let lights = [
        LocalLight::point(Vec3::new(1.0, 1.0, 1.0), Color::rgb(1.0, 0.3, 0.2), 3.0),
        LocalLight::point(Vec3::new(-1.0, 1.0, 1.0), Color::rgb(0.2, 0.4, 1.0), 3.0),
        LocalLight::spot(
            Vec3::new(0.0, 2.0, 0.5),
            Vec3::NEG_Y,
            Color::WHITE,
            5.0,
            0.3,
            0.6,
        ),
    ]
    .map(|light| client.create_light(light.with_range(6.0)).unwrap());
    let coarse = client
        .create_mesh(primitives::uv_sphere(0.5, 8, 4), MeshUsage::Static)
        .unwrap();
    let glass = client
        .create_material(MaterialSpec {
            render_state: RenderState {
                blend: BlendMode::AlphaBlend,
                ..RenderState::default()
            },
            ..MaterialSpec::lit(Color::new(0.2, 0.6, 1.0, 0.5))
        })
        .unwrap();
    let pane = client
        .create_node(
            coarse,
            glass,
            Mat4::from_translation(Vec3::new(0.3, 0.2, 1.0)),
        )
        .unwrap();
    client
        .set_node_lod(
            node,
            Some(LodSpec::new(vec![LodLevelSpec::new(coarse, 0.01)])),
        )
        .unwrap();
    client
        .set_ambient_occlusion(Some(AmbientOcclusion::default()))
        .unwrap();
    client
        .set_render_settings(RenderSettings {
            depth_prepass: true,
            occlusion_culling: true,
            tiled_lighting: true,
            order_independent_transparency: true,
            ..RenderSettings::default()
        })
        .unwrap();
    let before = status().presented;
    app.until("the optional passes", |s| {
        s.presented >= before + 5 && client.is_idle()
    });
    let passes = client.stats();
    println!("optional passes: {passes:?}");
    assert!(passes.prepass_draw_calls >= 1, "{passes:?}");
    assert_eq!(passes.ambient_occlusion_passes, 2, "{passes:?}");
    assert_eq!(passes.nodes_lod_reduced, 1, "{passes:?}");
    assert_eq!(passes.nodes_lod_culled, 0, "{passes:?}");
    assert!(passes.occlusion_culled_draws >= 1, "{passes:?}");
    assert!(passes.occlusion_tested_instances >= 1, "{passes:?}");
    assert_eq!(passes.local_lights, 3, "{passes:?}");
    // The light grid (64 x 64 columns) is used only where it culls; these few
    // lights may cover too much of the scene, so 0 is right too.
    assert!(matches!(passes.light_tiles, 0 | 4096), "{passes:?}");
    // Order-independent transparency needs an Apple GPU, which every Apple-silicon Mac has.
    if cfg!(all(feature = "experimental-metal", target_arch = "aarch64")) {
        assert!(passes.transparency_draw_calls >= 1, "{passes:?}");
    }
    assert_eq!(client.poll_error(), None);
    // The new settings' report, of the frame that drew them, agrees with the counters.
    let features = client
        .effective_features()
        .expect("the new settings' frame");
    println!("effective features: {features:?}");
    assert_eq!(features.requested(), RenderFeatures::ALL, "{features:?}");
    assert_eq!(features.depth_prepass, FeatureStatus::On);
    assert_eq!(features.occlusion_culling, FeatureStatus::On);
    assert_eq!(features.tiled_lighting, FeatureStatus::On);
    assert_eq!(features.ambient_occlusion, FeatureStatus::On);
    assert_eq!(features.tone_mapping, FeatureStatus::Off);
    let transparency = features.order_independent_transparency;
    assert_eq!(
        transparency.is_effective(),
        passes.transparency_draw_calls >= 1,
        "{features:?} {passes:?}"
    );
    if !cfg!(feature = "experimental-metal") {
        assert_eq!(transparency, FeatureStatus::UnsupportedBuild);
    } else if cfg!(target_arch = "aarch64") {
        assert_eq!(transparency, FeatureStatus::On);
    }
    assert_eq!(features.sample_count, passes.sample_count);
    // A light moved behind the camera (culled by its range) and one removed: one left.
    client
        .set_light(
            lights[0],
            LocalLight::point(Vec3::new(40.0, 30.0, 60.0), Color::WHITE, 1.0).with_range(1.0),
        )
        .unwrap();
    client.destroy_light(lights[1]).unwrap();
    let before = status().presented;
    app.until("lights changed", |s| {
        s.presented >= before + 2 && client.is_idle()
    });
    assert_eq!(client.stats().local_lights, 1, "{:?}", client.stats());
    // The cube hidden by its cull distance instead.
    client
        .set_node_lod(node, Some(LodSpec::new(vec![]).with_cull_distance(0.01)))
        .unwrap();
    app.until("culled by distance", |_| client.is_idle());
    let culled = client.stats();
    assert_eq!(
        (culled.nodes_lod_reduced, culled.nodes_lod_culled),
        (0, 1),
        "{culled:?}"
    );
    // And everything off again: the scene draws as before.
    client.set_node_lod(node, None).unwrap();
    client.set_ambient_occlusion(None).unwrap();
    client
        .set_render_settings(ScenePainterConfig::default().render)
        .unwrap();
    client.destroy_node(pane).unwrap();
    client.destroy_material(glass).unwrap();
    client.destroy_mesh(coarse).unwrap();
    client.destroy_light(lights[0]).unwrap();
    client.destroy_light(lights[2]).unwrap();
    let before = status().presented;
    app.until("the passes off", |s| {
        s.presented >= before + 3 && client.is_idle()
    });
    let off = client.stats();
    let counters = [
        off.prepass_draw_calls,
        off.ambient_occlusion_passes,
        off.nodes_lod_reduced,
        off.nodes_lod_culled,
        off.occlusion_culled_draws,
        off.occlusion_tested_instances,
        off.local_lights,
        off.light_tiles,
        off.transparency_draw_calls,
    ];
    assert_eq!(counters, [0; 9], "{off:?}");
    assert_eq!((off.draw_calls, off.triangles), (1, 12), "{off:?}");
    assert_eq!(client.poll_error(), None);
    let features = client
        .effective_features()
        .expect("the default settings' frame");
    assert_eq!(features.requested(), RenderFeatures::NONE, "{features:?}");
    assert_eq!(features.effective(), RenderFeatures::NONE, "{features:?}");
    assert_eq!(features.ambient_occlusion, FeatureStatus::Off);

    let scene_buffers = buffers_per_frame(&mut app, 30);
    println!("command buffers per frame: triangle {triangle_buffers:.2}, scene {scene_buffers:.2}");

    // 12b. Frame stages (native Metal with `experimental-metal`): their command buffers are made
    // by the observed queue during the encode, and committed by the frame's one submit inside
    // its section.
    let native = Arc::new(StageCounts::default());
    client.set_frame_hooks(Some(stage_hooks(&native, false)));
    let before = status().presented;
    app.until("native stages", |s| {
        s.presented >= before + 5 && native.encoded.load(Ordering::Relaxed) >= 15
    });
    assert_eq!(native.ready.load(Ordering::Relaxed), 1);
    let native_buffers = buffers_per_frame(&mut app, 30);
    println!(
        "command buffers per frame with {} stages: {native_buffers:.2}",
        stages::KIND
    );
    assert!(native_buffers >= scene_buffers + 4.0, "{native_buffers}");
    // Room for one more section is more than a frame makes.
    assert!(
        native_buffers < engine_ios::records::ROOM as f64,
        "{native_buffers}"
    );
    let d = app.diagnostics();
    assert_eq!((d.ledger.unseen, d.ledger.forwarded), (0, 0));
    assert_eq!(d.ledger.commits_outside_sections, 0);
    assert_eq!(client.poll_error(), None);

    // 13. On demand: an idle scene commits nothing; a transform draws exactly one frame.
    set_render_mode(RenderMode::OnDemand);
    app.idle(15);
    let idle_from = (status().presented, app.diagnostics().ledger.committed);
    app.idle(20);
    let idle_to = (status().presented, app.diagnostics().ledger.committed);
    assert_eq!(idle_to, idle_from, "an idle scene commits nothing");
    assert!(client.is_idle());
    client
        .set_node_transform(node, Mat4::from_rotation_y(0.5))
        .unwrap();
    assert!(!client.is_idle());
    app.until("moved", |s| s.presented > idle_from.0);
    app.idle(15);
    assert_eq!(status().presented, idle_from.0 + 1, "exactly one frame");
    assert!(client.is_idle());

    // 14. A burst of a thousand commands, applied in order: a destroy out of order would fail.
    let applied = client.stats().commands_applied;
    let mut made = Vec::new();
    for i in 0..1000 {
        match i % 4 {
            0 => made.push(client.create_node(cube, lit, Mat4::IDENTITY).unwrap()),
            1 => client.destroy_node(made.pop().unwrap()).unwrap(),
            _ => client
                .set_node_transform(node, Mat4::from_rotation_y(i as f32 * 0.001))
                .unwrap(),
        }
    }
    let before = status().presented;
    app.until("the burst", |_| client.is_idle());
    let burst = client.stats();
    assert_eq!(burst.commands_applied, applied + 1000);
    assert_eq!(client.poll_error(), None, "applied in order");
    assert_eq!(burst.draw_calls, 1);
    println!(
        "a burst of 1000 commands took {} frame(s)",
        status().presented - before
    );

    // 15. Churn: what is made and removed again leaves the renderer's counts flat.
    set_render_mode(RenderMode::Continuous);
    churn(&mut client);
    app.until("warmed up", |_| client.is_idle());
    let flat = gpu_counts(&client.stats());
    for round in 0..60 {
        churn(&mut client);
        if round % 3 == 0 {
            app.tick();
        }
    }
    app.until("churned", |_| client.is_idle());
    let before = status().presented;
    app.until("settled", |s| s.presented >= before + 3);
    assert_eq!(gpu_counts(&client.stats()), flat, "{:?}", client.stats());
    assert_eq!(client.poll_error(), None);

    // 16. Background and foreground: nothing committed after the close.
    close(CloseReason::Resign);
    app_phase(Phase::Inactive);
    close(CloseReason::Background);
    app_phase(Phase::Background);
    app.until("scene closed out", |_| {
        let d = diagnostics().unwrap();
        let epoch = d.last_closed.map_or(0, |e| e.epoch);
        epoch > 0 && d.closed_out == epoch
    });
    let background = app.diagnostics();
    client
        .set_node_tint(node, Color::rgb(1.0, 0.9, 0.9))
        .unwrap();
    app.idle(10);
    let still = app.diagnostics();
    assert_eq!(still.ledger.committed, background.ledger.committed);
    assert_eq!(still.ledger.commits_after_close, 0);
    app_phase(Phase::Inactive);
    app_phase(Phase::Active);
    let before = status().presented;
    app.until("foreground", |s| s.presented > before && client.is_idle());
    let cycled = app.diagnostics();
    summary("scene after background", &cycled);
    assert_eq!(cycled.ledger.commits_after_close, 0);
    assert_eq!(cycled.ledger.commits_outside_sections, 0);
    assert_eq!(cycled.ledger.unseen, 0);
    assert_eq!(cycled.ledger.forwarded, 0);

    // 17. A dropped frame: encoded, then the gate closes before it is admitted. Its uploads (a
    // new texture and mesh) are kept and written with the next admitted frame.
    set_render_mode(RenderMode::OnDemand);
    app.idle(5);
    let dropped_before = app.diagnostics().ledger.frames_dropped;
    let deferred_before = client.stats().deferred_bytes_total;
    armed.store(true, Ordering::Release);
    let sphere = client
        .create_mesh(primitives::uv_sphere(0.5, 24, 16), MeshUsage::Static)
        .unwrap();
    let texture = client
        .create_texture(
            ImageData::solid(Color::rgb(0.3, 0.3, 0.9), 64, 64).unwrap(),
            TextureOptions::default(),
        )
        .unwrap();
    let mut spec = MaterialSpec::lit(Color::WHITE);
    spec.textures[0] = Some(texture);
    let textured = client.create_material(spec).unwrap();
    client
        .create_node(
            sphere,
            textured,
            Mat4::from_translation(Vec3::new(1.5, 0.0, 0.0)),
        )
        .unwrap();
    let start = Instant::now();
    loop {
        app.tick();
        if held.try_recv().is_ok() {
            break;
        }
        assert!(start.elapsed() < BOUND, "no frame was encoded");
        std::thread::sleep(Duration::from_millis(1));
    }
    close(CloseReason::Resign);
    release.send(()).unwrap();
    app.until("dropped", |_| client.stats().frames_dropped == 1);
    assert!(!client.is_idle(), "a dropped frame satisfies nothing");
    assert_eq!(app.diagnostics().ledger.frames_dropped, dropped_before + 1);
    app_phase(Phase::Active);
    app.until("deferred uploads written", |_| client.is_idle());
    let deferred = client.stats();
    assert!(
        deferred.deferred_bytes_total > deferred_before + 64 * 64 * 4,
        "{deferred:?}"
    );
    assert_eq!(deferred.draw_calls, 2);
    assert_eq!(client.poll_error(), None);
    let d = app.diagnostics();
    assert_eq!(d.ledger.commits_after_close, 0);
    assert_eq!(d.halt, engine_ios::Halt::None);

    // 18. A device loss, simulated: marked, destroyed, parked; the host detaches the generation
    // by itself and the next one rebuilds the device, once. The scene is realised again.
    set_render_mode(RenderMode::Continuous);
    let realised = gpu_counts(&client.stats());
    simulate_device_loss();
    let before = status().presented;
    let rebuilt = app.until("rebuilt", |s| {
        s.handle > scene_handle
            && s.state == State::Running
            && s.presented >= before + 3
            && client.is_idle()
    });
    assert_eq!(scene_ready.load(Ordering::Relaxed), 2, "a new device");
    let after_loss = app.diagnostics();
    summary("after loss", &after_loss);
    assert_eq!(after_loss.device_losses, 1);
    assert_eq!(after_loss.ledger.devices, 2);
    assert_eq!(rebuilt.halt, engine_ios::Halt::None);
    let stats = client.stats();
    assert_eq!(gpu_counts(&stats)[..4], realised[..4], "{stats:?}");
    assert_eq!(stats.draw_calls, 2);
    assert_eq!(client.poll_error(), None);
    // The stage hooks were told of the dropped frame (step 17) and of the new device.
    assert!(native.dropped.load(Ordering::Relaxed) >= 1);
    assert_eq!(native.lost.load(Ordering::Relaxed), 1);
    assert_eq!(native.ready.load(Ordering::Relaxed), 2);

    // 18b. A failing stage drops its frame, is removed and reported; the frames that follow
    // draw without it, and the dropped frame's buffers were let go, not left behind.
    let failing = Arc::new(StageCounts::default());
    client.set_frame_hooks(Some(stage_hooks(&failing, true)));
    let dropped_before = app.diagnostics().ledger.frames_dropped;
    let before = status().presented;
    let mut reported = None;
    app.until("the failing hooks removed", |s| {
        reported = reported.take().or_else(|| client.poll_error());
        reported.is_some() && s.presented >= before + 3
    });
    let message = reported.unwrap();
    assert!(message.contains("failed on purpose"), "{message}");
    assert_eq!(failing.encoded.load(Ordering::Relaxed), 1, "not retried");
    assert_eq!(failing.dropped.load(Ordering::Relaxed), 0, "removed before");
    assert_eq!(app.diagnostics().ledger.frames_dropped, dropped_before + 1);
    client.set_frame_hooks(None);

    // 19. The triangle again, on the rebuilt device.
    detach(rebuilt.handle);
    app.until("scene dropped", |s| s.state.is_dropped());
    assert_eq!(destroy(rebuilt.handle), Destroyed::Retired);
    app.painter = triangle;
    let before = status().presented;
    let again = app.until("triangle again", |s| {
        s.handle > rebuilt.handle && s.state == State::Running && s.presented >= before + 3
    });
    assert_eq!(
        app.counts.ready.load(Ordering::Relaxed),
        2,
        "told of the new device"
    );

    // 19b. A first frame dropped with more than the deferred limit of writes. A scene that
    // released its CPU copies keeps the writes for the next admitted frame: re-creating would
    // find nothing to upload. A scene that kept them gives the writes up and uploads again.
    detach(again.handle);
    app.until("triangle dropped for the deferred limit", |s| {
        s.state.is_dropped()
    });
    assert_eq!(destroy(again.handle), Destroyed::Retired);
    let (released, errors, stats) = drop_the_first_frame(
        &mut app,
        ResourceRetention::ReleaseAfterUpload,
        again.handle,
    );
    assert!(
        !errors.iter().any(|e| e.contains("resource unavailable")),
        "{errors:?}"
    );
    assert!(
        errors
            .iter()
            .any(|e| e.contains("kept until GPU work is admitted")),
        "{errors:?}"
    );
    assert_eq!(stats.draw_calls, 1, "{stats:?}");
    detach(released.handle);
    app.until("released scene dropped", |s| s.state.is_dropped());
    assert_eq!(destroy(released.handle), Destroyed::Retired);
    unregister_painter(app.painter);
    let (kept, errors, stats) =
        drop_the_first_frame(&mut app, ResourceRetention::KeepCpuCopies, released.handle);
    assert!(
        !errors.iter().any(|e| e.contains("resource unavailable")),
        "{errors:?}"
    );
    assert!(
        errors
            .iter()
            .any(|e| e.contains("the scene is uploaded again")),
        "{errors:?}"
    );
    assert_eq!(stats.draw_calls, 1, "{stats:?}");
    detach(kept.handle);
    app.until("kept scene dropped", |s| s.state.is_dropped());
    assert_eq!(destroy(kept.handle), Destroyed::Retired);
    unregister_painter(app.painter);
    app.painter = triangle;
    let before = status().presented;
    let again = app.until("triangle after the deferred limit", |s| {
        s.handle > kept.handle && s.state == State::Running && s.presented >= before + 3
    });

    let end = app.diagnostics();
    assert_eq!(end.ledger.unseen, 0, "buffers made without a record");
    assert_eq!(
        end.ledger.forwarded, 0,
        "selectors forwarded to the real queue"
    );
    assert_eq!(end.ledger.missing, None);
    assert_eq!(end.ledger.commits_outside_sections, 0);
    assert_eq!(end.ledger.commits_after_close, 0);
    assert_eq!(end.generations_retained, 0);

    // 20. And the end, cleanly.
    detach(again.handle);
    app.until("dropped again", |s| s.state.is_dropped());
    assert_eq!(destroy(again.handle), Destroyed::Retired);
    assert_eq!(app.retains(), initial_retains);
    let counts = &app.counts;
    println!(
        "painter: ready={} encoded={} uploaded={} dropped={} trimmed={}; ticks={}",
        counts.ready.load(Ordering::Relaxed),
        counts.encoded.load(Ordering::Relaxed),
        counts.uploaded.load(Ordering::Relaxed),
        counts.dropped.load(Ordering::Relaxed),
        counts.trimmed.load(Ordering::Relaxed),
        app.ticks,
    );
    println!("scene: {:?}", client.stats());
    summary("end", &app.diagnostics());
}
