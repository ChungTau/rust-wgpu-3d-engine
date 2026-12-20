//! Registered ScenePainter clusters on the real windowless macOS Metal host.
#![cfg(target_os = "macos")]

#[path = "metal_stream_cluster/fixture.rs"]
mod fixture;

use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use engine_core::math::Vec3;
use engine_core::{AmbientLight, Camera, Color};
use engine_ios::{
    CloseReason, Destroyed, Halt, HostConfig, PaintError, PaintFrame, Painter, PainterId, Phase,
    RenderMode, SceneClient, ScenePainter, ScenePainterConfig, State, UploadSink, View, app_phase,
    close, configure, destroy, detach, diagnostics, memory_warning, register_painter,
    simulate_device_loss, status, tick, unregister_painter, wake,
};
use engine_render::streaming::cluster::{
    ClusterFeedback, ClusterMode, ClusterOptions, ClusterReason, ClusterStats,
};
use engine_render::streaming::session::{SessionError, SessionLimits, SessionStats};
use engine_render::streaming::texture::{TextureLimits, TextureState};
use engine_render::streaming::{
    Budget, Cost, MemorySource, PackLimits, Source, SourceId, StreamHub, StreamLimits,
};
use engine_render::{RenderSettings, ext};
use objc2::rc::Retained;
use objc2_quartz_core::CAMetalLayer;

use fixture::{ASSET, FIRST, pack};

const REPLACEMENT: SourceId = SourceId {
    namespace: 428,
    version: 2,
};
const SIDE: u32 = 192;
const TIMEOUT: Duration = Duration::from_secs(12);
const CAP: Cost = Cost {
    cpu: 32 << 20,
    staging: 2 << 20,
    gpu: 4 << 20,
    slots: 128,
};

struct Block {
    reached: mpsc::Sender<()>,
    proceed: mpsc::Receiver<()>,
}

struct ColdSibling {
    source: MemorySource,
    offset: u64,
    body_bytes: Arc<AtomicU64>,
    block: Mutex<Option<Block>>,
}

impl Source for ColdSibling {
    fn id(&self) -> SourceId {
        self.source.id()
    }

    fn len(&self) -> u64 {
        self.source.len()
    }

    fn external_bytes(&self) -> u64 {
        self.source.external_bytes()
    }

    fn read_exact_at(&self, offset: u64, bytes: &mut [u8]) -> io::Result<()> {
        if offset == self.offset {
            self.body_bytes
                .fetch_add(bytes.len() as u64, Ordering::AcqRel);
            if let Some(block) = self.block.lock().unwrap().take() {
                block.reached.send(()).unwrap();
                block
                    .proceed
                    .recv_timeout(TIMEOUT)
                    .map_err(io::Error::other)?;
            }
        }
        self.source.read_exact_at(offset, bytes)
    }
}

enum Action {
    Options(ClusterOptions),
    BlockAfterEncode(Block),
    ReplaceSource,
    Unload,
    Rebuild(Budget),
}

#[derive(Default)]
struct Snapshot {
    physical: AtomicU64,
    removed: AtomicBool,
    stats: Mutex<Option<ClusterStats>>,
    session: Mutex<Option<SessionStats>>,
}

struct Probe {
    painter: ScenePainter,
    actions: mpsc::Receiver<(Action, mpsc::Sender<()>)>,
    probe: Arc<Snapshot>,
    block: Option<Block>,
    rebuild: Option<Budget>,
}

impl Drop for Probe {
    fn drop(&mut self) {
        self.probe.removed.store(true, Ordering::Release);
    }
}

impl Painter for Probe {
    fn device_ready(&mut self, gpu: ext::Gpu<'_>, format: wgpu::TextureFormat) {
        self.probe
            .physical
            .store(gpu.generation(), Ordering::Release);
        self.painter.device_ready(gpu, format);
        if let Some(budget) = self.rebuild.take() {
            self.painter.replace_streaming_device(budget).unwrap();
        }
    }

    fn device_lost(&mut self) {
        self.painter.device_lost();
        assert!(self.painter.cluster_stats().is_none());
        *self.probe.stats.lock().unwrap() = None;
    }

    fn wants_frame(&mut self) -> bool {
        self.painter.wants_frame()
    }

    fn encode(&mut self, frame: &mut PaintFrame<'_>) -> Result<(), PaintError> {
        self.painter.encode(frame)?;
        if frame.recorded() != 0
            && let Some(block) = self.block.take()
        {
            let current = self.painter.cluster_stats().and_then(|stats| stats.frame);
            assert!(matches!(
                self.painter.set_cluster_options(ClusterOptions::default()),
                Err(SessionError::FrameState),
            ));
            block.reached.send(()).unwrap();
            block.proceed.recv_timeout(TIMEOUT).unwrap();
            assert_eq!(
                self.painter.cluster_stats().and_then(|stats| stats.frame),
                current
            );
        }
        Ok(())
    }

    fn upload(&mut self, sink: &UploadSink<'_>) {
        self.painter.upload(sink);
    }

    fn frame_dropped(&mut self) {
        self.painter.frame_dropped();
    }

    fn trim(&mut self) {
        self.painter.trim();
    }

    fn service(&mut self) -> bool {
        let more = self.painter.service();
        while let Ok((action, reply)) = self.actions.try_recv() {
            match action {
                Action::Options(options) => self.painter.set_cluster_options(options).unwrap(),
                Action::BlockAfterEncode(block) => self.block = Some(block),
                Action::ReplaceSource => {
                    assert!(self.painter.unload_cooked(FIRST, ASSET));
                    self.painter.load_cooked(REPLACEMENT, ASSET).unwrap();
                }
                Action::Unload => assert!(self.painter.unload_cooked(REPLACEMENT, ASSET)),
                Action::Rebuild(budget) => self.rebuild = Some(budget),
            }
            reply.send(()).unwrap();
        }
        *self.probe.stats.lock().unwrap() = self.painter.cluster_stats();
        *self.probe.session.lock().unwrap() = self.painter.streaming_stats();
        more
    }

    fn device_error(&mut self, error: &str) {
        self.painter.device_error(error);
    }
}

struct App {
    layer: Retained<CAMetalLayer>,
    painter: PainterId,
    actions: mpsc::Sender<(Action, mpsc::Sender<()>)>,
    probe: Arc<Snapshot>,
}

impl App {
    fn new(painter: ScenePainter) -> Self {
        let (actions, inbox) = mpsc::channel();
        let probe = Arc::new(Snapshot::default());
        let painter = register_painter(Box::new(Probe {
            painter,
            actions: inbox,
            probe: probe.clone(),
            block: None,
            rebuild: None,
        }));
        Self {
            layer: CAMetalLayer::new(),
            painter,
            actions,
            probe,
        }
    }

    fn tick(&self) {
        // SAFETY: App owns its layer until the host retires the attached surface.
        unsafe {
            tick(
                Retained::as_ptr(&self.layer).cast_mut().cast(),
                View {
                    in_window: true,
                    hidden: false,
                    size: (SIDE, SIDE),
                },
                1.0,
                self.painter,
                engine_ios::now(),
            );
        }
    }

    fn send(&self, action: Action) {
        let (reply, done) = mpsc::channel();
        self.actions.send((action, reply)).unwrap();
        wake();
        done.recv_timeout(TIMEOUT).unwrap();
    }

    fn accepted(&self) -> Option<ClusterStats> {
        *self.probe.stats.lock().unwrap()
    }

    fn retire(&self) {
        let handle = status().handle;
        assert_ne!(handle, 0);
        detach(handle);
        wait("retired surface", || destroy(handle) == Destroyed::Retired);
    }

    fn complete(&self) -> bool {
        diagnostics().is_some_and(|d| {
            d.ledger.committed != 0
                && d.ledger.committed == d.ledger.completed
                && d.frames_in_flight == 0
        }) && self
            .probe
            .session
            .lock()
            .unwrap()
            .is_some_and(|s| s.held_frames == 0 && s.quarantined_frames == 0)
    }
}

#[track_caller]
fn wait(label: &str, mut ready: impl FnMut() -> bool) {
    let start = Instant::now();
    while !ready() {
        assert!(
            start.elapsed() < TIMEOUT && status().halt == Halt::None,
            "{label}: {:?} {:?}",
            status(),
            diagnostics(),
        );
        thread::sleep(Duration::from_millis(2));
    }
}

fn active(client: &SceneClient, source: SourceId, triangles: u64) -> bool {
    client
        .cooked_geometry_info(source, ASSET, 0)
        .is_some_and(|row| row.triangles == triangles && row.active_pages > 0)
}

fn options() -> ClusterOptions {
    ClusterOptions::new(ClusterMode::Indirect).with_feedback(ClusterFeedback::Desktop)
}

fn indirect(stats: ClusterStats) {
    assert_eq!(stats.requested, ClusterMode::Indirect, "{stats:?}");
    assert_eq!(stats.effective, ClusterMode::Indirect, "{stats:?}");
    assert_eq!(stats.reason, ClusterReason::None, "{stats:?}");
    assert_eq!(stats.feedback_requested, ClusterFeedback::Desktop);
    assert_eq!(stats.feedback_effective, ClusterFeedback::Cpu);
    assert_eq!(stats.feedback_reason, ClusterReason::RestrictedHost);
    assert!(
        stats.workgroups > 0 && stats.indirect_calls > 0,
        "{stats:?}"
    );
    assert_eq!(stats.argument_records, stats.indirect_calls);
    assert_eq!(stats.argument_bytes, u64::from(stats.indirect_calls) * 20);
    assert_eq!(stats.readback_gpu_bytes, 0);
    assert!(stats.observation.is_none());
    assert_eq!(stats.feedback.copies, 0);
    assert_eq!(stats.feedback.copy_bytes, 0);
    assert_eq!(stats.feedback.hints_accepted, 0);
    assert_eq!(stats.feedback.matching_reads, 0);
}

#[test]
fn registered_apple_clusters_submit_recover_and_keep_feedback_on_cpu() {
    assert!(configure(HostConfig {
        render_mode: RenderMode::OnDemand,
        ..HostConfig::default()
    }));
    app_phase(Phase::Active);
    let global = Budget::new(CAP);
    let device = Budget::new(CAP);
    let hub = StreamHub::new(global.clone(), StreamLimits::default()).unwrap();
    let (bytes, (offset, expected_bytes)) = pack(false);
    let body_bytes = Arc::new(AtomicU64::new(0));
    let (arrived, reached) = mpsc::channel();
    let (release, proceed) = mpsc::channel();
    hub.open(
        Arc::new(ColdSibling {
            source: MemorySource::new(FIRST, bytes),
            offset,
            body_bytes: body_bytes.clone(),
            block: Mutex::new(Some(Block {
                reached: arrived,
                proceed,
            })),
        }),
        PackLimits::default(),
    )
    .unwrap();
    hub.open(
        Arc::new(MemorySource::new(REPLACEMENT, pack(true).0)),
        PackLimits::default(),
    )
    .unwrap();
    let (mut painter, mut client) = ScenePainter::new(ScenePainterConfig {
        render: RenderSettings {
            sample_count: 1,
            ..RenderSettings::default()
        },
        ..ScenePainterConfig::default()
    });
    painter.set_cluster_options(options()).unwrap();
    let mut limits = SessionLimits::default();
    limits.max_frames = 1;
    painter
        .attach_streaming(&hub, device.clone(), limits)
        .unwrap();
    painter.enable_cooked(TextureLimits::default()).unwrap();
    painter.load_cooked(FIRST, ASSET).unwrap();
    client
        .set_clear_color(Color::new(0.025, 0.036, 0.055, 1.0))
        .unwrap();
    client
        .set_ambient_light(AmbientLight::new(Color::WHITE, 0.8))
        .unwrap();
    let center = Vec3::new(2.0, 2.0, 0.0);
    client
        .set_camera(Camera::orthographic(5.0, 0.01, 20.0).looking_at(
            center + Vec3::Z * 6.0,
            center,
            Vec3::Y,
        ))
        .unwrap();
    let app = App::new(painter);
    app.tick();
    reached
        .recv_timeout(TIMEOUT)
        .expect("CPU-requested sibling reached the Source");
    wait("indirect complete parent with partial refinement", || {
        app.complete()
            && active(&client, FIRST, 1)
            && app
                .accepted()
                .is_some_and(|s| s.effective == ClusterMode::Indirect)
    });
    indirect(app.accepted().unwrap());
    assert_eq!(body_bytes.load(Ordering::Acquire), expected_bytes);
    let coarse = app.accepted().unwrap();
    release.send(()).unwrap();
    wait("CPU demand publishes the complete fine cut", || {
        app.complete()
            && active(&client, FIRST, 3)
            && app.accepted().is_some_and(|s| s.indirect_calls == 3)
    });
    let warm = app.accepted().unwrap();
    indirect(warm);
    assert!(warm.cut_epoch > coarse.cut_epoch);
    let first_image = client.cooked_texture_info(FIRST, ASSET, 0).unwrap();
    assert_eq!(first_image.state, TextureState::Resident);
    let first_image = first_image.image.unwrap();
    println!(
        "Apple accepted parent/detail: {coarse:?} / {warm:?}; cold sibling {expected_bytes} bytes"
    );

    let limit = options().with_limits(1, 1, 16 << 20).unwrap();
    app.send(Action::Options(limit));
    wait("capacity policy preserves the complete direct cut", || {
        app.complete()
            && app
                .accepted()
                .is_some_and(|s| s.reason == ClusterReason::Limit)
    });
    let fallback = app.accepted().unwrap();
    assert_eq!(fallback.effective, ClusterMode::Direct);
    assert_eq!((fallback.workgroups, fallback.indirect_calls), (0, 0));
    assert!(active(&client, FIRST, 3));
    app.send(Action::Options(options()));
    wait("indirect recovers on the same install", || {
        app.complete()
            && app
                .accepted()
                .is_some_and(|s| s.effective == ClusterMode::Indirect)
    });
    let before_drop = app.accepted().unwrap();
    indirect(before_drop);

    let (arrived, reached) = mpsc::channel();
    let (release, proceed) = mpsc::channel();
    app.send(Action::BlockAfterEncode(Block {
        reached: arrived,
        proceed,
    }));
    client.request_frame();
    wake();
    reached
        .recv_timeout(TIMEOUT)
        .expect("encoded frame is awaiting admission");
    let presented = status().presented;
    let before_uploads = client.stats().upload_bytes_total;
    let dropped = client.stats().frames_dropped;
    close(CloseReason::Resign);
    app_phase(Phase::Background);
    release.send(()).unwrap();
    wait("gate drops encoded clusters before flush", || {
        client.stats().frames_dropped > dropped
    });
    assert_eq!(app.accepted().unwrap().frame, before_drop.frame);
    assert_eq!(status().presented, presented);
    assert_eq!(client.stats().upload_bytes_total, before_uploads);
    app_phase(Phase::Active);
    wait("reopen admits and publishes a fresh cluster frame", || {
        app.tick();
        app.complete() && app.accepted().is_some_and(|s| s.frame != before_drop.frame)
    });
    indirect(app.accepted().unwrap());

    app.send(Action::ReplaceSource);
    wait("replaced texture and geometry converge", || {
        app.complete()
            && active(&client, REPLACEMENT, 3)
            && client
                .cooked_texture_info(REPLACEMENT, ASSET, 0)
                .is_some_and(|row| row.state == TextureState::Resident)
            && app.accepted().is_some_and(|s| s.indirect_calls == 3)
    });
    assert!(client.cooked_texture_info(FIRST, ASSET, 0).is_none());
    assert_ne!(
        client
            .cooked_texture_info(REPLACEMENT, ASSET, 0)
            .unwrap()
            .image,
        Some(first_image),
    );
    let before_trim = app.accepted().unwrap();
    memory_warning();
    client.request_frame();
    wake();
    wait("memory trim presents the retained parent", || {
        app.complete()
            && active(&client, REPLACEMENT, 1)
            && app.accepted().is_some_and(|s| {
                s.effective == ClusterMode::Indirect
                    && s.indirect_calls == 1
                    && s.frame != before_trim.frame
            })
    });
    indirect(app.accepted().unwrap());

    let before_loss = app.accepted().unwrap().frame.unwrap();
    let old_physical = app.probe.physical.load(Ordering::Acquire);
    let rebuilt = Budget::new(CAP);
    app.send(Action::Rebuild(rebuilt.clone()));
    simulate_device_loss();
    wait("loss clears accepted stats", || {
        status().state == State::DeviceLost && app.accepted().is_none()
    });
    app.retire();
    assert_eq!(device.used(), Cost::default());
    wait("new Metal device restores opt-in clusters", || {
        app.tick();
        app.complete()
            && active(&client, REPLACEMENT, 3)
            && app.accepted().is_some_and(|s| {
                s.effective == ClusterMode::Indirect
                    && s.frame
                        .is_some_and(|id| id.device_generation != before_loss.device_generation)
            })
    });
    let recovered = app.accepted().unwrap();
    indirect(recovered);
    assert_ne!(app.probe.physical.load(Ordering::Acquire), old_physical);
    assert!(rebuilt.used().gpu > 0);

    // A known completed frame followed by ordinary on-demand service should go idle.
    client.request_frame();
    wake();
    wait("final deliberate frame retires", || {
        app.complete() && app.accepted().is_some_and(|s| s.frame != recovered.frame)
    });
    let idle = diagnostics().unwrap().ledger.committed;
    let reads = hub.stats().read_bytes;
    thread::sleep(Duration::from_millis(80));
    assert_eq!(diagnostics().unwrap().ledger.committed, idle);
    assert_eq!(hub.stats().read_bytes, reads);
    assert_eq!(body_bytes.load(Ordering::Acquire), expected_bytes);

    let last_accepted = app.accepted().unwrap();
    assert!(last_accepted.table_cache_hit && last_accepted.table_gpu_bytes > 0);
    let before_unload = status().presented;
    app.send(Action::Unload);
    wait("the unbound scene presents and retires", || {
        app.complete()
            && status().presented > before_unload
            && client.cooked_geometry_info(REPLACEMENT, ASSET, 0).is_none()
    });
    wait(
        "no cache or device lease survives removing the final install",
        || rebuilt.used() == Cost::default(),
    );
    assert_eq!(
        app.accepted().unwrap().frame,
        last_accepted.frame,
        "the ordinary empty present has no cluster record",
    );
    app.send(Action::Options(ClusterOptions::default()));
    wait("disabling the opt-in clears cluster diagnostics", || {
        app.accepted().is_none()
    });
    app.retire();
    unregister_painter(app.painter);
    wait("unregistered painter and old-device leases retire", || {
        app.probe.removed.load(Ordering::Acquire) && rebuilt.used() == Cost::default()
    });
    assert!(hub.forget_source(FIRST).unwrap());
    assert!(hub.forget_source(REPLACEMENT).unwrap());
    hub.close();
    drop(hub);
    wait("retired sources and device leases", || {
        global.used() == Cost::default() && rebuilt.used() == Cost::default()
    });
    let d = diagnostics().unwrap();
    assert_eq!(d.halt, Halt::None);
    assert_eq!(d.device_losses, 1);
    assert_eq!(d.ledger.commits_after_close, 0);
    assert_eq!(d.ledger.commits_outside_sections, 0);
    assert_eq!(d.ledger.created_after_close, 0);
    assert_eq!(d.ledger.handler_failures, 0);
    assert_eq!(d.ledger.handlers_after_let_go, 0);
    assert_eq!(d.ledger.errored, 0);
    assert_eq!(d.ledger.missing, None);
    assert_eq!(d.ledger.committed, d.ledger.completed);
    assert_eq!(d.frames_in_flight, 0);
    assert!(client.poll_error().is_none());
    println!(
        "Apple accepted after generation replacement: {recovered:?}; {idle} completed commitments"
    );
}
