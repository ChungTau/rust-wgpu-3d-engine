//! Registered ScenePainter geometry playback on the real windowless macOS Metal host.
#![cfg(target_os = "macos")]

#[path = "stream_textures/capture.rs"]
mod capture;

use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use engine_core::math::{Mat4, Vec3};
use engine_core::mesh::StandardVertex;
use engine_core::{AmbientLight, Camera, Color, Indices, MeshData, ModelData, ModelPrimitive};
use engine_ios::time::Nanos;
use engine_ios::{
    Destroyed, Halt, HostConfig, PaintError, PaintFrame, Painter, Phase, RenderMode, SceneClient,
    ScenePainter, ScenePainterConfig, State, UploadSink, View, app_phase, configure, destroy,
    detach, diagnostics, now, register_painter, simulate_device_loss, status, tick,
    unregister_painter, wake,
};
use engine_render::RenderSettings;
use engine_render::ext;
use engine_render::streaming::geometry::{
    AuthoredLevel, GeometryCompiler, GeometryInfo, GeometryLimits, GeometryState, MeshSplits,
};
use engine_render::streaming::manifest::{AssetKey, AssetManifest, GEOMETRY_KIND};
use engine_render::streaming::session::{SessionLimits, SessionStats};
use engine_render::streaming::texture::TextureLimits;
use engine_render::streaming::{
    Budget, Cost, MemorySource, Pack, PackLimits, PackWriter, Source, SourceId, StreamHub,
    StreamLimits,
};
use objc2::rc::Retained;
use objc2_quartz_core::CAMetalLayer;

use capture::{CaptureColor, Captures};

const SIDE: u32 = 384;
const BOUND: Duration = Duration::from_secs(12);
const PACK_LIMITS: PackLimits = PackLimits {
    max_directory_bytes: 4096,
    max_entries: 32,
    max_dependencies: 32,
    max_page_bytes: 8192,
    max_decoded_bytes: 65_536,
    max_dependency_depth: 8,
};
const ASSET: AssetKey = AssetKey {
    asset: 31,
    revision: 17,
};
const FIRST: SourceId = SourceId {
    namespace: 427,
    version: 1,
};
const REPLACEMENT: SourceId = SourceId {
    namespace: 427,
    version: 2,
};
const CAP: Cost = Cost {
    cpu: 32 << 20,
    staging: 2 << 20,
    gpu: 4 << 20,
    slots: 128,
};
const REBUILD_CAP: Cost = Cost {
    gpu: 1 << 20,
    ..CAP
};

fn model(positions: &[[f32; 3]], indices: Vec<u32>) -> ModelData {
    let vertices = positions
        .iter()
        .map(|&p| StandardVertex::new(p, [0.0, 0.0, 1.0], [0.0; 2], [0.8, 0.3, 0.15, 1.0]))
        .collect();
    let mesh = MeshData::from_standard_vertices(vertices, Some(Indices::U32(indices))).unwrap();
    ModelData {
        primitives: vec![ModelPrimitive {
            mesh: Arc::new(mesh),
            material: None,
            transform: Mat4::IDENTITY,
            name: None,
        }],
        ..ModelData::default()
    }
}

fn fixture() -> (Arc<[u8]>, u64) {
    let positions = [
        [0.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [0.0, 4.0, 0.0],
        [1.0, 1.0, 0.6],
    ];
    let coarse = model(&positions[..3], vec![0, 1, 2]);
    let fine = model(&positions, vec![0, 1, 3, 1, 2, 3, 2, 0, 3]);
    let levels = [AuthoredLevel {
        model: &coarse,
        splits: &[MeshSplits {
            mesh: 0,
            children: vec![vec![0, 1, 2]],
        }],
    }];
    let mut limits = GeometryLimits::default();
    limits.max_page_bytes = 330;
    let cooked = GeometryCompiler::compile(ASSET, &fine, &levels, limits).unwrap();
    let manifest = AssetManifest {
        key: ASSET,
        geometry: Some(cooked.reference()),
        materials: vec![],
        textures: vec![],
    }
    .encode_page(limits.manifest)
    .unwrap();
    let mut writer = PackWriter::new(PACK_LIMITS);
    manifest.push_to(&mut writer).unwrap();
    cooked.append_to(&mut writer).unwrap();
    let path = std::env::temp_dir().join(format!("w3d-apple-geometry-{}.pack", std::process::id()));
    writer.finish(&path).unwrap();
    let bytes: Arc<[u8]> = std::fs::read(&path).unwrap().into();
    std::fs::remove_file(path).unwrap();
    let pack = Pack::open(
        Arc::new(MemorySource::new(FIRST, bytes.clone())),
        PACK_LIMITS,
    )
    .unwrap();
    let sibling = pack
        .entries()
        .iter()
        .filter(|entry| entry.key.kind == GEOMETRY_KIND)
        .max_by_key(|entry| entry.key.part)
        .unwrap();
    assert!(sibling.key.part >= 3);
    (bytes, sibling.offset)
}

struct Delayed {
    source: MemorySource,
    offset: u64,
    gate: Mutex<Option<(mpsc::Sender<usize>, mpsc::Receiver<()>)>>,
}

impl Source for Delayed {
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
        if offset == self.offset
            && let Some((entered, release)) = self.gate.lock().unwrap().take()
        {
            let _ = entered.send(bytes.len());
            release.recv_timeout(BOUND).map_err(io::Error::other)?;
        }
        self.source.read_exact_at(offset, bytes)
    }
}

enum Action {
    Load(SourceId),
    Unload(SourceId),
    ReplaceBudget(Budget),
}

#[derive(Default)]
struct Probe {
    generation: AtomicU64,
    session: Mutex<Option<SessionStats>>,
    geometry: Mutex<Option<GeometryInfo>>,
}

struct Harness {
    painter: ScenePainter,
    actions: mpsc::Receiver<(Action, mpsc::Sender<Nanos>)>,
    capture: Captures,
    probe: Arc<Probe>,
    replacement: Option<Budget>,
}

impl Painter for Harness {
    fn device_ready(&mut self, gpu: ext::Gpu<'_>, format: wgpu::TextureFormat) {
        self.probe
            .generation
            .store(gpu.generation(), Ordering::Release);
        self.painter.device_ready(gpu, format);
        if let Some(budget) = self.replacement.take() {
            self.painter.replace_streaming_device(budget).unwrap();
        }
    }

    fn device_lost(&mut self) {
        self.painter.device_lost();
        self.capture.lock().unwrap().take();
    }

    fn wants_frame(&mut self) -> bool {
        self.painter.wants_frame()
    }

    fn encode(&mut self, frame: &mut PaintFrame<'_>) -> Result<(), PaintError> {
        self.painter.encode(frame)
    }

    fn upload(&mut self, sink: &UploadSink<'_>) {
        self.painter.upload(sink);
    }

    fn frame_dropped(&mut self) {
        self.painter.frame_dropped();
        self.capture.lock().unwrap().take();
    }

    fn service(&mut self) -> bool {
        while let Ok((action, done)) = self.actions.try_recv() {
            match action {
                Action::Load(source) => self.painter.load_cooked(source, ASSET).unwrap(),
                Action::Unload(source) => assert!(self.painter.unload_cooked(source, ASSET)),
                Action::ReplaceBudget(budget) => self.replacement = Some(budget),
            }
            let _ = done.send(now());
        }
        let more = self.painter.service();
        *self.probe.session.lock().unwrap() = self.painter.streaming_stats();
        *self.probe.geometry.lock().unwrap() =
            self.painter.cooked_geometry_info(REPLACEMENT, ASSET, 0);
        more
    }
}

struct App {
    layer: Retained<CAMetalLayer>,
    painter: engine_ios::PainterId,
    actions: mpsc::Sender<(Action, mpsc::Sender<Nanos>)>,
    capture: Captures,
    probe: Arc<Probe>,
}

impl App {
    fn new(painter: ScenePainter, capture: Captures) -> Self {
        let (actions, inbox) = mpsc::channel();
        let probe = Arc::new(Probe::default());
        let painter = register_painter(Box::new(Harness {
            painter,
            actions: inbox,
            capture: capture.clone(),
            probe: probe.clone(),
            replacement: None,
        }));
        Self {
            layer: CAMetalLayer::new(),
            painter,
            actions,
            capture,
            probe,
        }
    }

    fn tick(&self, hidden: bool, size: (u32, u32)) {
        // SAFETY: App owns the layer until the attached generation has retired.
        unsafe {
            tick(
                Retained::as_ptr(&self.layer).cast_mut().cast(),
                View {
                    in_window: true,
                    hidden,
                    size,
                },
                1.0,
                self.painter,
                now(),
            );
        }
    }

    fn present(&self) {
        let before = status().presented;
        wait("windowless Metal present", || {
            self.tick(false, (SIDE, SIDE));
            status().presented > before
        });
    }

    fn send(&self, action: Action) -> Nanos {
        let (done, observed) = mpsc::channel();
        self.actions.send((action, done)).unwrap();
        wake();
        observed.recv_timeout(BOUND).unwrap()
    }

    fn retire(&self) {
        let handle = status().handle;
        assert_ne!(handle, 0);
        detach(handle);
        wait("surface retired under the host gate", || {
            destroy(handle) == Destroyed::Retired
        });
    }

    fn completed(&self) -> bool {
        diagnostics().is_some_and(|d| {
            d.ledger.committed != 0
                && d.ledger.completed == d.ledger.committed
                && d.frames_in_flight == 0
        }) && self
            .probe
            .session
            .lock()
            .unwrap()
            .is_some_and(|s| s.held_frames == 0 && s.quarantined_frames == 0)
    }

    fn pixels_after(&self, after: Option<Nanos>) -> Vec<u8> {
        let mut pixels = None;
        wait("post-present Metal image witness", || {
            if let Ok(capture) = self.capture.try_lock() {
                pixels = capture.as_ref().and_then(|readback| match after {
                    Some(boundary) => readback.completed_pixels_after(Some(boundary)),
                    None => readback.completed_pixels(),
                });
            }
            pixels.is_some()
        });
        pixels.unwrap()
    }
}

#[track_caller]
fn wait(label: &str, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(
            status().halt == Halt::None && start.elapsed() < BOUND,
            "{label}: {:?} {:?}",
            status(),
            diagnostics()
        );
        thread::sleep(Duration::from_millis(2));
    }
}

fn complete_cut(client: &SceneClient, source: SourceId, triangles: u64) -> Option<GeometryInfo> {
    client
        .cooked_geometry_info(source, ASSET, 0)
        .filter(|row| row.triangles == triangles && row.active_pages != 0)
}

fn foreground(pixels: &[u8]) -> usize {
    pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|pixel| pixel.as_slice() != &pixels[..4])
        .count()
}

#[test]
fn registered_scene_painter_publishes_complete_geometry_and_rebuilds() {
    assert!(configure(HostConfig {
        render_mode: RenderMode::OnDemand,
        ..HostConfig::default()
    }));
    app_phase(Phase::Active);
    let (bytes, offset) = fixture();
    let (entered, reached) = mpsc::channel();
    let (release, proceed) = mpsc::channel();
    let global = Budget::new(CAP);
    let device = Budget::new(CAP);
    let hub = StreamHub::new(global.clone(), StreamLimits::default()).unwrap();
    let (mut painter, mut client) = ScenePainter::new(ScenePainterConfig {
        render: RenderSettings {
            sample_count: 1,
            ..RenderSettings::default()
        },
        ..ScenePainterConfig::default()
    });
    let mut limits = SessionLimits::default();
    limits.max_frames = 1;
    painter
        .attach_streaming(&hub, device.clone(), limits)
        .unwrap();
    painter.enable_cooked(TextureLimits::default()).unwrap();
    hub.open(
        Arc::new(Delayed {
            source: MemorySource::new(FIRST, bytes.clone()),
            offset,
            gate: Mutex::new(Some((entered, proceed))),
        }),
        PACK_LIMITS,
    )
    .unwrap();
    hub.open(Arc::new(MemorySource::new(REPLACEMENT, bytes)), PACK_LIMITS)
        .unwrap();
    painter.load_cooked(FIRST, ASSET).unwrap();
    assert!(painter.cooked_geometry_info(FIRST, ASSET, 0).is_none());
    assert!(client.geometry_stats().is_none());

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
    let captures = Captures::default();
    client.set_frame_hooks(Some(Box::new(CaptureColor(captures.clone()))));
    let app = App::new(painter, captures);
    app.present();

    wait(
        "root submission publishes and paints one complete parent",
        || app.completed() && complete_cut(&client, FIRST, 1).is_some(),
    );
    let coarse = complete_cut(&client, FIRST, 1).unwrap();
    assert_ne!(coarse.state, GeometryState::Failed);
    let coarse_pixels = foreground(&app.pixels_after(None));
    assert!(coarse_pixels > 1_000);
    let received = client.geometry_stats().unwrap();
    assert!(received.published_pages >= 1 && received.published_bytes != 0);
    assert!(received.submitted_pages >= received.published_pages);
    println!(
        "Metal root: {} submitted pages, {} published bytes, {coarse_pixels} foreground pixels",
        received.submitted_pages, received.published_bytes,
    );

    let bytes_waiting = reached
        .recv_timeout(BOUND)
        .expect("published parent triggered sibling I/O");
    let held = complete_cut(&client, FIRST, 1).expect("delayed sibling keeps the complete parent");
    assert!(held.missing_pages > 0);
    assert_eq!(held.cut_epoch, coarse.cut_epoch);

    app.tick(true, (SIDE, SIDE));
    app.tick(false, (0, 0));
    let before_hidden = status().presented;
    app.send(Action::Unload(FIRST));
    assert!(client.cooked_geometry_info(FIRST, ASSET, 0).is_none());
    app.send(Action::Load(REPLACEMENT));
    release.send(()).unwrap();
    wait("old reads drain with no drawable", || hub.stats().jobs == 0);
    assert_eq!(status().presented, before_hidden);
    assert!(client.cooked_geometry_info(FIRST, ASSET, 0).is_none());
    assert!(complete_cut(&client, REPLACEMENT, 3).is_none());

    app.present();
    wait(
        "replacement installs and publishes its complete fine cut",
        || app.completed() && complete_cut(&client, REPLACEMENT, 3).is_some(),
    );
    let fine = complete_cut(&client, REPLACEMENT, 3).unwrap();
    assert_eq!(fine.state, GeometryState::Resident);
    assert!(fine.active_pages > coarse.active_pages);
    assert!(fine.projected_error_px > 0.0);
    assert_eq!(
        app.probe
            .geometry
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .cut_epoch,
        fine.cut_epoch
    );
    assert!(client.cooked_geometry_info(FIRST, ASSET, 0).is_none());
    let fine_pixels = app.pixels_after(None);
    assert!(foreground(&fine_pixels) > 1_000);

    // SceneClient enqueues commands. An OnDemand host needs the ordinary UI wake.
    client.set_lod_bias(1.5).unwrap();
    wake();
    wait(
        "client refreshes projected error without changing the complete cut",
        || {
            complete_cut(&client, REPLACEMENT, 3).is_some_and(|row| {
                row.cut_epoch == fine.cut_epoch && row.projected_error_px > fine.projected_error_px
            })
        },
    );
    client.set_lod_bias(0.001).unwrap();
    wake();
    wait(
        "client reports the lower projected error and complete coarse cut",
        || {
            complete_cut(&client, REPLACEMENT, 1).is_some_and(|row| {
                row.cut_epoch > fine.cut_epoch && row.projected_error_px < fine.projected_error_px
            })
        },
    );
    client.set_lod_bias(1.0).unwrap();
    wake();
    wait("client reports the restored fine cut", || {
        app.completed() && complete_cut(&client, REPLACEMENT, 3).is_some()
    });

    let old_generation = app.probe.generation.load(Ordering::Acquire);
    let replacement = Budget::new(REBUILD_CAP);
    app.send(Action::ReplaceBudget(replacement.clone()));
    simulate_device_loss();
    wait("device loss invalidates diagnostics", || {
        status().state == State::DeviceLost && client.geometry_stats().is_none()
    });
    assert!(client.cooked_geometry_info(REPLACEMENT, ASSET, 0).is_none());
    app.retire();
    assert_eq!(device.used(), Cost::default());
    app.present();
    wait("replacement device republishes the cooked cut", || {
        app.completed() && complete_cut(&client, REPLACEMENT, 3).is_some()
    });
    assert_ne!(app.probe.generation.load(Ordering::Acquire), old_generation);
    assert!(replacement.used().gpu > 0);
    assert_eq!(
        app.pixels_after(None),
        fine_pixels,
        "rebuild reproduces the last complete fine image"
    );

    let unloaded_at = app.send(Action::Unload(REPLACEMENT));
    wait(
        "unloaded geometry retires and presents without an explicit redraw",
        || {
            app.completed()
                && status()
                    .last_present
                    .is_some_and(|presented| presented > unloaded_at)
                && replacement.used() == Cost::default()
                && client.cooked_geometry_info(REPLACEMENT, ASSET, 0).is_none()
        },
    );
    let unloaded_pixels = app.pixels_after(Some(unloaded_at));
    assert_eq!(foreground(&unloaded_pixels), 0);
    println!(
        "Metal unload: fresh completed present {:?} after unload {unloaded_at:?}, zero foreground",
        status().last_present
    );
    app.retire();
    unregister_painter(app.painter);
    assert!(hub.forget_source(FIRST).unwrap());
    assert!(hub.forget_source(REPLACEMENT).unwrap());
    hub.close();
    drop(hub);
    wait("global streaming charges retire", || {
        global.used() == Cost::default()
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
        "Metal geometry: {bytes_waiting} delayed sibling bytes, {coarse_pixels} coarse pixels, {} fine pixels, {} presents, {} completed commitments, device peak {:?}, replacement peak {:?}",
        foreground(&fine_pixels),
        status().presented,
        d.ledger.completed,
        device.peak(),
        replacement.peak(),
    );
}
