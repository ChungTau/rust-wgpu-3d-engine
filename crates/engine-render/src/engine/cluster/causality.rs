#![cfg(test)]

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, TryRecvError};
use std::time::{Duration, Instant};

use engine_core::math::Vec3;
use engine_core::{AmbientLight, Camera, Color, DirectionalLight, ImageData};

use crate::streaming::cluster::dispatch_audit::{Dispatch, DispatchAudit};
use crate::streaming::cluster::{
    ClusterFeedback, ClusterMode, ClusterOptions, ClusterReason, ClusterStats, DispatchOrigin,
    FeedbackId, TargetHint,
};
use crate::streaming::session::{FrameId, SessionLimits, StreamSession};
use crate::streaming::texture::{CookedInstance, TextureLimits};
use crate::streaming::{
    Budget, Consumer, Cost, PackLimits, ResourceKey, SourceStatus, StreamHub, StreamLimits,
};
use crate::{
    Engine, EngineConfig, FrameOutcome, GpuConfig, GpuError, Material, Node, RenderError,
    RenderSettings, SkipReason, TextureOptions,
};

use super::{FeedbackTicket, HEADER_WORDS};
use fixture::{Family, Fixture, KEY, Observed, ReadLog, SIZE, SOURCE};

mod fixture;

#[derive(Clone, Debug)]
struct Report {
    id: FeedbackId,
    words: Box<[u32]>,
    target_bit: Option<u32>,
}

impl Report {
    fn bit_set(&self) -> bool {
        self.target_bit.is_some_and(|bit| {
            self.words[HEADER_WORDS + bit as usize / 32] & (1 << (bit % 32)) != 0
        })
    }
}

struct Audit {
    key: ResourceKey,
    suppress: bool,
    reports: Vec<Report>,
}

thread_local! { static AUDIT: RefCell<Option<Audit>> = const { RefCell::new(None) }; }

struct AuditScope {
    dispatch: DispatchAudit,
}

impl AuditScope {
    fn new(key: ResourceKey, suppress: bool) -> Self {
        let dispatch = DispatchAudit::new(key);
        AUDIT.with_borrow_mut(|audit| {
            assert!(audit.is_none(), "one report audit per test thread");
            *audit = Some(Audit {
                key,
                suppress,
                reports: Vec::new(),
            });
        });
        Self { dispatch }
    }

    fn reports(&self) -> Vec<Report> {
        AUDIT.with_borrow(|audit| audit.as_ref().unwrap().reports.clone())
    }

    fn dispatches(&self) -> Vec<Dispatch> {
        self.dispatch.records()
    }
}

impl Drop for AuditScope {
    fn drop(&mut self) {
        AUDIT.take();
    }
}

pub(super) fn observe_mapped(ticket: &FeedbackTicket, mut words: Box<[u32]>) -> Option<Box<[u32]>> {
    AUDIT.with_borrow_mut(|audit| {
        let Some(audit) = audit else {
            return;
        };
        let target_bit = (0..ticket.dictionary.len() as u32).find(|&bit| {
            ticket
                .dictionary
                .target(bit)
                .is_some_and(|target| match target {
                    TargetHint::Geometry(hint) => hint.key == audit.key,
                    TargetHint::Mip(hint) => hint.key == audit.key,
                })
        });
        audit.reports.push(Report {
            id: ticket.id,
            words: words.clone(),
            target_bit,
        });
        if audit.suppress
            && let Some(bit) = target_bit
        {
            words[HEADER_WORDS + bit as usize / 32] &= !(1 << (bit % 32));
        }
    });
    faults::after_raw_report(ticket.id, words)
}

const WAIT: Duration = Duration::from_secs(8);
const CLEAR: Color = Color::new(0.02, 0.04, 0.06, 1.0);

fn engine() -> Option<Engine> {
    let gpu = GpuConfig {
        backends: if cfg!(target_os = "macos") {
            wgpu::Backends::METAL
        } else {
            wgpu::Backends::PRIMARY
        },
        ..GpuConfig::default()
    };
    let mut engine = match Engine::new_headless(
        &gpu,
        EngineConfig {
            render: RenderSettings {
                sample_count: 1,
                ..Default::default()
            },
            headless_size: SIZE,
            ..Default::default()
        },
    ) {
        Ok(engine) => engine,
        Err(RenderError::Gpu(GpuError::NoAdapter(_) | GpuError::RequestDevice(_)))
            if std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") =>
        {
            eprintln!("no GPU for the cluster control");
            return None;
        }
        Err(error) => panic!("required real GPU: {error}"),
    };
    let scene = engine.scene_mut();
    scene.set_clear_color(CLEAR);
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.29));
    scene.set_directional(DirectionalLight::new(
        Vec3::new(-0.25, -0.20, -1.0),
        Color::WHITE,
        0.55,
    ));
    Some(engine)
}

fn camera(height: f32) -> Camera {
    Camera::orthographic(height, 0.1, 10.0).looking_at(Vec3::Z * 3.0, Vec3::ZERO, Vec3::Y)
}

fn near_reference(fixture: &Fixture, fine: bool) -> Option<ImageData> {
    let mut engine = engine()?;
    let source = if fine { &fixture.fine } else { &fixture.coarse };
    let scene = engine.scene_mut();
    let texture = matches!(fixture.family, Family::Texture).then(|| {
        scene
            .add_texture(fixture::reference_image(fine), TextureOptions::default())
            .unwrap()
    });
    let material = scene
        .add_material(Material::from_desc(&source.materials[0], texture))
        .unwrap();
    let mesh = scene
        .add_mesh((*source.primitives[0].mesh).clone())
        .unwrap();
    scene.add_node(Node::new(mesh, material));
    scene.set_camera(camera(2.5));
    let FrameOutcome::Rendered(stats) = engine.render_frame(Duration::ZERO).unwrap() else {
        panic!("reference did not render");
    };
    assert_eq!(
        stats.triangles,
        source.primitives[0].mesh.triangle_count() as u64
    );
    Some(engine.read_headless_pixels().unwrap())
}

struct Rig {
    engine: Engine,
    hub: StreamHub,
    instance: CookedInstance,
    reads: ReadLog,
    started: Instant,
    accepted: BTreeMap<FrameId, ClusterStats>,
    wakes: Receiver<()>,
}

impl Rig {
    fn new(fixture: &Fixture) -> Option<Self> {
        Self::with_cpu_lock(fixture, true)
    }

    fn with_cpu_lock(fixture: &Fixture, lock_cpu: bool) -> Option<Self> {
        let budget = || {
            Budget::new(Cost {
                cpu: 128 << 20,
                gpu: 128 << 20,
                staging: 32 << 20,
                slots: 512,
            })
        };
        let mut engine = engine()?;
        let hub = StreamHub::new(budget(), StreamLimits::default()).unwrap();
        let owner = std::thread::current();
        let (notifications, wakes) = mpsc::sync_channel(1);
        let consumer = hub
            .subscribe(Arc::new(move || {
                let _ = notifications.try_send(());
                owner.unpark();
            }))
            .unwrap();
        engine
            .attach_streaming(
                StreamSession::new(consumer, budget(), SessionLimits::default()).unwrap(),
            )
            .unwrap();
        engine.enable_cooked(TextureLimits::default()).unwrap();
        let started = Instant::now();
        let (source, reads) = Observed::new(fixture);
        hub.open(Arc::new(source), PackLimits::default()).unwrap();
        while !matches!(hub.source_status(SOURCE), Some(SourceStatus::Ready)) {
            assert!(
                started.elapsed() < WAIT,
                "source status {:?}",
                hub.source_status(SOURCE)
            );
            std::thread::park_timeout(Duration::from_millis(2));
        }
        let ticket = engine.request_cooked(SOURCE, KEY).unwrap();
        let instance = loop {
            engine.service_streaming(8, 1 << 20);
            if let Some(instance) = engine.install_cooked(ticket).unwrap() {
                break instance;
            }
            assert!(started.elapsed() < WAIT, "cooked install timeout");
            std::thread::park_timeout(Duration::from_millis(2));
        };
        if lock_cpu {
            match fixture.family {
                Family::Geometry => {
                    assert!(engine.renderer_mut().lock_cluster_geometry_cpu(fixture.key))
                }
                Family::Texture => {
                    assert!(engine.renderer_mut().lock_cluster_texture_cpu(fixture.key))
                }
            }
        }
        let (height, bias) = match fixture.family {
            Family::Geometry => (2.5, 0.002),
            Family::Texture => (12.0, 1.0),
        };
        engine.scene_mut().set_lod_bias(bias);
        engine.scene_mut().set_camera(camera(height));
        let mut rig = Self {
            engine,
            hub,
            instance,
            reads,
            started,
            accepted: BTreeMap::new(),
            wakes,
        };
        rig.until("drawn far parent or tail", |rig| {
            rig.baseline_resident(fixture.family)
        });
        rig.draw();
        assert_eq!(rig.reads.reads(), 0);
        let far = rig.image();
        let clear = CLEAR.to_srgb_u8();
        assert!(
            far.pixels.as_chunks::<4>().0.iter().any(|p| *p != clear),
            "far parent/tail must be visible"
        );
        Some(rig)
    }

    fn assert_locked(&self, fixture: &Fixture) {
        let renderer = self.engine.renderer();
        let locked = match fixture.family {
            Family::Geometry => renderer.cluster_geometry_cpu_locked(fixture.key),
            Family::Texture => renderer.cluster_texture_cpu_locked(fixture.key),
        };
        assert!(locked, "CPU latch must stay closed");
    }

    fn texture(&self) -> crate::streaming::texture::ResidentInfo {
        self.engine
            .resident_info(self.instance.textures()[0])
            .unwrap()
    }

    fn geometry(&self) -> crate::streaming::geometry::GeometryInfo {
        self.engine
            .geometry_info(self.instance.meshes()[0])
            .unwrap()
    }

    fn baseline_resident(&self, family: Family) -> bool {
        match family {
            Family::Geometry => self.geometry().triangles == 1,
            Family::Texture => self
                .texture()
                .image
                .is_some_and(|image| image.visible_use && image.source_base == 1),
        }
    }

    fn fine_resident(&self, fixture: &Fixture) -> bool {
        match fixture.family {
            Family::Geometry => {
                self.geometry().triangles == 3 && self.geometry().active_pages == fixture.leaf_pages
            }
            Family::Texture => self
                .texture()
                .image
                .is_some_and(|image| image.visible_use && image.source_base == 0),
        }
    }

    fn wants(&self, family: Family) -> bool {
        match family {
            Family::Geometry => self.geometry().missing_pages > 0,
            Family::Texture => self.texture().requested_base == Some(0),
        }
    }

    fn tick(&mut self) -> FrameOutcome {
        let outcome = self.engine.render_frame(self.started.elapsed()).unwrap();
        if matches!(outcome, FrameOutcome::Rendered(_))
            && let Some(stats) = self.engine.cluster_stats()
            && let Some(frame) = stats.frame
        {
            self.accepted.insert(frame, stats);
        }
        outcome
    }

    fn draw(&mut self) {
        self.engine.request_frame();
        assert!(matches!(self.tick(), FrameOutcome::Rendered(_)));
    }

    fn image(&self) -> ImageData {
        self.engine.read_headless_pixels().unwrap()
    }

    fn until(&mut self, stage: &str, mut predicate: impl FnMut(&Self) -> bool) {
        let deadline = Instant::now() + WAIT;
        loop {
            self.tick();
            if predicate(self) {
                return;
            }
            if Instant::now() >= deadline {
                panic!(
                    "{stage}: {:?}; geometry={:?}; textures={:?}; hub={:?}",
                    self.engine.cluster_stats(),
                    self.geometry(),
                    self.engine.texture_stats(),
                    self.hub.stats()
                );
            }
            std::thread::park_timeout(Duration::from_millis(1));
        }
    }

    fn wait_for_gpu(&self) {
        self.engine
            .device()
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(WAIT),
            })
            .unwrap();
    }

    fn idle(&mut self) {
        let (acknowledge, barrier) = mpsc::sync_channel(1);
        let probe = self
            .hub
            .subscribe(Arc::new(move || {
                let _ = acknowledge.try_send(());
            }))
            .unwrap();

        let deadline = Instant::now() + WAIT;
        let (read_count, submissions) = loop {
            self.wait_for_gpu();
            fence_hub_worker(&probe, &barrier);
            let submissions = self.engine.submissions();
            self.tick();
            let hub = self.hub.stats();
            // A just-submitted frame can complete before the delay query. Its
            // completion and any queued hub deliveries still need host service.
            if self.engine.submissions() == submissions
                && self.engine.streaming_service_delay().is_none()
                && hub.jobs == 0
                && hub.deliveries == 0
            {
                break (hub.successful_reads, submissions);
            }
            assert!(Instant::now() < deadline, "quiesce: {hub:?}");
        };

        // Discard notifications for the work serviced above before measuring
        // the quiet interval. No submissions or outstanding deliveries remain.
        fence_hub_worker(&probe, &barrier);
        let _ = self.wakes.try_recv();

        assert_eq!(
            self.wakes.recv_timeout(Duration::from_millis(35)),
            Err(RecvTimeoutError::Timeout),
            "idle hub woke the host"
        );
        assert_eq!(self.tick(), FrameOutcome::Skipped(SkipReason::Idle));
        fence_hub_worker(&probe, &barrier);
        assert_eq!(self.wakes.try_recv(), Err(TryRecvError::Empty));
        assert_eq!(self.hub.stats().successful_reads, read_count);
        assert_eq!(self.engine.submissions(), submissions);
        assert!(self.engine.streaming_service_delay().is_none());
        let hub = self.hub.stats();
        assert_eq!((hub.jobs, hub.deliveries), (0, 0));
    }

    fn finish(&mut self) {
        self.engine
            .set_cluster_options(ClusterOptions::new(ClusterMode::Direct))
            .unwrap();
        self.engine.remove_cooked(&self.instance).unwrap();
        self.idle();
        let stats = self.engine.streaming_stats().unwrap();
        assert_eq!(stats.held_frames, 0);
        assert_eq!(stats.quarantined_frames, 0);
        assert_eq!((stats.device.gpu, stats.device.staging), (0, 0));
        self.hub.close();
    }
}

fn fence_hub_worker(probe: &Consumer, acknowledgements: &Receiver<()>) {
    // A wake moves its consumer to the back of the worker's order. If the
    // host has moved behind the probe, the first acknowledgement can precede
    // a queued host wake. It puts the probe last, so the next acknowledgement
    // follows any host wake already queued.
    for _ in 0..2 {
        probe.service_notifier()();
        acknowledgements
            .recv_timeout(WAIT)
            .expect("hub worker barrier");
    }
}

#[test]
fn idle_worker_fence_drains_a_wake_after_the_host_rotates_behind_the_probe() {
    let hub = StreamHub::new(
        Budget::new(Cost {
            cpu: 128 << 20,
            slots: 512,
            ..Cost::default()
        }),
        StreamLimits::default(),
    )
    .unwrap();
    let (record, events) = mpsc::channel();
    let (started, entered) = mpsc::sync_channel(1);
    let (resume, blocked) = mpsc::sync_channel(1);
    let gate = std::sync::Mutex::new(Some(blocked));
    let host = hub
        .subscribe(Arc::new({
            let record = record.clone();
            move || {
                if let Some(blocked) = gate.lock().unwrap().take() {
                    started.send(()).unwrap();
                    blocked.recv_timeout(WAIT).unwrap();
                }
                record.send("host").unwrap();
            }
        }))
        .unwrap();
    let (acknowledge, barrier) = mpsc::sync_channel(1);
    let probe = hub
        .subscribe(Arc::new(move || {
            record.send("probe").unwrap();
            acknowledge.send(()).unwrap();
        }))
        .unwrap();

    let wake_host = host.service_notifier();
    wake_host();
    entered.recv_timeout(WAIT).unwrap();
    wake_host();
    // The first host callback has already rotated the host behind the probe.
    // Queue the first probe wake before the worker returns from that callback.
    probe.service_notifier()();
    resume.send(()).unwrap();
    barrier.recv_timeout(WAIT).unwrap();
    probe.service_notifier()();
    barrier.recv_timeout(WAIT).unwrap();

    assert_eq!(
        events.try_iter().collect::<Vec<_>>(),
        ["host", "probe", "host", "probe"]
    );
}

impl Drop for Rig {
    fn drop(&mut self) {
        self.reads.open_gate();
    }
}

fn exact(got: &ImageData, expected: &ImageData) {
    assert_eq!((got.width, got.height), (expected.width, expected.height));
    assert_eq!(
        got.pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(expected.pixels.as_chunks::<4>().0)
            .filter(|(a, b)| a != b)
            .count(),
        0,
        "real image differs from independent source"
    );
}

fn causal(family: Family) {
    let fixture = Fixture::new(family);
    let Some(coarse) = near_reference(&fixture, false) else {
        return;
    };
    let fine = near_reference(&fixture, true).expect("ordinary control device");
    assert!(
        coarse.pixels != fine.pixels,
        "the control must reveal new detail"
    );
    for suppress in [true, false] {
        let mut rig = Rig::new(&fixture).expect("streamed control device");
        let audit = AuditScope::new(fixture.key, suppress);
        rig.assert_locked(&fixture);
        rig.engine
            .set_cluster_options(
                ClusterOptions::new(ClusterMode::Indirect).with_feedback(ClusterFeedback::Desktop),
            )
            .unwrap();
        rig.engine.scene_mut().set_lod_bias(1.0);
        rig.engine.scene_mut().set_camera(camera(2.5));
        rig.assert_locked(&fixture);
        rig.draw();
        rig.engine
            .device()
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(WAIT),
            })
            .unwrap();
        assert!(audit.reports().is_empty());
        assert_eq!(rig.engine.service_streaming(0, 1 << 20).count, 0);
        assert_eq!(rig.engine.service_streaming(8, 0).bytes, 0);
        assert!(audit.reports().is_empty());
        assert!(audit.dispatches().is_empty());
        assert_eq!(rig.reads.reads(), 0);
        rig.until("mapped real positive bit for protected key", |_| {
            audit.reports().iter().any(Report::bit_set)
        });
        let mapped = audit.reports().into_iter().find(Report::bit_set).unwrap();
        let applied = rig
            .accepted
            .get(&mapped.id.frame)
            .expect("the accepted frame that produced the mapped report");
        assert_eq!(
            (applied.effective, applied.reason),
            (ClusterMode::Indirect, ClusterReason::None)
        );
        assert_eq!(applied.feedback_effective, ClusterFeedback::Desktop);
        assert!(
            applied.indirect_calls > 0 && applied.workgroups > 0 && applied.feedback.copies > 0
        );
        if suppress {
            rig.until("near CPU sweep confirms quality demand", |rig| {
                rig.wants(family)
            });
            rig.idle();
            assert!(!rig.reads.entered());
            assert_eq!(rig.reads.reads(), 0);
            assert!(audit.dispatches().is_empty());
            let real = audit.reports().into_iter().find(Report::bit_set).unwrap();
            println!(
                "causal_negative\tfamily={family:?}\tframe={:?}\tnonce={}\tbit={:?}\twords={:?}\trange={:?}\tcold_reads=0",
                real.id.frame, real.id.generation, real.target_bit, real.words, fixture.range
            );
            assert!(rig.baseline_resident(family));
            exact(&rig.image(), &coarse);
            rig.assert_locked(&fixture);
            rig.finish();
            continue;
        }
        if matches!(family, Family::Geometry) {
            rig.until("gated last cold sibling", |rig| rig.reads.entered());
            assert!(rig.baseline_resident(family));
            assert_eq!(rig.reads.reads(), 0);
            assert!(!rig.fine_resident(&fixture));
            exact(&rig.image(), &coarse);
            rig.reads.open_gate();
        }
        rig.until("published cold detail", |rig| rig.fine_resident(&fixture));
        rig.draw();
        exact(&rig.image(), &fine);
        let complete = rig.engine.cluster_stats().unwrap();
        assert_eq!(
            complete.request_slots, 0,
            "the completed live frontier is empty"
        );
        assert_eq!(complete.feedback_reason, ClusterReason::NoFeedbackWork);
        rig.assert_locked(&fixture);
        let dispatches = audit.dispatches();
        assert_eq!(dispatches.len(), 1, "{dispatches:?}");
        let dispatch = dispatches[0];
        let DispatchOrigin::Gpu(id, bit) = dispatch.origin else {
            panic!("CPU dispatch through closed exclusion")
        };
        let report = audit
            .reports()
            .into_iter()
            .find(|report| report.id == id)
            .unwrap();
        assert_eq!(report.target_bit, Some(bit));
        assert!(report.bit_set());
        assert_eq!(
            &report.words[..HEADER_WORDS],
            &[0, report.words[1], report.words[2], 0]
        );
        assert!(report.words[1] > 0);
        assert_eq!(rig.reads.reads(), 1);
        if matches!(family, Family::Texture) {
            let texture = rig.texture().image.unwrap();
            assert_eq!(texture.variant, KEY.variant(3));
            assert_eq!(
                texture.encoding.format,
                crate::streaming::codec::TextureFormat::Rgba8UnormSrgb
            );
        }
        let feedback = rig.engine.cluster_stats().unwrap().feedback;
        assert!(
            feedback.hints_accepted >= 1
                && feedback.matching_reads >= 1
                && feedback.delivered >= 1
                && feedback.published >= 1,
            "{feedback:?}"
        );
        assert!(feedback.matching_read_bytes >= fixture.range.1);
        println!(
            "causal\tfamily={family:?}\trequest={:?}\tframe={:?}\tattempt={}\tnonce={}\tbit={bit}\twords={:?}\trange={:?}\tcounts={feedback:?}",
            dispatch.request, id.frame, id.attempt, id.generation, report.words, fixture.range
        );
        let source_reads = rig.reads.reads();
        rig.idle();
        assert_eq!(rig.reads.reads(), source_reads);
        rig.engine
            .set_cluster_options(ClusterOptions::new(ClusterMode::Direct))
            .unwrap();
        rig.draw();
        exact(&rig.image(), &fine);
        rig.finish();
    }
}

#[test]
fn geometry_read_requires_its_real_gpu_report_with_cpu_excluded() {
    causal(Family::Geometry);
}

#[test]
fn texture_read_requires_its_real_gpu_report_with_cpu_excluded() {
    causal(Family::Texture);
}

pub(in crate::engine) fn shared_visibility_fixture(
    repeated: bool,
) -> (
    crate::streaming::MemorySource,
    crate::streaming::manifest::AssetKey,
    engine_core::ModelData,
    ImageData,
) {
    let fixture = Fixture::shared_pair_with_meshlets(repeated);
    (
        crate::streaming::MemorySource::new(SOURCE, fixture.backing),
        KEY,
        fixture.fine,
        fixture::reference_image(true),
    )
}

pub(in crate::engine) fn authored_visibility_fixture() -> (
    (
        crate::streaming::MemorySource,
        crate::streaming::manifest::AssetKey,
        engine_core::ModelData,
        ImageData,
    ),
    (u64, u64),
) {
    let fixture = Fixture::authored_with_texture();
    (
        (
            crate::streaming::MemorySource::new(SOURCE, fixture.backing),
            KEY,
            fixture.fine,
            fixture::reference_image(true),
        ),
        fixture.range,
    )
}

#[test]
fn accepted_native_indirect_arguments_and_pixels_match_two_material_source() {
    use engine_core::math::Mat4;

    let fixture = Fixture::shared_pair();
    if let Some(out) = std::env::var_os("W3D_R9_SHARED_PAIR_OUT") {
        std::fs::write(out, &fixture.backing).unwrap();
    }
    let Some(mut rig) = Rig::new(&fixture) else {
        return;
    };
    rig.engine.scene_mut().set_camera(camera(2.5));
    let node = rig.instance.nodes()[0].handle();
    rig.engine
        .scene_mut()
        .set_node_keyed_instances(
            node,
            vec![
                (4, crate::InstanceTransform::new(Mat4::IDENTITY)),
                (
                    9,
                    crate::InstanceTransform::new(Mat4::from_translation(Vec3::X * 8.0)),
                ),
            ],
        )
        .unwrap();
    rig.draw();
    let direct = rig.image();
    let geometry = rig.geometry();
    let texture = rig.texture().image.unwrap();
    assert_eq!(geometry.active_pages, 2);
    assert_eq!(texture.source_base, 1);

    let mut reference = engine().expect("independent ordinary reference device");
    let scene = reference.scene_mut();
    scene.set_camera(camera(2.5));
    let image = scene
        .add_texture(fixture::reference_image(false), TextureOptions::default())
        .unwrap();
    let mesh = scene
        .add_mesh((*fixture.coarse.primitives[0].mesh).clone())
        .unwrap();
    for primitive in &fixture.coarse.primitives {
        let factors = &fixture.coarse.materials[primitive.material.unwrap()];
        let material = scene
            .add_material(Material::from_desc(factors, Some(image)))
            .unwrap();
        scene.add_node(Node::new(mesh, material).with_transform(primitive.transform));
    }
    assert!(matches!(
        reference.render_frame(Duration::ZERO).unwrap(),
        FrameOutcome::Rendered(_)
    ));
    exact(&direct, &reference.read_headless_pixels().unwrap());
    let row = SIZE.1 as usize / 2;
    let sample = |x: usize| direct.pixels[(row * SIZE.0 as usize + x) * 4..][..4].to_vec();
    let (left, right) = (sample(30), sample(65));
    assert!(
        left[0] > left[1] && right[1] > right[0],
        "visible material identity {left:?} {right:?}"
    );

    rig.engine
        .set_cluster_options(ClusterOptions::new(ClusterMode::CpuOracle))
        .unwrap();
    rig.draw();
    let cpu = rig.engine.cluster_stats().unwrap();
    assert_eq!(
        (cpu.effective, cpu.oracle_retained),
        (ClusterMode::CpuOracle, Some(4))
    );
    exact(&rig.image(), &direct);

    rig.engine
        .set_cluster_options(ClusterOptions::new(ClusterMode::Indirect))
        .unwrap();
    rig.engine.renderer_mut().request_cluster_arguments();
    rig.draw();
    let gpu = rig.engine.cluster_stats().unwrap();
    let (stamp, actual, expected) = super::arguments::take(rig.engine.device());
    assert_eq!(Some(stamp.frame), gpu.frame);
    assert_eq!(stamp.sample_count, 1);
    assert_eq!(stamp.extent, [SIZE.0, SIZE.1]);
    assert_eq!(stamp.cut, geometry.cut_epoch);
    assert_eq!(
        (gpu.effective, gpu.reason),
        (ClusterMode::Indirect, ClusterReason::None)
    );
    assert_eq!(
        (
            gpu.resident_slots,
            gpu.argument_records,
            gpu.indirect_calls,
            gpu.workgroups
        ),
        (6, 6, 6, 1)
    );
    assert_eq!(gpu.readback_gpu_bytes, 120);
    let visible = [3, 1, 0, 0, 0];
    let clipped = [3, 0, 0, 0, 0];
    // Independent layout for a two-page mesh at two real placements, plus
    // the second instance of the first placement strictly right of the frustum.
    assert_eq!(
        actual,
        [visible, visible, clipped, clipped, visible, visible]
    );
    assert_eq!(actual, expected);
    exact(&rig.image(), &direct);
    assert_eq!(rig.texture().image.unwrap(), texture);
    assert_eq!(rig.geometry().cut_epoch, geometry.cut_epoch);
    assert_eq!(rig.reads.reads(), 0);
    println!(
        "indirect_live\tframe={:?}\tcut={}\targs={actual:?}\tforeground_samples={left:?},{right:?}",
        stamp.frame, stamp.cut
    );

    rig.draw();
    assert_eq!(rig.engine.cluster_stats().unwrap().readback_gpu_bytes, 0);
    exact(&rig.image(), &direct);
    rig.idle();
    rig.finish();
}

mod visibility;

pub(super) mod faults;
