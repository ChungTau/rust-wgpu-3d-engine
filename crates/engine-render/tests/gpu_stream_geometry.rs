//! Metal acceptance of submitted hierarchy cuts through the desktop Engine.

#[path = "gpu_stream_geometry/appearance.rs"]
mod appearance;
#[path = "stream_geometry_runtime/fixture.rs"]
mod fixture;
#[path = "../examples/geometry_streaming/playback.rs"]
mod playback;
#[path = "../examples/cooked_streaming/trace.rs"]
mod trace;

use std::io;
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use engine_core::math::Vec3;
use engine_core::mesh::StandardVertex;
use engine_core::{Camera, ImageData, Indices, MaterialDesc, MeshData, ModelData};
use engine_render::streaming::geometry::{
    AuthoredLevel, GeometryFailure, GeometryIndex, GeometryLimits, MeshSplits,
};
use engine_render::streaming::manifest::AssetManifest;
use engine_render::streaming::{Budget, Cost, FileSource, MemorySource, Source, SourceId};
use engine_render::{FrameOutcome, GpuError, Lod, Material, Node, RenderError, wgpu};

use fixture::{ASSET, Cooked, SOURCE};
use playback::{Limits, Player};
use trace::{ObservedSource, ReadLog};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const SIZE: (u32, u32) = (96, 72);

fn meshes() -> (ModelData, ModelData) {
    fn mesh(positions: &[[f32; 3]], indices: Vec<u16>) -> ModelData {
        let vertices = positions
            .iter()
            .enumerate()
            .map(|(i, &position)| {
                StandardVertex::new(
                    position,
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0],
                    if i == 3 {
                        [0.8, 0.1, 0.09, 1.0]
                    } else {
                        [0.25, 0.65, 0.95, 1.0]
                    },
                )
            })
            .collect();
        fixture::model(Arc::new(
            MeshData::from_standard_vertices(vertices, Some(Indices::U16(indices))).unwrap(),
        ))
    }
    let positions = [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [-0.35, -0.35, 0.6],
    ];
    (
        mesh(&positions[..3], vec![0, 1, 2]),
        mesh(&positions, vec![0, 1, 3, 1, 2, 3, 2, 0, 3]),
    )
}

fn cook(coarse: &ModelData, fine: &ModelData) -> (Cooked, Vec<(u64, u64)>) {
    let mut limits = GeometryLimits::default();
    limits.max_page_bytes = 330;
    let cooked = Cooked::write(
        fine,
        &[AuthoredLevel {
            model: coarse,
            splits: &[MeshSplits {
                mesh: 0,
                children: vec![vec![0, 1, 2]],
            }],
        }],
        limits,
    );
    let pack = cooked.open_file();
    let manifest = AssetManifest::read(&pack, ASSET, limits.manifest).unwrap();
    let index = GeometryIndex::read(&pack, ASSET, manifest.geometry.unwrap(), limits).unwrap();
    let ranges = index
        .pages()
        .iter()
        .map(|part| {
            let entry = pack.entry(part.key.key).unwrap();
            (entry.offset, entry.stored)
        })
        .collect::<Vec<_>>();
    assert_eq!(ranges.len(), 4);
    (cooked, ranges)
}

fn player(source: impl Source, limits: &Limits) -> Option<(Player, ReadLog)> {
    let (source, log) = ObservedSource::new(source);
    match Player::open(
        Arc::new(source),
        log.clone(),
        ASSET,
        limits,
        SIZE,
        wgpu::Features::empty(),
    ) {
        Ok(player) => Some((player, log)),
        Err(error)
            if matches!(
                error.downcast_ref::<RenderError>(),
                Some(RenderError::Gpu(
                    GpuError::NoAdapter(_) | GpuError::RequestDevice(_)
                )),
            ) && std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") =>
        {
            eprintln!("desktop geometry test requires a GPU: {error}");
            None
        }
        Err(error) => panic!("{error}"),
    }
}

#[derive(Default)]
struct GateState {
    entered: bool,
    released: bool,
}
type Gate = Arc<(Mutex<GateState>, Condvar)>;

struct GatedSource {
    memory: MemorySource,
    range: Range<u64>,
    gate: Gate,
}

impl Source for GatedSource {
    fn id(&self) -> SourceId {
        self.memory.id()
    }
    fn len(&self) -> u64 {
        self.memory.len()
    }
    fn external_bytes(&self) -> u64 {
        self.memory.external_bytes()
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        let end = offset.saturating_add(dst.len() as u64);
        if offset < self.range.end && end > self.range.start {
            if (offset..end) != self.range {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "gated page must be read separately",
                ));
            }
            let (lock, wait) = &*self.gate;
            let mut state = lock.lock().unwrap();
            state.entered = true;
            let (state, _) = wait
                .wait_timeout_while(state, playback::WAIT, |s| !s.released)
                .unwrap();
            if !state.released {
                return Err(io::ErrorKind::TimedOut.into());
            }
        }
        self.memory.read_exact_at(offset, dst)
    }
}

struct ReleaseGate(Gate);

impl Drop for ReleaseGate {
    fn drop(&mut self) {
        let (lock, wait) = &*self.0;
        lock.lock().unwrap().released = true;
        wait.notify_all();
    }
}

fn camera(height: f32) -> Camera {
    Camera::orthographic(height, 0.1, 10.0).looking_at(Vec3::Z * 3.0, Vec3::ZERO, Vec3::Y)
}

fn reference_image(source: &ModelData, camera: Camera) -> ImageData {
    let mut engine = playback::make_engine(SIZE, wgpu::Features::empty()).unwrap();
    playback::illuminate(&mut engine);
    let scene = engine.scene_mut();
    let material = scene
        .add_material(Material::from_desc(&MaterialDesc::default(), None))
        .unwrap();
    for primitive in &source.primitives {
        let mesh = scene.add_mesh((*primitive.mesh).clone()).unwrap();
        scene.add_node(Node::new(mesh, material).with_transform(primitive.transform));
    }
    scene.set_camera(camera);
    let FrameOutcome::Rendered(stats) = engine.render_frame(Duration::ZERO).unwrap() else {
        panic!("ordinary reference did not render");
    };
    assert!(stats.triangles > 0);
    engine.read_headless_pixels().unwrap()
}

fn exact_image(actual: &ImageData, expected: &ImageData) {
    assert_eq!(
        (actual.width, actual.height),
        (expected.width, expected.height)
    );
    let clear = playback::CLEAR.to_srgb_u8();
    assert!(
        expected
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .any(|pixel| *pixel != clear)
    );
    let differences = actual
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected.pixels.as_chunks::<4>().0)
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(differences, 0, "RGBA mismatch in {differences} pixels");
}

fn content_reads(log: &ReadLog, ranges: &[(u64, u64)]) -> Vec<usize> {
    let windows = content_read_windows(log, ranges);
    assert!(
        windows.iter().all(|window| window.len() == 1),
        "{windows:?}"
    );
    windows.into_iter().flatten().collect()
}

fn content_read_windows(log: &ReadLog, ranges: &[(u64, u64)]) -> Vec<Vec<usize>> {
    let mut windows = Vec::new();
    for read in log.snapshot() {
        let mut overlaps = ranges
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, (offset, bytes))| {
                read.range.end > offset && offset + bytes > read.range.start
            });
        let Some(first) = overlaps.next() else {
            continue;
        };
        let mut end = (first.1).0;
        assert_eq!(read.range.start, end);
        assert!(read.result.is_ok());
        let mut window = Vec::new();
        for (i, (offset, bytes)) in std::iter::once(first).chain(overlaps) {
            // The cooker packs these fixture pages in key order. Include
            // only the padding needed to reach the next page's alignment.
            assert_eq!(offset, end.next_multiple_of(16));
            end = offset + bytes;
            assert!(end <= read.range.end);
            window.push(i);
        }
        assert_eq!(read.range.end, end);
        windows.push(window);
    }
    windows
}

#[test]
fn gated_siblings_publish_one_complete_switch_and_match_ordinary_source_pixels() {
    let (coarse, fine) = meshes();
    let (cooked, ranges) = cook(&coarse, &fine);
    let gate = Gate::default();
    let release = ReleaseGate(gate.clone());
    let source = GatedSource {
        memory: MemorySource::new(SOURCE, std::fs::read(&cooked.pack).unwrap().into()),
        range: ranges[3].0..ranges[3].0 + ranges[3].1,
        gate: gate.clone(),
    };
    assert!(!source.supports_read_ahead());
    let Some((mut player, log)) = player(source, &Limits::default()) else {
        return;
    };
    let mesh = player.instance.meshes()[0];
    assert!(player.engine.scene().mesh(mesh.handle()).is_none());
    assert_eq!(player.bounds.min, Vec3::new(-1.0, -1.0, 0.0));
    assert_eq!(player.bounds.max, Vec3::new(1.0, 1.0, 0.6));
    player.set_camera(player.camera(160.0, Vec3::ZERO));
    player.drain("far-roots").unwrap();
    assert_eq!(player.geometry()[0].triangles, 1);
    assert_eq!(content_reads(&log, &ranges), [0]);
    assert_eq!(player.engine.geometry_stats().unwrap().cut_switches, 1);

    let close = camera(2.5);
    player.set_camera(close);
    let deadline = Instant::now() + playback::WAIT;
    loop {
        playback::remaining(deadline, "first two submitted children").unwrap();
        let outcome = player.tick("partial-siblings").unwrap();
        let info = &player.geometry()[0];
        assert_eq!(
            (info.active_pages, info.triangles),
            (1, 1),
            "partial child cut"
        );
        if let FrameOutcome::Rendered(stats) = outcome {
            assert!(stats.triangles <= 1);
        }
        if gate.0.lock().unwrap().entered && info.resident_pages == 3 {
            break;
        }
        std::thread::park_timeout(Duration::from_millis(2));
    }
    assert_eq!(content_reads(&log, &ranges), [0, 1, 2]);
    assert_eq!(player.engine.geometry_stats().unwrap().published_pages, 3);
    let parent = player.capture().unwrap();
    exact_image(&parent, &reference_image(&coarse, close));

    drop(release);
    player.drain("complete-siblings").unwrap();
    let info = &player.geometry()[0];
    assert_eq!((info.active_pages, info.triangles), (3, 3));
    assert_eq!(player.engine.geometry_stats().unwrap().cut_switches, 2);
    assert_eq!(content_reads(&log, &ranges), [0, 1, 2, 3]);
    let leaf = player.capture().unwrap();
    exact_image(&leaf, &reference_image(&fine, close));
    assert!(
        leaf.pixels != parent.pixels,
        "fine interior must change the rendered image"
    );

    for height in [29.0, 32.0] {
        player.set_camera(camera(height));
        player.drain("band").unwrap();
        assert_eq!(player.geometry()[0].triangles, 3);
    }
    player.engine.renderer_mut().set_cooked_view(1).unwrap();
    player.set_camera(camera(160.0));
    player.drain("far-second-view").unwrap();
    assert_eq!(
        player.geometry()[0].triangles,
        3,
        "near view 0 keeps detail resident"
    );
    assert!(player.engine.renderer_mut().clear_cooked_view(0));
    player.engine.request_frame();
    player.drain("clear-near-view").unwrap();
    assert_eq!(player.geometry()[0].triangles, 1);
    player.set_camera(close);
    player.drain("return-near").unwrap();
    assert_eq!(player.geometry()[0].triangles, 3);
    assert_eq!(content_reads(&log, &ranges), [0, 1, 2, 3]);
    player.check_idle().unwrap();
    player.unload().unwrap();
}

#[test]
fn body_checksum_failure_has_no_partial_root_or_detail_draw() {
    let (coarse, fine) = meshes();
    let (cooked, ranges) = cook(&coarse, &fine);
    for part in [0, 3] {
        let mut bytes = std::fs::read(&cooked.pack).unwrap();
        bytes[ranges[part].0 as usize] ^= 1;
        let source = MemorySource::new(SOURCE, bytes.into());
        let Some((mut player, log)) = player(source, &Limits::default()) else {
            return;
        };
        let close = camera(2.5);
        player.set_camera(close);
        player.drain("corrupt-part").unwrap();
        let info = &player.geometry()[0];
        assert_eq!(info.fallback, Some(GeometryFailure::Checksum), "{info:?}");
        assert_eq!(
            (info.active_pages, info.triangles),
            if part == 0 { (0, 0) } else { (1, 1) }
        );
        if part != 0 {
            exact_image(&player.capture().unwrap(), &reference_image(&coarse, close));
        }
        assert_eq!(
            content_reads(&log, &ranges)
                .iter()
                .filter(|&&i| i == part)
                .count(),
            1
        );
        player.check_idle().unwrap();
        player.unload().unwrap();
    }
}

#[test]
fn small_geometry_budget_keeps_parent_and_explicit_lod_cull_has_no_main_draw() {
    let (coarse, fine) = meshes();
    let (cooked, ranges) = cook(&coarse, &fine);
    // One 156 B root fits the device ledger, the 624 B complete replacement set does not.
    let limits = Limits {
        gpu_bytes: 400,
        ..Limits::default()
    };
    let source = FileSource::open(SOURCE, &cooked.pack).unwrap();
    let Some((mut player, log)) = player(source, &limits) else {
        return;
    };
    let close = camera(2.5);
    player.set_camera(close);
    player.drain("limited-detail").unwrap();
    let info = &player.geometry()[0];
    assert_eq!(
        info.fallback,
        Some(GeometryFailure::GroupBudget),
        "{info:?}"
    );
    assert_eq!((info.active_pages, info.triangles), (1, 1));
    exact_image(&player.capture().unwrap(), &reference_image(&coarse, close));
    assert_eq!(content_reads(&log, &ranges), [0]);

    let node = player.instance.nodes()[0].handle();
    let scene = player.engine.scene_mut();
    let culled = scene
        .node(node)
        .unwrap()
        .clone()
        .with_lod(Lod::new(vec![]).unwrap().with_cull_distance(1.0).unwrap());
    scene.set_node(node, culled).unwrap();
    let FrameOutcome::Rendered(stats) = player.tick("explicit-lod-cull").unwrap() else {
        panic!("explicit Lod update must schedule a frame");
    };
    assert_eq!(stats.draw_calls, 0);
    assert_eq!(stats.nodes_lod_culled, 1);
    player.check_idle().unwrap();
    player.unload().unwrap();
}

#[test]
fn destroyed_device_cannot_publish_a_gated_old_generation_child() {
    let (coarse, fine) = meshes();
    let (cooked, ranges) = cook(&coarse, &fine);
    let gate = Gate::default();
    let release = ReleaseGate(gate.clone());
    let source = GatedSource {
        memory: MemorySource::new(SOURCE, std::fs::read(&cooked.pack).unwrap().into()),
        range: ranges[3].0..ranges[3].0 + ranges[3].1,
        gate: gate.clone(),
    };
    let limits = Limits::default();
    let Some((mut player, log)) = player(source, &limits) else {
        return;
    };
    player.set_camera(camera(2.5));
    let deadline = Instant::now() + playback::WAIT;
    loop {
        playback::remaining(deadline, "old generation final child").unwrap();
        player.tick("old-generation").unwrap();
        if gate.0.lock().unwrap().entered && player.geometry()[0].resident_pages == 3 {
            break;
        }
        std::thread::park_timeout(Duration::from_millis(2));
    }
    assert_eq!(content_reads(&log, &ranges), [0, 1, 2]);
    let mesh = player.instance.meshes()[0];
    let generation = player.engine.device_generation();
    let device = player.engine.device().clone();
    device.destroy();
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(playback::WAIT),
        })
        .unwrap();
    assert!(player.engine.context().is_device_lost());
    assert!(matches!(
        player.engine.render_frame(Duration::ZERO),
        Err(RenderError::DeviceLost)
    ));
    assert!(player.engine.geometry_info(mesh).is_none());
    assert_eq!(player.engine.streaming_stats().unwrap().held_frames, 0);

    // Discard the stale child before the renewed host can consider near demand.
    player.engine.recover_device().unwrap();
    assert!(player.engine.device_generation() > generation);
    player
        .engine
        .replace_streaming_device(Budget::new(Cost {
            cpu: limits.cpu_bytes,
            gpu: limits.gpu_bytes,
            staging: limits.upload_bytes,
            slots: limits.slots,
        }))
        .unwrap();
    let far = camera(36.0 * 2.0);
    player.set_camera(far);
    drop(release);
    player.drain("recovered-roots").unwrap();
    let root = &player.geometry()[0];
    assert_eq!(
        (root.resident_pages, root.active_pages, root.triangles),
        (1, 1, 1),
        "{root:?}"
    );
    assert_eq!(player.engine.geometry_stats().unwrap().published_pages, 1);
    exact_image(&player.capture().unwrap(), &reference_image(&coarse, far));

    let close = camera(2.5);
    player.set_camera(close);
    player.drain("recovered-detail").unwrap();
    assert_eq!(player.geometry()[0].triangles, 3);
    exact_image(&player.capture().unwrap(), &reference_image(&fine, close));
    player.check_idle().unwrap();
    player.unload().unwrap();
}
