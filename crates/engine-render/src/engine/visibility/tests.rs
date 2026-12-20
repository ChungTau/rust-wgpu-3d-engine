#![cfg(test)]

use std::sync::Arc;
use std::time::{Duration, Instant};

use engine_core::math::{Mat4, Vec3};
use engine_core::{AmbientLight, Camera, Color, DirectionalLight, ImageData, ModelData};

use super::{CAPTURE, Raster, WAIT, take};
use crate::engine::cluster::{causality::shared_visibility_fixture, take_test_arguments};
use crate::streaming::cluster::{ClusterMode, ClusterOptions, ClusterReason};
use crate::streaming::session::{SessionLimits, StreamSession};
use crate::streaming::texture::{CookedInstance, TextureLimits};
use crate::streaming::{Budget, Cost, PackLimits, Source, SourceStatus, StreamHub, StreamLimits};
use crate::visibility::{FrameProductKind, VisibilityMode, VisibilityReason};
use crate::{
    Engine, EngineConfig, GpuConfig, GpuError, InstanceTransform, Material, Node, RenderError,
    RenderSettings, TextureOptions,
};

const EXTENT: (u32, u32) = (129, 97);
const CAMERA_HEIGHT: f32 = 2.5;

fn budget() -> Budget {
    Budget::new(Cost {
        cpu: 128 << 20,
        gpu: 128 << 20,
        staging: 32 << 20,
        slots: 1024,
    })
}

fn camera(height: f32) -> Camera {
    Camera::orthographic(height, 0.1, 10.0).looking_at(Vec3::Z * 3.0, Vec3::ZERO, Vec3::Y)
}

fn engine() -> Option<Engine> {
    let gpu = GpuConfig {
        backends: if cfg!(target_os = "macos") {
            wgpu::Backends::METAL
        } else {
            wgpu::Backends::PRIMARY
        },
        ..Default::default()
    };
    let config = EngineConfig {
        headless_size: EXTENT,
        render: RenderSettings {
            sample_count: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut engine = match Engine::new_headless(&gpu, config) {
        Ok(engine) => engine,
        Err(RenderError::Gpu(GpuError::NoAdapter(_) | GpuError::RequestDevice(_)))
            if std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") =>
        {
            eprintln!("no GPU for desktop visibility");
            return None;
        }
        Err(error) => panic!("required real GPU: {error}"),
    };
    let scene = engine.scene_mut();
    scene.set_camera(camera(CAMERA_HEIGHT));
    scene.set_clear_color(Color::new(0.02, 0.04, 0.06, 1.0));
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.29));
    scene.set_directional(DirectionalLight::new(
        Vec3::new(-0.25, -0.20, -1.0),
        Color::WHITE,
        0.55,
    ));
    Some(engine)
}

struct Scene {
    engine: Engine,
    hub: StreamHub,
    cooked: CookedInstance,
    source: ModelData,
    texels: ImageData,
}

impl Scene {
    fn new() -> Option<Self> {
        Self::with_repeated_meshlets(false)
    }

    fn with_repeated_meshlets(repeated: bool) -> Option<Self> {
        let (pack, key, source, texels) = shared_visibility_fixture(repeated);
        let pages = if repeated { 1 } else { 2 };
        let mut scene = Self::install(Arc::new(pack), key, source, texels, camera(CAMERA_HEIGHT))?;
        let deadline = Instant::now() + WAIT;
        loop {
            scene.draw();
            let geometry = scene
                .engine
                .geometry_info(scene.cooked.meshes()[0])
                .unwrap();
            if geometry.active_pages == pages
                && scene
                    .texture()
                    .is_some_and(|image| image.visible_use && image.source_base == 0)
            {
                return Some(scene);
            }
            assert!(
                Instant::now() < deadline,
                "failed to acquire both pages and full visible mip"
            );
            std::thread::park_timeout(Duration::from_millis(1));
        }
    }

    fn install(
        pack: Arc<dyn Source>,
        key: crate::streaming::manifest::AssetKey,
        source: ModelData,
        texels: ImageData,
        camera: Camera,
    ) -> Option<Self> {
        let mut engine = engine()?;
        engine.scene_mut().set_camera(camera);
        let id = pack.id();
        let hub = StreamHub::new(budget(), StreamLimits::default()).unwrap();
        let owner = std::thread::current();
        let consumer = hub.subscribe(Arc::new(move || owner.unpark())).unwrap();
        engine
            .attach_streaming(
                StreamSession::new(consumer, budget(), SessionLimits::default()).unwrap(),
            )
            .unwrap();
        engine.enable_cooked(TextureLimits::default()).unwrap();
        // The proof must be retained on upload, before the first resident page.
        engine
            .set_visibility_mode(VisibilityMode::Visibility)
            .unwrap();
        hub.open(pack, PackLimits::default()).unwrap();
        let deadline = Instant::now() + WAIT;
        while !matches!(hub.source_status(id), Some(SourceStatus::Ready)) {
            assert!(Instant::now() < deadline, "{:?}", hub.source_status(id));
            std::thread::park_timeout(Duration::from_millis(1));
        }
        let ticket = engine.request_cooked(id, key).unwrap();
        let cooked = loop {
            engine.service_streaming(64, 1 << 20);
            if let Some(instance) = engine.install_cooked(ticket).unwrap() {
                break instance;
            }
            assert!(Instant::now() < deadline);
            std::thread::park_timeout(Duration::from_millis(1));
        };
        engine
            .scene_mut()
            .set_node_keyed_instances(
                cooked.nodes()[0].handle(),
                vec![
                    (4, InstanceTransform::new(Mat4::IDENTITY)),
                    (
                        9,
                        InstanceTransform::new(Mat4::from_translation(Vec3::X * 8.0)),
                    ),
                ],
            )
            .unwrap();

        Some(Self {
            engine,
            hub,
            cooked,
            source,
            texels,
        })
    }

    fn texture(&self) -> Option<crate::streaming::texture::ResidentImage> {
        self.engine
            .resident_info(self.cooked.textures()[0])
            .unwrap()
            .image
    }

    fn draw(&mut self) -> ImageData {
        self.engine.render_to_image(EXTENT.0, EXTENT.1).unwrap()
    }

    fn ordinary(&self) -> ImageData {
        let mut reference = engine().unwrap();
        let scene = reference.scene_mut();
        let texture = scene
            .add_texture(self.texels.clone(), TextureOptions::default())
            .unwrap();
        for part in &self.source.primitives {
            let mesh = scene.add_mesh((*part.mesh).clone()).unwrap();
            let material = scene
                .add_material(Material::from_desc(
                    &self.source.materials[part.material.unwrap()],
                    Some(texture),
                ))
                .unwrap();
            scene.add_node(Node::new(mesh, material).with_transform(part.transform));
        }
        reference.render_to_image(EXTENT.0, EXTENT.1).unwrap()
    }
}

// Expected IDs follow authored node/key order and the one-triangle-per-page
// recipe. Compute coverage directly from the original triangles, without a
// renderer draw list, culling decision, ID image, or visibility table.
fn expected_ids(model: &ModelData, extent: (u32, u32)) -> Vec<[u32; 2]> {
    source_raster(
        model,
        extent,
        camera(CAMERA_HEIGHT),
        [
            (Mat4::IDENTITY, [[1, 0], [2, 0]]),
            (Mat4::IDENTITY, [[5, 0], [6, 0]]),
        ],
    )
    .0
}

fn source_raster(
    model: &ModelData,
    extent: (u32, u32),
    camera: Camera,
    placements: [(Mat4, [[u32; 2]; 2]); 2],
) -> (Vec<[u32; 2]>, Vec<f64>) {
    let vp = camera.projection_matrix(extent.0 as f32 / extent.1 as f32) * camera.view_matrix();
    let count = (extent.0 * extent.1) as usize;
    let mut ids = vec![[0; 2]; count];
    let mut depths = vec![1.0; count];
    let [width, height] = [f64::from(extent.0), f64::from(extent.1)];
    let edge = |a: [f64; 3], b: [f64; 3], x: f64, y: f64| {
        (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
    };
    for (part, (placement, triangle_ids)) in model.primitives.iter().zip(placements) {
        let positions: Vec<_> = part.mesh.positions().collect();
        let index: Vec<_> = part.mesh.indices.as_ref().unwrap().iter().take(6).collect();
        // The repeated mesh has the same two source triangles in the last
        // meshlet, which wins each equal-depth tie with previous duplicates.
        for (&corners, id) in index.as_chunks::<3>().0.iter().zip(triangle_ids) {
            let [a, b, c] = corners.map(|vertex| {
                let clip = vp * part.transform * placement * positions[vertex as usize].extend(1.0);
                let [x, y, z] = (clip / clip.w).truncate().to_array().map(f64::from);
                [(x + 1.0) * 0.5 * width, (1.0 - y) * 0.5 * height, z]
            });
            let area = edge(a, b, c[0], c[1]);
            if area >= 0.0 {
                continue;
            }
            let oriented_edges = [(b, c), (c, a), (a, b)];
            for y in 0..extent.1 {
                for x in 0..extent.0 {
                    let [sx, sy] = [f64::from(x) + 0.5, f64::from(y) + 0.5];
                    let weights = oriented_edges.map(|(from, to)| edge(from, to, sx, sy));
                    let covered = weights
                        .into_iter()
                        .zip(oriented_edges)
                        .all(|(w, (from, to))| {
                            w < 0.0
                                || (w == 0.0
                                    && (to[1] > from[1] || (from[1] == to[1] && to[0] < from[0])))
                        });
                    if covered {
                        let depth =
                            (weights[0] * a[2] + weights[1] * b[2] + weights[2] * c[2]) / area;
                        let at = (y * extent.0 + x) as usize;
                        if depth <= depths[at] {
                            ids[at] = id;
                            depths[at] = depth;
                        }
                    }
                }
            }
        }
    }
    (ids, depths)
}

#[test]
fn accepted_visibility_maps_match_source_raster_and_same_mip_forward() {
    let Some(mut scene) = Scene::new() else {
        return;
    };
    let selected = scene.texture().unwrap();
    let cut = scene
        .engine
        .geometry_info(scene.cooked.meshes()[0])
        .unwrap()
        .cut_epoch;
    let reads = scene.hub.stats().successful_reads;
    let expected = expected_ids(&scene.source, EXTENT);
    let ordinary = scene.ordinary();
    // A deliberately tiny cluster cap requests the already-prepared native
    // forward draw while leaving opt-in CPU upload proofs resident.
    scene
        .engine
        .set_cluster_options(
            ClusterOptions::new(ClusterMode::Indirect)
                .with_limits(1, 1, 16 << 20)
                .unwrap(),
        )
        .unwrap();
    let forward = scene.draw();
    let ordinary_difference = forward
        .pixels
        .iter()
        .zip(&ordinary.pixels)
        .position(|(streamed, source)| streamed != source);
    assert_eq!(
        ordinary_difference, None,
        "streamed and ordinary forward at mip 0"
    );
    let stats = scene.engine.visibility_stats().unwrap();
    assert_eq!(
        (stats.effective, stats.reason, stats.readback_bytes),
        (
            VisibilityMode::Forward,
            VisibilityReason::UnsupportedFrame,
            0
        )
    );
    assert!(
        scene
            .engine
            .frame_plan()
            .unwrap()
            .product(FrameProductKind::Id)
            .is_none()
    );
    assert!(CAPTURE.with_borrow(Option::is_none));

    let mut direct = None;
    for (mode, draws) in [
        (ClusterMode::Direct, 6),
        (ClusterMode::CpuOracle, 4),
        (ClusterMode::Indirect, 6),
    ] {
        scene
            .engine
            .set_cluster_options(ClusterOptions::new(mode))
            .unwrap();
        if mode == ClusterMode::Indirect {
            scene.engine.renderer_mut().request_cluster_arguments();
        }
        scene.engine.renderer_mut().request_visibility_capture();
        let color = scene.draw();
        let stats = scene.engine.visibility_stats().unwrap();
        assert_eq!(
            (stats.effective, stats.reason, stats.input),
            (VisibilityMode::Visibility, VisibilityReason::None, mode)
        );
        assert_eq!((stats.pages, stats.slots, stats.draws), (2, 6, draws));
        let Raster { plan, ids, depth } = take(scene.engine.device());
        assert_eq!((plan.frame, plan.attempt), (stats.frame, stats.attempt));
        let mut completed = scene.engine.frame_plan().unwrap();
        assert!(
            completed.timing.completed.is_some(),
            "diagnostic mapping awaits the exact native completion"
        );
        if plan.timing.completed.is_none() {
            completed.timing.completed = None;
        }
        assert_eq!(plan, completed);
        assert_eq!(plan.cut_epoch, cut);
        assert_eq!(scene.texture().unwrap(), selected);
        assert_eq!(scene.hub.stats().successful_reads, reads);
        let mismatches: Vec<_> = ids
            .iter()
            .zip(&expected)
            .enumerate()
            .filter(|&(_, (actual, expected))| actual != expected)
            .take(10)
            .collect();
        assert!(
            mismatches.is_empty(),
            "exact source coverage and identity: {mismatches:?}"
        );
        let foreground = ids.iter().filter(|id| id[0] != 0).count();
        assert!(foreground > 1300);
        let z = (3.0_f64 - 0.1) / (10.0 - 0.1);
        let mut max_depth_error = 0.0_f64;
        for (id, got) in ids.iter().zip(depth) {
            assert!(got.is_finite());
            if *id == [0, 0] {
                assert_eq!(got, 1.0);
            } else {
                max_depth_error = max_depth_error.max((f64::from(got) - z).abs());
            }
        }
        assert!(max_depth_error <= 1e-7, "depth error {max_depth_error}");
        let mut different = 0;
        let mut max_color_error = 0;
        for (id, (actual, reference)) in ids.iter().zip(
            color
                .pixels
                .as_chunks::<4>()
                .0
                .iter()
                .zip(forward.pixels.as_chunks::<4>().0),
        ) {
            different += usize::from(actual != reference);
            if *id == [0, 0] {
                assert_eq!(actual, reference);
            }
            max_color_error = max_color_error.max(
                actual
                    .iter()
                    .zip(reference)
                    .map(|(a, b)| a.abs_diff(*b))
                    .max()
                    .unwrap(),
            );
        }
        if let Some(direct) = &direct {
            assert_eq!(&color.pixels, direct);
        } else {
            direct = Some(color.pixels);
        }
        println!(
            "visibility_live mode={mode:?} frame={:?} attempt={} cut={cut} diagnostic_bytes={} foreground={foreground} max_depth_error={max_depth_error} max_color_error={max_color_error} differing_pixels={different}",
            plan.frame, plan.attempt, stats.readback_bytes
        );
        assert!(max_color_error <= 1);
        if mode == ClusterMode::Indirect {
            let cluster = scene.engine.cluster_stats().unwrap();
            let (stamp, args, cpu) = take_test_arguments(scene.engine.device());
            assert_eq!(
                (stamp.frame, stamp.attempt, stamp.cut),
                (plan.frame, plan.attempt, plan.cut_epoch)
            );
            assert_eq!(
                (
                    cluster.effective,
                    cluster.reason,
                    cluster.workgroups,
                    cluster.indirect_calls
                ),
                (mode, ClusterReason::None, 1, 6)
            );
            let visible = [3, 1, 0, 0, 0];
            let invisible = [3, 0, 0, 0, 0];
            assert_eq!(
                args,
                [visible, visible, invisible, invisible, visible, visible]
            );
            assert_eq!(args, cpu);
        }
    }
    assert!(scene.engine.take_errors().is_empty());
}

mod variants;

mod transitions;
