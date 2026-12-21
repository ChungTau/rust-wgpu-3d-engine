#![cfg(test)]

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use engine_core::glam::{Mat4, Vec2, Vec3};
use engine_core::{
    Camera, Color, DirectionalLight, LocalLight, ModelData, ModelPrimitive, primitives,
};

use super::*;
use crate::streaming::codec::{Decode, Sampling, TextureEncoding, TextureFormat};
use crate::streaming::geometry::{
    GeometryCompiler, GeometryFailure, GeometryLimits, GeometryState,
};
use crate::streaming::ktx2;
use crate::streaming::manifest::{
    AssetKey, AssetManifest, CookedTexture, SourcePrecision, TextureRole, TextureVariant, Transfer,
};
use crate::streaming::session::{SessionLimits, StreamSession};
use crate::streaming::texture::{CookedInstance, TextureLimits};
use crate::streaming::{
    Budget, Cost, Key, MemorySource, PackLimits, PackWriter, PageSpec, ResourceKey, SourceId,
    SourceStatus, StreamHub, StreamLimits,
};
use crate::{
    Engine, EngineConfig, FrameOutcome, GpuConfig, GpuError, Material, Node, RenderSettings,
    SkipReason,
};

const KEY: AssetKey = AssetKey {
    asset: 81,
    revision: 1,
};
const SOURCE: SourceId = SourceId {
    namespace: 82,
    version: 1,
};
const COST: Cost = Cost {
    cpu: 128 << 20,
    gpu: 128 << 20,
    staging: 64 << 20,
    slots: 1024,
};

fn fixture(meshes: impl IntoIterator<Item = Arc<engine_core::MeshData>>) -> Arc<[u8]> {
    fixture_with_families(meshes, None)
}

fn fixture_with_families(
    meshes: impl IntoIterator<Item = Arc<engine_core::MeshData>>,
    grant: Option<u64>,
) -> Arc<[u8]> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let model = ModelData {
        primitives: meshes
            .into_iter()
            .map(|mesh| ModelPrimitive {
                mesh,
                material: None,
                transform: Mat4::IDENTITY,
                name: None,
            })
            .collect(),
        materials: Vec::new(),
        images: Vec::new(),
    };
    let limits = GeometryLimits::default();
    let compiled = GeometryCompiler::compile(KEY, &model, &[], limits).unwrap();
    let mut blobs = Vec::new();
    let mut textures = Vec::new();
    let format = TextureFormat::Rgba8UnormSrgb;
    if let Some(grant) = grant {
        // Full 2×14 mip chain matches one standard triangle upload exactly.
        let dims = [2, 14];
        let mips = [112, 28, 12, 4].map(|bytes| vec![u8::MAX; bytes]);
        let mip_slices = mips.each_ref().map(Vec::as_slice);
        assert_eq!(
            mip_slices.iter().map(|mip| mip.len() as u64).sum::<u64>(),
            grant
        );
        for index in 0..4 {
            let key = KEY.variant(index);
            let blob =
                ktx2::write(format, dims[0], dims[1], &mip_slices, limits.manifest.ktx2).unwrap();
            let pages = ktx2::File::parse(&blob, limits.manifest.ktx2)
                .unwrap()
                .pack_pages(key)
                .unwrap();
            textures.push(CookedTexture {
                name: None,
                role: TextureRole::BaseColor,
                transfer: Transfer::Srgb,
                source_precision: SourcePrecision::Unorm(8),
                source_dimensions: dims,
                target_dimensions: dims,
                has_alpha: false,
                alpha_cutoff: None,
                exact_height: false,
                signed_hdr: false,
                environment_sh: None,
                preferred: Vec::new(),
                fallback: TextureVariant {
                    key,
                    encoding: TextureEncoding::native(format, Decode::Direct, Sampling::Filtering),
                    blob_len: blob.len() as u64,
                    base_dimensions: dims,
                    tail_base: 0,
                },
            });
            blobs.push((blob, pages));
        }
    }
    let manifest = AssetManifest {
        key: KEY,
        geometry: Some(compiled.reference()),
        textures,
        materials: Vec::new(),
    };
    let mut writer = PackWriter::new(PackLimits::default());
    let manifest_page = manifest.encode_page(limits.manifest).unwrap();
    manifest_page.push_to(&mut writer).unwrap();
    compiled.append_to(&mut writer).unwrap();
    for (blob, pages) in &blobs {
        writer.push_blob(blob, pages).unwrap();
    }
    let buffers = grant.map(|bytes| vec![1; 4 * bytes as usize]);
    let buffer_specs: [_; 4] = std::array::from_fn(|i| {
        let bytes = grant.unwrap_or(0);
        PageSpec {
            offset: i as u64 * bytes,
            ..PageSpec::whole(buffer_page(i as u32 + 1).key, bytes)
        }
    });
    if let Some(buffers) = &buffers {
        writer.push_blob(buffers, &buffer_specs).unwrap();
    }
    let file = std::env::temp_dir().join(format!(
        "w3d-r8-renderer-{}-{}.pack",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    writer.finish(&file).unwrap();
    let bytes = std::fs::read(&file).unwrap();
    std::fs::remove_file(file).unwrap();
    bytes.into()
}

fn buffer_page(part: u32) -> ResourceKey {
    ResourceKey {
        source: SOURCE,
        key: Key {
            asset: KEY.asset + 1,
            revision: KEY.revision,
            variant: 0,
            kind: 1,
            part,
        },
    }
}

fn engine() -> Option<Engine> {
    let mut gpu = GpuConfig::default();
    if cfg!(target_os = "macos") {
        gpu.backends = wgpu::Backends::METAL;
    }
    let config = EngineConfig {
        headless_size: (64, 64),
        render: RenderSettings {
            depth_prepass: true,
            shadow_map_size: 64,
            local_shadow_map_size: 64,
            ..RenderSettings::default()
        },
        ..EngineConfig::default()
    };
    let mut engine = match Engine::new_headless(&gpu, config) {
        Ok(engine) => engine,
        Err(RenderError::Gpu(GpuError::NoAdapter(_) | GpuError::RequestDevice(_)))
            if std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") =>
        {
            return None;
        }
        Err(error) => panic!("required GPU: {error}"),
    };
    engine
        .scene_mut()
        .set_camera(Camera::orthographic(2.5, 0.1, 10.0).looking_at(
            Vec3::new(0.0, 2.0, 2.0),
            Vec3::ZERO,
            Vec3::Y,
        ));
    engine.scene_mut().set_clear_color(Color::BLACK);
    engine.scene_mut().set_directional(DirectionalLight::new(
        Vec3::new(0.1, -1.0, 0.4),
        Color::WHITE,
        1.0,
    ));
    engine.scene_mut().add_light(
        LocalLight::point(Vec3::new(0.5, 2.0, 1.0), Color::WHITE, 2.0).with_shadows(true),
    );
    Some(engine)
}

fn wait(start: Instant, phase: &str) {
    let max = Duration::from_secs(5);
    assert!(
        start.elapsed() < max,
        "geometry playback timed out during {phase}"
    );
    std::thread::park_timeout(Duration::from_millis(2));
}

fn load(
    engine: &mut Engine,
    mesh: Arc<engine_core::MeshData>,
    limits: SessionLimits,
) -> (CookedInstance, StreamHub) {
    load_pack(engine, fixture([mesh]), limits)
}

fn load_pack(
    engine: &mut Engine,
    bytes: Arc<[u8]>,
    limits: SessionLimits,
) -> (CookedInstance, StreamHub) {
    load_pack_with_slabs(engine, bytes, limits, false)
}

fn load_pack_with_slabs(
    engine: &mut Engine,
    bytes: Arc<[u8]>,
    limits: SessionLimits,
    slabs: bool,
) -> (CookedInstance, StreamHub) {
    let hub = StreamHub::new(Budget::new(COST), StreamLimits::default()).unwrap();
    let thread = std::thread::current();
    let consumer = hub.subscribe(Arc::new(move || thread.unpark())).unwrap();
    let mut session = StreamSession::new(consumer, Budget::new(COST), limits).unwrap();
    session.set_geometry_slab_batching(slabs).unwrap();
    engine.attach_streaming(session).unwrap();
    engine.enable_cooked(TextureLimits::default()).unwrap();
    hub.open(
        Arc::new(MemorySource::new(SOURCE, bytes)),
        PackLimits::default(),
    )
    .unwrap();

    let start = Instant::now();
    loop {
        match hub.source_status(SOURCE) {
            Some(SourceStatus::Ready) => break,
            Some(SourceStatus::Failed(error)) => panic!("pack load: {error}"),
            _ => wait(start, "source ready"),
        }
    }
    let ticket = engine.request_cooked(SOURCE, KEY).unwrap();
    loop {
        engine.service_streaming(8, 1 << 20);
        if let Some(instance) = engine.install_cooked(ticket).unwrap() {
            return (instance, hub);
        }
        wait(start, "cooked asset install");
    }
}

#[test]
fn real_root_submission_draws_all_passes_like_the_source_mesh() {
    let (Some(mut engine), Some(mut ordinary)) = (engine(), engine()) else {
        return;
    };
    let mesh = Arc::new(primitives::plane(Vec2::splat(1.5), 15));
    let triangles = mesh.triangle_count() as u64;
    let (instance, _hub) = load(&mut engine, mesh.clone(), SessionLimits::default());
    let start = Instant::now();
    let handle = instance.meshes()[0];
    let pending = engine
        .renderer()
        .geometry_info(engine.scene(), handle)
        .unwrap();
    assert_eq!(pending.state, GeometryState::PendingRoots);
    assert_eq!(pending.active_pages, 0);

    let mut saw_upload_only = false;
    let drawn = loop {
        let outcome = engine.render_frame(start.elapsed()).unwrap();
        if let FrameOutcome::Rendered(stats) = outcome {
            let geometry = engine.renderer().geometry_stats().unwrap();
            if stats.triangles == 0 && geometry.published_pages != 0 {
                saw_upload_only = true;
            }
            if stats.triangles != 0 {
                break stats;
            }
        }
        if start.elapsed() >= Duration::from_secs(5) {
            panic!(
                "geometry draw stalled: {:?}, {:?}, {:?}",
                engine.renderer().geometry_info(engine.scene(), handle),
                engine.renderer().geometry_stats(),
                engine.renderer().streaming_stats(),
            );
        }
        wait(start, "geometry draw");
    };
    assert!(saw_upload_only);
    assert_eq!(drawn.triangles, triangles);
    assert!(drawn.prepass_draw_calls > 0);
    assert!(drawn.shadow_draw_calls > 0);
    assert!(drawn.local_shadow_draw_calls > 0);
    let active = engine
        .renderer()
        .geometry_info(engine.scene(), handle)
        .unwrap();
    assert_eq!(active.state, GeometryState::Resident);
    assert_eq!(active.triangles, triangles);
    let stats = engine.renderer().geometry_stats().unwrap();
    assert_eq!(stats.staged_pages, stats.published_pages);
    assert_eq!(stats.flushed_pages, stats.published_pages);
    assert_eq!(stats.submitted_pages, stats.published_pages);
    assert!(stats.published_bytes > 0);
    assert_eq!(stats.cut_switches, 1);
    assert_eq!(stats.main_draw_calls, u64::from(drawn.draw_calls));
    assert_eq!(stats.main_triangles, triangles);
    assert_eq!(stats.depth_draw_calls, u64::from(drawn.prepass_draw_calls));
    assert_eq!(stats.depth_triangles, triangles);
    assert_eq!(
        stats.directional_shadow_draw_calls,
        u64::from(drawn.shadow_draw_calls)
    );
    assert_eq!(
        stats.directional_shadow_triangles,
        triangles * stats.directional_shadow_draw_calls
    );
    assert_eq!(
        stats.local_shadow_draw_calls,
        u64::from(drawn.local_shadow_draw_calls)
    );
    assert_eq!(
        stats.local_shadow_triangles,
        triangles * stats.local_shadow_draw_calls
    );
    let merged = engine.read_headless_pixels().unwrap().pixels;

    Renderer::set_reference_draw_streams(true);
    let reference = engine.render_to_image(64, 64);
    Renderer::set_reference_draw_streams(false);
    assert_eq!(reference.unwrap().pixels, merged);
    let scene = ordinary.scene_mut();
    let material = scene
        .add_material(Material::from_desc(
            &engine_core::MaterialDesc::default(),
            None,
        ))
        .unwrap();
    let ordinary_mesh = scene.add_mesh((*mesh).clone()).unwrap();
    scene.add_node(Node::new(ordinary_mesh, material));
    let original = ordinary.render_to_image(64, 64).unwrap().pixels;
    assert_eq!(merged, original);
    assert!(merged.as_chunks::<4>().0.iter().any(|pixel| pixel[0] > 0));
}

#[test]
fn oversized_root_receipt_is_reported_before_issuing_partial_passes() {
    let Some(mut engine) = engine() else {
        return;
    };
    let (instance, hub) = load(
        &mut engine,
        Arc::new(primitives::plane(Vec2::splat(1.5), 15)),
        SessionLimits {
            max_uses: 4,
            max_passes: 2,
            ..SessionLimits::default()
        },
    );
    let mesh = instance.meshes()[0];
    let start = Instant::now();
    loop {
        if let FrameOutcome::Rendered(stats) = engine.render_frame(start.elapsed()).unwrap() {
            assert_eq!(stats.triangles, 0);
            assert_eq!(stats.prepass_draw_calls, 0);
            assert_eq!(stats.shadow_draw_calls, 0);
            assert_eq!(stats.local_shadow_draw_calls, 0);
        }
        let info = engine
            .renderer()
            .geometry_info(engine.scene(), mesh)
            .unwrap();
        if info.fallback == Some(GeometryFailure::ReceiptCapacity) {
            assert_eq!(info.state, GeometryState::Limited);
            assert_eq!(info.active_pages, 0);
            break;
        }
        wait(start, "capacity fallback");
    }
    assert!(engine.renderer_mut().take_errors().is_empty());
    let reads = hub.stats().successful_reads;
    let mut settings = engine.renderer().settings();
    settings.depth_prepass = false;
    settings.shadow_map_size = 0;
    settings.local_shadow_map_size = 0;
    engine.renderer_mut().set_settings(settings);
    engine.request_frame();
    let start = Instant::now();
    loop {
        if let FrameOutcome::Rendered(stats) = engine.render_frame(start.elapsed()).unwrap()
            && stats.triangles != 0
        {
            assert_eq!(stats.triangles, 450);
            break;
        }
        wait(start, "same installation recovers from an empty cut");
    }
    assert_eq!(engine.geometry_info(mesh).unwrap().fallback, None);
    assert_eq!(hub.stats().successful_reads, reads);
}

#[test]
fn submitted_clear_acknowledges_an_invisible_root_and_reaches_idle() {
    let Some(mut engine) = engine() else {
        return;
    };
    let (instance, _hub) = load(
        &mut engine,
        Arc::new(primitives::plane(Vec2::splat(1.5), 15)),
        SessionLimits::default(),
    );
    let node = engine.scene().resolve(instance.nodes()[0]).unwrap();
    engine.scene_mut().set_node_visible(node, false).unwrap();

    let start = Instant::now();
    loop {
        let outcome = engine.render_frame(start.elapsed()).unwrap();
        let info = engine
            .renderer()
            .geometry_info(engine.scene(), instance.meshes()[0])
            .unwrap();
        if let FrameOutcome::Rendered(stats) = outcome {
            assert_eq!(stats.triangles, 0);
            assert_eq!(stats.prepass_draw_calls, 0);
            assert_eq!(stats.shadow_draw_calls, 0);
            assert_eq!(stats.local_shadow_draw_calls, 0);
        }
        if info.active_pages != 0 && outcome == FrameOutcome::Skipped(SkipReason::Idle) {
            let stats = engine.renderer().geometry_stats().unwrap();
            assert_eq!(stats.cut_switches, 0);
            assert_eq!(stats.main_draw_calls, 0);
            let submissions = engine.submissions();
            for _ in 0..4 {
                assert_eq!(
                    engine.render_frame(start.elapsed()).unwrap(),
                    FrameOutcome::Skipped(SkipReason::Idle)
                );
            }
            assert_eq!(engine.submissions(), submissions);
            break;
        }
        wait(start, "idle after clear");
    }
}

#[test]
fn four_ready_root_pages_use_one_exact_grant_and_one_real_metal_submission() {
    let Some(mut engine) = engine() else {
        return;
    };
    let meshes =
        [4, 5, 6, 7].map(|segments| Arc::new(primitives::plane(Vec2::splat(1.5), segments)));
    let triangles = meshes
        .iter()
        .map(|mesh| mesh.triangle_count() as u64)
        .sum::<u64>();
    let (instance, _hub) = load_pack(&mut engine, fixture(meshes), SessionLimits::default());
    engine.renderer_mut().set_stream_upload_allowance(Some(0));
    let start = Instant::now();
    let grant = loop {
        engine.service_streaming(8, 1 << 20);
        let runtime = engine
            .renderer()
            .streaming
            .as_ref()
            .unwrap()
            .geometry_runtime()
            .unwrap();
        if runtime.ready().count() == crate::streaming::geometry::MAX_GEOMETRY_BATCH {
            break runtime.ready().map(|intent| intent.bytes()).sum::<u64>();
        }
        wait(start, "four charged ready pages");
    };
    assert_eq!(engine.submissions(), 0);
    let queued = engine.renderer().geometry_stats().unwrap();
    assert_eq!(queued.candidate_pages, 4);
    assert_eq!(queued.staged_pages, 0);
    engine
        .renderer_mut()
        .set_stream_upload_allowance(Some(grant));

    let stats = loop {
        if let FrameOutcome::Rendered(stats) = engine.render_frame(start.elapsed()).unwrap() {
            break stats;
        }
        wait(start, "one upload-only submission");
    };
    assert_eq!(engine.submissions(), 1);
    assert_eq!(stats.triangles, 0);
    let written = engine.renderer().geometry_stats().unwrap();
    assert_eq!(written.staged_pages, 4);
    assert_eq!(written.flushed_pages, 4);
    assert_eq!(written.submitted_pages, 4);
    assert_eq!(written.published_pages, 4);
    assert_eq!(written.staged_bytes, grant);
    assert_eq!(written.flushed_bytes, grant);
    assert_eq!(written.submitted_bytes, grant);
    assert_eq!(written.published_bytes, grant);

    let stats = loop {
        if let FrameOutcome::Rendered(stats) = engine.render_frame(start.elapsed()).unwrap() {
            break stats;
        }
        wait(start, "first drawable complete root cut");
    };
    assert_eq!(engine.submissions(), 2);
    assert_eq!(stats.triangles, triangles);
    assert_eq!(engine.renderer().geometry_stats().unwrap().cut_switches, 1);

    let renderer = engine.renderer();
    let cut = renderer.geometry_cut().unwrap();
    let mut pins = PassPins::default();
    assert!(pins.geometry_slots.is_empty());
    let mut expected = Vec::new();
    for mesh in instance.meshes().iter().rev() {
        let mesh = engine.scene().resolve(*mesh).unwrap();
        let DrawMesh::Paged(draw) =
            DrawMesh::resolve(&renderer.mirrors, Some(&cut), mesh.index()).unwrap()
        else {
            panic!("published mesh had no paged draw");
        };
        let candidate = &draw.pages[0].candidate;
        let last = draw.pages[0].meshlets.last().unwrap();
        let vertices = last.first_vertex + last.vertex_count;
        let indices = last.first_index + last.index_count;
        draw.pin(
            &mut pins,
            draw.first_page,
            candidate,
            vertices,
            indices,
            false,
        )
        .unwrap();
        draw.pin(
            &mut pins,
            draw.first_page,
            candidate,
            vertices,
            indices,
            true,
        )
        .unwrap();
        assert!(
            draw.pin(
                &mut pins,
                draw.first_page,
                candidate,
                vertices,
                indices + 3,
                true
            )
            .is_err()
        );
        expected.push(candidate.lease().id());
    }
    assert_eq!(pins.geometry_slots.len(), 4);
    assert_eq!(
        pins.geometry
            .iter()
            .map(|pin| pin.candidate.lease().id())
            .collect::<Vec<_>>(),
        expected
    );
    assert!(pins.geometry.iter().all(|pin| pin.color));

    let allocated = pins.capacities();
    pins.clear();
    assert_eq!(pins.capacities(), allocated);
    assert!(pins.geometry.is_empty());
    assert!(pins.geometry_slots.iter().all(|&slot| slot == usize::MAX));
    assert_eq!(pins.geometry_cut, None);

    let (_, allocation_requests) = crate::renderer::scratch_tests::count_allocations(|| {
        for mesh in instance.meshes() {
            let mesh = engine.scene().resolve(*mesh).unwrap();
            let DrawMesh::Paged(draw) =
                DrawMesh::resolve(&renderer.mirrors, Some(&cut), mesh.index()).unwrap()
            else {
                panic!("published mesh had no paged draw");
            };
            let candidate = &draw.pages[0].candidate;
            let last = draw.pages[0].meshlets.last().unwrap();
            draw.pin(
                &mut pins,
                draw.first_page,
                candidate,
                last.first_vertex + last.vertex_count,
                last.first_index + last.index_count,
                false,
            )
            .unwrap();
        }
    });
    assert_eq!(allocation_requests, 0);
    assert_eq!(pins.capacities(), allocated);
    assert!(pins.geometry.iter().all(|pin| !pin.color));
    assert!(
        pins.geometry
            .iter()
            .map(|pin| pin.candidate.lease().id())
            .eq(expected.into_iter().rev())
    );
    drop(pins);
    drop(cut);

    let retained = engine.renderer().stream_pass_scratch_capacities();
    assert!(retained[2] >= 4 && retained[3] >= 4);
    engine.renderer_mut().trim();
    assert_eq!(engine.renderer().stream_pass_scratch_capacities(), [0; 4]);
    engine.request_frame();
    let stats = loop {
        if let FrameOutcome::Rendered(stats) = engine.render_frame(start.elapsed()).unwrap() {
            break stats;
        }
        wait(start, "geometry draw after trimming pass scratch");
    };
    assert_eq!(stats.triangles, triangles);
    assert_eq!(engine.renderer().stream_pass_scratch_capacities(), retained);
}

#[test]
fn one_tight_grant_rotates_all_three_families_past_a_large_geometry_head() {
    let Some(mut engine) = engine() else {
        return;
    };
    let small = primitives::triangle();
    let grant = u64::from(small.layout.stride) * 3 + 12;
    let meshes = [
        Arc::new(primitives::plane(Vec2::splat(1.5), 15)),
        Arc::new(small.clone()),
        Arc::new(small.clone()),
        Arc::new(small),
    ];
    let (instance, hub) = load_pack(
        &mut engine,
        fixture_with_families(meshes, Some(grant)),
        SessionLimits::default(),
    );
    for part in 1..=4 {
        let handle = engine.scene_mut().add_buffer(vec![0; grant as usize]);
        let handle = engine.scene().scoped(handle);
        engine
            .bind_stream_buffer(handle, buffer_page(part))
            .unwrap();
    }
    // Engine exposes the scene and renderer through separate mutable accessors.
    // Move the same installed scene out while selecting the four explicit texture tails.
    let scene = std::mem::take(engine.scene_mut());
    for &texture in instance.textures() {
        engine
            .renderer_mut()
            .request_texture_base(&scene, texture, Some(0))
            .unwrap();
    }
    *engine.scene_mut() = scene;
    engine
        .renderer_mut()
        .set_stream_upload_allowance(Some(grant));
    let start = Instant::now();
    let before_large = loop {
        engine.service_streaming(8, 1 << 20);
        let streaming = engine.renderer().streaming.as_ref().unwrap();
        let geometry = streaming.geometry_runtime().unwrap();
        if geometry.ready().count() == 4
            && engine.streaming_stats().unwrap().ready_buffers == 4
            && streaming.texture_runtime().unwrap().ready().count() == 4
        {
            let ready = geometry.ready().collect::<Vec<_>>();
            let large = ready
                .iter()
                .position(|intent| intent.bytes() > grant)
                .unwrap();
            assert_eq!(
                ready
                    .iter()
                    .filter(|intent| intent.bytes() == grant)
                    .count(),
                3
            );
            break Arc::clone(ready[(large + ready.len() - 1) % ready.len()]);
        }
        if start.elapsed() >= Duration::from_secs(5) {
            panic!(
                "ready window stalled: {} geometry, {} textures, {:?} buffers",
                geometry.ready().count(),
                streaming.texture_runtime().unwrap().ready().count(),
                engine.streaming_stats().unwrap().ready_buffers
            );
        }
        wait(start, "ready buffers, texture tails and geometry roots");
    };
    // Make the large page the first item in geometry's next scan even when
    // the worker delivered the four ready pages out of request order.
    engine
        .renderer_mut()
        .streaming
        .as_mut()
        .unwrap()
        .admission
        .set_last_geometry(&before_large);

    // Each family always has another eligible write during these three rounds.
    let mut expected = [0_u64; 3];
    for family in [0, 1, 2].into_iter().cycle().take(9).chain([0, 1]) {
        loop {
            if let FrameOutcome::Rendered(stats) = engine.render_frame(start.elapsed()).unwrap() {
                assert_eq!(stats.triangles, 0, "one root remains unsubmitted");
                break;
            }
            wait(start, "one-grant mixed rendering");
        }
        expected[family] += 1;
        assert_eq!(
            engine.streaming_stats().unwrap().resident_buffers as u64,
            expected[0]
        );
        assert_eq!(
            engine.texture_stats().unwrap().submitted_bytes,
            expected[1] * grant
        );
        assert_eq!(
            engine.geometry_stats().unwrap().submitted_pages,
            expected[2]
        );
    }
    assert_eq!(expected, [4, 4, 3]);
    assert_eq!(engine.geometry_stats().unwrap().published_bytes, 3 * grant);
    assert_eq!(
        engine
            .geometry_info(instance.meshes()[0])
            .unwrap()
            .active_pages,
        0
    );

    loop {
        if engine.render_frame(start.elapsed()).unwrap() == FrameOutcome::Skipped(SkipReason::Idle)
        {
            break;
        }
        wait(start, "oversized ready head settles under a fixed grant");
    }
    let submissions = engine.submissions();
    let reads = hub.stats().successful_reads;
    for _ in 0..4 {
        assert_eq!(
            engine.render_frame(start.elapsed()).unwrap(),
            FrameOutcome::Skipped(SkipReason::Idle)
        );
    }
    assert_eq!(engine.submissions(), submissions);
    assert_eq!(hub.stats().successful_reads, reads);

    let large = engine
        .renderer()
        .streaming
        .as_ref()
        .unwrap()
        .geometry_runtime()
        .unwrap()
        .ready()
        .next()
        .unwrap()
        .bytes();
    assert!(large > grant);
    engine
        .renderer_mut()
        .set_stream_upload_allowance(Some(large));
    loop {
        if let FrameOutcome::Rendered(stats) = engine.render_frame(start.elapsed()).unwrap() {
            assert_eq!(
                stats.triangles, 0,
                "the upload-only producer cannot draw its new page"
            );
            break;
        }
        wait(start, "larger grant wakes the withheld page");
    }
    assert_eq!(engine.submissions(), submissions + 1);
    let completed = engine.geometry_stats().unwrap();
    assert_eq!(completed.published_pages, 4);
    assert_eq!(completed.published_bytes, 3 * grant + large);
    assert_eq!(hub.stats().successful_reads, reads);
}

mod capacity;
mod clusters;
mod slabs;
