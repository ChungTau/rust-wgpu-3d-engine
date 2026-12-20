#![cfg(test)]

use super::*;
use crate::RenderStats;
use crate::streaming::geometry::{AuthoredLevel, MeshSplits};
use engine_core::{Indices, MeshData, mesh::StandardVertex};

const OTHER_SOURCE: SourceId = SourceId {
    namespace: SOURCE.namespace + 1,
    version: 1,
};

fn fan_model(points: &[[f32; 3]], indices: Vec<u32>) -> ModelData {
    let vertices = points
        .iter()
        .enumerate()
        .map(|(id, &point)| {
            let color = match id {
                3 => [0.0, 1.0, 0.0, 0.75],
                4 => [1.0, 0.0, 0.0, 0.5],
                5 => [0.0, 0.0, 1.0, 0.5],
                _ => [1.0; 4],
            };
            StandardVertex::new(point, [0.0, 0.0, 1.0], [point[0], point[1]], color)
        })
        .collect();
    ModelData {
        primitives: vec![ModelPrimitive {
            mesh: Arc::new(
                MeshData::from_standard_vertices(vertices, Some(Indices::U32(indices))).unwrap(),
            ),
            material: None,
            transform: Mat4::IDENTITY,
            name: None,
        }],
        ..ModelData::default()
    }
}

fn authored_fan() -> Arc<[u8]> {
    let points = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.5, 0.5, 0.0],
    ];
    let coarse = fan_model(&points[..3], vec![0, 1, 2]);
    let fine = fan_model(&points, vec![0, 1, 3, 1, 2, 3, 2, 0, 3]);
    let splits = [MeshSplits {
        mesh: 0,
        children: vec![vec![0, 1, 2]],
    }];
    let limits = GeometryLimits::default();
    let compiled = GeometryCompiler::compile(
        KEY,
        &fine,
        &[AuthoredLevel {
            model: &coarse,
            splits: &splits,
        }],
        limits,
    )
    .unwrap();
    pack_authored(&compiled, limits)
}

fn pack_authored(
    compiled: &crate::streaming::geometry::CompiledGeometry,
    limits: GeometryLimits,
) -> Arc<[u8]> {
    let manifest = AssetManifest {
        key: KEY,
        geometry: Some(compiled.reference()),
        textures: Vec::new(),
        materials: Vec::new(),
    };
    let manifest_page = manifest.encode_page(limits.manifest).unwrap();
    let mut writer = PackWriter::new(PackLimits::default());
    manifest_page.push_to(&mut writer).unwrap();
    compiled.append_to(&mut writer).unwrap();
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let file = std::env::temp_dir().join(format!(
        "w3d-receipt-fallback-{}-{}.pack",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    writer.finish(&file).unwrap();
    let bytes = std::fs::read(&file).unwrap();
    std::fs::remove_file(file).unwrap();
    bytes.into()
}

fn shadowless(engine: &mut Engine, depth: bool) {
    let mut settings = engine.renderer().settings();
    settings.depth_prepass = depth;
    settings.shadow_map_size = 0;
    settings.local_shadow_map_size = 0;
    engine.renderer_mut().set_settings(settings);
    engine.request_frame();
}

fn visibility(engine: &mut Engine, instance: &CookedInstance, visible: bool) {
    for &node in instance.nodes() {
        let handle = engine.scene().resolve(node).unwrap();
        engine
            .scene_mut()
            .set_node_visible(handle, visible)
            .unwrap();
    }
}

fn next_draw(engine: &mut Engine, start: Instant) -> RenderStats {
    loop {
        if let FrameOutcome::Rendered(stats) = engine.render_frame(start.elapsed()).unwrap() {
            return stats;
        }
        wait(start, "receipt-capacity witness submission");
    }
}

fn additional_install(engine: &mut Engine, hub: &StreamHub, bytes: Arc<[u8]>) -> CookedInstance {
    install_source(
        engine,
        hub,
        Arc::new(MemorySource::new(OTHER_SOURCE, bytes)),
    )
}

fn install_source(
    engine: &mut Engine,
    hub: &StreamHub,
    source: Arc<dyn crate::streaming::Source>,
) -> CookedInstance {
    assert_eq!(source.id(), OTHER_SOURCE);
    hub.open(source, PackLimits::default()).unwrap();
    let start = Instant::now();
    loop {
        match hub.source_status(OTHER_SOURCE) {
            Some(SourceStatus::Ready) => break,
            Some(SourceStatus::Failed(error)) => panic!("second source: {error}"),
            _ => wait(start, "second pack ready"),
        }
    }
    let ticket = engine.request_cooked(OTHER_SOURCE, KEY).unwrap();
    loop {
        engine.service_streaming(8, 1 << 20);
        if let Some(instance) = engine.install_cooked(ticket).unwrap() {
            return instance;
        }
        wait(start, "second geometry asset install");
    }
}

#[test]
fn overflowing_visible_asset_preserves_nonparticipating_larger_asset_and_recovers() {
    for reversed in [false, true] {
        let Some(mut engine) = engine() else {
            return;
        };
        shadowless(&mut engine, false);
        let limits = SessionLimits {
            max_uses: 6,
            ..SessionLimits::default()
        };
        let roots = || {
            fixture([
                Arc::new(primitives::triangle()),
                Arc::new(primitives::triangle()),
            ])
        };
        let (a, b, hub) = if reversed {
            let (b, hub) = load_pack(&mut engine, roots(), limits);
            let a = additional_install(&mut engine, &hub, authored_fan());
            (a, b, hub)
        } else {
            let (a, hub) = load_pack(&mut engine, authored_fan(), limits);
            let b = additional_install(&mut engine, &hub, roots());
            (a, b, hub)
        };
        visibility(&mut engine, &a, false);
        let start = Instant::now();
        while next_draw(&mut engine, start).triangles != 2
            || engine.geometry_info(a.meshes()[0]).unwrap().resident_pages == 0
        {}
        assert_eq!(
            engine.geometry_info(a.meshes()[0]).unwrap().resident_pages,
            1
        );
        assert!(b.meshes().iter().all(|&mesh| {
            engine
                .geometry_info(mesh)
                .is_some_and(|info| info.resident_pages == 1 && info.active_pages == 1)
        }));

        shadowless(&mut engine, true);
        let blocked = next_draw(&mut engine, Instant::now());
        assert_eq!(blocked.triangles, 0);
        assert_eq!(
            blocked.prepass_draw_calls, 0,
            "do not elide only one contributing pass"
        );
        assert!(b.meshes().iter().all(|&mesh| {
            engine.geometry_info(mesh).is_some_and(|info| {
                info.fallback == Some(GeometryFailure::ReceiptCapacity)
                    && info.active_pages == 0
                    && info.resident_pages == 1
            })
        }));
        assert_eq!(engine.geometry_stats().unwrap().limited_groups, 1);
        let unrelated = engine.geometry_info(a.meshes()[0]).unwrap();
        assert_eq!(
            unrelated.fallback, None,
            "asset A added no uses to the rejected receipt"
        );
        assert_eq!(
            unrelated.resident_pages, 1,
            "fallback must retain an unrelated root"
        );

        let reads = hub.stats().successful_reads;
        shadowless(&mut engine, false);
        assert_eq!(next_draw(&mut engine, Instant::now()).triangles, 2);
        assert!(
            b.meshes()
                .iter()
                .all(|&mesh| engine.geometry_info(mesh).unwrap().fallback.is_none())
        );
        visibility(&mut engine, &b, false);
        visibility(&mut engine, &a, true);
        engine
            .scene_mut()
            .set_camera(Camera::orthographic(100.0, 0.1, 10.0).looking_at(
                Vec3::new(0.5, 0.5, 3.0),
                Vec3::new(0.5, 0.5, 0.0),
                Vec3::Y,
            ));
        assert_eq!(next_draw(&mut engine, Instant::now()).triangles, 1);
        assert_eq!(
            hub.stats().successful_reads,
            reads,
            "recovery reuses all existing roots"
        );
    }
}

fn load_near_fan(engine: &mut Engine, depth: bool) -> (CookedInstance, StreamHub) {
    shadowless(engine, depth);
    engine
        .scene_mut()
        .set_camera(Camera::orthographic(2.8, 0.1, 10.0).looking_at(
            Vec3::new(0.8, 0.8, 3.0),
            Vec3::new(0.8, 0.8, 0.0),
            Vec3::Y,
        ));
    engine.scene_mut().set_lod_bias(8.0);
    load_pack(
        engine,
        authored_fan(),
        SessionLimits {
            max_uses: 4,
            ..SessionLimits::default()
        },
    )
}

#[test]
fn exactly_full_root_receipt_reports_limited_and_refines_when_depth_is_disabled() {
    let Some(mut engine) = engine() else {
        return;
    };
    let (instance, hub) = load_near_fan(&mut engine, true);
    let mesh = instance.meshes()[0];
    let start = Instant::now();
    let parent = loop {
        let stats = next_draw(&mut engine, start);
        if stats.triangles != 0 {
            break stats;
        }
    };
    assert_eq!(parent.triangles, 1);
    assert_eq!(parent.prepass_draw_calls, 1);
    let info = loop {
        let outcome = engine.render_frame(start.elapsed()).unwrap();
        if let FrameOutcome::Rendered(stats) = outcome {
            assert_eq!(
                stats.triangles, 1,
                "partial refinement must never reach any draw"
            );
            assert_eq!(stats.prepass_draw_calls, 1);
        }
        let info = engine.geometry_info(mesh).unwrap();
        if outcome == FrameOutcome::Skipped(SkipReason::Idle)
            && (info.missing_pages == 2 || info.fallback == Some(GeometryFailure::ReceiptCapacity))
        {
            break info;
        }
        wait(start, "quiescent exact-fit parent");
    };
    assert_eq!(info.active_pages, 1);
    assert_eq!(info.state, GeometryState::Limited);
    assert_eq!(info.fallback, Some(GeometryFailure::ReceiptCapacity));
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

    shadowless(&mut engine, false);
    let start = Instant::now();
    loop {
        let stats = next_draw(&mut engine, start);
        assert_eq!(stats.prepass_draw_calls, 0);
        assert!(matches!(stats.triangles, 1 | 3));
        if stats.triangles == 3 {
            break;
        }
    }
    let fine = engine.geometry_info(mesh).unwrap();
    assert_eq!(fine.active_pages, 2);
    assert_eq!(fine.fallback, None);
    assert_eq!(engine.geometry_stats().unwrap().limited_groups, 0);
}

#[test]
fn receipt_suppresses_only_the_contributing_install_that_frees_enough_uses() {
    let Some(mut engine) = engine() else {
        return;
    };
    shadowless(&mut engine, false);
    let limits = SessionLimits {
        max_uses: 6,
        ..SessionLimits::default()
    };
    let (a, hub) = load_pack(
        &mut engine,
        fixture([Arc::new(primitives::triangle())]),
        limits,
    );
    let b = additional_install(
        &mut engine,
        &hub,
        fixture([
            Arc::new(primitives::triangle()),
            Arc::new(primitives::triangle()),
        ]),
    );
    let start = Instant::now();
    while next_draw(&mut engine, start).triangles != 3 {}
    shadowless(&mut engine, true);
    let reduced = next_draw(&mut engine, Instant::now());
    assert_eq!(reduced.triangles, 1);
    assert_eq!(reduced.prepass_draw_calls, 1);
    assert_eq!(engine.geometry_info(a.meshes()[0]).unwrap().fallback, None);
    for &mesh in b.meshes() {
        let info = engine.geometry_info(mesh).unwrap();
        assert_eq!(info.fallback, Some(GeometryFailure::ReceiptCapacity));
        assert_eq!(info.active_pages, 0);
        assert_eq!(info.resident_pages, 1);
    }
}

#[test]
fn structural_write_limit_preserves_ready_siblings_until_a_real_receipt_change() {
    let Some(mut engine) = engine() else {
        return;
    };
    let (instance, hub) = load_near_fan(&mut engine, false);
    let mesh = instance.meshes()[0];
    let start = Instant::now();
    while next_draw(&mut engine, start).triangles != 1 {}
    engine.renderer_mut().set_stream_upload_allowance(Some(0));

    let ready = |engine: &Engine| {
        engine
            .renderer()
            .streaming
            .as_ref()
            .unwrap()
            .geometry_runtime()
            .unwrap()
            .ready()
            .count()
    };
    let start = Instant::now();
    while ready(&engine) != 2 {
        engine.service_streaming(8, 1 << 20);
        wait(
            start,
            "both authored replacements ready before capacity change",
        );
    }
    assert_eq!(
        engine.geometry_info(mesh).unwrap().fallback,
        None,
        "zero grant is reversible without structural rejection"
    );

    shadowless(&mut engine, true);
    let blocked = next_draw(&mut engine, Instant::now());
    assert_eq!((blocked.triangles, blocked.prepass_draw_calls), (1, 1));
    assert_eq!(
        engine.geometry_info(mesh).unwrap().fallback,
        Some(GeometryFailure::ReceiptCapacity)
    );
    assert_eq!(ready(&engine), 2);
    let reads = hub.stats().successful_reads;
    let submitted = engine.geometry_stats().unwrap().submitted_pages;
    engine.renderer_mut().set_stream_upload_allowance(None);
    let start = Instant::now();
    while engine.render_frame(start.elapsed()).unwrap() != FrameOutcome::Skipped(SkipReason::Idle) {
        wait(start, "exact-fit view remains quiet with more bytes");
    }
    assert_eq!(engine.geometry_stats().unwrap().submitted_pages, submitted);
    assert_eq!(ready(&engine), 2);

    shadowless(&mut engine, false);
    let start = Instant::now();
    loop {
        let stats = next_draw(&mut engine, start);
        assert!(matches!(stats.triangles, 1 | 3));
        if stats.triangles == 3 {
            break;
        }
    }
    assert_eq!(
        engine.geometry_stats().unwrap().submitted_pages,
        submitted + 2
    );
    assert_eq!(engine.geometry_info(mesh).unwrap().fallback, None);
    assert_eq!(hub.stats().successful_reads, reads);
}

mod window;
