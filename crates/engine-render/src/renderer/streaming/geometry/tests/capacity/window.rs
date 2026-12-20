#![cfg(test)]

use super::*;
use crate::streaming::geometry::GeometryIndex;
use crate::streaming::{Pack, Source};

fn refinement_window() -> Arc<[u8]> {
    let points = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.75, 0.125, 0.0],
        [0.75, 0.75, 0.0],
    ];
    let coarse = fan_model(&points[..3], vec![0, 1, 2]);
    let mid = fan_model(&points[..4], vec![0, 1, 3, 1, 2, 3, 2, 0, 3]);
    let fine = fan_model(
        &points,
        vec![
            0, 1, 4, 1, 3, 4, 3, 0, 4, 1, 2, 5, 2, 3, 5, 3, 1, 5, 2, 0, 3,
        ],
    );
    let first = [MeshSplits {
        mesh: 0,
        children: vec![vec![0, 1, 2]],
    }];
    let second = [MeshSplits {
        mesh: 0,
        children: vec![vec![0, 1, 2], vec![3, 4, 5], vec![6]],
    }];
    // The first intermediate node has two split parents. Each descendant
    // fan spans two pages at 400 B, giving four pages in one proof group.
    let limits = GeometryLimits {
        max_page_bytes: 400,
        ..GeometryLimits::default()
    };
    let compiled = GeometryCompiler::compile(
        KEY,
        &fine,
        &[
            AuthoredLevel {
                model: &coarse,
                splits: &first,
            },
            AuthoredLevel {
                model: &mid,
                splits: &second,
            },
        ],
        limits,
    )
    .unwrap();
    let bytes = pack_authored(&compiled, limits);
    let pack = Pack::open(
        Arc::new(MemorySource::new(SOURCE, bytes.clone())),
        PackLimits::default(),
    )
    .unwrap();
    let manifest = AssetManifest::read(&pack, KEY, limits.manifest).unwrap();
    let index = GeometryIndex::read(&pack, KEY, manifest.geometry.unwrap(), limits).unwrap();
    let root = &index.nodes()[0];
    assert_eq!(root.parts.len(), 1);
    assert_eq!(root.children.len(), 2);
    assert!(
        root.children
            .clone()
            .all(|child| index.nodes()[child as usize].parts.len() == 1)
    );
    let refine = &index.nodes()[root.children.start as usize];
    assert_eq!(
        refine
            .children
            .clone()
            .map(|child| index.nodes()[child as usize].parts.len())
            .sum::<usize>(),
        4
    );
    bytes
}

struct RootReads {
    source: MemorySource,
    root: (u64, u64),
    reads: AtomicU64,
}

impl RootReads {
    fn new(bytes: Arc<[u8]>) -> Self {
        let source = MemorySource::new(OTHER_SOURCE, bytes);
        let pack = Pack::open(Arc::new(source.clone()), PackLimits::default()).unwrap();
        let key = Key {
            asset: KEY.asset,
            revision: KEY.revision,
            variant: 0,
            kind: crate::streaming::manifest::GEOMETRY_KIND,
            part: 1,
        };
        let entry = pack.entry(key).unwrap();
        Self {
            source,
            root: (entry.offset, entry.stored),
            reads: AtomicU64::new(0),
        }
    }

    fn completed(&self) -> u64 {
        self.reads.load(Ordering::Acquire)
    }
}

impl Source for RootReads {
    fn id(&self) -> SourceId {
        self.source.id()
    }
    fn len(&self) -> u64 {
        self.source.len()
    }
    fn read_exact_at(&self, offset: u64, buffer: &mut [u8]) -> std::io::Result<()> {
        self.source.read_exact_at(offset, buffer)?;
        if (offset, buffer.len() as u64) == self.root {
            self.reads.fetch_add(1, Ordering::Release);
        }
        Ok(())
    }
}

#[test]
fn clamped_full_ready_window_leaves_room_for_an_unrelated_live_root() {
    let Some(mut engine) = engine() else {
        return;
    };
    shadowless(&mut engine, false);
    engine
        .scene_mut()
        .set_camera(Camera::orthographic(2.8, 0.1, 10.0).looking_at(
            Vec3::new(0.8, 0.8, 3.0),
            Vec3::new(0.8, 0.8, 0.0),
            Vec3::Y,
        ));
    engine.scene_mut().set_lod_bias(8.0);
    let (a, hub) = load_pack(
        &mut engine,
        refinement_window(),
        SessionLimits {
            max_uses: 11,
            ..SessionLimits::default()
        },
    );
    let a_mesh = a.meshes()[0];
    let start = Instant::now();
    loop {
        let stats = next_draw(&mut engine, start);
        assert!(
            matches!(stats.triangles, 0 | 1 | 3),
            "the deeper group must wait for the intermediate draw"
        );
        if stats.triangles == 3 {
            break;
        }
    }
    assert_eq!(engine.geometry_info(a_mesh).unwrap().active_pages, 2);

    engine.renderer_mut().set_stream_upload_allowance(Some(0));
    let start = Instant::now();
    loop {
        engine.service_streaming(8, 1 << 20);
        let runtime = engine
            .renderer()
            .streaming
            .as_ref()
            .unwrap()
            .geometry_runtime()
            .unwrap();
        if runtime.ready().count() == 4 {
            let keys = runtime
                .ready()
                .map(|intent| intent.key())
                .collect::<Vec<_>>();
            assert!(
                keys.iter()
                    .all(|key| key.source == SOURCE && matches!(key.key.part, 4..=7))
            );
            break;
        }
        wait(start, "four deeper pages in the real Ready window");
    }
    let before = engine.geometry_stats().unwrap();
    assert_eq!((before.published_pages, before.candidate_pages), (3, 7));
    let b_reads = Arc::new(RootReads::new(fixture([Arc::new(primitives::triangle())])));
    let b = install_source(&mut engine, &hub, b_reads.clone());
    let b_mesh = b.meshes()[0];
    let b_node = engine.scene().resolve(b.nodes()[0]).unwrap();
    let b_placement = engine
        .scene()
        .node(b_node)
        .unwrap()
        .clone()
        .with_cast_shadows(false);
    engine.scene_mut().set_node(b_node, b_placement).unwrap();
    let mut shadows = *engine.scene().shadows();
    shadows.cascades = 1;
    engine.scene_mut().set_shadows(shadows);
    let mut settings = engine.renderer().settings();
    settings.depth_prepass = true;
    settings.shadow_map_size = 64;
    engine.renderer_mut().set_settings(settings);
    engine.request_frame();
    assert_eq!(b_reads.completed(), 0);

    // Keep the byte grant at zero for the clamp itself. With A's two
    // intermediate pages, main + depth + one caster layer would take 12 uses.
    let clamped = next_draw(&mut engine, Instant::now());
    assert_eq!(
        (
            clamped.triangles,
            clamped.prepass_draw_calls,
            clamped.shadow_draw_calls
        ),
        (1, 1, 1)
    );
    let a_info = engine.geometry_info(a_mesh).unwrap();
    assert_eq!((a_info.active_pages, a_info.resident_pages), (1, 3));
    assert_eq!(a_info.fallback, Some(GeometryFailure::ReceiptCapacity));
    assert_eq!(
        engine.geometry_info(b_mesh).unwrap().state,
        GeometryState::PendingRoots
    );
    assert_eq!(
        engine.geometry_stats().unwrap().published_pages,
        before.published_pages
    );
    engine.renderer_mut().set_stream_upload_allowance(None);

    // Once B arrives, A still needs six uses and B needs four. One write
    // fits, so only an admission-window blockage can leave B pending at idle.
    let start = Instant::now();
    loop {
        let service = engine.service_streaming(8, 1 << 20);
        let outcome = engine.render_frame(start.elapsed()).unwrap();
        if let FrameOutcome::Rendered(stats) = outcome {
            assert!(matches!(stats.triangles, 1 | 2));
            assert_eq!(stats.shadow_draw_calls, 1);
            assert_eq!(stats.prepass_draw_calls, stats.triangles as u32);
            if stats.triangles == 2 {
                break;
            }
        }
        let work = hub.stats();
        if outcome == FrameOutcome::Skipped(SkipReason::Idle)
            && !service.more
            && !service.changed
            && work.jobs == 0
            && work.subscriptions == 0
            && work.deliveries == 0
        {
            assert_ne!(
                engine.geometry_info(b_mesh).unwrap().state,
                GeometryState::PendingRoots,
                "clamped A filled the Ready window and blocked B's compatible root, with no body read: {}",
                b_reads.completed()
            );
        }
        wait(
            start,
            "unrelated root draws alongside the complete coarse A",
        );
    }
    assert_eq!(b_reads.completed(), 1);
    assert_eq!(engine.geometry_info(b_mesh).unwrap().active_pages, 1);
    assert_eq!(engine.geometry_info(a_mesh).unwrap().active_pages, 1);
    assert_eq!(
        engine.geometry_stats().unwrap().published_pages,
        before.published_pages + 1
    );

    // Hiding B leaves its guaranteed root in the receipt floor. A's five
    // fine pages and B's root would be twelve uses, so this must stay limited.
    visibility(&mut engine, &b, false);
    shadowless(&mut engine, false);
    let start = Instant::now();
    loop {
        let outcome = engine.render_frame(start.elapsed()).unwrap();
        if let FrameOutcome::Rendered(stats) = outcome {
            assert!(matches!(stats.triangles, 1 | 3));
            assert_eq!(stats.prepass_draw_calls, 0);
        }
        let info = engine.geometry_info(a_mesh).unwrap();
        if outcome == FrameOutcome::Skipped(SkipReason::Idle)
            && info.state == GeometryState::Limited
            && info.fallback == Some(GeometryFailure::ReceiptCapacity)
        {
            assert_ne!(info.active_pages, 0);
            break;
        }
        wait(
            start,
            "hidden B still contributes its guaranteed root floor",
        );
    }
    assert_eq!(engine.geometry_info(b_mesh).unwrap().resident_pages, 1);
    assert_eq!(b_reads.completed(), 1);
    assert_eq!(
        engine.render_frame(start.elapsed()).unwrap(),
        FrameOutcome::Skipped(SkipReason::Idle)
    );

    // Remove B's root obligation while keeping A's accepted main-only view.
    engine.remove_cooked(&b).unwrap();
    let start = Instant::now();
    loop {
        let outcome = engine.render_frame(start.elapsed()).unwrap();
        let FrameOutcome::Rendered(stats) = outcome else {
            if start.elapsed() > Duration::from_secs(5) {
                panic!(
                    "A did not recover: {:?}; {:?}; {:?}",
                    engine.geometry_info(a_mesh),
                    engine.geometry_stats(),
                    hub.stats()
                );
            }
            wait(start, "A detail returns after relief");
            continue;
        };
        assert_eq!(stats.prepass_draw_calls, 0);
        assert!(matches!(stats.triangles, 1 | 3 | 7));
        if stats.triangles == 7 {
            break;
        }
    }
    assert_eq!(b_reads.completed(), 1);
    assert!(engine.geometry_info(b_mesh).is_none());
    assert_eq!(engine.geometry_info(a_mesh).unwrap().fallback, None);

    let start = Instant::now();
    loop {
        if engine.render_frame(start.elapsed()).unwrap() == FrameOutcome::Skipped(SkipReason::Idle)
        {
            break;
        }
        wait(start, "receipt recovery idle");
    }
    let reads = hub.stats().successful_reads;
    let submits = engine.submissions();
    for _ in 0..4 {
        assert_eq!(
            engine.render_frame(start.elapsed()).unwrap(),
            FrameOutcome::Skipped(SkipReason::Idle)
        );
    }
    assert_eq!(hub.stats().successful_reads, reads);
    assert_eq!(engine.submissions(), submits);
}
