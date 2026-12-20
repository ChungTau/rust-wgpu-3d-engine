//! Native placement demand, physical pack intervals and bounded service cost.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::mpsc;

use engine_render::streaming::texture::TextureStats;

use super::*;

struct CountingAllocator;

thread_local! {
    static ALLOCATIONS: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

fn allocation(bytes: usize) {
    let _ = ALLOCATIONS.try_with(|slot| {
        if let Some((count, total)) = slot.get() {
            slot.set(Some((count + 1, total + bytes)));
        }
    });
}

// Count only allocations on the owner thread and only while one service call runs.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        allocation(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        allocation(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        allocation(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn camera(x: f32, height: f32) -> Camera {
    Camera::new(Projection::Orthographic {
        height,
        near: 0.1,
        far: 20.0,
    })
    .looking_at(Vec3::new(x, 0.0, 3.0), Vec3::new(x, 0.0, 0.0), Vec3::Y)
}

fn placement_case(
    fixture: &mut Fixture,
    count: usize,
    transform: Mat4,
) -> engine_render::NodeHandle {
    let node = fixture.instance.nodes()[0].handle();
    fixture.scene.set_camera(camera(0.0, 16.0));
    fixture.scene.set_node_visible(node, true).unwrap();
    fixture
        .scene
        .set_node_instances(node, Some(vec![InstanceTransform::new(transform); count]))
        .unwrap();
    node
}

// The hub worker invokes callbacks serially and rotates a notified consumer to
// the back of its queue. Two zero-charge rounds ensure this observer has
// passed the fixture's ready or in-flight callbacks without creating page work.
fn fence_worker(hub: &StreamHub) {
    let (posted, wake) = mpsc::channel();
    let observer = hub
        .subscribe(Arc::new(move || {
            let _ = posted.send(());
        }))
        .unwrap();
    let budget = observer.budget();
    for _ in 0..2 {
        observer
            .wake_on_budget_available(Cost::default(), &budget, Cost::default())
            .unwrap();
        wake.recv_timeout(TIMEOUT)
            .expect("placement worker callback fence timed out");
    }
}

struct Drain {
    start: Instant,
    calls: Vec<u128>,
    allocations: usize,
    allocated: usize,
    submissions: usize,
    wakes: u64,
    reads_before: usize,
    retained_peak: u64,
    logical_peak: u64,
}

impl Drain {
    fn new(fixture: &Fixture) -> Self {
        Self {
            start: Instant::now(),
            calls: Vec::new(),
            allocations: 0,
            allocated: 0,
            submissions: 0,
            wakes: fixture.wakes.load(Ordering::Relaxed),
            reads_before: fixture.reads.snapshot().len(),
            retained_peak: 0,
            logical_peak: 0,
        }
    }

    fn service(&mut self, fixture: &mut Fixture) -> bool {
        let start = Instant::now();
        ALLOCATIONS.set(Some((0, 0)));
        let report = fixture
            .renderer
            .service_streaming(&fixture.scene, 8, CEILING);
        let (allocations, allocated) = ALLOCATIONS.replace(None).unwrap();
        self.calls.push(start.elapsed().as_nanos());
        self.allocations += allocations;
        self.allocated += allocated;
        let stats = fixture.renderer.texture_stats().unwrap();
        self.retained_peak = self.retained_peak.max(stats.retained_cpu_bytes);
        self.logical_peak = self
            .logical_peak
            .max(stats.resident_gpu_bytes + stats.retained_tail_gpu_bytes);
        report.more
    }

    fn settle(&mut self, fixture: &mut Fixture) {
        loop {
            let more = self.service(fixture);
            if fixture.renderer.cooked_frame_ready() {
                let frame = fixture.encode();
                let (mut submitted, token, _) = fixture.submit(frame);
                fixture
                    .renderer
                    .publish_stream_frame(&fixture.scene, &mut submitted)
                    .unwrap();
                assert!(fixture.retirement.complete(token));
                self.submissions += 1;
            } else if !more {
                let hub = fixture.hub.stats();
                if hub.jobs == 0 && hub.subscriptions == 0 && hub.deliveries == 0 {
                    break;
                }
                std::thread::park_timeout(Duration::from_micros(100));
            }
            assert!(
                self.start.elapsed() < TIMEOUT,
                "placement drain did not settle"
            );
        }
    }

    fn finish(&mut self, fixture: &Fixture, label: &str) -> (Vec<(u64, u64, u32)>, TextureStats) {
        let stats = fixture.renderer.texture_stats().unwrap();
        let snapshot = fixture.reads.snapshot();
        let reads = &snapshot[self.reads_before..];
        let mut mips = Vec::new();
        for read in reads {
            assert!(read.result.is_ok());
            if let Some((range, part)) = fixture
                .mip_entries
                .iter()
                .find(|(range, _)| range == &read.range)
            {
                mips.push((range.start, range.end, *part));
            }
        }
        mips.sort_unstable();
        self.calls.sort_unstable();
        let percentile = |p| self.calls[(self.calls.len() - 1) * p / 100];
        println!(
            "placement {label} calls={} p50_ns={} p95_ns={} settle_us={} allocations={} allocated={} posts={} submits={} reads={} body_reads={} body_bytes={} fresh={} staged={} submitted={} retained_peak={} cpu_global_peak={} logical_gpu_peak={} ledger_gpu_peak={} logical_gpu_settled={}",
            self.calls.len(),
            percentile(50),
            percentile(95),
            self.start.elapsed().as_micros(),
            self.allocations,
            self.allocated,
            fixture.wakes.load(Ordering::Relaxed) - self.wakes,
            self.submissions,
            reads.len(),
            mips.len(),
            mips.iter().map(|(start, end, _)| end - start).sum::<u64>(),
            stats.fresh_mip_bytes,
            stats.staged_bytes,
            stats.submitted_bytes,
            self.retained_peak,
            stats.global_peak.cpu,
            self.logical_peak,
            stats.device_peak.gpu,
            stats.resident_gpu_bytes + stats.retained_tail_gpu_bytes,
        );
        (mips, stats)
    }
}

#[test]
fn distant_repeats_match_singleton_io_and_the_offscreen_control_reads_no_body() {
    let mut baseline = None;
    let mut native_baseline = None;
    let default_limit = TextureLimits::default().max_view_samples;
    for (name, count, plain, visible, native, budget) in [
        ("singleton", 1, 0, true, false, 1),
        ("distant9", 9, 0, true, false, 1),
        ("distant1000", 1_000, 0, true, false, 1),
        ("distant10000", 10_000, 0, true, false, 1),
        ("mixed1000", 1_000, 40, true, false, 1),
        ("offscreen10000", 10_000, 0, false, false, 1),
        ("native-singleton", 1, 0, true, true, default_limit),
        ("native-distant10000", 10_000, 0, true, true, default_limit),
    ] {
        let wanted = if native {
            wgpu::Features::TEXTURE_COMPRESSION_ASTC
        } else {
            wgpu::Features::empty()
        };
        let Some(context) = context(wanted) else {
            return;
        };
        let enabled = context
            .device()
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC);
        let mut fixture = Fixture::with_view_budget(context, budget);
        let offset = if visible { 0.0 } else { 1_000.0 };
        let node = placement_case(
            &mut fixture,
            count,
            Mat4::from_translation(Vec3::new(offset, 0.0, 0.0)),
        );
        if plain != 0 {
            let mesh = fixture.scene.node(node).unwrap().mesh;
            let material = fixture
                .scene
                .add_material(engine_render::Material::unlit(engine_core::Color::WHITE))
                .unwrap();
            for _ in 0..plain {
                fixture
                    .scene
                    .add_node(engine_render::Node::new(mesh, material));
            }
        }
        if count == 1 && !native {
            let mut unattached = Renderer::new(fixture.context.device(), RenderSettings::default());
            let start = Instant::now();
            ALLOCATIONS.set(Some((0, 0)));
            for _ in 0..1_000 {
                let report = unattached.service_streaming(&fixture.scene, 8, CEILING);
                assert!(!report.changed && !report.more);
            }
            let (allocations, allocated) = ALLOCATIONS.replace(None).unwrap();
            assert_eq!((allocations, allocated), (0, 0));
            println!(
                "placement unattached calls=1000 average_ns={} allocations={allocations} allocated={allocated}",
                start.elapsed().as_nanos() / 1_000
            );
        }
        let mut cold = Drain::new(&fixture);
        fixture.draw_without_stream_receipt();
        cold.settle(&mut fixture);
        let (mips, stats) = cold.finish(&fixture, name);
        assert_eq!(fixture.info(0).requested_base, visible.then_some(6));
        if visible {
            assert!(fixture.info(0).image.is_some_and(|image| image.visible_use));
            let evidence = (
                mips,
                stats.fresh_mip_bytes,
                stats.staged_bytes,
                stats.submitted_bytes,
                stats.device_peak.gpu,
                stats.resident_gpu_bytes + stats.retained_tail_gpu_bytes,
            );
            let baseline = if native {
                &mut native_baseline
            } else {
                &mut baseline
            };
            if enabled {
                assert_eq!(
                    fixture.info(0).image.unwrap().format,
                    wgpu::TextureFormat::Astc {
                        block: wgpu::AstcBlock::B6x6,
                        channel: wgpu::AstcChannel::UnormSrgb,
                    }
                );
            }
            if let Some(previous) = baseline {
                assert_eq!(&evidence, previous);
            } else {
                assert!(!evidence.0.is_empty());
                assert!(evidence.0.iter().all(|&(_, _, part)| part >= 2));
                *baseline = Some(evidence);
            }
        } else {
            assert!(mips.is_empty());
            assert_eq!(stats.fresh_mip_bytes, 0);
            assert_eq!(stats.staged_bytes, 0);
            assert_eq!(cold.submissions, 0);
        }

        // Retirement can leave a cold retry wake pending after the hub's
        // job and delivery counts reach zero.
        fence_worker(&fixture.hub);
        let setup_wakes = fixture.wakes.load(Ordering::Relaxed);
        fixture.scene.set_camera(camera(0.01, 16.0));
        let frame = fixture.encode();
        // Discarding this command buffer is intentional. CPU coverage can use the
        // exact lists, but dropping this receipt must not count as GPU sampling.
        drop(
            fixture
                .renderer
                .take_stream_receipt(&fixture.scene)
                .unwrap(),
        );
        drop(frame);
        fixture.uploads.discard();
        // Encoding can post one wake for the new CPU coverage sweep.
        // Finish that notification before timing the warm service calls.
        fence_worker(&fixture.hub);
        let setup_posts = fixture.wakes.load(Ordering::Relaxed) - setup_wakes;
        assert!(setup_posts <= 1);
        println!("placement setup {name} posts={setup_posts}");
        let mut warm = Drain::new(&fixture);
        warm.settle(&mut fixture);
        let (mips, warm_stats) = warm.finish(&fixture, &format!("{name}-warm"));
        assert!(mips.is_empty());
        assert_eq!(warm_stats.submitted_bytes, stats.submitted_bytes);
        assert_eq!(warm.submissions, 0);
        assert_eq!(
            warm.calls.len(),
            (count + plain).div_ceil(budget as usize) + 2
        );
        assert_eq!((warm.allocations, warm.allocated), (0, 0));
        std::thread::sleep(Duration::from_millis(10));
        for _ in 0..4 {
            let report = fixture
                .renderer
                .service_streaming(&fixture.scene, 8, CEILING);
            assert!(!report.more && !report.changed);
        }
        // Keep this fence outside the service timings and count any warm
        // wake even if the worker dispatches it after the last service call.
        fence_worker(&fixture.hub);
        assert_eq!(fixture.wakes.load(Ordering::Relaxed), warm.wakes);
        assert_eq!(fixture.reads.snapshot().len(), warm.reads_before);
    }
}

fn discard_encoding(fixture: &mut Fixture) {
    let frame = fixture.encode();
    drop(
        fixture
            .renderer
            .take_stream_receipt(&fixture.scene)
            .unwrap(),
    );
    drop(frame);
    fixture.uploads.discard();
}

#[test]
fn a_late_near_placement_refines_and_a_restarted_far_view_keeps_it_until_exact() {
    let Some(context) = context(wgpu::Features::empty()) else {
        return;
    };
    let mut fixture = Fixture::with_view_budget(context, 1);
    let node = placement_case(&mut fixture, 1_000, Mat4::IDENTITY);
    fixture.draw_without_stream_receipt();
    Drain::new(&fixture).settle(&mut fixture);
    assert_eq!(fixture.info(0).image.unwrap().source_base, 2);

    assert!(fixture.renderer.clear_cooked_view(0));
    let far = vec![InstanceTransform::new(Mat4::IDENTITY); 1_000];
    let mut near = far.clone();
    near[999] = InstanceTransform::new(Mat4::from_scale(Vec3::splat(512.0)));
    fixture.scene.set_node_instances(node, Some(near)).unwrap();
    discard_encoding(&mut fixture);
    let mut closer = Drain::new(&fixture);
    for _ in 0..999 {
        assert!(closer.service(&mut fixture));
        assert_eq!(fixture.info(0).requested_base, Some(6));
    }
    assert!(closer.service(&mut fixture));
    assert_eq!(fixture.info(0).requested_base, Some(0));
    assert_eq!(fixture.info(0).image.unwrap().source_base, 2);
    closer.settle(&mut fixture);
    let (additional, _) = closer.finish(&fixture, "late-near1000");
    assert!(additional.iter().any(|&(_, _, part)| part == 0));
    assert_eq!(fixture.info(0).image.unwrap().source_base, 0);

    fixture.scene.set_node_instances(node, Some(far)).unwrap();
    let stale = fixture
        .renderer
        .service_streaming(&fixture.scene, 8, CEILING);
    assert!(
        !stale.more,
        "the old list cannot advance after a scene change"
    );
    assert_eq!(fixture.info(0).requested_base, Some(0));
    discard_encoding(&mut fixture);
    let mut returning = Drain::new(&fixture);
    for _ in 0..999 {
        assert!(returning.service(&mut fixture));
        assert_eq!(fixture.info(0).requested_base, Some(0));
    }
    assert!(returning.service(&mut fixture));
    assert_eq!(fixture.info(0).requested_base, Some(6));
    returning.settle(&mut fixture);
    let (additional, _) = returning.finish(&fixture, "return-far1000");
    assert!(additional.is_empty());
    assert_eq!(fixture.info(0).image.unwrap().source_base, 2);
}

#[test]
fn multiple_slots_and_camera_only_restarts_preserve_fair_probes_without_ageing_siblings() {
    let Some(context) = context(wgpu::Features::empty()) else {
        return;
    };
    let mut fixture = Fixture::with_view_budget(context, 1);
    let node = placement_case(&mut fixture, 9, Mat4::IDENTITY);
    let mut repeats = vec![InstanceTransform::new(Mat4::IDENTITY); 9];
    repeats[8] = InstanceTransform::new(Mat4::from_scale(Vec3::splat(512.0)));
    fixture
        .scene
        .set_node_instances(node, Some(repeats))
        .unwrap();

    // Re-encode after each call. No sweep ever drains, but the probe lap rotates.
    for index in 0..9 {
        fixture.scene.set_camera(camera(index as f32 * 0.01, 16.0));
        discard_encoding(&mut fixture);
        let report = fixture
            .renderer
            .service_streaming(&fixture.scene, 8, CEILING);
        assert!(report.more);
        assert_eq!(
            fixture.info(0).requested_base,
            Some(if index == 8 { 0 } else { 6 })
        );
    }
    let original = fixture.info(0).requested_base;
    fixture.renderer.set_cooked_view(1).unwrap();
    fixture
        .target
        .resize(fixture.context.device(), 64, 64)
        .unwrap();
    fixture.scene.set_node_visible(node, false).unwrap();
    discard_encoding(&mut fixture);
    let mut drain = Drain::new(&fixture);
    for _ in 0..32 {
        drain.service(&mut fixture);
        assert_eq!(fixture.info(0).requested_base, original);
    }
    // New recordings age the previous view. CPU-only confirmations above do not.
    for _ in 0..9 {
        discard_encoding(&mut fixture);
        drain.service(&mut fixture);
    }
    assert!(fixture.info(0).requested_base.is_none());
    assert!(
        !fixture.renderer.clear_cooked_view(0),
        "the renderer cursor expires with its demand"
    );
    fixture.renderer.set_cooked_view(0).unwrap();
    fixture.scene.set_node_visible(node, true).unwrap();
    discard_encoding(&mut fixture);
    assert!(drain.service(&mut fixture));
    assert_eq!(fixture.info(0).requested_base, Some(5));
}
