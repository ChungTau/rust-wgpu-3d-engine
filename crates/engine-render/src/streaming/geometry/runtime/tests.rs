#![cfg(test)]

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

use engine_core::math::Mat4;
use engine_core::{ModelData, ModelPrimitive, primitives};

use super::super::proof_tests::{ASSET, compile};
use super::super::{CompiledGeometry, GeometryCompiler, GeometryLimits};
use super::*;
use crate::streaming::codec::TextureCapabilities;
use crate::streaming::manifest::AssetManifest;
use crate::streaming::session::{
    CompletionSource, ExecutionLane, FrameUses, Phase, Retirement, SessionLimits,
};
use crate::streaming::texture::TextureRuntime;
use crate::streaming::{
    DrainReport, MemorySource, Pack, PackLimits, PackWriter, SourceId, SourceStatus, StreamHub,
    StreamLimits,
};

const SOURCE: SourceId = SourceId {
    namespace: 231,
    version: 3,
};
const GENERATION: u64 = 1;
const CEILING: u64 = 16 << 10;
const TIMEOUT: Duration = Duration::from_secs(5);
const PACK_LIMITS: PackLimits = PackLimits {
    max_entries: 64,
    max_dependencies: 0,
    max_directory_bytes: 4096,
    max_page_bytes: CEILING,
    max_decoded_bytes: 64 << 10,
    max_dependency_depth: 1,
};

struct TestPack(PathBuf);

impl Drop for TestPack {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn pack_file(geometry: &CompiledGeometry) -> TestPack {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = TestPack(std::env::temp_dir().join(format!(
        "w3d-r8-runtime-{}-{}.pack",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed),
    )));
    let mut writer = PackWriter::new(PACK_LIMITS);
    let manifest = AssetManifest {
        key: ASSET,
        geometry: Some(geometry.reference()),
        materials: Vec::new(),
        textures: Vec::new(),
    }
    .encode_page(GeometryLimits::default().manifest)
    .unwrap();
    manifest.push_to(&mut writer).unwrap();
    geometry.append_to(&mut writer).unwrap();
    writer.finish(&path.0).unwrap();
    path
}

fn packed(geometry: &CompiledGeometry, damaged: Option<u32>) -> Arc<[u8]> {
    let path = pack_file(geometry);
    let mut bytes: Arc<[u8]> = std::fs::read(&path.0).unwrap().into();
    if let Some(part) = damaged {
        let pack = Pack::open(
            Arc::new(MemorySource::new(SOURCE, bytes.clone())),
            PACK_LIMITS,
        )
        .unwrap();
        let entry = pack.entry(super::super::key(ASSET, part)).unwrap();
        Arc::make_mut(&mut bytes)[entry.offset as usize] ^= 1;
    }
    bytes
}

fn multiple_roots() -> CompiledGeometry {
    roots(2)
}

fn roots(count: u32) -> CompiledGeometry {
    let model = ModelData {
        primitives: (0..count)
            .map(|_| ModelPrimitive {
                mesh: Arc::new(primitives::triangle()),
                material: None,
                transform: Mat4::IDENTITY,
                name: None,
            })
            .collect(),
        ..ModelData::default()
    };
    GeometryCompiler::compile(ASSET, &model, &[], GeometryLimits::default()).unwrap()
}

fn desktop_gpu() -> Option<crate::GpuContext> {
    let mut config = crate::GpuConfig::default();
    if cfg!(target_os = "macos") {
        config.backends = wgpu::Backends::METAL;
    }
    match crate::GpuContext::new_headless(&config) {
        Ok(gpu) => Some(gpu),
        Err(error @ (crate::GpuError::NoAdapter(_) | crate::GpuError::RequestDevice(_)))
            if std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") =>
        {
            eprintln!("SKIPPED (no GPU adapter): {error}");
            None
        }
        Err(error) => panic!("GPU test context creation failed: {error}"),
    }
}

struct Rig {
    gpu: crate::GpuContext,
    hub: StreamHub,
    wake: Receiver<()>,
    session: StreamSession,
    retirement: Retirement,
    scene: Scene,
    _textures: TextureRuntime,
    instance: CookedInstance,
    geometry: GeometryRuntime,
    device: Budget,
    global: Budget,
}

impl Rig {
    fn new(bytes: Arc<[u8]>, device_gpu: u64, uses: usize) -> Option<Self> {
        Self::with_source(
            Arc::new(MemorySource::new(SOURCE, bytes)),
            device_gpu,
            uses,
            GeometryScheduling::Standard,
            StreamLimits::default().max_deliveries_per_consumer,
        )
    }

    fn with_source(
        source: Arc<dyn crate::streaming::Source>,
        device_gpu: u64,
        uses: usize,
        scheduling: GeometryScheduling,
        delivery_cap: u32,
    ) -> Option<Self> {
        let gpu = desktop_gpu()?;
        let cap = Cost {
            cpu: 16 << 20,
            gpu: 16 << 10,
            staging: 16 << 10,
            slots: 64,
        };
        let global = Budget::new(cap);
        let device = Budget::new(Cost {
            gpu: device_gpu,
            ..cap
        });
        let hub = StreamHub::new(
            global.clone(),
            StreamLimits {
                max_cached_pages: 0,
                max_deliveries_per_consumer: delivery_cap,
                max_root_bytes: CEILING,
                max_page_bytes: CEILING,
                ..StreamLimits::default()
            },
        )
        .unwrap();
        let (sender, wake) = mpsc::channel();
        let consumer = hub
            .subscribe(Arc::new(move || {
                let _ = sender.send(());
            }))
            .unwrap();
        let mut session = StreamSession::new(
            consumer,
            device.clone(),
            SessionLimits {
                max_uses: uses,
                ..SessionLimits::default()
            },
        )
        .unwrap();
        session.set_geometry_scheduling(scheduling).unwrap();
        let retirement = session.attach_host().unwrap();
        session.activate_device(GENERATION).unwrap();
        hub.open(source, PACK_LIMITS).unwrap();
        let policy = TextureLimits {
            max_view_samples: 4,
            ..TextureLimits::default()
        };
        let caps = TextureCapabilities::query(gpu.adapter(), gpu.device(), wgpu::Features::empty());
        let mut textures = TextureRuntime::new(
            session.owner(),
            GENERATION,
            (global.clone(), device.clone()),
            caps,
            policy.clone(),
            CEILING,
        )
        .unwrap();
        let mut scene = Scene::new();
        let consumer = session.texture_consumer();
        let deadline = Instant::now() + TIMEOUT;
        loop {
            let _: DrainReport = consumer.drain_mixed(1, 0, |_| {});
            if matches!(consumer.source_status(SOURCE), Some(SourceStatus::Ready)) {
                break;
            }
            wake.recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .unwrap();
        }
        let ticket = textures
            .request_cooked(consumer, &scene, SOURCE, ASSET)
            .unwrap();
        let asset = loop {
            let report = session.service_with_pages(1, CEILING, &mut textures);
            if let Some(asset) = textures.take_cooked(ticket).unwrap() {
                break asset;
            }
            if !report.more {
                wake.recv_timeout(deadline.saturating_duration_since(Instant::now()))
                    .unwrap();
            }
        };
        let instance = scene.add_cooked(&asset).unwrap();
        let mut geometry =
            GeometryRuntime::new(&session, &policy, CEILING, textures.retained_budget()).unwrap();
        geometry.set_buffer_limits(gpu.device().limits().max_buffer_size, 0);
        Some(Self {
            gpu,
            hub,
            wake,
            session,
            retirement,
            scene,
            _textures: textures,
            instance,
            geometry,
            device,
            global,
        })
    }

    fn bind(&mut self) -> Result<(), CookedError> {
        self.geometry
            .bind(&self.session, &self.scene, &self.instance)
    }

    fn mesh(&self, mesh: usize) -> MeshHandle {
        self.scene.resolve(self.instance.meshes()[mesh]).unwrap()
    }

    fn info(&self) -> GeometryInfo {
        self.geometry.info(self.mesh(0)).unwrap()
    }

    fn until(&mut self, condition: impl Fn(&Self) -> bool) {
        let deadline = Instant::now() + TIMEOUT;
        while !condition(self) {
            let report = self
                .session
                .service_with_pages(1, CEILING, &mut self.geometry);
            if !report.more && !condition(self) {
                self.wake
                    .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                    .unwrap_or_else(|error| {
                        panic!(
                            "geometry service stalled ({error}): {:?}",
                            self.geometry.stats()
                        )
                    });
            }
            assert!(Instant::now() < deadline, "geometry service kept spinning");
        }
    }

    fn next_upload(&mut self) -> FrameUses {
        self.until(|rig| rig.geometry.ready().next().is_some());
        let intent = self.geometry.ready().next().unwrap().clone();
        let mut frame = self.session.begin_frame(GENERATION).unwrap();
        let pass = frame
            .add_pass(Phase::Upload, ExecutionLane::WGPU, &[])
            .unwrap();
        self.stage_into(&mut frame, pass, intent);
        frame
    }

    fn stage_into(
        &mut self,
        frame: &mut FrameUses,
        pass: crate::streaming::session::PassId,
        intent: Arc<GeometryIntent>,
    ) {
        let pending = self
            .session
            .prepare_geometry(intent.clone())
            .unwrap()
            .unwrap();
        let (data, cpu) = self
            .geometry
            .take_upload(&intent, pending.proposal_witness())
            .unwrap();
        assert!(self.geometry.proposal_current(&intent));
        let buffer = self.gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("R8 runtime test page"),
            size: intent.bytes(),
            usage: wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::INDEX
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        buffer
            .slice(..)
            .get_mapped_range_mut()
            .unwrap()
            .copy_from_slice(&data);
        buffer.unmap();
        frame.stage_geometry(pass, pending, buffer).unwrap();
        drop(data);
        drop(cpu);
    }

    fn submit(&mut self, frame: FrameUses, publish: bool) -> FrameId {
        let mut receipt = frame.seal().unwrap();
        let frame = receipt.id();
        receipt.mark_flushed().unwrap();
        self.gpu.queue().submit([]);
        self.gpu
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let completion = frame.completion(CompletionSource::WGPU, 1);
        let mut submitted = receipt.mark_submitted(&[completion]).unwrap();
        assert!(self.retirement.complete(completion));
        if publish {
            let owner = self.session.owner();
            let clock = self.session.tick_use_clock();
            let candidates = submitted.take_geometry(owner).unwrap();
            let expected = candidates.len();
            let cut = submitted.take_geometry_cut(owner).unwrap();
            let mut first_draw = false;
            submitted
                .visit_geometry_draws(owner, |intent, allocation, color| {
                    first_draw |= self.geometry.mark_draw(intent, allocation, color, clock);
                })
                .unwrap();
            if let Some(epoch) = cut {
                self.geometry.confirm_cut(frame, epoch);
            }
            assert_eq!(
                self.geometry
                    .publish_batch(candidates, clock, &self.session, first_draw),
                expected
            );
        }
        frame
    }

    fn upload(&mut self) {
        let frame = self.next_upload();
        self.submit(frame, true);
    }

    fn observe(&mut self, view: u32, color: bool, placements: u32, last_bias: f32) {
        let mesh = self.mesh(0);
        let node = self.scene.resolve(self.instance.nodes()[0]).unwrap();
        let mut placement = 0;
        let mut restart = true;
        loop {
            self.geometry.begin_view(view, restart).unwrap();
            restart = false;
            while placement < placements {
                let complete = self.geometry.observe(GeometrySample {
                    view,
                    mesh,
                    node,
                    instance: placement,
                    placement: None,
                    population_revision: None,
                    model: Mat4::IDENTITY,
                    view_matrix: Mat4::IDENTITY,
                    projection: Mat4::IDENTITY,
                    extent: [480, 640],
                    perspective: false,
                    near: 0.1,
                    bias: if placement + 1 == placements {
                        last_bias
                    } else {
                        0.0
                    },
                    color,
                });
                if !complete {
                    break;
                }
                placement += 1;
            }
            self.geometry
                .finish_view(&self.session, view, placement == placements);
            if placement == placements {
                break;
            }
        }
    }

    fn draw(&mut self, color: bool, publish: bool) -> FrameId {
        let snapshot = self.geometry.cut_snapshot();
        let mut frame = self.session.begin_frame(GENERATION).unwrap();
        let pass = frame
            .add_pass(
                if color { Phase::Draw } else { Phase::Depth },
                ExecutionLane::WGPU,
                &[],
            )
            .unwrap();
        for part in snapshot.pages(self.mesh(0)).unwrap() {
            let last = part.meshlets.last().unwrap();
            frame
                .record_geometry(
                    pass,
                    &part.candidate,
                    0..last.first_vertex + last.vertex_count,
                    0..last.first_index + last.index_count,
                    color,
                )
                .unwrap();
        }
        frame.record_geometry_cut(snapshot.epoch()).unwrap();
        self.submit(frame, publish)
    }

    fn prior_wakes(&self) -> usize {
        // No service is invoked here. These are notifications already queued
        // from completed setup, deliveries, submissions and cancellations.
        let count = self.wake.try_iter().take(32).count();
        assert!(count < 32, "unexpected queued callback burst");
        count
    }

    fn quiet(&mut self) {
        self.quiet_with_ready(0);
    }

    fn quiet_with_ready(&mut self, ready: usize) {
        let requests = self.geometry.stats().requested_pages;
        // The scheduler can have claimed an edge notification before a cancellation
        // or delivery. A finite tail is fine as long as it cannot generate work.
        for _ in 0..8 {
            let report = self
                .session
                .service_with_pages(1, CEILING, &mut self.geometry);
            assert!(!report.more, "settled service has runnable work");
            assert_eq!(report.count, 0);
            assert_eq!(self.geometry.stats().requested_pages, requests);
            assert_eq!(self.geometry.ready().count(), ready);
            match self.wake.recv_timeout(Duration::from_millis(40)) {
                Ok(()) => continue,
                Err(mpsc::RecvTimeoutError::Timeout) => return,
                Err(mpsc::RecvTimeoutError::Disconnected) => panic!("service wake disconnected"),
            }
        }
        panic!("settled service kept waking");
    }
}

#[test]
fn roots_publish_as_one_install_and_frozen_cut_owns_physical_pages() {
    let Some(mut rig) = Rig::new(packed(&multiple_roots(), None), 4096, 32) else {
        return;
    };
    rig.bind().unwrap();
    rig.upload();
    assert!(rig.geometry.cut().is_empty());
    assert_eq!(rig.info().state, GeometryState::PendingRoots);
    rig.upload();
    assert_eq!(rig.geometry.cut().pages(rig.mesh(0)).unwrap().len(), 1);
    assert_eq!(rig.geometry.cut().pages(rig.mesh(1)).unwrap().len(), 1);
    let snapshot = rig.geometry.cut_snapshot();
    assert_eq!(rig.device.used().gpu, rig.geometry.logical_bytes());
    let held_gpu = rig.device.used().gpu;
    let cpu = rig.global.used().cpu;
    assert!(rig.geometry.unbind(&rig.session, &rig.scene, &rig.instance));
    assert!(snapshot.pages(rig.mesh(0)).is_none());
    assert!(rig.geometry.cut().is_empty());
    assert_eq!(rig.device.used().gpu, held_gpu);
    assert!(rig.global.used().cpu < cpu);
    let held_cpu = rig.global.used().cpu;
    drop(snapshot);
    assert!(rig.global.used().cpu < held_cpu);
    assert_eq!(rig.device.used().gpu, 0);
    rig.quiet();
}

#[test]
fn cluster_frontier_uses_packed_revision_and_only_current_cold_children() {
    let Some(mut rig) = Rig::new(packed(&compile(), None), 4096, 32) else {
        return;
    };
    rig.bind().unwrap();
    rig.upload();
    let mesh = rig.mesh(0);
    let scene_revision = rig
        .scene
        .meshes
        .get(mesh.index(), mesh.generation())
        .unwrap()
        .revision;
    assert_ne!(scene_revision, ASSET.revision);
    let cut = rig.geometry.cut_snapshot();
    let page = &cut.pages(mesh).unwrap()[0];
    let slabs = page.draw_range(48).unwrap();
    assert_eq!(slabs.vertex_bytes, 0..u64::from(slabs.vertex_count) * 48);
    assert_eq!(slabs.index_bytes.start, slabs.vertex_bytes.end);
    assert_eq!(
        slabs.index_bytes.end - slabs.index_bytes.start,
        u64::from(slabs.index_count) * 4
    );
    assert!(matches!(
        page.draw_range(32),
        Err(SessionError::InvalidResource)
    ));

    let requested = rig.geometry.stats().requested_pages;
    let mut hints = Vec::new();
    rig.geometry
        .visit_frontier(mesh, cut.epoch(), page.node, &mut |hint| {
            hints.push(hint);
            true
        })
        .unwrap();
    assert_eq!(hints.len(), 2);
    assert!(
        hints
            .iter()
            .all(|hint| hint.revision == ASSET.revision && hint.key.key.revision == ASSET.revision)
    );
    assert_eq!(
        hints
            .iter()
            .map(|hint| hint.key.key.part)
            .collect::<Vec<_>>(),
        [2, 3]
    );
    assert_eq!(rig.geometry.stats().requested_pages, requested);
    let mut allowance = 0;
    assert!(matches!(
        rig.geometry.visit_frontier_bounded(
            mesh,
            cut.epoch(),
            page.node,
            &mut allowance,
            &mut |_| panic!("zero allowance emitted a part")
        ),
        Err(SessionError::Capacity)
    ));
    assert!(rig.geometry.unbind(&rig.session, &rig.scene, &rig.instance));
    assert!(matches!(
        page.draw_range(48),
        Err(SessionError::StaleTarget)
    ));
    assert!(matches!(
        rig.geometry
            .visit_frontier(mesh, cut.epoch(), page.node, &mut |_| true),
        Err(SessionError::StaleTarget)
    ));
}

#[test]
fn incomplete_and_corrupt_siblings_keep_the_parent_and_release_partial_residency() {
    let Some(mut rig) = Rig::new(packed(&compile(), Some(3)), 4096, 32) else {
        return;
    };
    // Force one-page admission to publish the valid sibling before the damaged one.
    rig.geometry.window_limit = 1;
    rig.bind().unwrap();
    rig.upload();
    let epoch = rig.info().cut_epoch;
    rig.observe(1, true, 1, 1.0);
    rig.quiet(); // Demand requires evidence of actual submitted use of the parent.
    assert!(rig.geometry.needs_paint());
    rig.draw(true, false);
    assert!(rig.geometry.needs_paint()); // Dropped submission proof cannot acknowledge the epoch.
    rig.draw(true, true);
    rig.upload(); // First sibling is valid, but cannot replace the parent.
    assert_eq!(rig.info().cut_epoch, epoch);
    assert_eq!(rig.info().active_pages, 1);
    rig.until(|rig| rig.info().fallback == Some(GeometryFailure::Checksum));
    assert_eq!(rig.info().cut_epoch, epoch);
    assert_eq!(rig.info().active_pages, 1);
    assert_eq!(rig.info().resident_pages, 1);
    assert_eq!(rig.geometry.stats().requested_pages, 3);
    assert_eq!(rig.geometry.stats().failed_groups, 1);
    assert!(!rig.geometry.needs_paint());
    rig.quiet();
}

#[test]
fn a_single_page_fits_but_complete_refinement_respects_tail_and_receipt_obligations() {
    let Some(mut rig) = Rig::new(packed(&compile(), None), 1024, 32) else {
        return;
    };
    rig.bind().unwrap();
    rig.upload();
    let root = rig.geometry.logical_bytes();
    let install = &rig.geometry.installs[0];
    let index = install.asset.geometry_index().unwrap();
    let left = pages::page_bytes(&index.pages()[1]);
    let right = pages::page_bytes(&index.pages()[2]);
    let obligation = Cost {
        gpu: 1024 - root - left.max(right),
        slots: 1,
        ..Cost::default()
    };
    rig.geometry
        .set_shared_obligations((obligation, obligation), Cost::default());
    rig.geometry.check_shared_roots(&rig.session).unwrap();
    rig.observe(1, true, 1, 1.0);
    rig.draw(true, true);
    rig.until(|rig| rig.info().fallback == Some(GeometryFailure::GroupBudget));
    assert_eq!(rig.geometry.stats().requested_pages, 1);
    assert_eq!(rig.info().active_pages, 1);
    rig.quiet();

    let mut receipt = Rig::new(packed(&compile(), None), 4096, 3).unwrap();
    receipt.bind().unwrap();
    receipt.upload();
    receipt.observe(1, true, 1, 1.0);
    receipt.draw(true, true);
    receipt.until(|rig| rig.info().fallback == Some(GeometryFailure::ReceiptCapacity));
    assert_eq!(receipt.geometry.stats().requested_pages, 1);
    receipt.quiet();
}

#[test]
fn view_work_resumes_with_one_outlier_and_cancel_retry_trim_keep_complete_cuts() {
    let Some(mut rig) = Rig::new(packed(&compile(), None), 4096, 32) else {
        return;
    };
    rig.bind().unwrap();
    rig.upload();
    rig.draw(false, true);
    for (view, count) in [(1, 9), (2, 1000), (3, 10_000)] {
        let visits = rig.geometry.stats().placement_node_visits;
        rig.observe(view, false, count, 0.0);
        assert_eq!(
            rig.geometry.stats().placement_node_visits - visits,
            u64::from(count) * 3
        );
    }
    let prior = rig.prior_wakes();
    eprintln!("view lifecycle settled check after draining {prior} earlier callbacks");
    rig.quiet();
    let mesh = rig.mesh(0);
    let node = rig.scene.resolve(rig.instance.nodes()[0]).unwrap();
    let shadow = GeometrySample {
        view: 3,
        mesh,
        node,
        instance: 0,
        placement: None,
        population_revision: None,
        model: Mat4::IDENTITY,
        view_matrix: Mat4::IDENTITY,
        projection: Mat4::IDENTITY,
        extent: [480, 640],
        perspective: false,
        near: 0.1,
        bias: 1.0,
        color: false,
    };
    rig.geometry.begin_view(3, true).unwrap();
    assert!(rig.geometry.spend_view_scan(3));
    assert!(rig.geometry.observe(shadow));
    assert!(!rig.geometry.spend_view_scan(3));
    rig.geometry.begin_view(3, false).unwrap();
    assert!(rig.geometry.observe(GeometrySample {
        bias: 0.0,
        color: true,
        ..shadow
    }));
    rig.geometry.finish_view(&rig.session, 3, true);
    let abandoned = rig.next_upload();
    drop(abandoned);
    rig.upload();
    assert_eq!(rig.geometry.stats().retried_pages, 1);
    assert!(rig.geometry.stats().retried_request_bytes > 0);
    assert_eq!(rig.info().active_pages, 1);
    let stale = rig.next_upload();
    rig.geometry.clear_view(&rig.session, 3);
    let mut receipt = stale.seal().unwrap();
    assert!(matches!(
        receipt.mark_flushed(),
        Err(SessionError::StaleTarget)
    ));
    drop(receipt);
    assert_eq!(rig.info().resident_pages, 1);
    rig.observe(3, false, 1, 1.0);
    rig.upload();
    rig.upload();
    assert_eq!(rig.info().active_pages, 2);
    let epoch = rig.info().cut_epoch;
    rig.geometry.begin_view(3, true).unwrap();
    rig.session
        .service_with_pages(1, CEILING, &mut rig.geometry);
    assert_eq!(rig.info().cut_epoch, epoch);
    assert_eq!(rig.info().active_pages, 2);
    rig.geometry.finish_view(&rig.session, 3, false);
    let mesh = rig.mesh(0);
    assert!(
        rig.geometry
            .limit_receipt(
                &rig.session,
                epoch,
                std::iter::once(mesh),
                ReceiptFallback::RootsOnly
            )
            .unwrap()
    );
    assert_eq!(rig.info().active_pages, 1);
    assert!(
        !rig.geometry
            .limit_receipt(
                &rig.session,
                epoch,
                std::iter::once(mesh),
                ReceiptFallback::Suppress
            )
            .unwrap()
    );
    assert!(rig.geometry.reset_receipt_limits(&rig.session).unwrap());
    assert_eq!(rig.info().active_pages, 2);
    let (_, victim) = rig.geometry.oldest_idle(&rig.session).unwrap();
    assert!(rig.geometry.trim_one(&rig.session, victim));
    assert_eq!(rig.info().active_pages, 1);
    let prior = rig.prior_wakes();
    eprintln!("view lifecycle settled check after draining {prior} earlier callbacks");
    rig.quiet();
}

#[test]
fn diagnostic_revision_tracks_visible_projection_and_selection_without_draw_counts() {
    let Some(mut rig) = Rig::new(packed(&compile(), None), 4096, 32) else {
        return;
    };
    rig.bind().unwrap();
    rig.upload();
    rig.draw(true, true);
    rig.observe(0, true, 1, 0.001);
    let first = rig.info();
    let revision = rig.geometry.info_revision();
    assert!(first.projected_error_px > 0.0);

    rig.draw(true, true);
    rig.observe(0, true, 1, 0.001);
    assert_eq!(rig.geometry.info_revision(), revision);
    assert_eq!(rig.info(), first);

    rig.observe(0, true, 1, 0.002);
    assert!(rig.geometry.info_revision() > revision);
    let next = rig.info();
    assert_eq!(next.cut_epoch, first.cut_epoch);
    assert!(next.projected_error_px > first.projected_error_px);

    let revision = rig.geometry.info_revision();
    rig.observe(0, true, 1, 1.0);
    rig.upload();
    rig.upload();
    assert!(rig.geometry.info_revision() > revision);
    assert!(rig.info().cut_epoch > next.cut_epoch);
}

#[test]
fn source_close_mesh_replacement_and_device_loss_revoke_stale_publication() {
    let Some(mut rig) = Rig::new(packed(&multiple_roots(), None), 4096, 32) else {
        return;
    };
    rig.bind().unwrap();
    rig.upload();
    let pending = rig.next_upload();
    let replaced = rig.mesh(1);
    let revision = rig.geometry.info_revision();
    rig.scene
        .replace_mesh(replaced, primitives::triangle())
        .unwrap();
    assert!(rig.geometry.validate(&rig.session, &rig.scene));
    let mut receipt = pending.seal().unwrap();
    assert!(matches!(
        receipt.mark_flushed(),
        Err(SessionError::StaleTarget)
    ));
    drop(receipt);
    assert!(rig.geometry.info_revision() > revision);
    assert!(rig.geometry.info(replaced).is_none());
    assert!(rig.geometry.cut().pages(replaced).is_none());
    assert!(rig.geometry.cut().pages(rig.mesh(0)).is_some());
    let snapshot = rig.geometry.cut_snapshot();
    let revision = rig.geometry.info_revision();
    rig.hub.close();
    assert!(rig.geometry.validate(&rig.session, &rig.scene));
    assert_eq!(rig.info().state, GeometryState::Failed);
    assert_eq!(rig.info().fallback, Some(GeometryFailure::SourceClosed));
    assert_eq!(rig.geometry.stats().failed_groups, 1);
    assert!(rig.geometry.info_revision() > revision);
    assert!(!rig.geometry.validate(&rig.session, &rig.scene));
    assert!(snapshot.is_empty());
    assert!(rig.geometry.cut().is_empty());
    assert!(rig.bind().is_err());
    drop(snapshot);
    assert_eq!(rig.device.used().gpu, 0);

    let mut loss = Rig::new(packed(&compile(), None), 4096, 32).unwrap();
    loss.bind().unwrap();
    let pending = loss.next_upload();
    loss.session.activate_device(GENERATION + 1).unwrap();
    assert!(loss.geometry.validate(&loss.session, &loss.scene));
    drop(pending);
    loss.retirement.retire_device(GENERATION);
    assert!(loss.geometry.cut().is_empty());
    assert_eq!(loss.device.used().gpu, 0);
}

#[test]
fn shared_root_pressure_releases_partial_pages_and_wakes_only_after_capacity() {
    let Some(mut rig) = Rig::new(packed(&multiple_roots(), None), 768, 32) else {
        return;
    };
    let roots = rig
        .scene
        .cooked_install(&rig.instance)
        .unwrap()
        .geometry_index()
        .unwrap()
        .pages()
        .iter()
        .map(pages::page_bytes)
        .collect::<Vec<_>>();
    let cap = rig.device.cap().gpu;
    let permanent = Cost {
        gpu: cap - roots[0],
        slots: 1,
        ..Cost::default()
    };
    rig.geometry
        .set_shared_obligations((permanent, permanent), Cost::default());
    assert!(matches!(
        rig.bind(),
        Err(CookedError::TooLarge("complete geometry roots"))
    ));
    rig.geometry
        .set_shared_obligations((Cost::default(), Cost::default()), Cost::default());
    rig.bind().unwrap();
    rig.upload();
    assert!(rig.geometry.cut().is_empty());
    assert!(rig.device.used().gpu > 0);
    let hold = rig
        .device
        .reserve(Cost {
            gpu: cap - roots[0].max(roots[1]),
            ..Cost::default()
        })
        .unwrap();
    let canceled = 1 + rig.geometry.window_depth() as u64;
    let grant = rig
        .session
        .service_with_pages(0, CEILING, &mut rig.geometry);
    assert_eq!(grant.count, 0);
    assert_eq!(rig.geometry.stats().published_pages, 1);
    assert_eq!(rig.geometry.stats().canceled_pages, 0);
    rig.session
        .service_with_pages(1, CEILING, &mut rig.geometry);
    assert_eq!(rig.geometry.stats().canceled_pages, canceled);
    assert_eq!(rig.device.used().gpu, hold.cost().gpu);
    assert!(rig.geometry.root_wait.is_some());
    rig.quiet();

    drop(hold);
    rig.wake
        .recv_timeout(TIMEOUT)
        .expect("root set capacity wake");
    rig.upload();
    assert!(rig.geometry.cut().is_empty());
    rig.upload();
    assert_eq!(rig.geometry.stats().published_pages, 3);
    assert_eq!(rig.geometry.cut().pages(rig.mesh(1)).unwrap().len(), 1);
    let paint = rig.session.begin_frame(GENERATION).unwrap();
    let cut = rig.geometry.cut().epoch();
    let frame = rig.submit(paint, true);
    rig.geometry.acknowledge_empty_paint(frame, cut);
    assert!(!rig.geometry.needs_paint());
    assert_eq!(rig.geometry.stats().cut_switches, 0);
    rig.quiet();
}

#[test]
fn canceling_a_pending_detail_request_keeps_the_parent_and_accounts_bytes_once() {
    let Some(mut rig) = Rig::new(packed(&compile(), None), 4096, 32) else {
        return;
    };
    rig.bind().unwrap();
    rig.upload();
    rig.draw(true, true);
    rig.observe(1, true, 1, 1.0);
    rig.until(|rig| rig.geometry.captures.iter().any(Option::is_some));
    let requests = rig.geometry.stats().requested_pages;
    rig.geometry.clear_view(&rig.session, 1);
    assert!(rig.geometry.captures.iter().all(Option::is_none));
    assert_eq!(rig.geometry.stats().canceled_pages, 1);
    assert!(rig.geometry.stats().canceled_request_bytes > 0);
    assert_eq!(rig.geometry.stats().requested_pages, requests);
    assert_eq!(rig.info().active_pages, 1);
    assert_eq!(rig.info().resident_pages, 1);
    rig.quiet();
}

fn flat_authored(split: bool) -> CompiledGeometry {
    use super::super::{AuthoredLevel, MeshSplits};
    use engine_core::mesh::StandardVertex;
    use engine_core::{Indices, MeshData};

    let input = |positions: &[[f32; 3]], indices| {
        let vertices = positions
            .iter()
            .enumerate()
            .map(|(id, &p)| {
                let color = if id == 3 {
                    [0.0, 1.0, 0.0, 0.75]
                } else {
                    [1.0; 4]
                };
                StandardVertex::new(p, [0.0, 0.0, 1.0], [p[0], p[1]], color)
            })
            .collect();
        ModelData {
            primitives: vec![ModelPrimitive {
                mesh: Arc::new(
                    MeshData::from_standard_vertices(vertices, Some(Indices::U32(indices)))
                        .unwrap(),
                ),
                material: None,
                transform: Mat4::IDENTITY,
                name: None,
            }],
            ..ModelData::default()
        }
    };
    let points = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.5, 0.5, 0.0],
    ];
    let coarse = input(&points[..3], vec![0, 1, 2]);
    let fine = if split {
        input(&points, vec![0, 1, 3, 1, 2, 3, 2, 0, 3])
    } else {
        coarse.clone()
    };
    let splits = [MeshSplits {
        mesh: 0,
        children: vec![if split { vec![0, 1, 2] } else { vec![0] }],
    }];
    GeometryCompiler::compile(
        ASSET,
        &fine,
        &[AuthoredLevel {
            model: &coarse,
            splits: &splits,
        }],
        GeometryLimits::default(),
    )
    .unwrap()
}

#[test]
fn flat_split_tracks_multiple_views_and_requires_submitted_shadow_use() {
    let Some(mut rig) = Rig::new(packed(&flat_authored(true), None), 4096, 32) else {
        return;
    };
    rig.bind().unwrap();
    rig.upload();
    let root = rig.info().cut_epoch;
    let index = rig.geometry.installs[0].asset.geometry_index().unwrap();
    assert!(index.nodes().iter().all(|node| node.error == 0.0));
    let unit = 320.0 * 2.0_f32.hypot(2.0);
    let (far, band) = (0.5 / unit, 1.5 / unit);

    rig.draw(true, true);
    rig.observe(1, true, 1, far);
    assert!((0.49..0.51).contains(&rig.info().projected_error_px));
    rig.quiet();
    rig.observe(2, false, 1, 1.0);
    rig.draw(false, false);
    rig.quiet(); // Color use and discarded shadow receipts cannot authorize shadow demand.
    rig.observe(2, false, 1, band);
    rig.draw(false, true);
    rig.quiet();
    assert_eq!(rig.info().cut_epoch, root);
    rig.observe(3, true, 1, 0.0);
    rig.observe(2, false, 1, 1.0);
    rig.upload();
    assert_eq!(rig.info().cut_epoch, root);
    rig.upload();
    assert_eq!(rig.info().triangles, 3);
    assert_eq!(rig.info().active_pages, 2);
    assert!(rig.info().cut_epoch > root);
    rig.draw(false, true);

    rig.observe(2, false, 1, band);
    assert_eq!(rig.info().triangles, 3);
    rig.observe(2, false, 1, far);
    assert_eq!(rig.info().triangles, 1);
    assert_eq!(rig.info().active_pages, 1);
    assert_eq!(rig.geometry.stats().requested_pages, 3);
    rig.quiet();
}

#[test]
fn flat_identity_levels_need_no_extra_reads_at_high_bias() {
    let Some(mut rig) = Rig::new(packed(&flat_authored(false), None), 4096, 32) else {
        return;
    };
    rig.bind().unwrap();
    rig.upload();
    rig.observe(1, true, 1, f32::MAX);
    rig.draw(true, true);
    assert_eq!(rig.info().active_pages, 1);
    assert_eq!(rig.info().projected_error_px, 0.0);
    assert_eq!(rig.geometry.stats().requested_pages, 1);
    rig.quiet();
}

#[test]
fn flat_split_corrupt_and_over_budget_groups_keep_the_parent() {
    for (damaged, gpu_budget, failure, requests) in [
        (Some(3), 4096, GeometryFailure::Checksum, 3),
        (None, 384, GeometryFailure::GroupBudget, 1),
    ] {
        let Some(mut rig) = Rig::new(packed(&flat_authored(true), damaged), gpu_budget, 32) else {
            return;
        };
        if damaged.is_some() {
            rig.geometry.window_limit = 1;
        }
        rig.bind().unwrap();
        rig.upload();
        rig.observe(1, true, 1, 1.0);
        rig.quiet();
        rig.draw(true, true);
        if damaged.is_some() {
            rig.upload();
        }
        rig.until(|rig| rig.info().fallback == Some(failure));
        assert_eq!(rig.info().triangles, 1);
        assert_eq!(rig.info().active_pages, 1);
        assert_eq!(rig.info().resident_pages, 1);
        assert_eq!(rig.geometry.stats().requested_pages, requests);
        rig.quiet();
    }
}

#[path = "throughput.rs"]
mod throughput;

#[path = "receipt_limits.rs"]
mod receipt_limits;
