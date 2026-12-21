//! Drive the public Engine host and observe receipt publication separately from I/O.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use engine_core::math::Vec3;
use engine_core::{Aabb, AmbientLight, Camera, Color, DirectionalLight, ImageData};
use engine_render::streaming::geometry::GeometryInfo;
use engine_render::streaming::manifest::AssetKey;
use engine_render::streaming::session::{GeometryScheduling, SessionLimits, StreamSession};
use engine_render::streaming::texture::{CookedInstance, TextureLimits};
use engine_render::streaming::{
    Budget, Cost, PackLimits, Source, SourceId, SourceStatus, StreamHub, StreamLimits,
};
use engine_render::{Engine, EngineConfig, FrameOutcome, GpuConfig, SkipReason, wgpu};

use crate::Result;
use crate::trace::ReadLog;

pub(crate) const WAIT: Duration = Duration::from_secs(20);
pub(crate) const CLEAR: Color = Color::new(0.025, 0.036, 0.055, 1.0);

pub(crate) struct Limits {
    pub(crate) cpu_bytes: u64,
    pub(crate) gpu_bytes: u64,
    pub(crate) upload_bytes: u64,
    pub(crate) slots: u32,
    pub(crate) uses: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            cpu_bytes: 128 << 20,
            gpu_bytes: 128 << 20,
            upload_bytes: 16 << 20,
            slots: 1024,
            uses: 512,
        }
    }
}

#[derive(Default)]
struct GeometryWrites {
    pages: u64,
    bytes: u64,
    published_pages: u64,
    published_bytes: u64,
}

pub(crate) struct Player {
    pub(crate) engine: Engine,
    pub(crate) instance: CookedInstance,
    pub(crate) started: Instant,
    pub(crate) bounds: Aabb,
    hub: StreamHub,
    observed: ReadLog,
    wakes: Arc<AtomicU64>,
    reads_reported: usize,
    source: SourceId,
    first_root_draw: bool,
    last_cut: Vec<(u64, u32)>,
    last_drawn_cut: u64,
    geometry_writes: GeometryWrites,
}

impl Player {
    pub(crate) fn open(
        backing: Arc<dyn Source>,
        observed: ReadLog,
        key: AssetKey,
        limits: &Limits,
        size: (u32, u32),
        features: wgpu::Features,
    ) -> Result<Self> {
        let mut engine = make_engine(size, features)?;
        illuminate(&mut engine);

        let budget = || {
            Budget::new(Cost {
                cpu: limits.cpu_bytes,
                gpu: limits.gpu_bytes,
                staging: limits.upload_bytes,
                slots: limits.slots,
            })
        };
        let mut stream_limits = StreamLimits::default();
        if let Some(cap) = std::env::var_os("W3D_GEOMETRY_DELIVERY_CAP") {
            stream_limits.max_deliveries_per_consumer = cap
                .to_str()
                .ok_or("W3D_GEOMETRY_DELIVERY_CAP must be a positive integer")?
                .parse()?;
        }
        let hub = StreamHub::new(budget(), stream_limits)?;
        let consumer_thread = std::thread::current();
        let wakes = Arc::new(AtomicU64::new(0));
        let count = wakes.clone();
        let consumer = hub.subscribe(Arc::new(move || {
            count.fetch_add(1, Ordering::Relaxed);
            consumer_thread.unpark();
        }))?;
        let mut receipt_limits = SessionLimits::default();
        receipt_limits.max_uses = limits.uses;
        let mut session = StreamSession::new(consumer, budget(), receipt_limits)?;
        session.set_geometry_slab_batching(
            std::env::var_os("W3D_GEOMETRY_SLABS").is_some_and(|value| value == "1"),
        )?;
        if std::env::var_os("W3D_GEOMETRY_SCHEDULING").is_some_and(|value| value == "dense-file") {
            session.set_geometry_scheduling(GeometryScheduling::DenseFile)?;
        }
        engine.attach_streaming(session)?;
        engine.set_cooked_ceiling(limits.upload_bytes)?;
        let mut cooked_limits = TextureLimits::default();
        cooked_limits.max_upload_bytes = limits.upload_bytes;
        engine.enable_cooked(cooked_limits)?;

        let started = Instant::now();
        let deadline = started + WAIT;
        let source = hub.open(backing, PackLimits::default())?;
        loop {
            match hub.source_status(source) {
                Some(SourceStatus::Ready) => break,
                Some(SourceStatus::Failed(error)) => return Err(error.into()),
                _ => std::thread::park_timeout(remaining(deadline, "source open")?),
            }
        }
        let ticket = engine.request_cooked(source, key)?;
        let instance = loop {
            remaining(deadline, "asset install")?;
            engine.service_streaming(8, limits.upload_bytes);
            if let Some(instance) = engine.install_cooked(ticket)? {
                break instance;
            }
            wait_until(&engine, deadline, "asset install")?;
        };
        let bounds = engine
            .scene()
            .nodes()
            .fold(Aabb::EMPTY, |bounds, (_, node)| {
                engine
                    .scene()
                    .mesh_info(node.mesh)
                    .map(|mesh| mesh.bounds.transformed(&node.transform))
                    .map_or(bounds, |next| bounds.union(&next))
            });
        if bounds.is_empty() || !bounds.min.is_finite() || !bounds.max.is_finite() {
            return Err("pack has no drawable finite geometry".into());
        }
        let adapter = engine.context().adapter_info();
        println!(
            "adapter\tname={}\tbackend={:?}",
            adapter.name, adapter.backend
        );
        println!(
            "install\tmeshes={}\tnodes={}\tns={}",
            instance.meshes().len(),
            instance.nodes().len(),
            started.elapsed().as_nanos()
        );
        let mut player = Self {
            engine,
            instance,
            started,
            bounds,
            hub,
            observed,
            wakes,
            source,
            reads_reported: 0,
            first_root_draw: false,
            last_cut: Vec::new(),
            last_drawn_cut: 0,
            geometry_writes: GeometryWrites::default(),
        };
        player.reads("install");
        Ok(player)
    }

    pub(crate) fn camera(&self, height: f32, center: Vec3) -> Camera {
        let depth = self.bounds.size().z.max(1.0);
        Camera::orthographic(height, depth * 0.01, depth * 4.0).looking_at(
            center + Vec3::Z * depth * 2.0,
            center,
            Vec3::Y,
        )
    }

    pub(crate) fn set_camera(&mut self, camera: Camera) {
        self.engine.scene_mut().set_camera(camera);
        self.engine.request_frame();
    }

    pub(crate) fn geometry(&self) -> Vec<GeometryInfo> {
        self.instance
            .meshes()
            .iter()
            .filter_map(|&mesh| self.engine.geometry_info(mesh))
            .collect()
    }

    pub(crate) fn tick(&mut self, phase: &str) -> Result<FrameOutcome> {
        let outcome = self.engine.render_frame(self.started.elapsed())?;
        if let FrameOutcome::Rendered(stats) = &outcome {
            println!(
                "frame\tphase={phase}\tframe={}\tns={}\tdraws={}\ttriangles={}\tdepth_draws={}\tdirectional_draws={}\tlocal_draws={}\tupload={}\tencode_ns={}\tsubmit_ns={}",
                self.engine.submissions(),
                self.started.elapsed().as_nanos(),
                stats.draw_calls,
                stats.triangles,
                stats.prepass_draw_calls,
                stats.shadow_draw_calls,
                stats.local_shadow_draw_calls,
                stats.upload_bytes,
                stats.encode_time.as_nanos(),
                stats.submit_time.as_nanos(),
            );
            if let Some(geometry) = self.engine.geometry_stats() {
                let last = std::mem::replace(
                    &mut self.geometry_writes,
                    GeometryWrites {
                        pages: geometry.submitted_pages,
                        bytes: geometry.submitted_bytes,
                        published_pages: geometry.published_pages,
                        published_bytes: geometry.published_bytes,
                    },
                );
                let submitted_pages = geometry.submitted_pages.saturating_sub(last.pages);
                let published_pages = geometry
                    .published_pages
                    .saturating_sub(last.published_pages);
                if submitted_pages != 0 || published_pages != 0 {
                    println!(
                        "geometry_submit\tphase={phase}\tframe={}\tsubmitted_pages={submitted_pages}\tsubmitted_bytes={}\tpublished_pages={published_pages}\tpublished_bytes={}",
                        self.engine.submissions(),
                        geometry.submitted_bytes.saturating_sub(last.bytes),
                        geometry
                            .published_bytes
                            .saturating_sub(last.published_bytes),
                    );
                }
                if geometry.cut_switches != self.last_drawn_cut {
                    self.last_drawn_cut = geometry.cut_switches;
                    println!(
                        "cut_drawn\tphase={phase}\tframe={}\tns={}\tswitch={}\ttriangles={}",
                        self.engine.submissions(),
                        self.started.elapsed().as_nanos(),
                        self.last_drawn_cut,
                        stats.triangles,
                    );
                }
            }
            let geometry = self.geometry();
            let cut = geometry
                .iter()
                .map(|row| (row.cut_epoch, row.active_pages))
                .collect::<Vec<_>>();
            if cut != self.last_cut {
                self.last_cut = cut;
                self.summary(phase);
            }
            if !self.first_root_draw
                && self.last_drawn_cut > 0
                && !geometry.is_empty()
                && geometry.iter().all(|mesh| mesh.active_pages > 0)
            {
                self.first_root_draw = true;
                println!(
                    "checkpoint\tphase=first-complete-root-draw\tframe={}\tns={}",
                    self.engine.submissions(),
                    self.started.elapsed().as_nanos(),
                );
                self.reads("first-complete-root-draw");
            }
        }
        Ok(outcome)
    }

    pub(crate) fn is_idle(&self, outcome: &FrameOutcome) -> bool {
        let hub = self.hub.stats();
        matches!(outcome, FrameOutcome::Skipped(SkipReason::Idle))
            && self.engine.streaming_service_delay().is_none()
            && hub.jobs == 0
            && hub.deliveries == 0
            && hub.subscriptions == 0
    }

    pub(crate) fn drain(&mut self, phase: &str) -> Result<()> {
        let start = Instant::now();
        let deadline = start + WAIT;
        let initial_submits = self.engine.submissions();
        let mut ticks = 0_u64;
        let mut skipped = 0_u64;
        loop {
            remaining(deadline, phase)?;
            let outcome = self.tick(phase)?;
            ticks += 1;
            skipped += u64::from(matches!(outcome, FrameOutcome::Skipped(_)));
            if self.is_idle(&outcome) {
                println!(
                    "checkpoint\tphase={phase}\tframe={}\tns={}\tphase_ns={}\tphase_submits={}\tticks={ticks}\tskipped={skipped}",
                    self.engine.submissions(),
                    self.started.elapsed().as_nanos(),
                    start.elapsed().as_nanos(),
                    self.engine.submissions() - initial_submits,
                );
                self.summary(phase);
                self.reads(phase);
                return Ok(());
            }
            if !matches!(outcome, FrameOutcome::Rendered(_)) {
                wait_until(&self.engine, deadline, phase)?;
            }
        }
    }

    pub(crate) fn check_idle(&mut self) -> Result<()> {
        // Let pending real GPU completion callbacks settle before checking that
        // an otherwise unchanged scene generates no new paint or source work.
        wait_gpu(&self.engine)?;
        self.drain("completion")?;
        let before = (
            self.engine.submissions(),
            self.hub.stats().successful_reads,
            self.wakes.load(Ordering::Relaxed),
        );
        std::thread::sleep(Duration::from_millis(40));
        let outcome = self.tick("idle")?;
        let after = (
            self.engine.submissions(),
            self.hub.stats().successful_reads,
            self.wakes.load(Ordering::Relaxed),
        );
        println!(
            "idle_window\tms=40\tsubmits={}\treads={}\twakes={}",
            after.0 - before.0,
            after.1 - before.1,
            after.2 - before.2,
        );
        if !self.is_idle(&outcome) || before != after {
            return Err(
                "settled scene produced a submission, read or wake during the idle sample".into(),
            );
        }
        self.summary("idle");
        Ok(())
    }

    pub(crate) fn summary(&self, phase: &str) {
        let hub = self.hub.stats();
        let session = self.engine.streaming_stats().expect("attached session");
        println!(
            "ledger\tphase={phase}\tframe={}\treads={}\tread_bytes={}\twakes={}\tjobs={}\theld={}\tquarantined={}\texternal_bytes={}\tglobal={:?}\tglobal_peak={:?}\tdevice={:?}",
            self.engine.submissions(),
            hub.successful_reads,
            hub.read_bytes,
            self.wakes.load(Ordering::Relaxed),
            hub.jobs,
            session.held_frames,
            session.quarantined_frames,
            hub.external_source_bytes,
            hub.used,
            hub.peak,
            session.device,
        );
        let ahead = self.hub.read_ahead_stats();
        println!(
            "read_ahead\tphase={phase}\twindows={}\tbytes={}\tpages={}\twaste={}\tfailures={}\tchecksum_failures={}",
            ahead.window_reads,
            ahead.window_bytes,
            ahead.window_pages,
            ahead.window_waste_bytes,
            ahead.window_failures,
            ahead.checksum_failures,
        );
        if let Some(s) = self.engine.geometry_stats() {
            println!(
                "geometry\tphase={phase}\tindex={}\tfresh={}\tcache={}\tlate={}\trejected={}\tstaged={}\tflushed={}\tsubmitted={}\tpublished={}\tresident={}\tactive={}\tpeak_gpu={}\tpeak_cpu={}\tswitches={}\tmissing={}\tlimited={}\tfailed={}\tmain_draws={}\tmain_triangles={}\tdepth_draws={}\tdirectional_draws={}\tlocal_draws={}\tscheduling={:?}\twindow_limit={}\twindow_peak={}",
                s.index_bytes,
                s.fresh_read_bytes,
                s.cache_hit_bytes,
                s.late_bytes,
                s.rejected_bytes,
                s.staged_bytes,
                s.flushed_bytes,
                s.submitted_bytes,
                s.published_bytes,
                s.resident_gpu_bytes,
                s.active_gpu_bytes,
                s.peak_resident_gpu_bytes,
                s.peak_retained_cpu_bytes,
                s.cut_switches,
                s.missing_pages,
                s.limited_groups,
                s.failed_groups,
                s.main_draw_calls,
                s.main_triangles,
                s.depth_draw_calls,
                s.directional_shadow_draw_calls,
                s.local_shadow_draw_calls,
                s.scheduling_status,
                s.scheduling_window_limit,
                s.scheduling_peak_window,
            );
        }
        for row in self.geometry() {
            println!(
                "cut\tphase={phase}\tmesh={}\tepoch={}\tstate={:?}\tresident={}\tactive={}\tmissing={}\ttriangles={}\terror_px={}\tfallback={:?}",
                row.mesh,
                row.cut_epoch,
                row.state,
                row.resident_pages,
                row.active_pages,
                row.missing_pages,
                row.triangles,
                row.projected_error_px,
                row.fallback,
            );
        }
    }

    pub(crate) fn reads(&mut self, phase: &str) {
        let reads = self.observed.snapshot();
        for read in &reads[self.reads_reported..] {
            println!(
                "read\tphase={phase}\toffset={}\tbytes={}\tresult={:?}",
                read.range.start,
                read.range.end - read.range.start,
                read.result,
            );
        }
        self.reads_reported = reads.len();
    }

    pub(crate) fn capture(&self) -> Result<ImageData> {
        Ok(self.engine.read_headless_pixels()?)
    }

    pub(crate) fn unload(mut self) -> Result<()> {
        self.engine.remove_cooked(&self.instance)?;
        self.drain("remove")?;
        wait_gpu(&self.engine)?;
        self.drain("retire")?;
        self.hub.forget_source(self.source)?;
        self.hub.close();
        self.summary("teardown");
        if self
            .engine
            .streaming_stats()
            .is_some_and(|s| s.held_frames != 0 || s.quarantined_frames != 0)
            || self
                .engine
                .geometry_stats()
                .is_some_and(|s| s.resident_gpu_bytes != 0)
        {
            return Err("teardown did not retire streaming geometry work".into());
        }
        Ok(())
    }
}

pub(crate) fn make_engine(size: (u32, u32), features: wgpu::Features) -> Result<Engine> {
    Ok(Engine::new_headless_with_textures(
        &GpuConfig {
            timestamp_queries: true,
            ..GpuConfig::default()
        },
        EngineConfig {
            headless_size: size,
            gpu_timing: features.contains(wgpu::Features::TIMESTAMP_QUERY),
            ..EngineConfig::default()
        },
        features,
    )?)
}

pub(crate) fn illuminate(engine: &mut Engine) {
    let scene = engine.scene_mut();
    scene.set_clear_color(CLEAR);
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.25));
    scene.set_directional(DirectionalLight::new(
        Vec3::new(-0.3, -0.4, -1.0),
        Color::WHITE,
        2.0,
    ));
}

pub(crate) fn remaining(deadline: Instant, phase: &str) -> Result<Duration> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err(format!("timed out during {phase}").into());
    }
    Ok(remaining)
}

pub(crate) fn wait_until(engine: &Engine, deadline: Instant, phase: &str) -> Result<()> {
    let remaining = remaining(deadline, phase)?;
    std::thread::park_timeout(
        engine
            .streaming_service_delay()
            .map_or(remaining, |delay| delay.min(remaining)),
    );
    Ok(())
}

pub(crate) fn wait_gpu(engine: &Engine) -> Result<()> {
    engine.device().poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: Some(WAIT),
    })?;
    Ok(())
}
