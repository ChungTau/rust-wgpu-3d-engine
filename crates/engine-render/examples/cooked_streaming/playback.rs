use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use engine_core::math::Vec3;
use engine_core::{Aabb, AmbientLight, Camera, Color, DirectionalLight, ImageData};
use engine_render::streaming::manifest::AssetKey;
use engine_render::streaming::session::{SessionLimits, StreamSession};
use engine_render::streaming::texture::{
    CookedInstance, ResidentInfo, TextureLimits, TextureState,
};
use engine_render::streaming::{
    Budget, Cost, PackLimits, Source, SourceId, SourceStatus, StreamHub, StreamLimits,
};
use engine_render::{Engine, EngineConfig, FrameOutcome, GpuConfig, RenderStats, SkipReason, wgpu};

use crate::Result;
use crate::trace::ReadLog;

const WAIT: Duration = Duration::from_secs(12);
const IDLE_WINDOW: Duration = Duration::from_millis(50);
const SERVICE_BYTES: u64 = 16 << 20;
const CLEAR: Color = Color::new(0.025, 0.036, 0.055, 1.0);

#[derive(Clone, Copy, Debug)]
pub(crate) enum CameraPath {
    Camera,
    Fixed,
}

pub(crate) struct Player {
    pub(crate) engine: Engine,
    pub(crate) started: Instant,
    hub: StreamHub,
    observed: ReadLog,
    wakes: Arc<AtomicU64>,
    source: SourceId,
    instance: CookedInstance,
    bounds: Aabb,
    reads_reported: usize,
    tail_seen: bool,
}

impl Player {
    pub(crate) fn new(
        backing: Arc<dyn Source>,
        observed: ReadLog,
        key: AssetKey,
        features: wgpu::Features,
    ) -> Result<Self> {
        Self::with_limits(backing, observed, key, features, TextureLimits::default())
    }

    pub(crate) fn with_limits(
        backing: Arc<dyn Source>,
        observed: ReadLog,
        key: AssetKey,
        features: wgpu::Features,
        limits: TextureLimits,
    ) -> Result<Self> {
        let mut engine = Engine::new_headless_with_textures(
            &GpuConfig {
                timestamp_queries: true,
                ..GpuConfig::default()
            },
            EngineConfig {
                headless_size: (1280, 960),
                ..EngineConfig::default()
            },
            features,
        )?;
        let adapter = engine.context().adapter_info();
        let caps = engine.context().texture_capabilities().caps();
        println!(
            "adapter\tname={}\tbackend={:?}\twanted={:?}\toffered={:?}\tenabled={:?}\tmax_2d={}",
            adapter.name,
            adapter.backend,
            features,
            caps.adapter_features,
            caps.device_features,
            caps.max_texture_dimension_2d
        );

        let budget = || {
            Budget::new(Cost {
                cpu: 128 << 20,
                gpu: 128 << 20,
                staging: 64 << 20,
                slots: 1024,
            })
        };
        let hub = StreamHub::new(budget(), StreamLimits::default())?;
        let owner = std::thread::current();
        let wakes = Arc::new(AtomicU64::new(0));
        let counter = wakes.clone();
        let consumer = hub.subscribe(Arc::new(move || {
            counter.fetch_add(1, Ordering::Relaxed);
            owner.unpark();
        }))?;
        engine.attach_streaming(StreamSession::new(
            consumer,
            budget(),
            SessionLimits::default(),
        )?)?;
        engine.enable_cooked(limits)?;
        let scene = engine.scene_mut();
        scene.set_clear_color(CLEAR);
        scene.set_ambient(AmbientLight::new(Color::WHITE, 0.25));
        scene.set_directional(DirectionalLight::new(
            Vec3::new(-0.3, -0.4, -1.0),
            Color::WHITE,
            2.0,
        ));

        let started = Instant::now();
        let deadline = started + WAIT;
        let source = hub.open(backing, PackLimits::default())?;
        loop {
            match hub.source_status(source) {
                Some(SourceStatus::Ready) => break,
                Some(SourceStatus::Failed(error)) => return Err(error.into()),
                _ => {
                    std::thread::park_timeout(remaining(deadline, "source open")?);
                }
            }
        }
        let ticket = engine.request_cooked(source, key)?;
        let instance = loop {
            engine.service_streaming(8, SERVICE_BYTES);
            if let Some(instance) = engine.install_cooked(ticket)? {
                break instance;
            }
            wait_until(&engine, deadline, "asset install")?;
        };
        if instance.nodes().is_empty() && instance.textures().len() == 1 {
            engine.scene_mut().add_cooked_preview(&instance, 0)?;
        }
        let bounds = scene_bounds(&engine)?;
        let mut player = Self {
            engine,
            started,
            hub,
            observed,
            wakes,
            source,
            instance,
            bounds,
            reads_reported: 0,
            tail_seen: false,
        };
        println!(
            "install\tmeshes={}\tmaterials={}\tnodes={}\ttextures={}\telapsed_ns={}",
            player.instance.meshes().len(),
            player.instance.materials().len(),
            player.engine.scene().nodes().count(),
            player.instance.textures().len(),
            player.started.elapsed().as_nanos()
        );
        player.reads("install");
        Ok(player)
    }

    pub(crate) fn residents(&self) -> Vec<ResidentInfo> {
        self.instance
            .textures()
            .iter()
            .filter_map(|&texture| self.engine.resident_info(texture))
            .collect()
    }

    pub(crate) fn replay(&mut self, path: CameraPath, first_near: bool) -> Result<()> {
        if matches!(path, CameraPath::Fixed) {
            self.frame_view(1.0);
            return self.drain("fixed");
        }
        for (name, zoom) in [
            ("first-far", 16.0),
            ("first-near", 1.0),
            ("return-far", 16.0),
            ("final-near", 1.0),
        ] {
            self.frame_view(zoom);
            self.drain(name)?;
            if first_near && name == "first-near" {
                break;
            }
        }
        Ok(())
    }

    pub(crate) fn frame_view(&mut self, zoom: f32) {
        let size = self.bounds.size();
        let center = self.bounds.center();
        let (width, height) = self.engine.size();
        let margin = size.y.max(size.x * height as f32 / width as f32).max(0.01) * 1.035;
        let depth = size.z.max(1.0);
        self.engine.scene_mut().set_camera(
            Camera::orthographic(margin * zoom, depth * 0.01, depth * 4.0).looking_at(
                center + Vec3::Z * depth * 2.0,
                center,
                Vec3::Y,
            ),
        );
        self.engine.request_frame();
    }

    pub(crate) fn drain(&mut self, phase: &str) -> Result<()> {
        let start = Instant::now();
        let deadline = start + WAIT;
        let submission = self.engine.submissions();
        loop {
            remaining(deadline, phase)?;
            let outcome = self.engine.render_frame(self.started.elapsed())?;
            let residents = self.residents();
            let active = residents
                .iter()
                .filter(|info| info.requested_base.is_some());
            let coherent = active.clone().count() > 0
                && active
                    .clone()
                    .all(|info| info.image.as_ref().is_some_and(|image| image.visible_use));
            if let FrameOutcome::Rendered(stats) = outcome {
                self.trace_frame(phase, stats, &residents);
                if coherent && !self.tail_seen {
                    self.tail_seen = true;
                    println!(
                        "checkpoint\tphase=first-coherent-tail\tframe={}\telapsed_ns={}",
                        self.engine.submissions(),
                        self.started.elapsed().as_nanos()
                    );
                    self.reads("first-coherent-tail");
                }
            }
            if let Some(failed) = active
                .clone()
                .find(|info| info.state == TextureState::Failed)
            {
                return Err(format!(
                    "texture {} failed: {:?}",
                    failed.logical_index, failed.last_failure
                )
                .into());
            }
            if coherent
                && self.engine.submissions() > submission
                && matches!(outcome, FrameOutcome::Skipped(SkipReason::Idle))
                && self.engine.streaming_service_delay().is_none()
                && self.hub.stats().jobs == 0
            {
                println!(
                    "checkpoint\tphase={phase}\tframe={}\telapsed_ns={}\tphase_ns={}",
                    self.engine.submissions(),
                    self.started.elapsed().as_nanos(),
                    start.elapsed().as_nanos()
                );
                self.summary(phase);
                self.reads(phase);
                return Ok(());
            }
            if matches!(outcome, FrameOutcome::Rendered(_)) {
                continue;
            }
            wait_until(&self.engine, deadline, phase).map_err(|error| {
                format!(
                    "{error}; residents={residents:?}; hub={:?}",
                    self.hub.stats()
                )
            })?;
        }
    }

    pub(crate) fn idle(&mut self, phase: &str) -> Result<()> {
        let before = (self.engine.submissions(), self.hub.stats());
        let wake = self.wakes.load(Ordering::Relaxed);
        // Drain the thread token for the already observed signal before the quiet window.
        std::thread::park_timeout(Duration::ZERO);
        let start = Instant::now();
        while start.elapsed() < IDLE_WINDOW {
            std::thread::park_timeout(IDLE_WINDOW.saturating_sub(start.elapsed()));
        }
        let outcome = self.engine.render_frame(self.started.elapsed())?;
        let after = self.hub.stats();
        let reads = after.successful_reads - before.1.successful_reads;
        let failed = after.unknown_reads - before.1.unknown_reads;
        let submits = self.engine.submissions() - before.0;
        let wakes = self.wakes.load(Ordering::Relaxed) - wake;
        println!(
            "idle\tphase={phase}\tsubmits={submits}\treads={reads}\tfailed_reads={failed}\twakes={wakes}"
        );
        if reads != 0
            || failed != 0
            || submits != 0
            || wakes != 0
            || !matches!(outcome, FrameOutcome::Skipped(SkipReason::Idle))
        {
            return Err("settled playback produced work during the idle observation window".into());
        }
        Ok(())
    }

    pub(crate) fn capture(&self, phase: &str) -> Result<ImageData> {
        let image = self.engine.read_headless_pixels()?;
        let checksum = image
            .pixels
            .iter()
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
            });
        let clear = &image.pixels[..4];
        let pixels = image
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|pixel| *pixel != clear)
            .count();
        println!(
            "image\tphase={phase}\tcopy=diagnostic\twidth={}\theight={}\tbytes={}\tfnv1a64={checksum:016x}\tdifferent_from_corner={pixels}",
            image.width,
            image.height,
            image.pixels.len()
        );
        if pixels == 0 {
            return Err("the playback image is uniform".into());
        }
        Ok(image)
    }

    pub(crate) fn unload(mut self) -> Result<()> {
        let deadline = Instant::now() + WAIT;
        self.engine.remove_cooked(&self.instance)?;
        loop {
            remaining(deadline, "retirement after unload")?;
            let outcome = self.engine.render_frame(self.started.elapsed())?;
            if matches!(outcome, FrameOutcome::Skipped(SkipReason::Idle))
                && self.engine.streaming_service_delay().is_none()
            {
                break;
            }
            if matches!(outcome, FrameOutcome::Skipped(_)) {
                wait_until(&self.engine, deadline, "retirement after unload")?;
            }
        }
        let retired = self
            .engine
            .streaming_stats()
            .ok_or("missing stream session")?;
        println!(
            "unload\theld_frames={}\tquarantined_frames={}\tdevice_gpu={}\tdevice_staging={}",
            retired.held_frames,
            retired.quarantined_frames,
            retired.device.gpu,
            retired.device.staging
        );
        if retired.held_frames != 0
            || retired.quarantined_frames != 0
            || retired.device.gpu != 0
            || retired.device.staging != 0
        {
            return Err(format!("charges remained after unload: {retired:?}").into());
        }
        let errors = self.engine.take_errors();
        if !errors.is_empty() {
            return Err(format!("playback errors: {errors:?}").into());
        }
        self.hub.forget_source(self.source)?;
        self.summary("unload-instance-held");
        self.reads("unload");
        drop(self.instance);
        let retained = self
            .engine
            .texture_stats()
            .ok_or("missing texture stats")?
            .retained_cpu_bytes;
        println!(
            "release\tretained_cpu={retained}\tcache_bytes={}\texternal={}",
            self.hub.stats().cached_bytes,
            self.hub.stats().external_source_bytes
        );
        if retained != 0 {
            return Err(format!(
                "{retained} renderer CPU bytes remained after dropping the instance"
            )
            .into());
        }
        Ok(())
    }

    fn trace_frame(&self, phase: &str, stats: RenderStats, residents: &[ResidentInfo]) {
        let frame = self.engine.submissions();
        println!(
            "frame\tphase={phase}\tframe={frame}\tdraws={}\tnodes={}\tinstances={}\ttriangles={}\tstaged_all={}\tencode_ns={}\tsubmit_ns={}",
            stats.draw_calls,
            stats.nodes_drawn,
            stats.instances,
            stats.triangles,
            stats.upload_bytes,
            stats.encode_time.as_nanos(),
            stats.submit_time.as_nanos()
        );
        for info in residents {
            if let Some(image) = &info.image {
                println!(
                    "resident\tphase={phase}\tframe={frame}\tindex={}\trole={:?}\tvariant={}\tvk={}\tfull={:?}\tresident={:?}\tbase={}\tlast={}\tepoch={}\tvisible={}\trequested={:?}\tfallback={}\trejection={:?}",
                    info.logical_index,
                    info.role,
                    image.variant.variant,
                    image.encoding.format.vk_format(),
                    image.variant_dimensions,
                    image.extent,
                    image.source_base,
                    image.last_level,
                    image.view_epoch,
                    image.visible_use,
                    info.requested_base,
                    info.fallback,
                    info.last_failure
                );
            }
        }
        self.summary(phase);
    }

    fn summary(&self, phase: &str) {
        let stats = self.engine.texture_stats().expect("opted-in texture stats");
        let session = self
            .engine
            .streaming_stats()
            .expect("attached stream session");
        let hub = self.hub.stats();
        println!(
            "stats\tphase={phase}\tframe={}\tsource={:016x}:{:016x}\texternal={}\treads={}\tread_bytes={}\tunknown_reads={}\tfresh={}\tdelivered={}\tshared={}\tdetached={}\treused={}\tmetadata={}\tgeometry={}\tlate={}\tstaged={}\tflushed={}\tsubmitted={}\tpublished={}\tnewly_visible={}\tresident_gpu={}\ttail_gpu={}\tretained_cpu={}\tcache_pages={}\tcache_bytes={}\tjobs={}\tglobal={:?}\tglobal_peak={:?}\tdevice={:?}\tdevice_peak={:?}\theld_frames={}\tquarantined_frames={}\tfaults={}",
            self.engine.submissions(),
            self.source.namespace,
            self.source.version,
            hub.external_source_bytes,
            hub.successful_reads,
            hub.read_bytes,
            hub.unknown_reads,
            stats.fresh_mip_bytes,
            stats.delivered_mip_bytes,
            stats.shared_mip_bytes,
            stats.captured_mip_bytes,
            stats.reused_mip_bytes,
            stats.metadata_bytes,
            stats.geometry_bytes,
            stats.discarded_late_bytes,
            stats.staged_bytes,
            stats.flushed_bytes,
            stats.submitted_bytes,
            stats.published_bytes,
            stats.newly_visible_images,
            stats.resident_gpu_bytes,
            stats.retained_tail_gpu_bytes,
            stats.retained_cpu_bytes,
            hub.cached_pages,
            hub.cached_bytes,
            hub.jobs,
            stats.global_used,
            stats.global_peak,
            stats.device_used,
            stats.device_peak,
            session.held_frames,
            session.quarantined_frames,
            stats.faults
        );
    }

    fn reads(&mut self, phase: &str) {
        let reads = self.observed.snapshot();
        for read in &reads[self.reads_reported..] {
            println!(
                "read\tphase={phase}\tsource={:016x}:{:016x}\toffset={}\tbytes={}\tresult={:?}",
                read.source.namespace,
                read.source.version,
                read.range.start,
                read.range.end - read.range.start,
                read.result
            );
        }
        self.reads_reported = reads.len();
    }
}

fn scene_bounds(engine: &Engine) -> Result<Aabb> {
    let scene = engine.scene();
    let bounds = scene.nodes().fold(Aabb::EMPTY, |bounds, (_, node)| {
        let next = scene
            .mesh(node.mesh)
            .and_then(|mesh| mesh.bounds_transformed(&node.transform));
        next.map_or(bounds, |next| bounds.union(&next))
    });
    if bounds.is_empty() || !bounds.min.is_finite() || !bounds.max.is_finite() {
        return Err("the cooked scene has no finite drawable bounds".into());
    }
    Ok(bounds)
}

fn remaining(deadline: Instant, stage: &str) -> Result<Duration> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err(format!("timed out during {stage}").into());
    }
    Ok(remaining)
}

pub(crate) fn wait_until(engine: &Engine, deadline: Instant, stage: &str) -> Result<()> {
    let remaining = remaining(deadline, stage)?;
    std::thread::park_timeout(
        engine
            .streaming_service_delay()
            .map_or(remaining, |delay| delay.min(remaining)),
    );
    Ok(())
}
