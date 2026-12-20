//! Apple host pixel regression. Only this test surface requests a copyable drawable.
#![cfg(target_os = "macos")]
#[path = "fixture.rs"]
mod fixture;
#[path = "visibility_fixture.rs"]
mod visibility_fixture;

use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use engine_core::math::Vec3;
use engine_core::{AmbientLight, Camera, Color};
use engine_render::RenderSettings;
use engine_render::streaming::cluster::{
    ClusterFeedback, ClusterMode, ClusterOptions, ClusterReason, ClusterStats,
};
use engine_render::streaming::session::SessionLimits;
use engine_render::streaming::texture::{TextureLimits, TextureState};
use engine_render::streaming::{Budget, Cost, MemorySource, PackLimits, StreamHub, StreamLimits};
use engine_render::visibility::{
    FrameClock, FramePlan, FrameProductKind, FrameTimeSource, HistoryReset, VisibilityMode,
    VisibilityReason, VisibilityStats,
};
use objc2::rc::Retained;
use objc2_metal::MTLBuffer;
use objc2_quartz_core::CAMetalLayer;

use super::*;
use crate::observer::Observer;
use crate::{Gate, ScenePainter, ScenePainterConfig, SectionKind};

const SIDE: u32 = 192;
const ROW: u32 = SIDE * 4;
const IMAGE_BYTES: usize = (ROW * SIDE) as usize;
const TIMEOUT: Duration = Duration::from_secs(12);

struct Rig {
    _layer: Retained<CAMetalLayer>,
    backend: Wgpu,
    ledger: Observer,
    gate: Gate,
    epoch: u64,
    next_frame: u64,
}

impl Rig {
    fn new() -> Self {
        let mut backend = Wgpu::default();
        let layer = CAMetalLayer::new();
        let raw_layer = NonNull::new(Retained::as_ptr(&layer).cast_mut().cast()).unwrap();
        backend
            .create_surface(raw_layer)
            .expect("real Metal drawable");
        let gate = Gate::new();
        let epoch = gate.open().unwrap();
        let mut ledger = Observer::new();
        let section = gate.admit(epoch).unwrap();
        ledger.section_begin(SectionKind::Open, epoch, epoch);
        backend.open_device(&section).unwrap();
        ledger.section_end(Present::NotApplicable);
        drop(section);
        let (surface, config) = backend.surface.as_mut().unwrap();
        let adapter = backend.adapter.as_ref().unwrap();
        assert!(
            surface
                .get_capabilities(adapter)
                .usages
                .contains(wgpu::TextureUsages::COPY_SRC)
        );
        config.usage |= wgpu::TextureUsages::COPY_SRC;
        backend.configure((SIDE, SIDE));
        Self {
            _layer: layer,
            backend,
            ledger,
            gate,
            epoch,
            next_frame: 1,
        }
    }

    fn frame(&mut self, painter: &mut Box<dyn Painter>, capture: bool) -> Option<Vec<u8>> {
        let start = self.record(painter);
        let pixels = capture.then(|| self.record_copy());
        let section = self.gate.admit(self.epoch).unwrap();
        self.ledger
            .section_begin(SectionKind::Frame, self.epoch, self.epoch);
        assert!(self.backend.upload(painter, &section));
        assert!(self.backend.submit_frame(&section));
        assert_eq!(self.backend.reported(), None);
        self.backend.present_frame(&section);
        let swept = self.ledger.section_end(Present::Ok);
        drop(section);
        assert!(swept.committed > swept.presents_seen && swept.presents_seen > 0);
        self.backend
            .frame_section_ended(swept, true, Present::Ok, &self.ledger);

        let completed = loop {
            if let Some(completed) = self.ledger.completed(swept.section, sys::now()) {
                break completed;
            }
            assert!(start.elapsed() < TIMEOUT, "{:?}", self.ledger.diagnostics());
            thread::sleep(Duration::from_millis(1));
        };
        self.backend
            .section_finished(swept.section, completed, &self.ledger);
        self.backend.service(painter, true);
        pixels.map(|pixels| {
            // SAFETY: the readback is a test-only shared Metal buffer. The section's real
            // completion handlers proved that both the copy and the paired present completed.
            let native = unsafe { pixels.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
            let bytes = native.raw_handle().contents();
            let slice = unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), IMAGE_BYTES) };
            slice.to_vec()
        })
    }

    fn record(&mut self, painter: &mut Box<dyn Painter>) -> Instant {
        self.backend.service(painter, true);
        let frame = self.next_frame;
        self.next_frame += 1;
        self.ledger.frame_begin(frame, self.epoch, self.epoch);
        let start = Instant::now();
        loop {
            match self.backend.acquire() {
                Acquired::Success(()) | Acquired::Suboptimal(()) => break,
                Acquired::Timeout => {
                    assert!(start.elapsed() < TIMEOUT);
                    thread::sleep(Duration::from_millis(1));
                }
                other => panic!("acquiring Metal drawable: {other:?}"),
            }
        }
        assert!(self.backend.encode(painter, 1.0, sys::now()));
        start
    }

    fn replace_surface(&mut self, (width, height): (u32, u32)) {
        self.backend.drop_surface();
        let ptr = Retained::as_ptr(&self._layer).cast_mut().cast();
        self.backend
            .create_surface(NonNull::new(ptr).unwrap())
            .unwrap();
        self.backend.configure((width, height));
    }

    fn record_copy(&mut self) -> wgpu::Buffer {
        let device = self.backend.device.as_ref().unwrap().device();
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Apple R9 test pixel witness"),
            size: IMAGE_BYTES as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Apple R9 test present copy"),
        });
        let texture = &self.backend.texture.as_ref().unwrap().texture;
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(ROW),
                    rows_per_image: Some(SIDE),
                },
            },
            texture.size(),
        );
        self.backend.commands.push(encoder.finish());
        buffer
    }
}

struct FramePolicy {
    options: ClusterOptions,
    upload_budget: Option<u64>,
}

struct Control {
    painter: ScenePainter,
    // The test sets one configuration before asking the real host to record.
    requested: Arc<Mutex<Option<FramePolicy>>>,
    accepted: Arc<Mutex<Option<ClusterStats>>>,
}

impl Painter for Control {
    fn device_ready(&mut self, gpu: engine_render::ext::Gpu<'_>, format: wgpu::TextureFormat) {
        self.painter.device_ready(gpu, format);
    }

    fn device_lost(&mut self) {
        self.painter.device_lost();
    }

    fn wants_frame(&mut self) -> bool {
        self.painter.wants_frame()
    }

    fn encode(&mut self, frame: &mut PaintFrame<'_>) -> Result<(), crate::PaintError> {
        self.painter.encode(frame)
    }

    fn upload(&mut self, sink: &crate::UploadSink<'_>) {
        self.painter.upload(sink);
    }

    fn service(&mut self) -> bool {
        if let Some(policy) = self.requested.lock().unwrap().take() {
            self.painter.set_upload_budget(policy.upload_budget);
            self.painter.set_cluster_options(policy.options).unwrap();
        }
        let more = self.painter.service();
        *self.accepted.lock().unwrap() = self.painter.cluster_stats();
        more
    }
}

#[test]
fn apple_live_indirect_pbr_has_identical_presented_pixels() {
    let mut rig = Rig::new();
    let cap = Cost {
        cpu: 32 << 20,
        staging: 2 << 20,
        gpu: 4 << 20,
        slots: 128,
    };
    let hub = StreamHub::new(Budget::new(cap), StreamLimits::default()).unwrap();
    hub.open(
        Arc::new(MemorySource::new(fixture::FIRST, fixture::pack(false).0)),
        PackLimits::default(),
    )
    .unwrap();
    let (mut painter, mut client) = ScenePainter::new(ScenePainterConfig {
        render: RenderSettings {
            sample_count: 1,
            ..RenderSettings::default()
        },
        ..ScenePainterConfig::default()
    });
    painter
        .attach_streaming(&hub, Budget::new(cap), SessionLimits::default())
        .unwrap();
    painter.enable_cooked(TextureLimits::default()).unwrap();
    painter.load_cooked(fixture::FIRST, fixture::ASSET).unwrap();
    client
        .set_clear_color(Color::new(0.025, 0.036, 0.055, 1.0))
        .unwrap();
    client
        .set_ambient_light(AmbientLight::new(Color::WHITE, 0.8))
        .unwrap();
    let center = Vec3::new(2.0, 2.0, 0.0);
    client
        .set_camera(Camera::orthographic(5.0, 0.01, 20.0).looking_at(
            center + Vec3::Z * 6.0,
            center,
            Vec3::Y,
        ))
        .unwrap();
    let requested = Arc::new(Mutex::new(None));
    let accepted = Arc::new(Mutex::new(None));
    let mut painter: Box<dyn Painter> = Box::new(Control {
        painter,
        requested: requested.clone(),
        accepted: accepted.clone(),
    });
    rig.backend.device_ready(&mut painter);
    let start = Instant::now();
    let (cut, texture) = loop {
        rig.frame(&mut painter, false);
        let cut = client.cooked_geometry_info(fixture::FIRST, fixture::ASSET, 0);
        let base_color = client.cooked_texture_info(fixture::FIRST, fixture::ASSET, 0);
        if let (Some(cut), Some(color)) = (cut, base_color)
            && cut.triangles == 3
            && color.state == TextureState::Resident
        {
            break (cut, color.image.unwrap());
        }
        assert!(start.elapsed() < TIMEOUT);
    };
    let direct = rig.frame(&mut painter, true).unwrap();
    assert!(accepted.lock().unwrap().is_none());
    let pixels = direct.as_chunks::<4>().0;
    let mut colors = [0; 3];
    for &[b, g, r, _] in pixels {
        colors[0] += usize::from(r > g.saturating_add(12) && r > b.saturating_add(12));
        colors[1] += usize::from(g > r.saturating_add(12) && g > b.saturating_add(12));
        colors[2] += usize::from(
            b > g.saturating_add(12) && b > r.saturating_add(12) && [b, g, r] != pixels[0][..3],
        );
    }
    let foreground = pixels.iter().filter(|p| **p != pixels[0]).count();
    assert!(
        foreground > 1_000 && colors.into_iter().all(|n| n > 20),
        "colors={colors:?}"
    );

    let indirect =
        ClusterOptions::new(ClusterMode::Indirect).with_feedback(ClusterFeedback::Desktop);
    for (options, upload_budget, mode, reason, calls) in [
        (
            indirect,
            None,
            ClusterMode::Indirect,
            ClusterReason::None,
            3,
        ),
        (
            indirect,
            Some(64),
            ClusterMode::Direct,
            ClusterReason::ReceiptCapacity,
            0,
        ),
        (
            indirect.with_limits(1, 1, 16 << 20).unwrap(),
            None,
            ClusterMode::Direct,
            ClusterReason::Limit,
            0,
        ),
        (
            indirect,
            None,
            ClusterMode::Indirect,
            ClusterReason::None,
            3,
        ),
    ] {
        *requested.lock().unwrap() = Some(FramePolicy {
            options,
            upload_budget,
        });
        let actual = rig.frame(&mut painter, true).unwrap();
        let stats = accepted
            .lock()
            .unwrap()
            .expect("positive Metal receipt and present");
        assert_eq!(
            (stats.effective, stats.reason, stats.indirect_calls),
            (mode, reason, calls)
        );
        assert_eq!(stats.workgroups, u32::from(calls != 0));
        assert_eq!(stats.feedback_reason, ClusterReason::RestrictedHost);
        assert_eq!(stats.feedback.copies, 0);
        assert_eq!(stats.readback_gpu_bytes, 0);
        let differences = actual.iter().zip(&direct).filter(|(a, b)| a != b).count();
        assert_eq!(differences, 0, "Apple pixels differ under {stats:?}");
        if calls == 0 {
            assert_eq!(
                (stats.staging_high_water, stats.table_bytes_uploaded),
                (0, 0)
            );
        }
        assert_eq!(
            client
                .cooked_geometry_info(fixture::FIRST, fixture::ASSET, 0)
                .unwrap()
                .cut_epoch,
            cut.cut_epoch
        );
        assert_eq!(
            client
                .cooked_texture_info(fixture::FIRST, fixture::ASSET, 0)
                .unwrap()
                .image,
            Some(texture.clone())
        );
    }
    let d = rig.ledger.diagnostics();
    assert_eq!(d.commits_after_close, 0);
    assert_eq!(d.commits_outside_sections, 0);
    assert_eq!(d.created_after_close, 0);
    assert_eq!(d.errored, 0);
    assert_eq!(d.missing, None);
    assert_eq!(d.committed, d.completed);
    assert!(client.poll_error().is_none());
    println!(
        "Apple PBR pixel proof: {IMAGE_BYTES} identical bytes, {foreground} foreground, dominant BGR channels {colors:?}, {} observed commitments",
        d.completed
    );
    rig.backend.drop_surface();
    hub.close();
}

#[derive(Default)]
struct VisibilityProbe {
    requested: Option<VisibilityMode>,
    upload_limit: Option<Option<u64>>,
    accepted: Option<(FramePlan, VisibilityStats)>,
}

struct VisibilityControl {
    painter: ScenePainter,
    probe: Arc<Mutex<VisibilityProbe>>,
}

impl Painter for VisibilityControl {
    fn device_ready(&mut self, gpu: engine_render::ext::Gpu<'_>, format: wgpu::TextureFormat) {
        self.painter.device_ready(gpu, format);
    }

    fn device_lost(&mut self) {
        self.painter.device_lost();
        assert!(self.painter.frame_plan().is_none());
        self.probe.lock().unwrap().accepted = None;
    }

    fn wants_frame(&mut self) -> bool {
        self.painter.wants_frame()
    }

    fn encode(&mut self, frame: &mut PaintFrame<'_>) -> Result<(), crate::PaintError> {
        self.painter.encode(frame)
    }

    fn upload(&mut self, sink: &crate::UploadSink<'_>) {
        self.painter.upload(sink);
    }

    fn frame_dropped(&mut self) {
        self.painter.frame_dropped();
    }

    fn service(&mut self) -> bool {
        let mut probe = self.probe.lock().unwrap();
        if let Some(mode) = probe.requested.take() {
            self.painter.set_visibility_mode(mode).unwrap();
        }
        if let Some(limit) = probe.upload_limit.take() {
            self.painter.set_upload_budget(limit);
        }
        let more = self.painter.service();
        probe.accepted = self
            .painter
            .frame_plan()
            .zip(self.painter.visibility_stats());
        more
    }
}

fn visibility_camera(height: f32) -> Camera {
    Camera::orthographic(height, 0.1, 10.0).looking_at(Vec3::Z * 3.0, Vec3::ZERO, Vec3::Y)
}

fn check_plan(plan: FramePlan, stats: VisibilityStats, extent: [u32; 2]) {
    assert_eq!((plan.frame, plan.attempt), (stats.frame, stats.attempt));
    assert_eq!(plan.allocation, extent);
    assert_eq!(plan.output, extent);
    assert_eq!(plan.content, [0, 0, extent[0], extent[1]]);
    assert_eq!(
        (
            plan.jitter_pixels,
            plan.timing.predicted_display,
            plan.timing.gpu_interval
        ),
        ([0.0; 2], None, None)
    );
    for (sample, source) in [
        (plan.timing.sampled, FrameTimeSource::HostSample),
        (plan.timing.submitted, FrameTimeSource::Submission),
        (plan.timing.completed, FrameTimeSource::Completion),
    ] {
        let sample = sample.expect("native timing proof");
        assert_eq!(
            (sample.clock, sample.source),
            (FrameClock::AppleMonotonic, source)
        );
        assert!(sample.nanos >= plan.timing.sampled.unwrap().nanos);
    }
    let color = plan.product(FrameProductKind::SceneColor).unwrap();
    assert_eq!(
        (color.frame, color.attempt, color.version),
        (plan.frame, plan.attempt, plan.output_id)
    );
    assert_eq!(
        (color.extent, color.format, color.content),
        (extent, plan.format, plan.content)
    );
    assert_eq!(color.usage, wgpu::TextureUsages::RENDER_ATTACHMENT);
    assert!(color.allocation.is_none());
    let mut allocated = Vec::new();
    for (kind, format, aspect) in [
        (
            FrameProductKind::Depth,
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureAspect::DepthOnly,
        ),
        (
            FrameProductKind::Id,
            wgpu::TextureFormat::Rg32Uint,
            wgpu::TextureAspect::All,
        ),
    ] {
        let product = plan.product(kind);
        if stats.effective == VisibilityMode::Visibility {
            let product = product.unwrap();
            assert_eq!(
                (product.frame, product.attempt, product.version),
                (plan.frame, plan.attempt, plan.output_id)
            );
            assert_eq!(
                (
                    product.extent,
                    product.content,
                    product.format,
                    product.aspect,
                    product.samples
                ),
                (extent, plan.content, format, aspect, 1)
            );
            assert_eq!(
                product.usage,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
            );
            let lease = product.allocation.unwrap();
            assert_eq!(
                (lease.owner, lease.device_generation),
                (plan.frame.owner, plan.frame.device_generation)
            );
            allocated.push(lease);
        } else {
            assert_eq!(product, None);
        }
    }
    if let [a, b] = allocated.as_slice() {
        assert_ne!(a, b);
    }
    for unproduced in [
        FrameProductKind::Motion,
        FrameProductKind::Reactive,
        FrameProductKind::History,
    ] {
        assert_eq!(plan.product(unproduced), None);
    }
}

#[test]
fn apple_visibility_products_follow_native_admission_and_recovery() {
    use visibility_fixture::{KEY, SOURCE};
    let mut rig = Rig::new();
    let cap = Cost {
        cpu: 128 << 20,
        staging: 16 << 20,
        gpu: 32 << 20,
        slots: 512,
    };
    let hub = StreamHub::new(Budget::new(cap), StreamLimits::default()).unwrap();
    hub.open(
        Arc::new(MemorySource::new(SOURCE, visibility_fixture::pack())),
        PackLimits::default(),
    )
    .unwrap();
    let (mut painter, mut client) = ScenePainter::new(ScenePainterConfig {
        render: RenderSettings {
            sample_count: 1,
            ..Default::default()
        },
        ..ScenePainterConfig::default()
    });
    assert!(painter.frame_plan().is_none());
    painter.set_cooked_rebuild_budget(cap);
    painter
        .set_visibility_mode(VisibilityMode::Visibility)
        .unwrap();
    painter
        .set_cluster_options(
            ClusterOptions::new(ClusterMode::Indirect).with_feedback(ClusterFeedback::Desktop),
        )
        .unwrap();
    painter
        .attach_streaming(&hub, Budget::new(cap), SessionLimits::default())
        .unwrap();
    painter.enable_cooked(TextureLimits::default()).unwrap();
    painter.load_cooked(SOURCE, KEY).unwrap();
    client.set_camera(visibility_camera(2.5)).unwrap();
    client
        .set_clear_color(Color::new(0.02, 0.04, 0.06, 1.0))
        .unwrap();
    client
        .set_ambient_light(AmbientLight::new(Color::WHITE, 0.29))
        .unwrap();
    let probe = Arc::new(Mutex::new(VisibilityProbe::default()));
    let accepted = || probe.lock().unwrap().accepted.unwrap();
    let mut painter: Box<dyn Painter> = Box::new(VisibilityControl {
        painter,
        probe: probe.clone(),
    });
    rig.backend.device_ready(&mut painter);
    let start = Instant::now();
    let settle = |rig: &mut Rig, painter: &mut Box<dyn Painter>, client: &crate::SceneClient| {
        loop {
            rig.frame(painter, false);
            if probe.lock().unwrap().accepted.is_some_and(|(_, stats)| {
                stats.effective == VisibilityMode::Visibility && stats.pages == 2
            }) && client
                .cooked_texture_info(SOURCE, KEY, 0)
                .and_then(|info| info.image)
                .is_some_and(|image| image.visible_use && image.source_base == 0)
            {
                return;
            }
            assert!(
                start.elapsed() < TIMEOUT,
                "{:?}",
                probe.lock().unwrap().accepted
            );
        }
    };
    settle(&mut rig, &mut painter, &client);
    let stable = Instant::now();
    let (visible, plan, stats) = loop {
        let pixels = rig.frame(&mut painter, true).unwrap();
        let (plan, stats) = accepted();
        if plan.reset == HistoryReset::None {
            break (pixels, plan, stats);
        }
        assert!(stable.elapsed() < TIMEOUT, "{plan:?}");
    };
    check_plan(plan, stats, [SIDE; 2]);
    assert_eq!(stats.input, ClusterMode::Indirect);
    assert_eq!(stats.readback_bytes, 0);
    assert_eq!(
        stats.attachment_bytes,
        u64::from(SIDE) * u64::from(SIDE) * 12
    );
    assert_eq!(plan.reset, HistoryReset::None);
    assert_eq!(plan.previous_view_projection, Some(plan.view_projection));
    let texture = client
        .cooked_texture_info(SOURCE, KEY, 0)
        .unwrap()
        .image
        .unwrap();

    rig.record(&mut painter);
    let native_commits = rig.ledger.diagnostics().committed;
    rig.gate.close(crate::CloseReason::Resign, sys::now);
    assert!(rig.gate.admit(rig.epoch).is_none());
    rig.backend.drop_commands();
    rig.backend.drop_texture();
    rig.backend.frame_dropped(&mut painter);
    rig.ledger.drop_frame(rig.next_frame - 1);
    assert_eq!(rig.ledger.diagnostics().committed, native_commits);
    assert_eq!(accepted().0, plan);
    rig.epoch = rig.gate.open().unwrap();
    rig.frame(&mut painter, false);
    let (reopened, _) = accepted();
    assert_ne!(reopened.output_id, plan.output_id);
    assert_eq!(reopened.reset, HistoryReset::Dropped);
    assert!(reopened.previous_view_projection.is_none());

    probe.lock().unwrap().upload_limit = Some(Some(550));
    let forward = rig.frame(&mut painter, true).unwrap();
    let (reference, stats) = accepted();
    assert_eq!(
        (stats.effective, stats.reason),
        (VisibilityMode::Forward, VisibilityReason::Budget)
    );
    check_plan(reference, stats, [SIDE; 2]);
    assert_eq!(
        client.cooked_texture_info(SOURCE, KEY, 0).unwrap().image,
        Some(texture)
    );
    let background = &forward[..4];
    let mut foreground = 0;
    let mut mismatch = 0;
    let mut max_error = 0;
    for (a, b) in visible
        .as_chunks::<4>()
        .0
        .iter()
        .zip(forward.as_chunks::<4>().0)
    {
        assert_eq!(a == background, b == background);
        foreground += usize::from(a != background);
        mismatch += usize::from(a != b);
        max_error = max_error.max(a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).max().unwrap());
    }
    assert!(foreground > 1000);
    println!(
        "R10 Apple PBR: {foreground} foreground pixels, {mismatch} differing, max channel delta {max_error}"
    );

    probe.lock().unwrap().upload_limit = Some(None);
    client.set_camera(visibility_camera(1.4)).unwrap();
    rig.frame(&mut painter, false);
    let (clipped, stats) = accepted();
    assert_eq!(
        (stats.effective, stats.reason),
        (VisibilityMode::Forward, VisibilityReason::Clipping)
    );
    assert_eq!((stats.attachment_bytes, stats.upload_bytes), (0, 0));
    check_plan(clipped, stats, [SIDE; 2]);

    client.set_camera(visibility_camera(2.5)).unwrap();
    rig.frame(&mut painter, false);
    let (camera, _) = accepted();
    assert_eq!(camera.reset, HistoryReset::Camera);
    assert_eq!(camera.previous_view_projection, None);

    rig.backend.configure((160, 176));
    rig.frame(&mut painter, false);
    let (resized, stats) = accepted();
    assert_eq!(resized.reset, HistoryReset::Output);
    check_plan(resized, stats, [160, 176]);

    rig.backend.service(&mut painter, false);
    rig.replace_surface((160, 176));
    rig.frame(&mut painter, false);
    let (reattached, stats) = accepted();
    assert_ne!(reattached.surface_generation, resized.surface_generation);
    assert!(reattached.previous_view_projection.is_none());
    check_plan(reattached, stats, [160, 176]);

    let before_idle = rig.ledger.diagnostics().committed;
    let reads = hub.stats().read_bytes;
    thread::sleep(Duration::from_millis(1050));
    assert_eq!(rig.ledger.diagnostics().committed, before_idle);
    assert_eq!(hub.stats().read_bytes, reads);
    rig.frame(&mut painter, false);
    assert_eq!(accepted().0.reset, HistoryReset::Idle);

    rig.backend.lose();
    rig.backend.device_lost(&mut painter);
    assert!(probe.lock().unwrap().accepted.is_none());
    rig.backend.drop_surface();
    rig.backend.park_device();
    rig.replace_surface((SIDE, SIDE));
    let section = rig.gate.admit(rig.epoch).unwrap();
    rig.ledger
        .section_begin(SectionKind::Rebuild, rig.epoch, rig.epoch);
    rig.backend.open_device(&section).unwrap();
    rig.ledger.section_end(Present::NotApplicable);
    drop(section);
    rig.backend.configure((SIDE, SIDE));
    rig.backend.device_ready(&mut painter);
    settle(&mut rig, &mut painter, &client);
    let (rebuilt, stats) = accepted();
    assert_ne!(
        rebuilt.frame.device_generation,
        reattached.frame.device_generation
    );
    check_plan(rebuilt, stats, [SIDE; 2]);

    probe.lock().unwrap().requested = Some(VisibilityMode::Forward);
    rig.frame(&mut painter, false);
    let (reference, stats) = accepted();
    assert_eq!(
        (stats.effective, stats.reason),
        (VisibilityMode::Forward, VisibilityReason::Reference)
    );
    check_plan(reference, stats, [SIDE; 2]);
    probe.lock().unwrap().requested = Some(VisibilityMode::Disabled);
    rig.frame(&mut painter, false);
    assert!(probe.lock().unwrap().accepted.is_none());
    let diagnostics = rig.ledger.diagnostics();
    assert_eq!(diagnostics.committed, diagnostics.completed);
    assert_eq!(diagnostics.commits_after_close, 0);
    assert_eq!(diagnostics.commits_outside_sections, 0);
    assert_eq!(diagnostics.created_after_close, 0);
    assert_eq!(diagnostics.missing, None);
    assert_eq!(diagnostics.errored, 0);
    assert_eq!(client.poll_error(), None);
    println!(
        "R10 Apple real accepted lifecycle: {} completions",
        diagnostics.completed
    );
    rig.backend.drop_surface();
    hub.close();
}
