//! Registered Apple R10 painter, including the host's zero-drawable branch.
#![cfg(target_os = "macos")]

#[path = "metal_stream_cluster/visibility_fixture.rs"]
mod fixture;

use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use engine_core::Camera;
use engine_core::math::Vec3;
use engine_ios::{
    Destroyed, Halt, HostConfig, PaintError, PaintFrame, Painter, Phase, RenderMode, ScenePainter,
    ScenePainterConfig, UploadSink, View, app_phase, configure, destroy, detach, diagnostics, now,
    register_painter, status, tick, unregister_painter, wake,
};
use engine_render::streaming::session::SessionLimits;
use engine_render::streaming::texture::TextureLimits;
use engine_render::streaming::{Budget, Cost, MemorySource, PackLimits, StreamHub, StreamLimits};
use engine_render::visibility::{FramePlan, FrameProductKind, VisibilityMode, VisibilityStats};
use engine_render::{RenderSettings, ext};
use objc2::rc::Retained;
use objc2_quartz_core::CAMetalLayer;

struct Probe {
    painter: ScenePainter,
    accepted: Arc<Mutex<Option<(FramePlan, VisibilityStats)>>>,
}

impl Painter for Probe {
    fn device_ready(&mut self, gpu: ext::Gpu<'_>, format: wgpu::TextureFormat) {
        self.painter.device_ready(gpu, format);
    }

    fn device_lost(&mut self) {
        self.painter.device_lost();
    }

    fn wants_frame(&mut self) -> bool {
        self.painter.wants_frame()
    }

    fn encode(&mut self, frame: &mut PaintFrame<'_>) -> Result<(), PaintError> {
        self.painter.encode(frame)
    }

    fn upload(&mut self, sink: &UploadSink<'_>) {
        self.painter.upload(sink);
    }

    fn frame_dropped(&mut self) {
        self.painter.frame_dropped();
    }

    fn service(&mut self) -> bool {
        let more = self.painter.service();
        *self.accepted.lock().unwrap() = self
            .painter
            .frame_plan()
            .zip(self.painter.visibility_stats());
        more
    }
}

#[track_caller]
fn wait(label: &str, mut ready: impl FnMut() -> bool) {
    let started = Instant::now();
    while !ready() {
        assert!(
            status().halt == Halt::None && started.elapsed() < Duration::from_secs(12),
            "{label}: {:?} {:?}",
            status(),
            diagnostics()
        );
        thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn registered_apple_visibility_resumes_after_zero_drawable_without_stale_products() {
    assert!(configure(HostConfig {
        render_mode: RenderMode::OnDemand,
        ..Default::default()
    }));
    app_phase(Phase::Active);
    let device = Budget::new(Cost {
        cpu: 128 << 20,
        gpu: 32 << 20,
        staging: 8 << 20,
        slots: 128,
    });
    let hub = StreamHub::new(Budget::new(device.cap()), StreamLimits::default()).unwrap();
    hub.open(
        Arc::new(MemorySource::new(fixture::SOURCE, fixture::pack())),
        PackLimits::default(),
    )
    .unwrap();
    let (mut painter, mut client) = ScenePainter::new(ScenePainterConfig {
        render: RenderSettings {
            sample_count: 1,
            ..Default::default()
        },
        ..Default::default()
    });
    painter
        .set_visibility_mode(VisibilityMode::Visibility)
        .unwrap();
    painter
        .attach_streaming(&hub, device, SessionLimits::default())
        .unwrap();
    painter.enable_cooked(TextureLimits::default()).unwrap();
    painter.load_cooked(fixture::SOURCE, fixture::KEY).unwrap();
    client
        .set_camera(Camera::orthographic(2.5, 0.1, 10.0).looking_at(
            Vec3::Z * 3.0,
            Vec3::ZERO,
            Vec3::Y,
        ))
        .unwrap();

    let accepted = Arc::new(Mutex::new(None));
    let snapshot = || *accepted.lock().unwrap();
    let id = register_painter(Box::new(Probe {
        painter,
        accepted: accepted.clone(),
    }));
    let layer = CAMetalLayer::new();
    let draw = |size| {
        // SAFETY: the layer is retained until the host has destroyed its last handle.
        unsafe {
            tick(
                Retained::as_ptr(&layer).cast_mut().cast(),
                View {
                    size,
                    in_window: true,
                    hidden: false,
                },
                1.0,
                id,
                now(),
            );
        }
    };
    let complete = || {
        diagnostics()
            .is_some_and(|d| d.frames_in_flight == 0 && d.ledger.committed == d.ledger.completed)
    };
    const SIZE: (u32, u32) = (192, 192);
    draw(SIZE);
    wait("registered native Visibility and full mip", || {
        complete()
            && snapshot().is_some_and(|(plan, stats)| {
                stats.effective == VisibilityMode::Visibility
                    && stats.pages == 2
                    && plan.timing.completed.is_some()
            })
            && client
                .cooked_texture_info(fixture::SOURCE, fixture::KEY, 0)
                .and_then(|info| info.image)
                .is_some_and(|image| image.source_base == 0 && image.visible_use)
    });
    // Ask for a warmed fence after all R7/R8 changes before closing drawable availability.
    let older = snapshot().unwrap().0.output_id;
    client.request_frame();
    wake();
    wait("warm frame has retired", || {
        complete() && snapshot().is_some_and(|(plan, _)| plan.output_id != older)
    });
    let (previous, _) = snapshot().unwrap();
    draw((0, 0));
    let presented = status().presented;
    let committed = diagnostics().unwrap().ledger.committed;
    client.request_frame();
    wake();
    thread::sleep(Duration::from_millis(80));
    assert_eq!(status().presented, presented);
    assert_eq!(diagnostics().unwrap().ledger.committed, committed);
    assert_eq!(snapshot().unwrap().0.output_id, previous.output_id);
    draw(SIZE);
    wait("native positive fresh visibility after zero size", || {
        complete()
            && snapshot().is_some_and(|(plan, stats)| {
                stats.effective == VisibilityMode::Visibility
                    && plan.output_id != previous.output_id
                    && plan.timing.completed.is_some()
            })
    });
    let (next, stats) = snapshot().unwrap();
    assert_eq!(next.previous_view_projection, None);
    assert_eq!((next.frame, next.attempt), (stats.frame, stats.attempt));
    let products = |plan: FramePlan| plan.product(FrameProductKind::Id).unwrap();
    assert_ne!(products(previous).allocation, products(next).allocation);
    assert_eq!(products(next).version, next.output_id);
    assert_eq!(next.output, [192, 192]);
    let handle = status().handle;
    detach(handle);
    wait("native surface retired", || {
        destroy(handle) == Destroyed::Retired
    });
    unregister_painter(id);
    hub.close();
    let d = diagnostics().unwrap();
    assert_eq!(d.ledger.commits_after_close, 0);
    assert_eq!(d.ledger.commits_outside_sections, 0);
    assert_eq!(d.ledger.created_after_close, 0);
    assert_eq!(d.ledger.missing, None);
    assert_eq!(client.poll_error(), None);
    println!(
        "registered R10 zero extent kept frame {:?}; positive reopen accepted {:?}",
        previous.frame, next.frame
    );
}
