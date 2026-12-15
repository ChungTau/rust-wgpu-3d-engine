//! The scene command queue while a view cannot draw, on this machine's GPU: a window-less
//! `CAMetalLayer`, the real render thread and wgpu on Metal. One test function, in order, because
//! the host is process-wide and this thread becomes its UI thread.
//!
//! 1. A scene is drawn, then its view is hidden, and the application keeps sending instance
//!    updates, many times the client's queue limit in all. The render thread applies them
//!    without drawing (`Painter::service`), so the bytes waiting stay within the limit (plus one
//!    command) and the only error the client ever returns is the recoverable `Busy`.
//! 2. The view is shown again: the last update is drawn.
//! 3. Last, because it halts the host for good: a painter whose encode makes the device report
//!    an error is told what the device said (`Painter::device_error`), and was given a device
//!    with passthrough shaders only in builds with `experimental-metal`.
#![cfg(target_vendor = "apple")]

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use engine_core::glam::{Mat4, Vec3};
use engine_core::{primitives, Camera, Color};
use engine_ios::{
    app_phase, configure, destroy, detach, now, register_painter, status, tick, wake, ClientError,
    Destroyed, Halt, HostConfig, MaterialSpec, PaintError, PaintTarget, Painter, PainterId, Phase,
    RenderMode, SceneCommand, ScenePainter, ScenePainterConfig, State, Status, Ticked, UploadSink,
    View,
};
use engine_render::{InstanceTransform, MeshUsage};
use objc2::rc::Retained;
use objc2_quartz_core::CAMetalLayer;

const TICK: Duration = Duration::from_millis(16);
const BOUND: Duration = Duration::from_secs(10);
/// The client's queue limit in this test: small, so that the updates exceed it many times.
const LIMIT: u64 = 1 << 20;
/// Instances per update, about 80 KiB.
const INSTANCES: usize = 1000;
/// Updates sent while the view is hidden: about 16 MiB, sixteen times the limit.
const UPDATES: usize = 200;

struct App {
    layer: Retained<CAMetalLayer>,
    painter: PainterId,
}

impl App {
    fn tick(&self, hidden: bool) -> Ticked {
        let view = View {
            in_window: true,
            hidden,
            size: (64, 64),
        };
        let layer = Retained::as_ptr(&self.layer).cast_mut().cast();
        // SAFETY: the layer is alive across the call; this struct holds it.
        unsafe { tick(layer, view, 1.0, self.painter, now()) }
    }

    #[track_caller]
    fn until(&self, what: &str, mut done: impl FnMut(&Status) -> bool) -> Status {
        let start = Instant::now();
        loop {
            let ticked = self.tick(false);
            let status = status();
            if done(&status) {
                return status;
            }
            assert!(
                start.elapsed() < BOUND,
                "{what}: not within {BOUND:?}: {ticked:?} {status:?}"
            );
            std::thread::sleep(TICK);
        }
    }
}

/// `count` instances at the origin, told apart by their tint.
fn instances(count: usize, shade: f32) -> Vec<InstanceTransform> {
    vec![
        InstanceTransform {
            transform: Mat4::IDENTITY,
            tint: Color::rgb(shade, 1.0 - shade, 0.5),
        };
        count
    ]
}

/// What the probe painter saw, from the render thread.
#[derive(Default)]
struct Seen {
    passthrough: Option<bool>,
    error: Option<String>,
}

/// A painter whose encode makes the device report a validation error.
struct Probe(Arc<Mutex<Seen>>);

impl Painter for Probe {
    fn device_ready(&mut self, device: &wgpu::Device, _: wgpu::TextureFormat) {
        let passthrough = device
            .features()
            .contains(wgpu::Features::PASSTHROUGH_SHADERS);
        self.0.lock().unwrap().passthrough = Some(passthrough);
    }

    fn device_lost(&mut self) {}

    fn wants_frame(&mut self) -> bool {
        true
    }

    fn encode(
        &mut self,
        device: &wgpu::Device,
        _: &PaintTarget<'_>,
    ) -> Result<wgpu::CommandBuffer, PaintError> {
        // Mapping for both reading and writing is invalid without a native-only feature: an
        // error outside any scope, which the host fails on.
        let _invalid = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("invalid on purpose"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::MAP_WRITE,
            mapped_at_creation: false,
        });
        let encoder = device.create_command_encoder(&Default::default());
        Ok(encoder.finish())
    }

    fn upload(&mut self, _: &UploadSink<'_>) {}

    fn device_error(&mut self, message: &str) {
        self.0.lock().unwrap().error = Some(message.to_owned());
    }
}

#[test]
fn a_hidden_view_keeps_the_command_queue_bounded() {
    assert!(configure(HostConfig {
        settle_ns: 50_000_000,
        render_mode: RenderMode::OnDemand,
        ..HostConfig::default()
    }));
    app_phase(Phase::Active);
    let (painter, mut client) = ScenePainter::new(ScenePainterConfig::default());
    let app = App {
        layer: CAMetalLayer::new(),
        painter: register_painter(Box::new(painter)),
    };
    client.set_queue_limit(LIMIT);
    let cube = client
        .create_mesh(primitives::cube(0.5), MeshUsage::Static)
        .unwrap();
    let lit = client
        .create_material(MaterialSpec::unlit(Color::WHITE))
        .unwrap();
    let node = client.create_node(cube, lit, Mat4::IDENTITY).unwrap();
    let camera = Camera::default().looking_at(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO, Vec3::Y);
    client.set_camera(camera).unwrap();
    let drawn = app.until("the first frame", |s| s.presented > 0 && client.is_idle());

    // 1. Hidden: nothing is drawn, every update is applied all the same.
    app.tick(true);
    let one = std::mem::size_of::<SceneCommand>() as u64
        + (INSTANCES * std::mem::size_of::<InstanceTransform>()) as u64;
    let (mut accepted, mut busy) = (0u64, 0u64);
    let start = Instant::now();
    let mut last = 0;
    for update in 0..UPDATES {
        // A different count each time, so the frame later shows which update it drew.
        last = INSTANCES - update % 7;
        loop {
            let shade = update as f32 / UPDATES as f32;
            match client.set_node_instances(node, Some(instances(last, shade))) {
                Ok(()) => break,
                Err(ClientError::Busy { queued, limit }) => {
                    assert_eq!(limit, LIMIT);
                    assert!(queued > 0);
                    busy += 1;
                    // The C ABI wakes the render thread after every change; this producer
                    // only does when it is refused, to outpace the render thread.
                    wake();
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(other) => panic!("only Busy is expected: {other}"),
            }
            assert!(
                start.elapsed() < BOUND,
                "update {update}: the queue did not drain while the view was hidden \
                 ({busy} refusals, {:?})",
                client.stats()
            );
        }
        accepted += one;
        if update % 20 == 0 {
            app.tick(true);
        }
    }
    assert!(accepted > 8 * LIMIT, "{accepted} bytes sent");
    let start = Instant::now();
    while client.stats().queued_commands > 0 {
        wake();
        assert!(start.elapsed() < BOUND, "drained: {:?}", client.stats());
        std::thread::sleep(Duration::from_millis(2));
    }
    let hidden = client.stats();
    println!(
        "hidden: {accepted} bytes in {UPDATES} updates, {busy} refusals, peak {} bytes \
         (limit {LIMIT})",
        hidden.peak_queued_bytes
    );
    assert!(
        hidden.peak_queued_bytes <= LIMIT + one,
        "peak {} beyond {LIMIT} + {one}",
        hidden.peak_queued_bytes
    );
    assert_eq!(hidden.queued_bytes, 0);
    assert_eq!(
        status().presented,
        drawn.presented,
        "nothing drawn while hidden"
    );
    assert_eq!(client.poll_error(), None);

    // 2. Shown again: the last update is what is drawn.
    let shown = app.until("drawn again", |s| {
        s.presented > drawn.presented && client.is_idle()
    });
    assert_eq!(shown.halt, Halt::None);
    assert_eq!(client.stats().instances as usize, last);
    assert_eq!(client.poll_error(), None);

    // 3. A device error halts the host, and the painter is told what it was.
    detach(shown.handle);
    app.until("dropped", |s| s.state.is_dropped());
    assert_eq!(destroy(shown.handle), Destroyed::Retired);
    let seen = Arc::new(Mutex::new(Seen::default()));
    let app = App {
        layer: app.layer,
        painter: register_painter(Box::new(Probe(Arc::clone(&seen)))),
    };
    let failed = app.until("failed", |s| s.halt == Halt::Failed);
    assert_ne!(failed.state, State::Retained);
    let seen = seen.lock().unwrap();
    let message = seen
        .error
        .as_deref()
        .expect("the painter heard of the error");
    println!("the device said: {message}");
    assert!(!message.is_empty());
    assert_eq!(
        seen.passthrough,
        Some(cfg!(feature = "experimental-metal")),
        "passthrough shaders only with the experimental feature"
    );
}
