//! A windowless Metal layer, the real host's frame gate and observer, and a slow pack source.
#![cfg(all(target_vendor = "apple", target_os = "macos"))]

use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use engine_core::glam::{Mat4, Vec2};
use engine_core::{Color, primitives};
use engine_ios::time::Nanos;
use engine_ios::{
    BufferId, CloseReason, Destroyed, Halt, HostConfig, MaterialSpec, PaintError, PaintFrame,
    Painter, PainterId, Phase, RenderMode, ScenePainter, ScenePainterConfig, State, UploadSink,
    View, app_phase, close, configure, destroy, detach, diagnostics, now, register_painter,
    request_frame, set_render_mode, simulate_device_loss, status, tick, unregister_painter, wake,
};
use engine_render::streaming::session::{SessionLimits, SessionStats};
use engine_render::streaming::{
    Budget, Cost, Key, PackLimits, PackWriter, PageSpec, ResourceKey, Source, SourceId, StreamHub,
    StreamLimits,
};
use engine_render::{FrameContext, FrameHooks, FullscreenPass, FullscreenPassDesc, MeshUsage, ext};
use objc2::rc::Retained;
use objc2_metal::MTLBuffer;
use objc2_quartz_core::CAMetalLayer;

const SIDE: u32 = 32;
const BOUND: Duration = Duration::from_secs(10);
const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const YELLOW: [f32; 4] = [1.0, 1.0, 0.0, 1.0];
const CYAN: [f32; 4] = [0.0, 1.0, 1.0, 1.0];
const MAGENTA: [f32; 4] = [1.0, 0.0, 1.0, 1.0];

const MATERIAL_SHADER: &str = r"
@group(2) @binding(0) var<storage, read> color: vec4<f32>;
@vertex fn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(position, 1.0);
}
@fragment fn fs_main() -> @location(0) vec4<f32> { return color; }
";
const PRESENT_SHADER: &str = r"
@group(0) @binding(0) var source: texture_2d<f32>;
@fragment fn fs_main(input: FullscreenVertex) -> @location(0) vec4<f32> {
    return fullscreen_output(textureLoad(source, vec2<i32>(input.position.xy), 0));
}
";
const READ_SHADER: &str = r"
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> color: vec4<f32>;
@compute @workgroup_size(1) fn main() {
    color = textureLoad(source, vec2<i32>(textureDimensions(source) / 2), 0);
}
";

fn pixel(color: [f32; 4]) -> Vec<u8> {
    color.into_iter().flat_map(f32::to_le_bytes).collect()
}

struct Readback {
    _allocation: wgpu::Buffer,
    address: usize,
    recorded: Nanos,
}

impl Readback {
    fn after_completion(&self) -> [f32; 4] {
        // SAFETY: the owner below waits on the host's observed section completion, and each
        // frame writes a fresh shared Metal allocation. The wgpu buffer keeps it alive.
        unsafe { (self.address as *const [f32; 4]).read() }
    }
}

struct ReadColor(Arc<Mutex<Option<Readback>>>);

impl FrameHooks for ReadColor {
    fn intermediate_format(&self) -> Option<wgpu::TextureFormat> {
        Some(wgpu::TextureFormat::Rgba8Unorm)
    }

    fn after_main_pass(&mut self, ctx: &mut FrameContext<'_>) {
        // SAFETY: the hook only allocates and records into the frame it received. Every copy
        // goes in the host's existing frame submission. The CPU checks the observer first.
        let frame = unsafe { ctx.trusted() };
        let shader = frame
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("stream test pixel"),
                source: wgpu::ShaderSource::Wgsl(READ_SHADER.into()),
            });
        let pipeline = frame
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("stream test pixel"),
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let buffer = |usage| {
            frame.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("stream test pixel"),
                size: 16,
                usage,
                mapped_at_creation: false,
            })
        };
        let storage = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let result = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let group = frame.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("stream test pixel"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(frame.scene_color),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: storage.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = frame.encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        frame
            .encoder
            .copy_buffer_to_buffer(&storage, 0, &result, 0, 16);
        // SAFETY: request this backend's shared readback allocation and record its address for
        // the test owner, which reads after verified completion and never resubmits it.
        let native = unsafe { result.as_hal::<wgpu::hal::api::Metal>() }.expect("Metal");
        let address = native.raw_handle().contents().as_ptr() as usize;
        drop(native);
        *self.0.lock().unwrap() = Some(Readback {
            _allocation: result,
            address,
            recorded: now(),
        });
        let mut pass = FullscreenPass::new(
            ctx.gpu,
            &FullscreenPassDesc {
                label: "stream test output",
                fragment_wgsl: PRESENT_SHADER,
                fragment_entry: None,
                format: ctx.output_format,
                blend: None,
                bind_group_layouts: None,
            },
        )
        .unwrap();
        let layout = pass.bind_group_layout(0).unwrap();
        let sampled = ctx
            .gpu
            .create_bind_group(
                Some("stream test output"),
                &layout,
                &[ext::BindEntry::texture_view(0, ctx.scene_color)],
            )
            .unwrap();
        pass.draw_to_output(ctx, &[(&sampled).into()], Some(wgpu::Color::BLACK))
            .unwrap();
    }
}

#[derive(Clone, Copy)]
struct Read {
    offset: u64,
    length: usize,
}

struct SlowSource {
    id: SourceId,
    bytes: Vec<u8>,
    start: Sender<Read>,
    release: Mutex<Receiver<()>>,
}

impl Source for SlowSource {
    fn id(&self) -> SourceId {
        self.id
    }

    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        if dst.len() == 16 {
            self.start
                .send(Read {
                    offset,
                    length: dst.len(),
                })
                .unwrap();
            self.release.lock().unwrap().recv_timeout(BOUND).unwrap();
        }
        let offset = offset as usize;
        dst.copy_from_slice(&self.bytes[offset..offset + dst.len()]);
        Ok(())
    }
}

fn new_budget() -> Budget {
    Budget::new(Cost {
        cpu: 1 << 24,
        staging: 512,
        gpu: 256,
        slots: 128,
    })
}

fn packed_pages() -> ([ResourceKey; 4], Vec<u8>) {
    let source = SourceId {
        namespace: 849,
        version: 1,
    };
    let keys = std::array::from_fn(|part| ResourceKey {
        source,
        key: Key {
            asset: 1,
            revision: 1,
            variant: 0,
            kind: 1,
            part: part as u32,
        },
    });
    let colors = [GREEN, BLUE, YELLOW, CYAN].map(pixel);
    let specs = keys.map(|key| [PageSpec::whole(key.key, 16)]);
    let mut pack = PackWriter::new(PackLimits::default());
    for (bytes, specs) in colors.iter().zip(&specs) {
        pack.push_blob(bytes, specs).unwrap();
    }
    let directory = std::env::var_os("CARGO_TARGET_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let path = directory.join(format!("metal-streaming-{}.pack", std::process::id()));
    pack.finish(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    (keys, bytes)
}

struct Hold {
    reached: Sender<()>,
    finish: Receiver<()>,
}

impl Hold {
    fn wait(self) {
        self.reached.send(()).unwrap();
        self.finish.recv_timeout(BOUND).unwrap();
    }
}

fn hold() -> (Hold, Receiver<()>, Sender<()>) {
    let (reached, wait) = mpsc::channel();
    let (release, finish) = mpsc::channel();
    (Hold { reached, finish }, wait, release)
}

enum Action {
    Bind(ResourceKey),
    Trim,
    HoldEncode(Hold),
    HoldUpload(Hold),
    Recover(Budget),
}

struct Controls {
    painter: ScenePainter,
    buffer: BufferId,
    actions: Receiver<Action>,
    stats: Arc<Mutex<SessionStats>>,
    dropped: Arc<AtomicBool>,
    encode_hold: Option<Hold>,
    upload_hold: Option<Hold>,
    replacement: Option<Budget>,
}

impl Drop for Controls {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::Release);
    }
}

impl Painter for Controls {
    fn device_ready(&mut self, gpu: ext::Gpu<'_>, format: wgpu::TextureFormat) {
        self.painter.device_ready(gpu, format);
        if let Some(budget) = self.replacement.take() {
            self.painter.replace_streaming_device(budget).unwrap();
        }
    }

    fn device_lost(&mut self) {
        self.painter.device_lost();
    }

    fn service(&mut self) -> bool {
        while let Ok(action) = self.actions.try_recv() {
            match action {
                Action::Bind(key) => self.painter.bind_stream_buffer(self.buffer, key).unwrap(),
                Action::Trim => assert_eq!(self.painter.trim_streaming(0), 16),
                Action::HoldEncode(hold) => self.encode_hold = Some(hold),
                Action::HoldUpload(hold) => self.upload_hold = Some(hold),
                Action::Recover(budget) => self.replacement = Some(budget),
            }
        }
        let backlog = self.painter.service();
        *self.stats.lock().unwrap() = self.painter.streaming_stats().unwrap();
        backlog
    }

    fn wants_frame(&mut self) -> bool {
        self.painter.wants_frame()
    }

    fn encode(&mut self, frame: &mut PaintFrame<'_>) -> Result<(), PaintError> {
        self.painter.encode(frame)?;
        if let Some(hold) = self.encode_hold.take() {
            hold.wait();
        }
        Ok(())
    }

    fn upload(&mut self, sink: &UploadSink<'_>) {
        self.painter.upload(sink);
        if let Some(hold) = self.upload_hold.take() {
            *self.stats.lock().unwrap() = self.painter.streaming_stats().unwrap();
            hold.wait();
        }
    }

    fn frame_dropped(&mut self) {
        self.painter.frame_dropped();
    }
}

struct App {
    layer: Retained<CAMetalLayer>,
    painter: PainterId,
}

impl App {
    fn tick(&self) {
        let view = View {
            in_window: true,
            hidden: false,
            size: (SIDE, SIDE),
        };
        // SAFETY: App holds the layer through every tick and generation teardown.
        unsafe {
            tick(
                Retained::as_ptr(&self.layer).cast_mut().cast(),
                view,
                1.0,
                self.painter,
                now(),
            )
        };
    }

    fn retire(&self) {
        let handle = status().handle;
        detach(handle);
        wait("surface retirement", || {
            destroy(handle) == Destroyed::Retired
        });
    }
}

#[track_caller]
fn wait(label: &str, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(
            start.elapsed() < BOUND,
            "{label}: {:?} {:?}",
            status(),
            diagnostics()
        );
        thread::sleep(Duration::from_millis(2));
    }
}

struct CompletedFrames {
    readback: Arc<Mutex<Option<Readback>>>,
    committed: u64,
}

impl CompletedFrames {
    #[track_caller]
    fn frame(&mut self, label: &str, total: u64, color: [f32; 4]) {
        wait(label, || {
            let recorded = self
                .readback
                .lock()
                .unwrap()
                .as_ref()
                .map(|read| read.recorded);
            status().presented >= total
                && diagnostics().is_some_and(|d| {
                    recorded.is_some_and(|recorded| {
                        d.ledger
                            .recent_epochs
                            .iter()
                            .any(|epoch| epoch.last_commit >= recorded)
                    }) && d.ledger.committed >= self.committed + 2
                        && d.ledger.completed + d.ledger.errored == d.ledger.committed
                        && d.frames_in_flight == 0
                })
        });
        self.committed = diagnostics().unwrap().ledger.committed;
        assert_eq!(status().presented, total, "{label}");
        assert_eq!(
            self.readback
                .lock()
                .unwrap()
                .take()
                .unwrap()
                .after_completion(),
            color,
            "{label}"
        );
    }
}

fn no_frame(total: u64) {
    let committed = diagnostics().unwrap().ledger.committed;
    thread::sleep(Duration::from_millis(120));
    assert_eq!(status().presented, total);
    assert_eq!(diagnostics().unwrap().ledger.committed, committed);
}

#[test]
fn streamed_storage_updates_the_real_host_at_idle_and_retires_only_with_ledger_proof() {
    assert!(configure(HostConfig {
        render_mode: RenderMode::OnDemand,
        ..HostConfig::default()
    }));
    app_phase(Phase::Active);
    let (keys, bytes) = packed_pages();
    let hub = StreamHub::new(new_budget(), StreamLimits::default()).unwrap();
    let budget = new_budget();
    let (start, reads) = mpsc::channel();
    let (release, proceed) = mpsc::channel();
    let source = Arc::new(SlowSource {
        id: keys[0].source,
        bytes,
        start,
        release: Mutex::new(proceed),
    });

    let (mut painter, mut client) = ScenePainter::new(ScenePainterConfig::default());
    let shader = client
        .create_shader("streamed color", MATERIAL_SHADER)
        .unwrap();
    let buffer = client.create_buffer(pixel(RED)).unwrap();
    let mut material = MaterialSpec::custom(shader);
    material.buffers.push(buffer);
    let material = client.create_material(material).unwrap();
    let mesh = client
        .create_mesh(primitives::quad(Vec2::ONE), MeshUsage::Static)
        .unwrap();
    client.create_node(mesh, material, Mat4::IDENTITY).unwrap();
    client.set_clear_color(Color::BLACK).unwrap();
    let readback = Arc::new(Mutex::new(None));
    client.set_frame_hooks(Some(Box::new(ReadColor(readback.clone()))));
    let mut captured = CompletedFrames {
        readback,
        committed: 0,
    };
    let mut session_limits = SessionLimits::default();
    session_limits.max_frames = 1;
    painter
        .attach_streaming(&hub, budget.clone(), session_limits)
        .unwrap();
    painter.bind_stream_buffer(buffer, keys[0]).unwrap();
    let limits = PackLimits {
        max_entries: 4,
        max_dependencies: 0,
        ..PackLimits::default()
    };
    hub.open(source, limits).unwrap();
    let (actions, inbox) = mpsc::channel();
    let stats = Arc::new(Mutex::new(SessionStats::default()));
    let dropped = Arc::new(AtomicBool::new(false));
    let app = App {
        layer: CAMetalLayer::new(),
        painter: register_painter(Box::new(Controls {
            painter,
            buffer,
            actions: inbox,
            stats: stats.clone(),
            dropped: dropped.clone(),
            encode_hold: None,
            upload_hold: None,
            replacement: None,
        })),
    };
    let send = |action| {
        actions.send(action).unwrap();
        wake();
    };
    let finish_read = |key| {
        let read = reads.recv_timeout(BOUND).unwrap();
        let entry = hub.entry(key).unwrap();
        assert_eq!((read.offset, read.length), (entry.offset, 16));
        release.send(()).unwrap();
    };

    wait("opening", || {
        app.tick();
        status().presented > 0
    });
    captured.frame("CPU fallback", 1, RED);
    no_frame(1);
    let requested = client.stats().requested;
    let pressure = budget
        .reserve(Cost {
            gpu: budget.cap().gpu,
            ..Cost::default()
        })
        .unwrap();
    finish_read(keys[0]);
    wait(
        "green page is ready but waiting on the device ledger",
        || stats.lock().unwrap().ready_buffers == 1,
    );
    no_frame(1);
    drop(pressure);
    captured.frame(
        "green page after budget wake, without a UI wake or display link",
        2,
        GREEN,
    );
    assert_eq!(client.stats().requested, requested);
    assert_eq!(stats.lock().unwrap().resident_bytes, 16);
    assert_eq!(budget.used().staging, 0);
    no_frame(2);
    let streamed_upload = client.stats().upload_bytes_last_frame;
    set_render_mode(RenderMode::Continuous);
    send(Action::Bind(keys[1]));
    no_frame(2);
    let (hold_upload, reached, proceed) = hold();
    send(Action::HoldUpload(hold_upload));
    request_frame();
    reached.recv_timeout(BOUND).unwrap();
    let reference = captured.readback.lock().unwrap().take().unwrap();
    let reference_upload = client.stats().upload_bytes_last_frame;
    assert_eq!(streamed_upload - reference_upload, 16);
    let in_flight = *stats.lock().unwrap();
    assert_eq!(in_flight.held_frames, 1);
    assert_eq!(in_flight.resident_bytes, 16);
    assert_eq!(
        status().presented,
        2,
        "the reference frame has yet to submit"
    );

    let source_bytes_before = hub.stats().read_bytes;
    finish_read(keys[1]);
    wait(
        "blue page read while the reference frame holds the sole receipt slot",
        || hub.stats().read_bytes == source_bytes_before + 16,
    );
    proceed.send(()).unwrap();
    // With the sole slot held by the reference frame, progress has no other UI or
    // display-link event to depend on. Both readbacks wait for observed GPU completion.
    captured.frame("continuous upgrade after the last slot retires", 4, BLUE);
    assert_eq!(reference.after_completion(), GREEN);
    assert_eq!(client.stats().requested, requested);
    assert_eq!(
        client.stats().upload_bytes_last_frame - reference_upload,
        16
    );
    assert_eq!(hub.stats().read_bytes - source_bytes_before, 16);
    assert_eq!(stats.lock().unwrap().held_frames, 0);
    no_frame(4);
    set_render_mode(RenderMode::OnDemand);

    let (hold_encode, reached, proceed) = hold();
    send(Action::HoldEncode(hold_encode));
    send(Action::Bind(keys[2]));
    finish_read(keys[2]);
    reached.recv_timeout(BOUND).unwrap();
    let before_drop = client.stats().upload_bytes_total;
    close(CloseReason::Resign);
    app_phase(Phase::Background);
    proceed.send(()).unwrap();
    wait("encoded frame dropped before admission", || {
        client.stats().frames_dropped > 0
    });
    assert_eq!(client.stats().upload_bytes_total, before_drop);
    assert!(client.stats().deferred_bytes >= 16);
    no_frame(4);
    app_phase(Phase::Active);
    wait("reopening", || {
        app.tick();
        status().presented >= 5
    });
    captured.frame("yellow page deferred across background", 5, YELLOW);
    assert!(client.stats().deferred_bytes_total >= 16);
    assert_eq!(client.stats().deferred_bytes, 0);

    send(Action::Trim);
    captured.frame("trim restored CPU fallback", 6, RED);
    assert_eq!(stats.lock().unwrap().resident_buffers, 0);
    assert_eq!(budget.used().gpu, 0);

    send(Action::Bind(keys[3]));
    let stale = reads.recv_timeout(BOUND).unwrap();
    assert_eq!(hub.entry(keys[3]).unwrap().offset, stale.offset);
    client.update_buffer(buffer, 0, pixel(MAGENTA)).unwrap();
    wake();
    captured.frame("CPU write invalidated an in-flight page", 7, MAGENTA);
    release.send(()).unwrap();
    no_frame(7);
    assert_eq!(stats.lock().unwrap().bindings, 0);

    let replacement = new_budget();
    send(Action::Recover(replacement.clone()));
    simulate_device_loss();
    wait("lost device", || status().state == State::DeviceLost);
    app.retire();
    wait("replacement device", || {
        app.tick();
        status().presented >= 8
    });
    captured.frame("recovered with current CPU fallback", 8, MAGENTA);
    assert_eq!(stats.lock().unwrap().bindings, 0);
    assert_eq!(budget.used().gpu, 0);

    let (held_upload, reached, proceed) = hold();
    send(Action::HoldUpload(held_upload));
    send(Action::Bind(keys[0]));
    reached.recv_timeout(BOUND).unwrap();
    assert!(replacement.used().gpu >= 16);
    close(CloseReason::Background);
    app_phase(Phase::Background);
    unregister_painter(app.painter);
    proceed.send(()).unwrap();
    wait("painter dropped in the background", || {
        dropped.load(Ordering::Acquire) && diagnostics().is_some_and(|d| d.frames_in_flight == 1)
    });
    assert_eq!(
        status().presented,
        9,
        "the already admitted frame and its present"
    );
    assert!(
        replacement.used().gpu >= 16,
        "retirement waits for the barrier outside background"
    );
    assert!(replacement.used().staging >= 16);
    app_phase(Phase::Inactive);
    wait("real section retires after painter removal", || {
        replacement.used().gpu == 0
    });
    assert_eq!(replacement.used().staging, 0);
    captured.frame("last submitted frame after unregister", 9, GREEN);
    app.retire();

    let counters = diagnostics().unwrap();
    assert_eq!(counters.halt, Halt::None);
    assert_eq!(counters.ledger.commits_after_close, 0);
    assert_eq!(counters.ledger.commits_outside_sections, 0);
    assert_eq!(counters.ledger.errored, 0);
    assert_eq!(counters.ledger.missing, None);
    assert!(client.poll_error().is_none(), "{:?}", client.poll_error());
    println!(
        "Metal stream: 9 presentations, 16-byte Continuous upgrade read and upload, {} committed buffers, three exact pages and a canceled read",
        counters.ledger.committed
    );
}
