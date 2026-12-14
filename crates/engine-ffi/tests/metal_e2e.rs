//! The C ABI end to end on this machine's GPU: a window-less `CAMetalLayer`, the host's render
//! thread and wgpu on Metal, driven only through the `w3d_*` functions, as an application would.
//! One test function, in order: the host is process-wide and this thread becomes its UI thread.
//!
//! A window-less layer on macOS is not an iPhone: this shows that the pieces work together on a
//! real Metal device, not what iOS does around the lifecycle.
#![cfg(target_vendor = "apple")]

use std::ffi::c_char;
use std::ptr::null;
use std::time::{Duration, Instant};

use engine_ffi::*;
use objc2::rc::Retained;
use objc2_quartz_core::CAMetalLayer;

const TICK: Duration = Duration::from_millis(16);
const BOUND: Duration = Duration::from_secs(10);

/// A storage-buffer palette indexed by a custom vertex attribute, scaled by a parameter block.
const PALETTE_WGSL: &str = r"
struct Frame { view_proj: mat4x4<f32> };
@group(0) @binding(0) var<uniform> frame: Frame;
struct Params { scale: vec4<f32> };
@group(1) @binding(0) var<uniform> params: Params;
@group(2) @binding(0) var<storage, read> palette: array<vec4<f32>>;

struct VertexOutput {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) slot: u32,
};

@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @location(5) slot: u32,
    @location(11) m0: vec4<f32>,
    @location(12) m1: vec4<f32>,
    @location(13) m2: vec4<f32>,
    @location(14) m3: vec4<f32>,
) -> VertexOutput {
    var out: VertexOutput;
    out.clip = frame.view_proj * mat4x4<f32>(m0, m1, m2, m3) * vec4<f32>(position, 1.0);
    out.slot = slot;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return palette[in.slot] * params.scale;
}
";

#[track_caller]
fn ok(status: W3DStatus) {
    if status != W3D_STATUS_OK {
        let mut buf = [0 as c_char; 512];
        // SAFETY: a writable buffer of its length.
        let len = unsafe { w3d_last_error_message(buf.as_mut_ptr(), buf.len()) };
        let bytes: Vec<u8> = buf[..len.min(511)].iter().map(|c| *c as u8).collect();
        panic!("status {status}: {}", String::from_utf8_lossy(&bytes));
    }
}

fn translation(x: f32, y: f32, z: f32) -> [f32; 16] {
    [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, x, y, z, 1.0,
    ]
}

struct App {
    layer: Retained<CAMetalLayer>,
    engine: W3DEngine,
    view: W3DViewState,
    ticks: u64,
}

impl App {
    fn tick(&mut self) -> W3DTick {
        let mut tick = W3DTick::default();
        let layer = Retained::as_ptr(&self.layer).cast_mut().cast();
        // SAFETY: the layer is alive across the call; valid view and output.
        ok(unsafe { w3d_engine_tick(self.engine, layer, &self.view, &mut tick) });
        self.ticks += 1;
        tick
    }

    fn until(
        &mut self,
        what: &str,
        mut done: impl FnMut(&W3DTick, &W3DHostStatus) -> bool,
    ) -> W3DTick {
        let start = Instant::now();
        loop {
            let tick = self.tick();
            let status = status();
            if done(&tick, &status) {
                return tick;
            }
            assert!(
                start.elapsed() < BOUND,
                "{what}: not within {BOUND:?}: {tick:?} {status:?}"
            );
            std::thread::sleep(TICK);
        }
    }

    fn idle(&mut self, count: u32) -> W3DTick {
        let mut last = W3DTick::default();
        for _ in 0..count {
            last = self.tick();
            std::thread::sleep(TICK);
        }
        last
    }

    fn stats(&self) -> W3DEngineStats {
        let mut stats = W3DEngineStats::default();
        // SAFETY: a valid output.
        ok(unsafe { w3d_engine_stats(self.engine, &mut stats) });
        stats
    }

    fn poll_error(&self) -> Option<String> {
        let mut buf = [0 as c_char; 512];
        let mut len = 0;
        // SAFETY: a writable buffer of its length and a valid output.
        ok(unsafe { w3d_engine_poll_error(self.engine, buf.as_mut_ptr(), buf.len(), &mut len) });
        let bytes: Vec<u8> = buf[..len.min(511)].iter().map(|c| *c as u8).collect();
        (len > 0).then(|| String::from_utf8_lossy(&bytes).into_owned())
    }
}

fn status() -> W3DHostStatus {
    let mut status = W3DHostStatus::default();
    // SAFETY: a valid output.
    ok(unsafe { w3d_host_status(&mut status) });
    status
}

fn diagnostics() -> W3DDiagnostics {
    let mut diagnostics = W3DDiagnostics::default();
    // SAFETY: a valid output.
    ok(unsafe { w3d_host_diagnostics(&mut diagnostics) });
    diagnostics
}

fn summary(label: &str, d: &W3DDiagnostics) {
    println!(
        "[{label}] halt={} devices={} created={} committed={} scheduled={} completed={} \
         errored={} commits_after_close={} commits_outside_sections={} created_after_close={} \
         frames_dropped={} unseen={} forwarded={} handlers_after_let_go={} handler_failures={} \
         refused={} device_losses={} surfaces_dropped={} retained={} epochs_closed_out={} \
         acknowledged={} closed_out={} | last epoch {} (reason {}): in flight at close {}, \
         committed {}, after close {}, finished {}, errored {}, listed={} missing={}",
        d.halt,
        d.devices,
        d.buffers_created,
        d.buffers_committed,
        d.buffers_scheduled,
        d.buffers_completed,
        d.buffers_errored,
        d.commits_after_close,
        d.commits_outside_sections,
        d.created_after_close,
        d.frames_dropped,
        d.unseen,
        d.forwarded,
        d.handlers_after_let_go,
        d.handler_failures,
        d.admissions_refused,
        d.device_losses,
        d.surfaces_dropped,
        d.surfaces_retained,
        d.epochs_closed_out,
        d.acknowledged_epoch,
        d.closed_out_epoch,
        d.last_epoch,
        d.last_close_reason,
        d.last_in_flight_at_close,
        d.last_committed,
        d.last_committed_after_close,
        d.last_finished,
        d.last_errored,
        d.records_listed,
        d.missing_reason,
    );
}

fn material(engine: W3DEngine, desc: &W3DMaterialDesc) -> W3DMaterial {
    let mut material = 0;
    // SAFETY: a valid description (its pointers live across the call) and output.
    ok(unsafe { w3d_material_create(engine, desc, &mut material) });
    material
}

fn node(engine: W3DEngine, mesh: W3DMesh, material: W3DMaterial, at: [f32; 16]) -> W3DNode {
    let mut node = 0;
    // SAFETY: 16 floats and a valid output.
    ok(unsafe { w3d_node_create(engine, mesh, material, at.as_ptr(), &mut node) });
    node
}

fn primitive(engine: W3DEngine, kind: u32, params: &[f32]) -> W3DMesh {
    let mut mesh = 0;
    // SAFETY: `params.len()` floats and a valid output.
    ok(unsafe {
        w3d_mesh_create_primitive(
            engine,
            kind,
            params.as_ptr(),
            params.len() as u32,
            &mut mesh,
        )
    });
    mesh
}

fn base_material(kind: u32, color: [f32; 4]) -> W3DMaterialDesc {
    W3DMaterialDesc {
        kind,
        blend: W3D_BLEND_MODE_OPAQUE,
        cull: W3D_CULL_MODE_BACK,
        buffer_count: 0,
        shader: 0,
        base_color: color,
        textures: [0; 4],
        buffers: [0; 4],
        params: null(),
        params_len: 0,
        disable_depth_test: 0,
        disable_depth_write: 0,
        reserved: [0; 6],
    }
}

#[test]
fn an_application_drives_the_engine_through_the_c_abi_on_metal() {
    assert_eq!(w3d_abi_version(), W3D_ABI_VERSION);
    let config = W3DHostConfig {
        settle_ns: 50_000_000,
        render_mode: W3D_RENDER_MODE_CONTINUOUS,
        reserved: 0,
    };
    // SAFETY: a valid configuration.
    ok(unsafe { w3d_host_configure(&config) });
    // SAFETY: as above.
    assert_eq!(unsafe { w3d_host_configure(&config) }, W3D_STATUS_REFUSED);
    ok(w3d_host_app_phase(W3D_APP_PHASE_ACTIVE));

    let mut engine = 0;
    // SAFETY: null configuration (defaults) and a valid output.
    ok(unsafe { w3d_engine_create(null(), &mut engine) });

    // The scene: primitives, a standard mesh, a custom mesh, a texture, a storage buffer, lit,
    // unlit and custom-shader materials, nodes (one instanced), camera, orbit and lights.
    let cube = primitive(engine, W3D_PRIMITIVE_CUBOID, &[1.0, 1.0, 1.0]);
    let sphere = primitive(engine, W3D_PRIMITIVE_SPHERE, &[0.4]);
    let torus = primitive(engine, W3D_PRIMITIVE_TORUS, &[0.5, 0.15, 24.0, 12.0]);
    let quad_vertices: Vec<W3DStandardVertex> =
        [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]
            .iter()
            .map(|[x, y]| W3DStandardVertex {
                position: [*x, *y, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [x + 0.5, 0.5 - y],
                color: [1.0; 4],
            })
            .collect();
    let quad_indices = [0u32, 1, 2, 0, 2, 3];
    let mut quad = 0;
    // SAFETY: the arrays hold the counts given; a valid output.
    ok(unsafe {
        w3d_mesh_create_standard(
            engine,
            quad_vertices.as_ptr(),
            4,
            quad_indices.as_ptr(),
            6,
            W3D_MESH_USAGE_DYNAMIC,
            &mut quad,
        )
    });
    // Two quads with a u32 palette slot each: 16-byte vertices.
    let mut custom_bytes = Vec::new();
    for (x0, slot) in [(-0.9f32, 0u32), (0.1, 1)] {
        for [x, y] in [
            [x0, -0.4],
            [x0 + 0.8, -0.4],
            [x0 + 0.8, 0.4],
            [x0, -0.4],
            [x0 + 0.8, 0.4],
            [x0, 0.4],
        ] {
            for value in [x, y, 0.0f32] {
                custom_bytes.extend_from_slice(&value.to_ne_bytes());
            }
            custom_bytes.extend_from_slice(&slot.to_ne_bytes());
        }
    }
    let attributes = [
        W3DVertexAttribute {
            semantic: W3D_VERTEX_SEMANTIC_POSITION,
            semantic_index: 0,
            format: W3D_VERTEX_FORMAT_FLOAT32X3,
            offset: 0,
            shader_location: 0,
        },
        W3DVertexAttribute {
            semantic: W3D_VERTEX_SEMANTIC_CUSTOM,
            semantic_index: 7,
            format: W3D_VERTEX_FORMAT_UINT32,
            offset: 12,
            shader_location: 5,
        },
    ];
    let desc = W3DMeshDesc {
        vertices: custom_bytes.as_ptr().cast(),
        vertex_bytes: custom_bytes.len(),
        vertex_stride: 16,
        attribute_count: 2,
        attributes: attributes.as_ptr(),
        indices: null(),
        index_count: 0,
        index_format: W3D_INDEX_FORMAT_NONE,
        topology: W3D_TOPOLOGY_TRIANGLE_LIST,
        usage: W3D_MESH_USAGE_STATIC,
    };
    let mut custom_mesh = 0;
    // SAFETY: the description's pointers hold its sizes; a valid output.
    ok(unsafe { w3d_mesh_create(engine, &desc, &mut custom_mesh) });

    let pixels: Vec<u8> = (0..16)
        .flat_map(|i| {
            if (i + i / 4) % 2 == 0 {
                [240, 240, 240, 255]
            } else {
                [40, 40, 40, 255]
            }
        })
        .collect();
    let texture_desc = W3DTextureDesc {
        pixels: pixels.as_ptr(),
        width: 4,
        height: 4,
        srgb: 1,
        mipmaps: 1,
        reserved: [0; 2],
        filter: W3D_FILTER_NEAREST,
        address_mode: W3D_ADDRESS_MODE_REPEAT,
    };
    let mut texture = 0;
    // SAFETY: 64 pixel bytes; a valid output.
    ok(unsafe { w3d_texture_create(engine, &texture_desc, &mut texture) });
    let palette = [1.0f32, 0.2, 0.2, 1.0, 0.2, 0.2, 1.0, 1.0];
    let mut buffer = 0;
    // SAFETY: 32 bytes; a valid output.
    ok(unsafe { w3d_buffer_create(engine, palette.as_ptr().cast(), 32, &mut buffer) });
    let mut shader = 0;
    let name = c"palette";
    // SAFETY: a NUL-terminated name, the source's bytes, a valid output.
    ok(unsafe {
        w3d_shader_create(
            engine,
            name.as_ptr(),
            PALETTE_WGSL.as_ptr().cast(),
            PALETTE_WGSL.len(),
            &mut shader,
        )
    });

    let mut lit_desc = base_material(W3D_MATERIAL_KIND_LIT, [0.9, 0.6, 0.3, 1.0]);
    lit_desc.textures[0] = texture;
    let lit = material(engine, &lit_desc);
    let unlit = material(
        engine,
        &base_material(W3D_MATERIAL_KIND_UNLIT, [0.3, 0.9, 0.4, 1.0]),
    );
    let scale = [1.0f32, 1.0, 1.0, 1.0];
    let mut custom_desc = base_material(W3D_MATERIAL_KIND_CUSTOM, [1.0; 4]);
    custom_desc.shader = shader;
    custom_desc.params = scale.as_ptr().cast();
    custom_desc.params_len = 16;
    custom_desc.buffer_count = 1;
    custom_desc.buffers[0] = buffer;
    custom_desc.cull = W3D_CULL_MODE_NONE;
    let custom = material(engine, &custom_desc);

    let moving = node(engine, cube, lit, translation(0.0, 0.0, 0.0));
    node(engine, sphere, unlit, translation(1.5, 0.0, 0.0));
    node(engine, torus, lit, translation(-1.5, 0.0, 0.0));
    node(engine, quad, lit, translation(0.0, 1.2, 0.0));
    node(engine, custom_mesh, custom, translation(0.0, -1.2, 0.0));
    let instanced = node(engine, sphere, lit, translation(0.0, 0.0, -2.0));
    let instances: Vec<W3DInstance> = (0..3)
        .map(|i| W3DInstance {
            transform: translation(i as f32 - 1.0, 0.0, 0.0),
            tint: [1.0, 1.0, 1.0, 1.0],
        })
        .collect();
    // SAFETY: three instances.
    ok(unsafe { w3d_node_set_instances(engine, instanced, instances.as_ptr(), 3) });

    ok(w3d_camera_set_perspective(engine, 1.0, 0.1, 100.0));
    // SAFETY: 3 floats each.
    unsafe {
        ok(w3d_orbit_set(engine, [0.0f32; 3].as_ptr(), 6.0, 0.4, 0.3));
        ok(w3d_orbit_frame_sphere(engine, [0.0f32; 3].as_ptr(), 2.5));
        ok(w3d_light_set_directional(
            engine,
            [-0.4f32, -1.0, -0.3].as_ptr(),
            [1.0f32, 1.0, 1.0].as_ptr(),
            2.0,
        ));
        ok(w3d_light_set_ambient(
            engine,
            [1.0f32, 1.0, 1.0].as_ptr(),
            0.15,
        ));
        ok(w3d_scene_set_clear_color(
            engine,
            [0.05f32, 0.05, 0.08, 1.0].as_ptr(),
        ));
    }
    ok(w3d_orbit_rotate(engine, 0.1, 0.05));
    ok(w3d_orbit_zoom(engine, 1.1));

    // Frames.
    let mut app = App {
        layer: CAMetalLayer::new(),
        engine,
        view: W3DViewState {
            width_px: 320,
            height_px: 240,
            scale: 2.0,
            in_window: 1,
            hidden: 0,
            reserved: [0; 2],
        },
        ticks: 0,
    };
    let mut opened = 0;
    let first = app.until("frames", |tick, status| {
        if tick.opened != 0 {
            opened = tick.opened;
        }
        status.presented >= 10
    });
    let surface = first.surface;
    assert_ne!(surface, 0);
    assert_eq!(opened, surface, "the tick that opened it said so");
    assert_eq!(first.state, W3D_SURFACE_STATE_RUNNING);
    assert_eq!(first.halt, W3D_HALT_NONE);
    assert!(first.wants_tick);
    assert!(status().live, "submission is admitted");
    let stats = app.stats();
    println!("stats: {stats:?}");
    assert_eq!(stats.draw_calls, 6, "{stats:?}");
    assert_eq!(stats.instances, 8);
    assert!(stats.triangles > 1000);
    assert_eq!(app.poll_error(), None);

    // Screen-space calls use the tick's view size.
    let (mut origin, mut direction) = ([0.0f32; 3], [0.0f32; 3]);
    // SAFETY: two outputs of 3 floats.
    ok(unsafe {
        w3d_camera_screen_ray(
            engine,
            160.0,
            120.0,
            origin.as_mut_ptr(),
            direction.as_mut_ptr(),
        )
    });
    let length = direction.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((length - 1.0).abs() < 1e-4, "{direction:?}");
    ok(w3d_orbit_pan(engine, 10.0, -5.0));

    // On demand: an idle scene lets the display link stop and commits nothing.
    ok(w3d_host_set_render_mode(W3D_RENDER_MODE_ON_DEMAND));
    app.until("idle", |tick, _| !tick.wants_tick);
    let idle_from = (status().presented, diagnostics().buffers_committed);
    let last = app.idle(20);
    assert!(!last.wants_tick);
    assert_eq!(
        (status().presented, diagnostics().buffers_committed),
        idle_from,
        "an idle scene commits nothing"
    );

    // A change: ticking resumes, exactly one more frame, then idle again.
    // SAFETY: 16 floats.
    ok(unsafe { w3d_node_set_transform(engine, moving, translation(0.0, 0.3, 0.0).as_ptr()) });
    let resumed = app.tick();
    assert!(resumed.wants_tick, "a change wants ticks");
    app.until("one frame", |_, status| status.presented > idle_from.0);
    app.until("idle again", |tick, _| !tick.wants_tick);
    app.idle(10);
    assert_eq!(status().presented, idle_from.0 + 1, "exactly one frame");
    ok(w3d_engine_request_frame(engine));
    app.until("requested", |_, status| status.presented > idle_from.0 + 1);
    app.until("idle after the request", |tick, _| !tick.wants_tick);
    assert_eq!(status().presented, idle_from.0 + 2);

    // Background and foreground.
    ok(w3d_host_close(W3D_CLOSE_REASON_RESIGN));
    ok(w3d_host_app_phase(W3D_APP_PHASE_INACTIVE));
    ok(w3d_host_close(W3D_CLOSE_REASON_BACKGROUND));
    ok(w3d_host_app_phase(W3D_APP_PHASE_BACKGROUND));
    assert!(!status().live, "closed");
    app.until("closed out", |_, _| {
        let d = diagnostics();
        d.last_epoch > 0 && d.closed_out_epoch == d.last_epoch
    });
    let background = diagnostics();
    // A change in the background is queued, not drawn.
    // SAFETY: 4 floats.
    ok(unsafe { w3d_node_set_tint(engine, moving, [1.0f32, 0.8, 0.8, 1.0].as_ptr()) });
    app.idle(10);
    let still = diagnostics();
    summary("background", &still);
    assert_eq!(still.buffers_committed, background.buffers_committed);
    assert_eq!(still.commits_after_close, 0);
    assert_eq!(still.last_committed_after_close, 0);
    assert_eq!(still.last_close_reason, 1, "a resign closed it first");
    ok(w3d_host_app_phase(W3D_APP_PHASE_INACTIVE));
    ok(w3d_host_app_phase(W3D_APP_PHASE_ACTIVE));
    let before = status().presented;
    let foreground = app.until("foreground", |_, status| status.presented > before);
    assert_eq!(foreground.surface, surface, "the same surface");
    let d = diagnostics();
    summary("foreground", &d);
    assert_eq!(d.commits_after_close, 0);
    assert_eq!(d.commits_outside_sections, 0);
    assert_eq!(d.unseen, 0);
    assert_eq!(d.forwarded, 0);
    assert_eq!(d.missing_reason, 0);
    assert_eq!(app.poll_error(), None);

    // Teardown: refused while the surface lives; detach; destroy once retired.
    assert_eq!(w3d_engine_destroy(engine), W3D_STATUS_REFUSED);
    ok(w3d_surface_detach(surface));
    let mut result = W3D_DESTROY_REFUSED;
    let start = Instant::now();
    while result == W3D_DESTROY_REFUSED {
        app.tick();
        // SAFETY: a valid output.
        ok(unsafe { w3d_surface_destroy(surface, &mut result) });
        assert!(start.elapsed() < BOUND, "never retired");
        std::thread::sleep(TICK);
    }
    assert_eq!(result, W3D_DESTROY_RETIRED);
    // SAFETY: a valid output.
    assert_eq!(
        unsafe { w3d_surface_destroy(surface, &mut result) },
        W3D_STATUS_INVALID_HANDLE
    );
    assert_eq!(w3d_surface_detach(surface), W3D_STATUS_INVALID_HANDLE);
    let end = diagnostics();
    ok(w3d_engine_destroy(engine));

    // Dead handles afterwards.
    let mut tick = W3DTick::default();
    let layer = Retained::as_ptr(&app.layer).cast_mut().cast();
    // SAFETY: valid pointers.
    assert_eq!(
        unsafe { w3d_engine_tick(engine, layer, &app.view, &mut tick) },
        W3D_STATUS_INVALID_HANDLE
    );
    assert_eq!(w3d_node_destroy(engine, moving), W3D_STATUS_INVALID_HANDLE);
    assert_eq!(w3d_engine_destroy(engine), W3D_STATUS_INVALID_HANDLE);
    assert_eq!(w3d_engine_request_frame(engine), W3D_STATUS_INVALID_HANDLE);

    summary("end", &end);
    assert_eq!(end.commits_after_close, 0);
    assert_eq!(end.commits_outside_sections, 0);
    assert_eq!(end.unseen, 0);
    assert_eq!(end.forwarded, 0);
    assert_eq!(end.surfaces_retained, 0);
    assert_eq!(end.halt, W3D_HALT_NONE);
    println!(
        "{} ticks; command buffers per presented frame overall: {:.2}",
        app.ticks,
        end.buffers_created as f64 / status().presented.max(1) as f64
    );
}
