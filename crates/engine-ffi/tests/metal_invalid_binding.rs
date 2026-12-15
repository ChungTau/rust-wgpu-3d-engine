//! A material whose storage buffer is smaller than its shader reads, created through the C ABI
//! and drawn by the host on this machine's GPU: the material is skipped and reported through
//! `w3d_engine_poll_error`, its sibling keeps drawing, the host does not halt, and the surface
//! retires as usual. Its own test file, so its own process: the host is process-wide.
#![cfg(target_vendor = "apple")]

use std::ffi::{c_char, c_void};
use std::ptr::null;
use std::time::{Duration, Instant};

use engine_ffi::*;
use objc2::rc::Retained;
use objc2_quartz_core::CAMetalLayer;

const TICK: Duration = Duration::from_millis(16);
const BOUND: Duration = Duration::from_secs(10);

/// Reads 64 bytes (`array<vec4<f32>, 4>`) from `@group(2) @binding(0)`.
const TINT_WGSL: &str = r"
@group(2) @binding(0) var<storage, read> tint: array<vec4<f32>, 4>;

@vertex
fn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(position, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return tint[0];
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

fn status() -> W3DHostStatus {
    let mut status = W3DHostStatus::default();
    // SAFETY: a valid output.
    ok(unsafe { w3d_host_status(&mut status) });
    status
}

fn identity() -> [f32; 16] {
    [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

fn material_desc(kind: u32, color: [f32; 4]) -> W3DMaterialDesc {
    W3DMaterialDesc {
        kind,
        blend: W3D_BLEND_MODE_OPAQUE,
        cull: W3D_CULL_MODE_NONE,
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

fn material(engine: W3DEngine, desc: &W3DMaterialDesc) -> W3DMaterial {
    let mut material = 0;
    // SAFETY: a valid description (its pointers live across the call) and output.
    ok(unsafe { w3d_material_create(engine, desc, &mut material) });
    material
}

fn node(engine: W3DEngine, mesh: W3DMesh, material: W3DMaterial) -> W3DNode {
    let mut node = 0;
    let at = identity();
    // SAFETY: 16 floats and a valid output.
    ok(unsafe { w3d_node_create(engine, mesh, material, at.as_ptr(), &mut node) });
    node
}

struct App {
    layer: Retained<CAMetalLayer>,
    engine: W3DEngine,
    view: W3DViewState,
}

impl App {
    fn tick(&mut self) -> W3DTick {
        let mut tick = W3DTick::default();
        let layer: *mut c_void = Retained::as_ptr(&self.layer).cast_mut().cast();
        // SAFETY: the layer is alive across the call; valid view and output.
        ok(unsafe { w3d_engine_tick(self.engine, layer, &self.view, &mut tick) });
        tick
    }

    /// Ticks until `done`, asserting on the way that the host never halts.
    fn until(&mut self, what: &str, mut done: impl FnMut(&W3DHostStatus) -> bool) -> W3DTick {
        let start = Instant::now();
        loop {
            let tick = self.tick();
            let status = status();
            assert_eq!(tick.halt, W3D_HALT_NONE, "{what}: {tick:?}");
            assert_eq!(status.halt, W3D_HALT_NONE, "{what}: {status:?}");
            if done(&status) {
                return tick;
            }
            assert!(
                start.elapsed() < BOUND,
                "{what}: not within {BOUND:?}: {tick:?} {status:?}"
            );
            std::thread::sleep(TICK);
        }
    }

    fn stats(&self) -> W3DEngineStats {
        let mut stats = W3DEngineStats::default();
        // SAFETY: a valid output.
        ok(unsafe { w3d_engine_stats(self.engine, &mut stats) });
        stats
    }

    /// Every queued render-thread error of the engine, oldest first.
    fn errors(&self) -> Vec<String> {
        let mut errors = Vec::new();
        loop {
            let mut buf = [0 as c_char; 1024];
            let mut len = 0;
            // SAFETY: a writable buffer of its length and a valid output.
            ok(unsafe {
                w3d_engine_poll_error(self.engine, buf.as_mut_ptr(), buf.len(), &mut len)
            });
            if len == 0 {
                return errors;
            }
            let bytes: Vec<u8> = buf[..len.min(1023)].iter().map(|c| *c as u8).collect();
            errors.push(String::from_utf8_lossy(&bytes).into_owned());
        }
    }
}

#[test]
fn an_undersized_storage_buffer_is_reported_and_the_host_keeps_presenting() {
    let config = W3DHostConfig {
        settle_ns: 50_000_000,
        render_mode: W3D_RENDER_MODE_CONTINUOUS,
        immediate_size: 0,
    };
    // SAFETY: a valid configuration.
    ok(unsafe { w3d_host_configure(&config) });
    ok(w3d_host_app_phase(W3D_APP_PHASE_ACTIVE));

    let mut engine = 0;
    // SAFETY: null configuration (defaults) and a valid output.
    ok(unsafe { w3d_engine_create(null(), &mut engine) });

    // A 16-byte storage buffer for a shader that reads 64, and an unlit sibling.
    let mut shader = 0;
    let name = c"tint";
    // SAFETY: a NUL-terminated name, the source's bytes, a valid output.
    ok(unsafe {
        w3d_shader_create(
            engine,
            name.as_ptr(),
            TINT_WGSL.as_ptr().cast(),
            TINT_WGSL.len(),
            &mut shader,
        )
    });
    let mut buffer = 0;
    let zeros = [0f32; 4];
    // SAFETY: 16 readable bytes and a valid output.
    ok(unsafe { w3d_buffer_create(engine, zeros.as_ptr().cast(), 16, &mut buffer) });
    let mut mesh = 0;
    // SAFETY: no parameters and a valid output.
    ok(unsafe { w3d_mesh_create_primitive(engine, W3D_PRIMITIVE_QUAD, null(), 0, &mut mesh) });
    let mut undersized = material_desc(W3D_MATERIAL_KIND_CUSTOM, [1.0; 4]);
    undersized.shader = shader;
    undersized.buffer_count = 1;
    undersized.buffers[0] = buffer;
    let undersized = material(engine, &undersized);
    let green = material(
        engine,
        &material_desc(W3D_MATERIAL_KIND_UNLIT, [0.0, 1.0, 0.0, 1.0]),
    );
    node(engine, mesh, undersized);
    node(engine, mesh, green);

    let mut app = App {
        layer: CAMetalLayer::new(),
        engine,
        view: W3DViewState {
            width_px: 64,
            height_px: 64,
            scale: 1.0,
            in_window: 1,
            hidden: 0,
            reserved: [0; 2],
        },
    };
    let first = app.until("frames", |status| status.presented >= 5);
    let surface = first.surface;
    assert_ne!(surface, 0);
    assert_eq!(app.stats().nodes_drawn, 1, "the sibling is drawn");

    // The error names the shader and the size it needs; it is reported once.
    let errors = app.errors();
    println!("errors: {errors:?}");
    assert!(
        errors
            .iter()
            .any(|e| e.contains("tint") && e.contains("64") && e.contains("16")),
        "{errors:?}"
    );

    // Frames keep coming, and nothing new is reported.
    let before = status().presented;
    app.until("more frames", |status| status.presented >= before + 5);
    assert_eq!(app.stats().nodes_drawn, 1);
    assert_eq!(app.errors(), Vec::<String>::new());

    // Teardown as usual: detach, destroy once retired.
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
    assert_eq!(status().halt, W3D_HALT_NONE);
    ok(w3d_engine_destroy(engine));
}
