//! Two engines on this machine's GPU, through the C ABI: editing an engine that has no view must
//! not make the attached engine's idle view draw or commit anything. One test function, in
//! order: the host is process-wide and this thread becomes its UI thread.
//!
//! Engine A is attached to a window-less `CAMetalLayer` and drawn on demand; after its first
//! frame the test stops ticking, as a display link of an idle view does. Engine B is created,
//! edited and destroyed without a view. Neither A's presentations nor the command buffers
//! committed may move, until A itself is changed.
#![cfg(target_vendor = "apple")]

use std::ffi::{c_char, c_void};
use std::ptr::null;
use std::time::{Duration, Instant};

use engine_ffi::*;
use objc2_quartz_core::CAMetalLayer;

const TICK: Duration = Duration::from_millis(16);
const BOUND: Duration = Duration::from_secs(10);
/// How long the test waits for work that must not happen: the render thread wakes within
/// microseconds of a change.
const QUIET: Duration = Duration::from_millis(200);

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

fn committed() -> u64 {
    let mut diagnostics = W3DDiagnostics::default();
    // SAFETY: a valid output.
    ok(unsafe { w3d_host_diagnostics(&mut diagnostics) });
    diagnostics.buffers_committed
}

/// Presentations of the current surface and command buffers committed in the process.
fn counts() -> (u64, u64) {
    (status().presented, committed())
}

fn create() -> W3DEngine {
    let mut engine = 0;
    // SAFETY: null configuration (defaults) and a valid output.
    ok(unsafe { w3d_engine_create(null(), &mut engine) });
    engine
}

fn clear_color(engine: W3DEngine, rgba: [f32; 4]) {
    // SAFETY: 4 floats.
    ok(unsafe { w3d_scene_set_clear_color(engine, rgba.as_ptr()) });
}

fn tick(engine: W3DEngine, layer: *mut c_void) -> W3DTick {
    let view = W3DViewState {
        width_px: 64,
        height_px: 64,
        scale: 1.0,
        in_window: 1,
        hidden: 0,
        reserved: [0; 2],
    };
    let mut tick = W3DTick::default();
    // SAFETY: the layer is alive across the call; valid view and output.
    ok(unsafe { w3d_engine_tick(engine, layer, &view, &mut tick) });
    tick
}

/// Waits, without ticking, until `done` holds.
#[track_caller]
fn until(what: &str, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < BOUND, "{what}: not within {BOUND:?}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Waits a while and checks that nothing was presented or committed meanwhile.
#[track_caller]
fn stays(what: &str, from: (u64, u64)) {
    std::thread::sleep(QUIET);
    assert_eq!(
        counts(),
        from,
        "{what}: (presented, committed) moved while the attached view was idle"
    );
}

#[test]
fn editing_an_engine_without_a_view_leaves_an_idle_view_alone() {
    let config = W3DHostConfig {
        settle_ns: 50_000_000,
        render_mode: W3D_RENDER_MODE_ON_DEMAND,
        immediate_size: 0,
    };
    // SAFETY: a valid configuration.
    ok(unsafe { w3d_host_configure(&config) });
    ok(w3d_host_app_phase(W3D_APP_PHASE_ACTIVE));

    // A: attached, drawn once, then idle; the display link stops.
    let a = create();
    let layer = CAMetalLayer::new();
    let pointer: *mut c_void = (&*layer as *const CAMetalLayer).cast_mut().cast();
    let start = Instant::now();
    let surface = loop {
        let ticked = tick(a, pointer);
        if status().presented > 0 && !ticked.wants_tick {
            break ticked.surface;
        }
        assert!(start.elapsed() < BOUND, "A's first frame: {ticked:?}");
        std::thread::sleep(TICK);
    };
    assert_ne!(surface, 0);
    std::thread::sleep(Duration::from_millis(100));
    let idle = counts();
    stays("A idle", idle);

    // B: created (which sends its camera), edited, asked for a frame and destroyed, never
    // attached. Before the fix every one of these made A draw a frame.
    let b = create();
    stays("creating B", idle);
    clear_color(b, [1.0, 0.0, 0.0, 1.0]);
    stays("B's clear colour", idle);
    ok(w3d_engine_request_frame(b));
    stays("B's frame request", idle);
    ok(w3d_engine_destroy(b));
    stays("destroying B", idle);

    // A's own change still draws, exactly once, without a tick.
    clear_color(a, [0.0, 0.0, 1.0, 1.0]);
    until("A's change drawn", || status().presented > idle.0);
    std::thread::sleep(QUIET);
    let drawn = counts();
    assert_eq!(drawn.0, idle.0 + 1, "exactly one frame");
    assert!(drawn.1 > idle.1, "its command buffers were committed");

    // The same colour again changes nothing that A drew: no frame.
    clear_color(a, [0.0, 0.0, 1.0, 1.0]);
    stays("an unchanged clear colour", drawn);
    assert!(!tick(a, pointer).wants_tick, "A is idle");

    // A's explicit request is drawn.
    ok(w3d_engine_request_frame(a));
    until("A's request drawn", || status().presented > drawn.0);
    let mut message = [0 as c_char; 256];
    let mut len = 0;
    // SAFETY: a writable buffer of its length and a valid output.
    ok(unsafe { w3d_engine_poll_error(a, message.as_mut_ptr(), message.len(), &mut len) });
    assert_eq!(len, 0, "no error");

    // Retire A's surface, then A.
    ok(w3d_surface_detach(surface));
    let start = Instant::now();
    loop {
        tick(a, std::ptr::null_mut());
        let mut result = W3D_DESTROY_REFUSED;
        // SAFETY: a valid output.
        ok(unsafe { w3d_surface_destroy(surface, &mut result) });
        if result != W3D_DESTROY_REFUSED {
            assert_eq!(result, W3D_DESTROY_RETIRED);
            break;
        }
        assert!(start.elapsed() < BOUND, "A's surface retired");
        std::thread::sleep(TICK);
    }
    ok(w3d_engine_destroy(a));
    assert_eq!(status().halt, W3D_HALT_NONE);
}
