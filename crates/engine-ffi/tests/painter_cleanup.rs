//! Engines destroyed before the host's render thread exists still let go of what they own: their
//! painter is dropped on the thread that destroys them, so native hooks get their `release`.
//!
//! Its own test binary, so that nothing in this process ever starts the render thread (nothing
//! here ticks), and one test function, because the first thread that calls the library becomes
//! its UI thread.
#![cfg(all(target_vendor = "apple", feature = "experimental-metal"))]

use std::ffi::c_void;
use std::ptr::null;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use engine_ffi::*;

/// What `release_calling_back` saw when it called into the library.
static CALLBACK_STATUS: AtomicU32 = AtomicU32::new(u32::MAX);

unsafe extern "C" fn stages(_: *mut c_void) -> u32 {
    W3D_NATIVE_STAGE_AFTER_FRAME
}

unsafe extern "C" fn encode(_: *mut c_void, _: *const W3DNativeFrameInfo, _: *mut c_void) -> bool {
    true
}

/// Counts in the `AtomicU64` that `context` points to.
unsafe extern "C" fn release(context: *mut c_void) {
    // SAFETY: every context here is a live `AtomicU64`.
    unsafe { &*context.cast::<AtomicU64>() }.fetch_add(1, Ordering::SeqCst);
}

/// Counts, after calling back into the library as a release may.
unsafe extern "C" fn release_calling_back(context: *mut c_void) {
    CALLBACK_STATUS.store(w3d_engine_request_frame(0), Ordering::SeqCst);
    // SAFETY: as above.
    unsafe { release(context) };
}

fn hooks(counter: &AtomicU64, release: unsafe extern "C" fn(*mut c_void)) -> W3DNativeHooks {
    W3DNativeHooks {
        context: (counter as *const AtomicU64).cast_mut().cast(),
        stages: Some(stages),
        device_ready: None,
        device_lost: None,
        encode: Some(encode),
        frame_dropped: None,
        release: Some(release),
    }
}

fn create() -> W3DEngine {
    let mut engine = 0;
    // SAFETY: null configuration (defaults) and a valid output.
    assert_eq!(
        unsafe { w3d_engine_create(null(), &mut engine) },
        W3D_STATUS_OK
    );
    engine
}

fn set_hooks(engine: W3DEngine, hooks: &W3DNativeHooks) {
    // SAFETY: valid hooks whose context outlives their release.
    assert_eq!(
        unsafe { w3d_engine_set_native_hooks(engine, hooks) },
        W3D_STATUS_OK
    );
}

#[test]
fn engines_destroyed_before_the_render_thread_starts_release_their_hooks() {
    // 100 engines, each with hooks, destroyed with no tick: every release has run on return.
    let released = AtomicU64::new(0);
    for round in 0..100 {
        let engine = create();
        set_hooks(engine, &hooks(&released, release));
        assert_eq!(w3d_engine_destroy(engine), W3D_STATUS_OK);
        assert_eq!(released.load(Ordering::SeqCst), round + 1);
    }

    // Hooks replaced before any tick: each set released once, no later than the engine.
    let (first, second) = (AtomicU64::new(0), AtomicU64::new(0));
    let engine = create();
    set_hooks(engine, &hooks(&first, release));
    set_hooks(engine, &hooks(&second, release));
    assert_eq!(w3d_engine_destroy(engine), W3D_STATUS_OK);
    assert_eq!(first.load(Ordering::SeqCst), 1);
    assert_eq!(second.load(Ordering::SeqCst), 1);

    // A release that calls back into the library is answered, not a panic.
    let called_back = AtomicU64::new(0);
    let engine = create();
    set_hooks(engine, &hooks(&called_back, release_calling_back));
    assert_eq!(w3d_engine_destroy(engine), W3D_STATUS_OK);
    assert_eq!(called_back.load(Ordering::SeqCst), 1);
    assert_eq!(
        CALLBACK_STATUS.load(Ordering::SeqCst),
        W3D_STATUS_INVALID_HANDLE
    );
    let mut status = W3DHostStatus::default();
    // SAFETY: a valid output.
    assert_eq!(unsafe { w3d_host_status(&mut status) }, W3D_STATUS_OK);
    assert_eq!(status.halt, W3D_HALT_NONE, "no panic failed the host");
}
