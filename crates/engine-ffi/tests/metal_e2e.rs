//! The C ABI end to end on this machine's GPU: a window-less `CAMetalLayer`, the host's render
//! thread and wgpu on Metal, driven only through the `w3d_*` functions, as an application would.
//! One test function, in order: the host is process-wide and this thread becomes its UI thread.
//!
//! A window-less layer on macOS is not an iPhone: this shows that the pieces work together on a
//! real Metal device, not what iOS does around the lifecycle.
#![cfg(target_vendor = "apple")]

use std::ffi::{c_char, c_void};
use std::ptr::{null, null_mut};
#[cfg(feature = "experimental-metal")]
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use engine_ffi::*;
use objc2::rc::Retained;
#[cfg(feature = "experimental-metal")]
use objc2::runtime::ProtocolObject;
use objc2::{msg_send, Encode, Encoding};
#[cfg(feature = "experimental-metal")]
use objc2_metal::{MTLLoadAction, MTLRenderPassDescriptor, MTLStoreAction, MTLTexture};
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

/// `CGSize` on 64-bit Apple platforms.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Size {
    width: f64,
    height: f64,
}

// SAFETY: the layout and encoding of `CGSize` with 64-bit `CGFloat`.
unsafe impl Encode for Size {
    const ENCODING: Encoding = Encoding::Struct("CGSize", &[f64::ENCODING, f64::ENCODING]);
}

/// The layer's drawable size in pixels, as the render thread configured it through wgpu.
fn drawable_size(layer: &CAMetalLayer) -> (u32, u32) {
    // SAFETY: `drawableSize` is a CAMetalLayer property of this type.
    let size: Size = unsafe { msg_send![layer, drawableSize] };
    (size.width as u32, size.height as u32)
}

fn retain_count(layer: &CAMetalLayer) -> usize {
    // SAFETY: a method of NSObject, with its type.
    unsafe { msg_send![layer, retainCount] }
}

fn pointer(layer: &CAMetalLayer) -> *mut c_void {
    (layer as *const CAMetalLayer).cast_mut().cast()
}

fn small_size(view: &W3DViewState) -> (u32, u32) {
    (view.width_px, view.height_px)
}

fn view(width_px: u32, height_px: u32) -> W3DViewState {
    W3DViewState {
        width_px,
        height_px,
        scale: 2.0,
        in_window: 1,
        hidden: 0,
        reserved: [0; 2],
    }
}

/// The world-space ray through a pixel.
fn screen_ray(engine: W3DEngine, x: f32, y: f32) -> ([f32; 3], [f32; 3]) {
    let (mut origin, mut direction) = ([0.0f32; 3], [0.0f32; 3]);
    // SAFETY: two outputs of 3 floats.
    ok(unsafe { w3d_camera_screen_ray(engine, x, y, origin.as_mut_ptr(), direction.as_mut_ptr()) });
    (origin, direction)
}

#[track_caller]
fn assert_near(actual: [f32; 3], expected: [f32; 3], what: &str) {
    let close = actual
        .iter()
        .zip(expected)
        .all(|(a, e)| (a - e).abs() < 1e-4);
    assert!(close, "{what}: {actual:?}, expected {expected:?}");
}

/// The unit direction through normalized device coordinates `(x, y)` of a camera at +Z looking
/// down -Z with a vertical field of view of 1 radian.
fn expected_direction(x: f32, y: f32, aspect: f32) -> [f32; 3] {
    let t = 0.5f32.tan();
    let v = [x * t * aspect, y * t, -1.0];
    let n = v.iter().map(|c| c * c).sum::<f32>().sqrt();
    [v[0] / n, v[1] / n, v[2] / n]
}

struct App {
    layer: Retained<CAMetalLayer>,
    engine: W3DEngine,
    view: W3DViewState,
    ticks: u64,
}

/// The oldest queued render-thread error of `engine`.
#[cfg(feature = "experimental-metal")]
fn app_error(engine: W3DEngine) -> Option<String> {
    let mut buf = [0 as c_char; 512];
    let mut len = 0;
    // SAFETY: a writable buffer of its length and a valid output.
    ok(unsafe { w3d_engine_poll_error(engine, buf.as_mut_ptr(), buf.len(), &mut len) });
    let bytes: Vec<u8> = buf[..len.min(511)].iter().map(|c| *c as u8).collect();
    (len > 0).then(|| String::from_utf8_lossy(&bytes).into_owned())
}

impl App {
    fn tick(&mut self) -> W3DTick {
        let layer = pointer(&self.layer);
        let view = self.view;
        self.tick_with(layer, &view)
    }

    /// A tick with any layer (or null) and view.
    fn tick_with(&mut self, layer: *mut c_void, view: &W3DViewState) -> W3DTick {
        let mut tick = W3DTick::default();
        // SAFETY: the layer is null or alive across the call; valid view and output.
        ok(unsafe { w3d_engine_tick(self.engine, layer, view, &mut tick) });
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

    fn render_stats(&self) -> W3DRenderStats {
        let mut stats = W3DRenderStats::default();
        // SAFETY: a valid output.
        ok(unsafe { w3d_engine_render_stats(self.engine, &mut stats) });
        stats
    }

    fn features(&self) -> W3DRenderFeatureReport {
        let mut report = W3DRenderFeatureReport::default();
        // SAFETY: a valid output.
        ok(unsafe { w3d_engine_effective_render_features(self.engine, &mut report) });
        assert_eq!(report.reserved, [0; 7]);
        report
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

#[cfg(feature = "experimental-metal")]
/// What the native hooks saw, written on the render thread. The callbacks are `extern "C"` and
/// must not unwind (a panic in one aborts the test process instead of failing the test), so they
/// record what they find wrong here and the test asserts after the calls.
#[derive(Default)]
struct NativeSeen {
    /// Problems a callback found, as a bit each (`PROBLEM_*`).
    problems: AtomicU64,
    ready: AtomicU64,
    family: AtomicU64,
    encoded: AtomicU64,
    encoders: AtomicU64,
    released: AtomicU64,
    /// The last pass handed to `encode`: dead once the call returned.
    last_pass: AtomicPtr<c_void>,
    /// Every stage fails.
    fail: AtomicBool,
}

#[cfg(feature = "experimental-metal")]
static NATIVE: NativeSeen = NativeSeen {
    problems: AtomicU64::new(0),
    ready: AtomicU64::new(0),
    family: AtomicU64::new(0),
    encoded: AtomicU64::new(0),
    encoders: AtomicU64::new(0),
    released: AtomicU64::new(0),
    last_pass: AtomicPtr::new(null_mut()),
    fail: AtomicBool::new(false),
};

/// `device_ready` was given no device.
#[cfg(feature = "experimental-metal")]
const PROBLEM_NO_DEVICE: u64 = 1;
/// `w3d_native_pass_render_encoder` accepted an object that is not a render pass descriptor.
#[cfg(feature = "experimental-metal")]
const PROBLEM_WRONG_DESCRIPTOR_ACCEPTED: u64 = 2;

/// Records a problem found inside a callback, for the test to assert on afterwards.
#[cfg(feature = "experimental-metal")]
fn problem(bit: u64) {
    NATIVE.problems.fetch_or(bit, Ordering::Relaxed);
}

/// Fails the test if a callback recorded a problem.
#[cfg(feature = "experimental-metal")]
fn assert_no_native_problems() {
    let problems = NATIVE.problems.load(Ordering::Relaxed);
    assert_eq!(
        problems & PROBLEM_NO_DEVICE,
        0,
        "device_ready was given a null device"
    );
    assert_eq!(
        problems & PROBLEM_WRONG_DESCRIPTOR_ACCEPTED,
        0,
        "an object that is not a render pass descriptor got an encoder"
    );
    assert_eq!(problems, 0, "unknown problems {problems:#x}");
}

#[cfg(feature = "experimental-metal")]
unsafe extern "C" fn native_stages(_: *mut c_void) -> u32 {
    W3D_NATIVE_STAGE_BEFORE_MAIN_PASS
        | W3D_NATIVE_STAGE_AFTER_MAIN_PASS
        | W3D_NATIVE_STAGE_AFTER_FRAME
}

#[cfg(feature = "experimental-metal")]
unsafe extern "C" fn native_ready(_: *mut c_void, info: *const W3DNativeDeviceInfo) {
    // SAFETY: valid for the call.
    let info = unsafe { &*info };
    if info.device.is_null() {
        problem(PROBLEM_NO_DEVICE);
    }
    NATIVE
        .family
        .store(u64::from(info.apple_gpu_family), Ordering::Relaxed);
    NATIVE.ready.fetch_add(1, Ordering::Relaxed);
}

#[cfg(feature = "experimental-metal")]
unsafe extern "C" fn native_encode(
    _: *mut c_void,
    frame: *const W3DNativeFrameInfo,
    pass: *mut c_void,
) -> bool {
    NATIVE.encoded.fetch_add(1, Ordering::Relaxed);
    if NATIVE.fail.load(Ordering::Relaxed) {
        return false;
    }
    // SAFETY: valid for the call.
    let frame = unsafe { &*frame };
    NATIVE.last_pass.store(pass, Ordering::Relaxed);
    let encoder = match frame.stage {
        W3D_NATIVE_STAGE_BEFORE_MAIN_PASS => w3d_native_pass_compute_encoder(pass),
        W3D_NATIVE_STAGE_AFTER_MAIN_PASS => {
            let descriptor = MTLRenderPassDescriptor::new();
            // SAFETY: index 0 is a colour attachment of every render pass descriptor.
            let attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
            // SAFETY: an id<MTLTexture> borrowed for the call.
            let texture = unsafe { &*frame.scene_color.cast::<ProtocolObject<dyn MTLTexture>>() };
            attachment.setTexture(Some(texture));
            attachment.setLoadAction(MTLLoadAction::Load);
            attachment.setStoreAction(MTLStoreAction::Store);
            // Not a render pass descriptor: refused.
            // SAFETY: a live object.
            let wrong = unsafe { w3d_native_pass_render_encoder(pass, frame.scene_color) };
            if !wrong.is_null() {
                problem(PROBLEM_WRONG_DESCRIPTOR_ACCEPTED);
            }
            let descriptor = Retained::as_ptr(&descriptor).cast_mut().cast();
            // SAFETY: a live MTLRenderPassDescriptor.
            unsafe { w3d_native_pass_render_encoder(pass, descriptor) }
        }
        _ => w3d_native_pass_blit_encoder(pass),
    };
    if !encoder.is_null() {
        NATIVE.encoders.fetch_add(1, Ordering::Relaxed);
    }
    !encoder.is_null()
}

#[cfg(feature = "experimental-metal")]
unsafe extern "C" fn native_release(_: *mut c_void) {
    NATIVE.released.fetch_add(1, Ordering::Relaxed);
}

#[cfg(feature = "experimental-metal")]
fn native_hooks() -> W3DNativeHooks {
    W3DNativeHooks {
        context: null_mut(),
        stages: Some(native_stages),
        device_ready: Some(native_ready),
        device_lost: None,
        encode: Some(native_encode),
        frame_dropped: None,
        release: Some(native_release),
    }
}

/// Native Metal hooks: every stage gets its encoder on the render thread; a pass used on
/// another thread and an object that is not a render pass descriptor are refused; removing the
/// hooks releases them once. Then hooks that fail: the frame is dropped, the hooks removed and
/// released, the error queued, and frames go on without them.
#[cfg(feature = "experimental-metal")]
fn native_step(app: &mut App, engine: W3DEngine) {
    // A macOS build with the feature has every capability (the simulator would lack the last two).
    assert_eq!(
        w3d_library_capabilities(),
        W3D_CAPABILITY_NATIVE_METAL
            | W3D_CAPABILITY_MSL_FRAGMENT
            | W3D_CAPABILITY_ORDER_INDEPENDENT_TRANSPARENCY
    );
    let missing = W3DNativeHooks {
        encode: None,
        ..native_hooks()
    };
    // SAFETY: a valid structure.
    assert_eq!(
        unsafe { w3d_engine_set_native_hooks(engine, &missing) },
        W3D_STATUS_INVALID_ARGUMENT
    );
    // SAFETY: a valid structure whose functions follow the contract.
    ok(unsafe { w3d_engine_set_native_hooks(engine, &native_hooks()) });
    let before = status().presented;
    app.until("native stages", |_, status| {
        status.presented >= before + 5 && NATIVE.encoders.load(Ordering::Relaxed) >= 15
    });
    assert_eq!(NATIVE.ready.load(Ordering::Relaxed), 1);
    assert!(NATIVE.family.load(Ordering::Relaxed) >= 1);
    assert_no_native_problems();
    let last = NATIVE.last_pass.load(Ordering::Relaxed);
    assert!(
        w3d_native_pass_blit_encoder(last).is_null(),
        "not on this thread"
    );
    assert_eq!(app.poll_error(), None);
    // SAFETY: null removes them.
    ok(unsafe { w3d_engine_set_native_hooks(engine, null()) });
    app.until("released", |_, _| {
        NATIVE.released.load(Ordering::Relaxed) == 1
    });
    NATIVE.fail.store(true, Ordering::Relaxed);
    let failing_from = NATIVE.encoded.load(Ordering::Relaxed);
    // SAFETY: as above.
    ok(unsafe { w3d_engine_set_native_hooks(engine, &native_hooks()) });
    let mut reported = None;
    let before = status().presented;
    app.until("failing hooks removed", |_, status| {
        reported = reported.take().or_else(|| app_error(engine));
        reported.is_some() && status.presented >= before + 3
    });
    assert!(reported.unwrap().contains("returned false"));
    assert_eq!(NATIVE.encoded.load(Ordering::Relaxed), failing_from + 1);
    assert_eq!(NATIVE.released.load(Ordering::Relaxed), 2);
    assert_no_native_problems();
    let native_end = diagnostics();
    assert_eq!(native_end.unseen, 0);
    assert_eq!(native_end.commits_outside_sections, 0);
    assert_eq!(native_end.missing_reason, 0);
}

/// Without `experimental-metal` the experimental functions exist and refuse, as the build's
/// capabilities say.
#[cfg(not(feature = "experimental-metal"))]
fn native_step(_: &mut App, engine: W3DEngine) {
    assert_eq!(w3d_library_capabilities(), 0);
    // SAFETY: null removes hooks (none can be installed).
    assert_eq!(
        unsafe { w3d_engine_set_native_hooks(engine, null()) },
        W3D_STATUS_UNSUPPORTED
    );
    assert!(w3d_native_pass_compute_encoder(null_mut()).is_null());
    assert!(w3d_native_pass_blit_encoder(null_mut()).is_null());
    let wgsl = PALETTE_WGSL;
    let msl = "fragment float4 fs_main() { return float4(1.0); }";
    let mut shader = 0;
    // SAFETY: valid buffers of the given lengths and a writable output.
    let status = unsafe {
        w3d_shader_create_with_msl_fragment(
            engine,
            null(),
            wgsl.as_ptr().cast(),
            wgsl.len(),
            msl.as_ptr().cast(),
            msl.len(),
            &mut shader,
        )
    };
    assert_eq!(status, W3D_STATUS_UNSUPPORTED);
    assert_eq!(shader, 0);
}

/// The optional passes through the C ABI: render features, ambient occlusion, a level of detail
/// and local lights (tiled lighting has them to shade with) switched on while frames run, their
/// counters read back, then all switched off again.
fn passes_step(app: &mut App, engine: W3DEngine, target: W3DNode, coarse: W3DMesh) {
    let mut glass_desc = base_material(W3D_MATERIAL_KIND_LIT, [0.2, 0.6, 1.0, 0.5]);
    glass_desc.blend = W3D_BLEND_MODE_ALPHA;
    let glass = material(engine, &glass_desc);
    let pane = node(engine, coarse, glass, translation(0.3, 0.2, 1.0));
    let levels = [W3DLodLevel {
        mesh: coarse,
        distance: 0.01,
        reserved: 0,
    }];
    // SAFETY: one level.
    ok(unsafe { w3d_node_set_lod(engine, target, levels.as_ptr(), 1, 0.0, 0.05) });
    ok(w3d_scene_set_ambient_occlusion(engine, 0.5, 1.0, 0.02));
    let point = |position, color| W3DLightDesc {
        kind: W3D_LIGHT_KIND_POINT,
        position,
        color,
        intensity: 3.0,
        range: 8.0,
        ..W3DLightDesc::default()
    };
    let descs = [
        point([1.5, 1.0, 1.5], [1.0, 0.4, 0.2]),
        point([-1.5, 1.0, 1.5], [0.2, 0.5, 1.0]),
        W3DLightDesc {
            kind: W3D_LIGHT_KIND_SPOT,
            direction: [0.0, -1.0, 0.0],
            inner_angle: 0.3,
            outer_angle: 0.7,
            ..point([0.0, 2.5, 0.5], [1.0, 1.0, 1.0])
        },
    ];
    let lights = descs.map(|desc| {
        let mut light = 0;
        // SAFETY: valid pointers.
        ok(unsafe { w3d_light_create(engine, &desc, &mut light) });
        light
    });
    let all = W3D_RENDER_FEATURE_DEPTH_PREPASS
        | W3D_RENDER_FEATURE_OCCLUSION_CULLING
        | W3D_RENDER_FEATURE_TILED_LIGHTING
        | W3D_RENDER_FEATURE_ORDER_INDEPENDENT_TRANSPARENCY;
    ok(w3d_engine_set_render_features(engine, all));
    // Echoed at once; resolved only by a frame of the render thread.
    let sent = app.features();
    assert_eq!(sent.requested, all);
    assert!(sent.pending == 1 || sent.resolved == all, "{sent:?}");
    let before = status().presented;
    app.until("the optional passes", |_, s| s.presented >= before + 5);
    let on = app.render_stats();
    println!("render stats: {on:?}");
    // The report agrees with the counters: the same frame decisions.
    let report = app.features();
    println!("render features: {report:?}");
    assert_eq!(
        (report.pending, report.requested, report.resolved),
        (0, all, all)
    );
    assert!(report.frame >= 1 && report.frame <= app.stats().frames_encoded);
    let oit = if cfg!(not(feature = "experimental-metal")) {
        W3D_FEATURE_STATUS_UNSUPPORTED_BUILD
    } else if cfg!(target_arch = "aarch64") {
        W3D_FEATURE_STATUS_ON
    } else {
        W3D_FEATURE_STATUS_UNSUPPORTED_DEVICE
    };
    let on_ = W3D_FEATURE_STATUS_ON;
    assert_eq!(
        report.status,
        [on_, on_, on_, oit, 0, 0, 0, 0],
        "{report:?}"
    );
    assert_eq!(report.ambient_occlusion, on_);
    assert_eq!(report.bloom, W3D_FEATURE_STATUS_OFF);
    assert_eq!(report.tone_mapping, W3D_FEATURE_STATUS_OFF);
    let oit_bit = if oit == on_ {
        W3D_RENDER_FEATURE_ORDER_INDEPENDENT_TRANSPARENCY
    } else {
        0
    };
    assert_eq!(
        report.effective,
        all & !W3D_RENDER_FEATURE_ORDER_INDEPENDENT_TRANSPARENCY | oit_bit
    );
    assert_eq!(on.transparency_draw_calls > 0, oit == on_, "{on:?}");
    assert_eq!(report.requested_sample_count, 4);
    assert_eq!(report.sample_count, app.stats().sample_count);
    assert!(on.prepass_draw_calls >= 1, "{on:?}");
    assert_eq!(on.ambient_occlusion_passes, 2, "{on:?}");
    assert_eq!(on.nodes_lod_reduced, 1, "{on:?}");
    assert!(on.occlusion_culled_draws >= 1, "{on:?}");
    assert!(
        on.occlusion_tested_instances >= on.occlusion_culled_draws,
        "{on:?}"
    );
    // The light grid (64 x 64 columns) is used only where it culls; these few
    // lights may cover too much of the scene, so 0 is right too.
    assert!(matches!(on.light_tiles, 0 | 4096), "{on:?}");
    assert_eq!(on.local_lights, 3, "{on:?}");
    // Order-independent transparency needs an Apple GPU, which every Apple-silicon Mac has.
    if cfg!(all(feature = "experimental-metal", target_arch = "aarch64")) {
        assert!(on.transparency_draw_calls >= 1, "{on:?}");
    }
    assert_eq!(app.poll_error(), None);

    // A large level-of-detail bias divides the camera's distance below the level's 0.01, so the
    // node draws its own mesh again; bias 1 brings the coarser level back.
    ok(w3d_scene_set_lod_bias(engine, 1.0e6));
    let before = status().presented;
    app.until("the biased level", |_, s| s.presented >= before + 5);
    let biased = app.render_stats();
    assert_eq!(biased.nodes_lod_reduced, 0, "{biased:?}");
    ok(w3d_scene_set_lod_bias(engine, 1.0));
    let before = status().presented;
    app.until("the unbiased level", |_, s| s.presented >= before + 5);
    assert_eq!(app.render_stats().nodes_lod_reduced, 1);

    // One light updated into a spot light, one removed: two left.
    let turned = W3DLightDesc {
        kind: W3D_LIGHT_KIND_SPOT,
        direction: [0.0, 0.0, -1.0],
        inner_angle: 0.0,
        outer_angle: 0.5,
        ..descs[0]
    };
    // SAFETY: a valid description.
    ok(unsafe { w3d_light_update(engine, lights[0], &turned) });
    ok(w3d_light_destroy(engine, lights[1]));
    let before = status().presented;
    app.until("lights changed", |_, s| s.presented >= before + 3);
    let changed = app.render_stats();
    assert_eq!(changed.local_lights, 2, "{changed:?}");
    assert_eq!(app.poll_error(), None);

    // SAFETY: no levels.
    ok(unsafe { w3d_node_set_lod(engine, target, std::ptr::null(), 0, 0.0, 0.05) });
    ok(w3d_scene_set_ambient_occlusion(engine, 0.0, 0.0, 0.0));
    ok(w3d_engine_set_render_features(engine, 0));
    ok(w3d_light_destroy(engine, lights[0]));
    ok(w3d_light_destroy(engine, lights[2]));
    ok(w3d_node_destroy(engine, pane));
    ok(w3d_material_destroy(engine, glass));
    let before = status().presented;
    app.until("the passes off", |_, s| s.presented >= before + 5);
    let off = app.render_stats();
    assert!(off.frame_cpu_p50_us > 0, "CPU times: {off:?}");
    assert!(off.frame_cpu_p95_us >= off.frame_cpu_p50_us, "{off:?}");
    assert!(off.frame_gpu_p50_us > 0, "GPU times: {off:?}");
    assert!(off.frame_gpu_p95_us >= off.frame_gpu_p50_us, "{off:?}");
    assert!(on.upload_peak_kib > 0, "{on:?}");
    assert!(off.upload_peak_kib >= on.upload_peak_kib, "{off:?}");
    assert!(off.deferred_peak_kib >= on.deferred_peak_kib, "{off:?}");
    assert!(off.deferred_kib <= off.deferred_peak_kib, "{off:?}");
    assert_eq!(
        W3DRenderStats {
            frame_cpu_p50_us: 0,
            frame_cpu_p95_us: 0,
            frame_gpu_p50_us: 0,
            frame_gpu_p95_us: 0,
            upload_peak_kib: 0,
            deferred_kib: 0,
            deferred_peak_kib: 0,
            ..off
        },
        W3DRenderStats::default(),
        "every pass counter back to 0: {off:?}"
    );
    let report = app.features();
    assert_eq!(
        (report.pending, report.requested, report.resolved),
        (0, 0, 0)
    );
    assert_eq!(report.effective, 0, "{report:?}");
    assert_eq!(report.status, [0; 8]);
    assert_eq!(report.ambient_occlusion, W3D_FEATURE_STATUS_OFF);
    assert_eq!(app.poll_error(), None);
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
        immediate_size: 16,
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
    // The built-in shaders have no immediate block: 16 bytes are more than it holds, so the
    // node is skipped until they are cleared again.
    let immediates = [0u8; 16];
    // SAFETY: 16 bytes.
    ok(unsafe { w3d_node_set_immediates(engine, instanced, immediates.as_ptr().cast(), 16) });
    // SAFETY: `len` 0 with null bytes.
    ok(unsafe { w3d_node_set_immediates(engine, instanced, std::ptr::null(), 0) });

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
    // No feature requested, and the frames ran none.
    let report = app.features();
    assert_eq!(
        (report.pending, report.requested, report.effective),
        (0, 0, 0),
        "{report:?}"
    );
    assert!(report.frame >= 1 && report.frame <= app.stats().frames_encoded);
    assert_eq!(report.status, [0; 8]);
    assert_eq!(report.requested_sample_count, 4);
    assert_eq!(report.sample_count, stats.sample_count);

    native_step(&mut app, engine);
    passes_step(&mut app, engine, moving, sphere);

    // Screen-space calls use the tick's view size, and follow it when it changes (a rotation):
    // the ray through the centre is the camera's forward direction, the rays through the
    // corners spread with the view's aspect ratio. The drawable follows the view as well, and
    // every frame's projection takes its aspect ratio from the drawable's size.
    assert_eq!(drawable_size(&app.layer), (320, 240));
    ok(w3d_camera_set_perspective(engine, 1.0, 0.1, 100.0));
    // SAFETY: 3 floats each.
    ok(unsafe {
        w3d_camera_look_at(
            engine,
            [0.0f32, 0.0, 5.0].as_ptr(),
            [0.0f32; 3].as_ptr(),
            [0.0f32, 1.0, 0.0].as_ptr(),
        )
    });
    let first_layer = app.layer.clone();
    for (width, height) in [(320u32, 240u32), (240, 320), (320, 240)] {
        app.view = view(width, height);
        app.until("resized", |_, _| {
            drawable_size(&first_layer) == (width, height)
        });
        let (w, h, aspect) = (width as f32, height as f32, width as f32 / height as f32);
        let what = format!("{width}x{height}");
        let (origin, centre) = screen_ray(engine, w / 2.0, h / 2.0);
        assert_near(origin, [0.0, 0.0, 5.0], &what);
        assert_near(centre, [0.0, 0.0, -1.0], &format!("{what} centre"));
        let (_, top_left) = screen_ray(engine, 0.0, 0.0);
        assert_near(
            top_left,
            expected_direction(-1.0, 1.0, aspect),
            &format!("{what} top left"),
        );
        let (_, bottom_right) = screen_ray(engine, w, h);
        let expected = expected_direction(1.0, -1.0, aspect);
        assert_near(bottom_right, expected, &format!("{what} bottom right"));
    }
    ok(w3d_orbit_pan(engine, 10.0, -5.0));
    // SAFETY: 3 floats.
    ok(unsafe { w3d_orbit_frame_sphere(engine, [0.0f32; 3].as_ptr(), 2.5) });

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

    // One live surface per process: a second engine ticking its own layer, no layer, or a
    // zero-sized view while the first is running is refused, retains nothing, and changes
    // nothing of the live surface, which keeps presenting at its size. So does the first engine
    // ticking with a layer that is not its surface's.
    let mut second_engine = 0;
    // SAFETY: null configuration (defaults) and a valid output.
    ok(unsafe { w3d_engine_create(null(), &mut second_engine) });
    let sphere_b = primitive(second_engine, W3D_PRIMITIVE_SPHERE, &[0.5]);
    let unlit_b = material(
        second_engine,
        &base_material(W3D_MATERIAL_KIND_UNLIT, [0.9, 0.2, 0.2, 1.0]),
    );
    node(second_engine, sphere_b, unlit_b, translation(0.0, 0.0, 0.0));
    let mut second = App {
        layer: CAMetalLayer::new(),
        engine: second_engine,
        view: view(64, 48),
        ticks: 0,
    };
    let second_layer = pointer(&second.layer);
    let second_retains = retain_count(&second.layer);
    let empty = view(0, 0);
    let small = second.view;
    // Continuous: the owner's every tick asks for a frame.
    ok(w3d_host_set_render_mode(W3D_RENDER_MODE_CONTINUOUS));
    let running = app.until("running", |tick, _| tick.state == W3D_SURFACE_STATE_RUNNING);
    assert_eq!(running.surface, surface);
    let before = status().presented;
    const ROUNDS: u64 = 30;
    for _ in 0..ROUNDS {
        let own = app.tick();
        assert_eq!(own.surface, surface);
        let foreign = [
            (
                second.tick_with(second_layer, &small),
                "another engine and layer",
            ),
            (
                second.tick_with(null_mut(), &small),
                "another engine, no layer",
            ),
            (
                second.tick_with(second_layer, &empty),
                "another engine, zero-sized view",
            ),
        ];
        for (tick, what) in foreign {
            assert_eq!(tick.refusal, W3D_REFUSAL_ALREADY_OPEN, "{what}: {tick:?}");
            assert_eq!((tick.opened, tick.surface), (0, 0), "{what}");
            assert_eq!(tick.state, W3D_SURFACE_STATE_NONE, "{what}");
            assert!(tick.wants_tick, "{what}: tick again later");
        }
        let own_elsewhere = app.tick_with(second_layer, &small);
        assert_eq!(own_elsewhere.refusal, W3D_REFUSAL_ALREADY_OPEN);
        assert_eq!((own_elsewhere.opened, own_elsewhere.surface), (0, surface));
        std::thread::sleep(TICK);
    }
    let presented = status().presented - before;
    println!("presented {presented} frames in {ROUNDS} rounds with a second engine ticking");
    assert!(
        presented >= ROUNDS / 2,
        "the live surface kept presenting: {presented} frames in {ROUNDS} rounds"
    );
    // Deterministic: only foreign ticks, and a frame requested of the owner after them. A
    // foreign tick that posted a size (or a size of zero) would stop or resize these frames.
    let before = status().presented;
    for _ in 0..ROUNDS {
        second.tick_with(second_layer, &small);
        second.tick_with(null_mut(), &empty);
        app.tick_with(second_layer, &small);
        ok(w3d_engine_request_frame(engine));
        std::thread::sleep(TICK);
    }
    let requested = status().presented - before;
    println!("presented {requested} requested frames in {ROUNDS} rounds of foreign ticks only");
    assert!(
        requested >= ROUNDS / 2,
        "requested frames were presented: {requested} in {ROUNDS} rounds"
    );
    assert_eq!(status().surface, surface);
    assert_eq!(
        second.render_stats(),
        W3DRenderStats::default(),
        "the unattached engine has no frame times"
    );
    assert_eq!(drawable_size(&app.layer), (320, 240), "at its own size");
    assert_eq!(retain_count(&second.layer), second_retains, "not retained");

    // Teardown: refused while the surface lives; detach; destroy once retired. The second
    // engine, ticking all along, is told that the surface is detaching.
    assert_eq!(w3d_engine_destroy(engine), W3D_STATUS_REFUSED);
    ok(w3d_surface_detach(surface));
    let mut result = W3D_DESTROY_REFUSED;
    let start = Instant::now();
    while result == W3D_DESTROY_REFUSED {
        app.tick();
        let waiting = second.tick();
        assert_eq!(waiting.refusal, W3D_REFUSAL_DETACHING, "{waiting:?}");
        assert_eq!(waiting.opened, 0);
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

    // Now the second engine opens a surface of its own, on its layer, at its size.
    let mut second_surface = 0;
    second.until("second surface", |tick, status| {
        if tick.opened != 0 {
            second_surface = tick.opened;
        }
        tick.surface != 0 && status.presented >= 5
    });
    assert_ne!(second_surface, 0);
    assert_ne!(second_surface, surface, "surface handles are never reused");
    assert_eq!(drawable_size(&second.layer), small_size(&small));
    assert_eq!(second.poll_error(), None);
    ok(w3d_surface_detach(second_surface));
    let mut result = W3D_DESTROY_REFUSED;
    let start = Instant::now();
    while result == W3D_DESTROY_REFUSED {
        second.tick_with(null_mut(), &view(0, 0));
        // SAFETY: a valid output.
        ok(unsafe { w3d_surface_destroy(second_surface, &mut result) });
        assert!(start.elapsed() < BOUND, "the second surface never retired");
        std::thread::sleep(TICK);
    }
    assert_eq!(result, W3D_DESTROY_RETIRED);
    assert_eq!(retain_count(&second.layer), second_retains, "released");
    ok(w3d_engine_destroy(second_engine));
    let after_second = diagnostics();
    summary("second", &after_second);
    assert_eq!(after_second.commits_after_close, 0);
    assert_eq!(after_second.commits_outside_sections, 0);
    assert_eq!(after_second.surfaces_retained, 0);
    assert_eq!(after_second.halt, W3D_HALT_NONE);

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

    // An engine destroyed while the render thread sleeps, with no tick after: the render thread
    // is woken to drop its painter, which releases the hooks.
    #[cfg(feature = "experimental-metal")]
    {
        let released = NATIVE.released.load(Ordering::Relaxed);
        let mut late = 0;
        // SAFETY: null configuration (defaults) and a valid output.
        ok(unsafe { w3d_engine_create(null(), &mut late) });
        // SAFETY: valid hooks with static functions and no context.
        ok(unsafe { w3d_engine_set_native_hooks(late, &native_hooks()) });
        // Setting hooks wakes the render thread, which takes the painter in and sleeps again.
        std::thread::sleep(Duration::from_millis(200));
        ok(w3d_engine_destroy(late));
        let start = Instant::now();
        while NATIVE.released.load(Ordering::Relaxed) == released {
            assert!(
                start.elapsed() < Duration::from_secs(2),
                "the hooks of an engine destroyed while the render thread slept were not released"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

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
