//! # engine-ios
//!
//! Lifecycle and GPU-submission safety for driving a wgpu renderer from a UI thread on Apple
//! platforms.
//!
//! iOS may terminate a process, or error its GPU work, if the process submits GPU commands after
//! it entered the background; and freeing a surface or its layer while the GPU still uses them is
//! a use-after-free. This crate contains the platform-independent logic that prevents both. That
//! logic uses no other crate and is tested on every platform with injected time; the parts that
//! touch wgpu, Metal and the layer build on it. (`engine-render` and `engine-core` serve only the
//! scene that the host draws.)
//!
//! ## Threads
//!
//! * **The UI thread** (on iOS, the main thread) receives lifecycle events and display-link
//!   ticks. It never waits for the GPU, a drawable or the render thread, and holds no lock the
//!   render thread takes: it changes atomics and wakes the render thread.
//! * **The render thread** (one per process) owns every wgpu object and makes every wgpu call.
//! * **Handler threads**, chosen by the GPU driver, run the scheduled and completed handlers of
//!   command buffers. They write atomics of their own buffer's record and nothing else.
//!
//! ## Invariants
//!
//! 1. **One word admits all GPU work** ([`gate`]). Every commit-capable call runs inside a
//!    [`Section`] that the render thread obtains from [`Gate::admit`] as its last step before the
//!    call. The UI thread's [`Gate::close`] is the first effect of every event that must stop GPU
//!    submission (resigning active, entering the background, detaching the view): a single atomic
//!    `fetch_and` that cannot panic. Every admission is ordered before the close, which then sees
//!    the section in progress, or after it and refused. A section admitted just before a close may
//!    still finish its submit and the paired present; nothing else is committed afterwards.
//! 2. **No stale work.** Each opening raises the epoch, and an admission names the epoch its
//!    work began in: work begun before a close (for example, a drawable acquired before the app
//!    resigned) can never be admitted after a later reopening.
//! 3. **Acknowledge, then close out** ([`barrier::Barrier`]). The render thread acknowledges a
//!    closed epoch only when no section runs and the UI thread has finished recording the close;
//!    it closes the epoch out only once every command buffer in flight at that moment has
//!    finished. The UI thread opens no new epoch before that ([`barrier::may_open`]). After the
//!    app first leaves the active phase, each activation also waits for a debounce interval
//!    ([`gate::Settle`]), which outlasts the brief spurious activation that locking a device can
//!    produce.
//! 4. **Release only on proof** ([`records`], [`ledger`]). An observed command queue records
//!    every command buffer and its completion. A detached generation's surface is dropped, and
//!    its layer released, only once every buffer it committed has completed (or ended with an
//!    error, which is terminal). If any buffer may exist without a record, or a record can never
//!    learn its buffer's end, the surface and layer are kept for the rest of the process and no
//!    new generation starts. A timeout is never permission to free.
//! 5. **Bounded work.** At most [`barrier::MAX_FRAMES_IN_FLIGHT`] frames are in flight, counted
//!    from the records. When the records are nearly full, admission is refused and frames are
//!    dropped rather than records of unfinished buffers given up.
//! 6. **Failures stop, they do not retry blindly.** A lost device is rebuilt once per process; a
//!    second loss is a failure. A lost surface is recreated at most twice per activation, with
//!    backoff ([`barrier::SurfaceRetries`]). A missing drawable is retried a bounded number of
//!    times ([`acquire::NoDrawablePolicy`]). The halt level ([`barrier::Halt`]) only gets worse,
//!    except for a quarantine that ends when its late buffers finish.
//!
//! ## Modules
//!
//! * [`time`]: timestamps and the injectable clock.
//! * [`gate`]: the admission word, the app phase and the activation debounce.
//! * [`acquire`]: what to do with each result of acquiring a drawable.
//! * [`records`]: the bookkeeping of every command buffer.
//! * [`ledger`]: the render thread's interface to that bookkeeping, and a test fake.
//! * [`barrier`]: the render thread's and the UI thread's decisions, and diagnostics.
//! * `painters` (Apple platforms): two built-in painters, a clear colour and a triangle.
//! * [`SceneClient`] and [`SceneInbox`]: an `engine-render` scene edited from the UI thread by
//!   commands, and, on Apple platforms, `ScenePainter`, the standard painter that draws it.
//!
//! On Apple platforms (iOS, and macOS for testing) the crate also has the host itself: the render
//! thread, wgpu on Metal behind an observed command queue, and the functions below. Elsewhere it
//! builds without them (and without wgpu's Metal backend and the Objective-C runtime).
//!
//! ## Experimental features
//!
//! * `experimental-metal` (off by default; enables `engine-render`'s feature of the same name):
//!   native Metal frame stages on Apple platforms (`NativeMetal`, `NativeMetalHooks`,
//!   `NativePass`, `NativeMetalCaps`), and `SceneClient::create_shader_with_msl_fragment`.
//!   Experimental APIs are outside the semver guarantees: they may change or go away in any
//!   release. Without the feature, frame stages (`SceneClient::set_frame_hooks` with any
//!   `engine_render::FrameHooks`) and everything else stay available.
//!
//! ## The host
//!
//! The host application calls, on the UI thread:
//!
//! * `configure(HostConfig)` once, then `app_phase(Phase)` at launch and on every phase change;
//! * `close(CloseReason)` as the **first statement** of its handlers for resigning active,
//!   entering the background, and the view leaving its window;
//! * `tick(layer, View, scale, PainterId, now())` on every display-link tick, while
//!   `Ticked::wants_tick` or `Status::live` says so;
//! * `detach(handle)` when the view goes away for good, then `destroy(handle)` on later ticks until
//!   it answers `Retired` or `RetiredWithError`;
//! * `wake()` after changing what a painter draws (on demand the attached painter decides
//!   whether that needs a frame; in continuous mode the next tick's frame draws it, or the render
//!   thread does if no tick comes within 50 ms), `request_frame()` for a frame whatever the
//!   painters say, and `memory_warning()`, `set_render_mode(RenderMode)`, `status()` and
//!   `diagnostics()` as it needs.
//!
//! What it draws comes from painters (`Painter`), registered from any thread with
//! `register_painter`. Every call to a painter is made on the render thread. A painter records
//! the frame's command buffers (usually one) into encoders the host owns (`PaintFrame::record`),
//! which the render thread submits with one submit; the painter's writes go through the
//! `UploadSink` that it is given inside the frame's admitted section. The host itself never hands
//! a painter the queue.
//!
//! ## Extension tiers
//!
//! The guarantees above (one word admits all GPU work, nothing committed after a close, release
//! only on proof) hold for the work the host submits. In wgpu 31 every wgpu object leads back to
//! its device and that device's queue in safe Rust, so what extension code may do depends on
//! whether it is handed wgpu objects. There are three tiers:
//!
//! * **Owner**: the host itself (it opens the device and keeps it and its queue for good, and is
//!   the gate) and the code that made a device of its own (`engine_render::Engine`, ...).
//! * **Restricted** (the default): a `Painter`, and frame hooks (`engine_render::FrameHooks`,
//!   installed with [`SceneClient::set_frame_hooks`]), written in safe Rust. They are given
//!   `engine_render::ext` handles only: `ext::Gpu` creates resources, `ext::Recorder` records into
//!   encoders the host owns, `ext::Staging` and the `UploadSink` stage writes, and resources are
//!   opaque handles whose wgpu object is reached only through `unsafe` calls. None is, or leads
//!   to, a device or a queue, so such code cannot reach the host's device or queue, and cannot
//!   submit, present, write the queue, poll or wait on them outside the host's admitted
//!   sections. Restricted is not a sandbox: it can still create invalid resources (a device
//!   error, on which the host fails), panic, take a lot of time, or make a Metal command queue
//!   or a wgpu device of its own (and wrap that device's objects with the safe
//!   `ext::Gpu::adopt_*`, a device mismatch); the host does not police work on queues it does
//!   not own.
//!   An application that only edits scenes through [`SceneClient`], the C ABI of `engine-ffi` or
//!   the Swift package's scene API, and installs no native Metal stages, is in this tier too.
//! * **Trusted**: code that opts into raw wgpu with `unsafe` (`PaintFrame::trusted`,
//!   `engine_render::FrameContext::trusted`, the `as_raw` of an `ext` handle), and native Metal
//!   stages (`NativeMetal`, an `unsafe trait`, with the `experimental-metal` feature; from C,
//!   `w3d_engine_set_native_hooks`), which are given the Metal device. Such code must keep the
//!   contract of `PaintFrame::trusted` (create and drop resources, encode and stage writes only,
//!   also with what is reached from the objects; never submit, present, write the queue, poll,
//!   wait or map; keep no queue, and keep the device or resources beyond a call only to use them
//!   under the same contract in later calls, never after `Painter::device_lost`). The host does not and cannot enforce that contract: work that trusted
//!   code submits by itself is outside the gate, can happen during or after a close, and is not
//!   reliably told apart by the observer's counters, so none of the guarantees above covers it.
//!   In this crate, only `ScenePainter` (which needs the device for `engine_render::Renderer`) and
//!   `NativeMetalHooks` are trusted.
//!
//! The `UploadSink` gives out no queue, and neither a sink nor a `PaintFrame` can be built
//! outside this crate; their documentation has the compile-fail examples.
//!
//! ## The host application's contract
//!
//! The host relies on these, and cannot check most of them:
//!
//! 1. The view's `layerClass` is `CAMetalLayer`, and the layer is passed to every tick. A tick
//!    with any other object opens nothing.
//! 2. The layer's delegate (normally the view) returns `NSNull()` from `action(for:forKey:)`: no
//!    implicit animation of the layer's properties, which the render thread changes.
//! 3. Sizes are in pixels: the view's bounds times its content scale. The host passes the size to
//!    the render thread, which sets the layer's `drawableSize` through wgpu. The UI side never
//!    sets or reads `drawableSize` itself.
//! 4. `close` is the first statement of the will-resign-active, did-enter-background and
//!    view-left-window handlers, before anything else that could take time or fail. Nothing in
//!    `close` before the gate's closing can panic.
//! 5. The view, and so its layer, is held strongly by the application until `destroy` returns
//!    `Retired` or `RetiredWithError` for its generation. The host also keeps its own retain of
//!    the layer until then; a generation that is `Retained` keeps the layer to the end of the
//!    process.
//! 6. Every host function is called on the UI thread: on iOS the main thread, elsewhere the first
//!    thread that called the host. Calls from other threads are refused and change nothing. Only
//!    `register_painter`, `unregister_painter` and `now` may be called from any thread.
//! 7. The process is built with `panic = "unwind"` (the crate refuses to build otherwise): a panic
//!    in the host is contained and halts it, rather than aborting the app.
#![warn(missing_docs)]

// A panic must stay on the thread that raised it: the render thread and the UI thread's calls
// contain theirs, and an abort would take the app down instead of halting the host.
#[cfg(panic = "abort")]
compile_error!("engine-ios needs panic = \"unwind\": it contains panics instead of aborting");

pub mod acquire;
pub mod barrier;
pub mod gate;
pub mod ledger;
pub mod records;
mod source_fingerprint;
pub mod time;

// Generic, and tested on every platform; only Apple builds run them.
#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
mod cadence;
#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
mod frame_times;
#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
mod host;
#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
mod painter;
#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
mod render;
#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
mod scene_client;

#[cfg(target_vendor = "apple")]
mod api;
#[cfg(target_vendor = "apple")]
mod backend;
#[cfg(all(target_vendor = "apple", feature = "experimental-metal"))]
mod native;
#[cfg(target_vendor = "apple")]
mod observer;
#[cfg(target_vendor = "apple")]
pub mod painters;
#[cfg(target_vendor = "apple")]
mod prewarm;
#[cfg(target_vendor = "apple")]
mod queue;
#[cfg(target_vendor = "apple")]
mod scene_painter;
#[cfg(target_vendor = "apple")]
mod streaming;
#[cfg(target_vendor = "apple")]
mod sys;

pub use acquire::{Acquired, NoDrawable, NoDrawablePolicy, SurfaceState};
pub use barrier::{
    Barrier, BarrierConfig, Diagnostics, EpochDiagnostics, Halt, OpenConditions, Refusal, Release,
    SurfaceRetries, View, may_open,
};
pub use cadence::{
    CADENCE_COOL_RECOVERY_NS, CadenceAdaptation, CadenceCounts, CadencePolicy, CadencePower,
    CadenceProfile, CadenceReason, CadenceStatus, CadenceThermal, CadenceTick, DisplayLinkTiming,
    EffectiveCadence,
};
pub use frame_times::FrameTimes;
pub use gate::{AppPhase, CloseReason, Closing, Gate, Phase, PhaseReading, Section, Settle, Word};
pub use host::{Destroyed, HostConfig, StartupMarks, State, Status, Ticked};
pub use ledger::{
    DeviceId, Finished, Ledger, LedgerDiagnostics, MissingReason, Present, SectionId, SectionKind,
    Snapshot, Swept,
};
pub use painter::{PaintError, PainterId, RenderMode};
pub use records::{Buffer, Counters, Outcome, Records};
pub use scene_client::{
    BufferId, ClientError, DEFAULT_QUEUE_LIMIT, LightId, LodLevelSpec, LodSpec, MAX_BUFFER_SIZE,
    MAX_QUEUED_ERRORS, MAX_TEXTURE_SIZE, MaterialId, MaterialSpec, MeshId, NodeId, SceneClient,
    SceneCommand, SceneHooks, SceneInbox, ScenePainterConfig, SceneStats, ShaderId, TextureId,
    scene_channel,
};
pub use scene_client::{
    MaskMaterialSpec, PbrMaterialSpec, SceneQueuePressure, StaticUnlitError, StaticUnlitMesh,
    TypedMaterialSpec,
};
pub use time::{AtomicNanos, Clock, ManualClock, MonotonicClock, Nanos};

#[cfg(target_vendor = "apple")]
pub use api::{
    app_phase, cadence_status, close, configure, configure_with_textures, contained,
    current_surface, destroy, detach, diagnostics, is_ui_thread, memory_warning, now,
    register_painter, request_frame, set_render_mode, simulate_device_loss, status, tick,
    tick_timed, tick_timed_with_mode, unregister_painter, wake,
};
#[cfg(all(target_vendor = "apple", feature = "experimental-metal"))]
pub use native::{
    NativeDevice, NativeFrameInfo, NativeMetal, NativeMetalCaps, NativeMetalHooks, NativePass,
};
#[cfg(target_vendor = "apple")]
pub use painter::{PaintFrame, PaintTarget, Painter, TrustedPaint};
#[cfg(target_vendor = "apple")]
pub use queue::UploadSink;
#[cfg(target_vendor = "apple")]
pub use scene_painter::{COMMANDS_PER_CALL, MAX_DEFERRED_BYTES, ScenePainter};

#[cfg(test)]
#[path = "scan_tests.rs"]
mod scan_tests;

#[cfg(test)]
#[path = "render_scan_tests.rs"]
mod render_scan_tests;
