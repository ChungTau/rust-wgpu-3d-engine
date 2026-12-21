//! The C ABI of rust-wgpu-3d-engine: every function of `include/w3d_engine.h`.
//!
//! An application links the static library (`libengine_ffi.a`) and includes the header. Each
//! engine is an `engine-render` scene drawn through the `engine-ios` host by a
//! [`ScenePainter`](engine_ios::ScenePainter); the application drives it from its UI thread
//! with one `w3d_engine_tick` per display refresh and reports lifecycle events with the
//! `w3d_host_*` functions.
//!
//! # Every entry point
//!
//! 1. checks its arguments: null pointers, sizes, enumeration values (each a `u32` compared
//!    with the header's constants; nothing from C is transmuted into a Rust enum), and copies
//!    what it reads with unaligned reads, so no pointer needs any alignment;
//! 2. checks the thread (`W3D_STATUS_WRONG_THREAD` elsewhere, with nothing changed), unless the
//!    header says "any thread";
//! 3. runs its body inside `catch_unwind`: a panic never crosses the boundary; it returns
//!    `W3D_STATUS_PANIC` and, on the UI thread, puts the host in its failed state for good;
//! 4. returns a status, and on failure records a message for the calling thread
//!    (`w3d_last_error_message`).
//!
//! The nine functions without a status (`w3d_abi_version`, `w3d_library_capabilities`,
//! `w3d_version_string`, `w3d_last_error_message`, `w3d_shader_prelude`, `w3d_host_now_ns` and
//! the three `w3d_native_pass_*` accessors) run on any thread (the accessors only inside the
//! encode callback) and do not go through that guard: they answer a fixed value (0 or null) for
//! a refusal, and run whatever more than a constant they do inside a fallback guard of their own,
//! so a panic does not cross the boundary from them either, and does not fail the host.
//!
//! # Build capabilities
//!
//! Every function exists in every build. What a build has compiled in (native Metal, MSL
//! fragment stages, order-independent transparency) is `w3d_library_capabilities`, independent
//! of `W3D_ABI_VERSION`; an experimental entry point without its capability answers
//! `W3D_STATUS_UNSUPPORTED` or null (the header's "Experimental features" table). Whether a
//! requested render feature ran, and why not, is `w3d_engine_effective_render_features`.
//!
//! # Extension trust tiers
//!
//! The header's "Extension trust tiers": the scene functions are the restricted tier (no device,
//! queue or object that leads to one is handed out; C has no restricted hook of its own); native
//! Metal hooks (`w3d_engine_set_native_hooks`, `w3d_native_pass_*`) are trusted, since an
//! `MTLDevice` can make command queues of its own; MSL fragment stages are trusted input, passed
//! to Metal unchecked.
//!
//! # State
//!
//! The engines live in a registry owned by the UI thread (a thread-local of that thread: every
//! entry point that reaches it has checked the thread). Engine handles are generational: a
//! process-wide counter under a tag byte, never 0 and never reused. Resource handles are the
//! ids of each engine's [`SceneClient`](engine_ios::SceneClient), which carry their kind and are
//! never reused either; an engine accepts only its own live ones, so a stale handle, one of
//! another kind or one of another engine is `W3D_STATUS_INVALID_HANDLE`, synchronously. Surface
//! handles are the host's generation numbers.
//!
//! The camera and the orbit controller are computed on the UI thread with `engine-core`; the
//! result is sent as the camera. Screen-space calls use the view size of the last tick.
//!
//! # Platforms
//!
//! Without `CAMetalLayer` (anything but Apple platforms) the crate builds and links; there is
//! no host, so `w3d_engine_tick`, the surface functions and the host functions (except
//! `w3d_host_now_ns`) return `W3D_STATUS_UNSUPPORTED`, while the scene functions validate and
//! apply their changes to a scene that is never drawn.

#[cfg(panic = "abort")]
compile_error!("engine-ffi needs panic = \"unwind\": it reports panics as W3D_STATUS_PANIC");

mod camera;
mod engine;
mod guard;
mod host;
#[cfg(all(target_vendor = "apple", feature = "experimental-metal"))]
mod lease;
mod library;
mod mobile;
mod native;
mod read;
mod registry;
mod scene;
mod source_fingerprint;
mod types;

pub use camera::*;
pub use engine::*;
pub use host::*;
pub use library::*;
pub use mobile::{
    w3d_engine_post_diagnostics, w3d_engine_render_diagnostics, w3d_engine_renderer_capabilities,
    w3d_engine_set_renderer_profile, w3d_engine_set_renderer_profile_with_post,
    w3d_host_cadence_status,
};
pub use native::*;
pub use scene::*;
pub use types::*;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod pure_tests;
