//! The engines of the process, owned by the UI thread.
//!
//! The registry is a thread-local of the UI thread: every entry point that reaches it has
//! checked the thread first, so no other thread ever sees it and no lock is needed. A call that
//! re-enters the library while the registry is borrowed (for example from a callback while a
//! layer is released) fails with `W3D_STATUS_INTERNAL` instead of aliasing it.
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use engine_core::{Camera, OrbitController, Viewport};
use engine_ios::{RenderMode, SceneClient};

use crate::guard::{Outcome, bad_handle, fail};
use crate::types::*;

/// The top byte of every engine handle; resource handles have their own (see
/// `engine_ios::MeshId` and friends).
const ENGINE_TAG: u64 = 0x45 << 56;
/// Engine handles are never reused within the process.
static NEXT_ENGINE: AtomicU64 = AtomicU64::new(1);

/// A new engine handle: never 0, never reused.
pub(crate) fn new_engine_handle() -> W3DEngine {
    ENGINE_TAG | (NEXT_ENGINE.fetch_add(1, Ordering::Relaxed) & ((1 << 56) - 1))
}

/// One engine: the client of its scene, how the scene is drawn, and the UI thread's own state.
pub(crate) struct Engine {
    /// Sends the scene's changes, validated.
    pub(crate) client: SceneClient,
    /// The painter that draws the scene on the render thread.
    #[cfg(target_vendor = "apple")]
    pub(crate) painter: engine_ios::PainterId,
    /// Without a host, the scene's changes are applied here, on the UI thread, as they are made.
    #[cfg(not(target_vendor = "apple"))]
    pub(crate) inbox: engine_ios::SceneInbox,
    /// The camera as last sent.
    pub(crate) camera: Camera,
    /// The orbit controller; its result is sent as the camera.
    pub(crate) orbit: OrbitController,
    /// The view's size at the last tick that had one, in pixels.
    pub(crate) view: Option<(u32, u32)>,
    /// The renderer's settings as last sent.
    pub(crate) render: engine_render::RenderSettings,
    /// CPU-copy policy for the lifetime of this scene.
    pub(crate) retention: engine_render::ResourceRetention,
}

impl Engine {
    /// After a change was sent: on Apple platforms the render thread is woken. On demand, the
    /// painter of this engine's scene decides whether it needs a frame (only if it is attached
    /// and the change altered what it drew), and the host's global frame request is left alone,
    /// so editing one engine never makes another engine's idle view draw. In continuous mode the
    /// change is noted and drawn by the next tick's frame, or, if no tick of the attached view
    /// comes in time (50 ms, or one and a half periods of steady ticks slower than 30 Hz), as on
    /// demand ([`engine_ios::wake`]). Elsewhere the change is applied at once.
    pub(crate) fn changed(&mut self) {
        #[cfg(target_vendor = "apple")]
        engine_ios::wake();
        #[cfg(not(target_vendor = "apple"))]
        self.inbox.apply(usize::MAX);
    }

    /// The viewport of the last tick, if there was one with a size.
    pub(crate) fn viewport(&self) -> Outcome<Viewport> {
        self.view
            .map(|(width, height)| Viewport::from_size(width as f32, height as f32))
            .ok_or_else(|| {
                fail(
                    W3D_STATUS_REFUSED,
                    "no view size yet: w3d_engine_tick has not seen a sized view",
                )
            })
    }

    /// The aspect ratio of the last tick's view, or 1.
    pub(crate) fn aspect(&self) -> f32 {
        self.viewport().map_or(1.0, |viewport| viewport.aspect())
    }

    /// Sends `camera`, and keeps it if it was accepted.
    pub(crate) fn send_camera(&mut self, camera: Camera) -> Outcome {
        self.client.set_camera(camera)?;
        self.camera = camera;
        self.changed();
        Ok(())
    }

    /// Applies `orbit` to the camera and sends it; both are kept only if it was accepted.
    pub(crate) fn send_orbit(&mut self, orbit: OrbitController, mut camera: Camera) -> Outcome {
        orbit.apply(&mut camera);
        self.send_camera(camera)?;
        self.orbit = orbit;
        Ok(())
    }
}

/// Every engine, the surfaces they opened, and the host settings this library tracks.
#[derive(Default)]
#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
pub(crate) struct Registry {
    pub(crate) engines: HashMap<W3DEngine, Engine>,
    /// Surfaces that a tick of an engine opened and `w3d_surface_destroy` has not retired.
    pub(crate) surfaces: HashMap<W3DSurface, W3DEngine>,
    /// The render mode given to the host last (or to be given when it is configured).
    pub(crate) render_mode: RenderMode,
    /// The host was configured, by `w3d_host_configure` or by the first tick.
    pub(crate) configured: bool,
}

thread_local! {
    static REGISTRY: RefCell<Registry> = RefCell::new(Registry::default());
}

/// Runs `body` with the registry. Call only on the UI thread.
pub(crate) fn with_registry<R>(body: impl FnOnce(&mut Registry) -> Outcome<R>) -> Outcome<R> {
    REGISTRY
        .try_with(|registry| {
            let mut registry = registry.try_borrow_mut().map_err(|_| {
                fail(
                    W3D_STATUS_INTERNAL,
                    "re-entrant call: the library was called while it was running",
                )
            })?;
            body(&mut registry)
        })
        .unwrap_or_else(|_| Err(fail(W3D_STATUS_INTERNAL, "the UI thread is ending")))
}

/// Runs `body` with one engine. Call only on the UI thread.
pub(crate) fn with_engine<R>(
    engine: W3DEngine,
    body: impl FnOnce(&mut Engine) -> Outcome<R>,
) -> Outcome<R> {
    with_registry(|registry| {
        let engine = registry
            .engines
            .get_mut(&engine)
            .ok_or_else(|| bad_handle("engine"))?;
        body(engine)
    })
}
