//! Experimental: native Metal work in a frame, from C. The application's callbacks run on the
//! render thread, inside the frame's encode, before its admission (see `engine_ios::NativeMetal`
//! for the contract and how the host's gate and ledger stay whole).
//!
//! A pass is handed to `encode` as an opaque pointer, valid during that call on that thread only:
//! the accessors compare it with the pass of the call in progress on the calling thread, and
//! answer null for any other pointer, on any other thread, or after the call.
//!
//! Without the `experimental-metal` feature (on by default), or off Apple platforms, the functions
//! exist but install nothing: `w3d_engine_set_native_hooks` answers `W3D_STATUS_UNSUPPORTED` and
//! the encoder accessors null.
use std::ffi::c_void;

use crate::guard::{guard, invalid, ui_thread};
use crate::read::value;
use crate::scene::engine_handle;
use crate::types::*;

/// Installs `hooks` as the native Metal work of `engine` (a copy of the structure is kept);
/// null removes them. Hooks replaced or removed get `release` on the render thread, after their
/// last other call. A call that fails installs nothing and never calls `release`.
/// `W3D_STATUS_UNSUPPORTED` off Apple platforms and without the `experimental-metal` feature.
///
/// # Safety
///
/// `hooks` is null or points to a `W3DNativeHooks` whose functions and context follow the
/// contract in the header, until `release` is called.
#[no_mangle]
pub unsafe extern "C" fn w3d_engine_set_native_hooks(
    engine: W3DEngine,
    hooks: *const W3DNativeHooks,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        let hooks = if hooks.is_null() {
            None
        } else {
            // SAFETY: non-null, a W3DNativeHooks by the caller's contract.
            Some(unsafe { value(hooks, "hooks") }?)
        };
        if hooks.is_some_and(|hooks| hooks.stages.is_none() || hooks.encode.is_none()) {
            return Err(invalid("hooks: stages and encode are required"));
        }
        ui_thread()?;
        apple::set(engine, hooks)
    })
}

/// A render command encoder (`id<MTLRenderCommandEncoder>`) on the pass's command buffer for
/// `descriptor` (an `MTLRenderPassDescriptor *`), borrowed until the next encoder is asked for or
/// `encode` returns; it ends the encoder asked for before. Null if `pass` is not the pass of the
/// call in progress on this thread, `descriptor` is not a render pass descriptor, or Metal
/// refused.
///
/// # Safety
///
/// `descriptor` is null or a live Objective-C object.
#[no_mangle]
pub unsafe extern "C" fn w3d_native_pass_render_encoder(
    pass: *mut c_void,
    descriptor: *mut c_void,
) -> *mut c_void {
    // SAFETY: as the caller's contract states.
    unsafe { apple::render(pass, descriptor) }
}

/// A compute command encoder (`id<MTLComputeCommandEncoder>`), as for
/// `w3d_native_pass_render_encoder`.
#[no_mangle]
pub extern "C" fn w3d_native_pass_compute_encoder(pass: *mut c_void) -> *mut c_void {
    apple::compute(pass)
}

/// A blit command encoder (`id<MTLBlitCommandEncoder>`), as for
/// `w3d_native_pass_render_encoder`.
#[no_mangle]
pub extern "C" fn w3d_native_pass_blit_encoder(pass: *mut c_void) -> *mut c_void {
    apple::blit(pass)
}

#[cfg(not(all(target_vendor = "apple", feature = "experimental-metal")))]
mod apple {
    use std::ffi::c_void;

    use crate::guard::{fail, Outcome};
    use crate::types::*;

    pub(super) fn set(_: W3DEngine, _: Option<W3DNativeHooks>) -> Outcome {
        Err(fail(
            W3D_STATUS_UNSUPPORTED,
            "native Metal needs an Apple platform and the experimental-metal feature",
        ))
    }

    pub(super) unsafe fn render(_: *mut c_void, _: *mut c_void) -> *mut c_void {
        std::ptr::null_mut()
    }

    pub(super) fn compute(_: *mut c_void) -> *mut c_void {
        std::ptr::null_mut()
    }

    pub(super) fn blit(_: *mut c_void) -> *mut c_void {
        std::ptr::null_mut()
    }
}

#[cfg(all(target_vendor = "apple", feature = "experimental-metal"))]
mod apple {
    use std::cell::Cell;
    use std::ffi::c_void;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use engine_ios::{NativeDevice, NativeMetal, NativeMetalHooks, NativePass};
    use engine_render::{FrameStage, FrameStages};
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2::Message;
    use objc2_metal::MTLRenderPassDescriptor;

    use crate::guard::Outcome;
    use crate::registry::with_engine;
    use crate::types::*;

    thread_local! {
        /// The pass of the `encode` call in progress on this thread, or null.
        static CURRENT: Cell<*mut c_void> = const { Cell::new(std::ptr::null_mut()) };
    }

    /// The C hooks, as native Metal work.
    struct CHooks(W3DNativeHooks);

    // SAFETY: the header's contract makes the context and functions usable from the render
    // thread, where every call is made (and `release`, normally, too).
    unsafe impl Send for CHooks {}

    impl Drop for CHooks {
        fn drop(&mut self) {
            if let Some(release) = self.0.release {
                // SAFETY: once, after the last other call, as the header promises.
                unsafe { release(self.0.context) };
            }
        }
    }

    fn pointer<T: ?Sized + Message>(object: &T) -> *mut c_void {
        (object as *const T).cast_mut().cast()
    }

    // SAFETY: the C side promises the contract of `NativeMetal` in the header's terms.
    unsafe impl NativeMetal for CHooks {
        fn stages(&mut self) -> FrameStages {
            match self.0.stages {
                // SAFETY: a function of the hooks, with their context, on the render thread.
                Some(stages) => FrameStages::from_bits(unsafe { stages(self.0.context) }),
                None => FrameStages::NONE,
            }
        }

        fn device_ready(&mut self, device: &NativeDevice<'_>) {
            let info = W3DNativeDeviceInfo {
                device: pointer(device.device),
                scene_color_format: device.scene_color_format.0 as u64,
                output_format: device.output_format.0 as u64,
                apple_gpu_family: device.caps.apple_family,
                tile_shaders: device.caps.tile_shaders,
                simulator: device.caps.simulator,
                reserved: [0; 2],
            };
            if let Some(ready) = self.0.device_ready {
                // SAFETY: as above; `info` lives across the call.
                unsafe { ready(self.0.context, &info) };
            }
        }

        fn device_lost(&mut self) {
            if let Some(lost) = self.0.device_lost {
                // SAFETY: as above.
                unsafe { lost(self.0.context) };
            }
        }

        fn encode(&mut self, stage: FrameStage, pass: &mut NativePass<'_>) -> Result<(), String> {
            let Some(encode) = self.0.encode else {
                return Ok(());
            };
            let info = pass.info();
            let frame = W3DNativeFrameInfo {
                stage: stage as u32,
                width: info.width,
                height: info.height,
                time_seconds: info.time_seconds,
                frame_index: info.frame_index,
                view: info.view,
                projection: info.projection,
                scene_color: pointer(pass.scene_color()),
                output: pointer(pass.output()),
            };
            let token: *mut c_void = (pass as *mut NativePass<'_>).cast();
            let outer = CURRENT.with(|current| current.replace(token));
            // SAFETY: as above; `frame` and the pass live across the call.
            let encoded = unsafe { encode(self.0.context, &frame, token) };
            CURRENT.with(|current| current.set(outer));
            if encoded {
                Ok(())
            } else {
                Err("the native encode callback returned false".to_owned())
            }
        }

        fn frame_dropped(&mut self) {
            if let Some(dropped) = self.0.frame_dropped {
                // SAFETY: as above.
                unsafe { dropped(self.0.context) };
            }
        }
    }

    pub(super) fn set(engine: W3DEngine, hooks: Option<W3DNativeHooks>) -> Outcome {
        with_engine(engine, |engine| {
            // Wrapped only now: a call that fails before owns nothing to release.
            let hooks = hooks.map(|hooks| -> Box<dyn engine_render::FrameHooks + Send> {
                Box::new(NativeMetalHooks::new(CHooks(hooks)))
            });
            engine.client.set_frame_hooks(hooks);
            engine.changed();
            Ok(())
        })
    }

    /// Runs `body` with the pass of the call in progress, if `token` names it.
    fn with_pass(
        token: *mut c_void,
        body: impl FnOnce(&mut NativePass<'_>) -> *mut c_void,
    ) -> *mut c_void {
        if token.is_null() || CURRENT.with(Cell::get) != token {
            return std::ptr::null_mut();
        }
        // SAFETY: the token is the address of the pass that `encode` above lent to the callback
        // in progress on this thread, alive and not otherwise borrowed until it returns.
        let pass = unsafe { &mut *token.cast::<NativePass<'_>>() };
        catch_unwind(AssertUnwindSafe(|| body(pass))).unwrap_or(std::ptr::null_mut())
    }

    pub(super) unsafe fn render(token: *mut c_void, descriptor: *mut c_void) -> *mut c_void {
        if descriptor.is_null() {
            return std::ptr::null_mut();
        }
        // SAFETY: a live Objective-C object, by the caller's contract.
        let object = unsafe { &*descriptor.cast::<AnyObject>() };
        let Some(descriptor) = object.downcast_ref::<MTLRenderPassDescriptor>() else {
            return std::ptr::null_mut();
        };
        with_pass(token, |pass| {
            pass.render(descriptor)
                .map_or(std::ptr::null_mut(), |encoder| {
                    pointer::<ProtocolObject<_>>(encoder)
                })
        })
    }

    pub(super) fn compute(token: *mut c_void) -> *mut c_void {
        with_pass(token, |pass| {
            pass.compute().map_or(std::ptr::null_mut(), |encoder| {
                pointer::<ProtocolObject<_>>(encoder)
            })
        })
    }

    pub(super) fn blit(token: *mut c_void) -> *mut c_void {
        with_pass(token, |pass| {
            pass.blit().map_or(std::ptr::null_mut(), |encoder| {
                pointer::<ProtocolObject<_>>(encoder)
            })
        })
    }
}
