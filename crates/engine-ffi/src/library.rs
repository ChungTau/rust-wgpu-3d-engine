//! Library: version, capabilities, the shader prelude and the last error. Any thread.
//!
//! None of these returns a status, so none goes through `guard`: each answers a fixed value
//! instead, and those that do more than return a constant run inside [`or_fallback`], so a panic
//! never crosses the boundary from them either.
use std::ffi::c_char;
use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::guard::{copy_string, last_error};
use crate::types::*;

/// Runs `body`, answering `fallback` if it panics: the guard of the entry points that have no
/// status to report a panic with. It does not touch the host (these functions run on any
/// thread).
pub(crate) fn or_fallback<R>(fallback: R, body: impl FnOnce() -> R) -> R {
    catch_unwind(AssertUnwindSafe(body)).unwrap_or(fallback)
}

/// The ABI revision of this library: [`W3D_ABI_VERSION`]. Any thread.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_abi_version() -> u32 {
    W3D_ABI_VERSION
}

/// What this build has compiled in, as [`w3d_library_capabilities`] answers it; also what the
/// experimental entry points check before they do anything.
pub(crate) const fn capabilities() -> u32 {
    let native = cfg!(all(target_vendor = "apple", feature = "experimental-metal"));
    let simulator = cfg!(target_abi = "sim");
    let mut capabilities = 0;
    if native {
        capabilities |= W3D_CAPABILITY_NATIVE_METAL;
        if !simulator {
            capabilities |=
                W3D_CAPABILITY_MSL_FRAGMENT | W3D_CAPABILITY_ORDER_INDEPENDENT_TRANSPARENCY;
        }
    }
    capabilities
}

/// What this build of the library has compiled in: a mask of `W3DCapability` bits. A fact of the
/// build (its features and its target), fixed for the process and independent of the ABI
/// revision; whether the device can run a capability is still decided at run time. A constant:
/// any thread, never fails, needs no host.
///
/// * [`W3D_CAPABILITY_NATIVE_METAL`]: Apple platforms with the `experimental-metal` feature
///   (also the simulator, whose devices report `simulator` to the hooks);
/// * [`W3D_CAPABILITY_MSL_FRAGMENT`] and [`W3D_CAPABILITY_ORDER_INDEPENDENT_TRANSPARENCY`]:
///   the same, except in the iOS simulator, whose GPU cannot run them.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_library_capabilities() -> u32 {
    capabilities()
}

/// Copies the library version into `buf` (NUL-terminated, truncated to `cap` bytes) and returns
/// the full length without the terminator. Any thread.
///
/// # Safety
///
/// `buf` is null or valid for writes of `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_version_string(buf: *mut c_char, cap: usize) -> usize {
    // SAFETY: forwarded.
    or_fallback(0, || unsafe {
        copy_string(env!("CARGO_PKG_VERSION"), buf, cap)
    })
}

/// Copies the WGSL prelude that custom material shaders are written against
/// ([`engine_render::shader::SHADER_PRELUDE`], the one source of it) into `buf`, as
/// [`w3d_version_string`] does, and returns its full length. Any thread.
///
/// # Safety
///
/// `buf` is null or valid for writes of `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_shader_prelude(buf: *mut c_char, cap: usize) -> usize {
    // SAFETY: forwarded.
    or_fallback(0, || unsafe {
        copy_string(engine_render::shader::SHADER_PRELUDE, buf, cap)
    })
}

/// Copies the calling thread's most recent failure message into `buf`, as
/// [`w3d_version_string`] does; 0 if the thread has had no failure. Any thread.
///
/// # Safety
///
/// `buf` is null or valid for writes of `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_last_error_message(buf: *mut c_char, cap: usize) -> usize {
    or_fallback(0, || match last_error() {
        // SAFETY: forwarded.
        Some(message) => unsafe { copy_string(&message, buf, cap) },
        None => {
            if !buf.is_null() && cap > 0 {
                // SAFETY: at least one writable byte by the caller's contract.
                unsafe { buf.write(0) };
            }
            0
        }
    })
}
