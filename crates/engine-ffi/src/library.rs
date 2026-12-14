//! Library: version, the shader prelude and the last error. Any thread.
use std::ffi::c_char;

use crate::guard::{copy_string, last_error};
use crate::types::*;

/// The ABI revision of this library: [`W3D_ABI_VERSION`]. Any thread.
#[no_mangle]
pub extern "C" fn w3d_abi_version() -> u32 {
    W3D_ABI_VERSION
}

/// Copies the library version into `buf` (NUL-terminated, truncated to `cap` bytes) and returns
/// the full length without the terminator. Any thread.
///
/// # Safety
///
/// `buf` is null or valid for writes of `cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn w3d_version_string(buf: *mut c_char, cap: usize) -> usize {
    // SAFETY: forwarded.
    unsafe { copy_string(env!("CARGO_PKG_VERSION"), buf, cap) }
}

/// Copies the WGSL prelude that custom material shaders are written against
/// ([`engine_render::shader::SHADER_PRELUDE`], the one source of it) into `buf`, as
/// [`w3d_version_string`] does, and returns its full length. Any thread.
///
/// # Safety
///
/// `buf` is null or valid for writes of `cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn w3d_shader_prelude(buf: *mut c_char, cap: usize) -> usize {
    // SAFETY: forwarded.
    unsafe { copy_string(engine_render::shader::SHADER_PRELUDE, buf, cap) }
}

/// Copies the calling thread's most recent failure message into `buf`, as
/// [`w3d_version_string`] does; 0 if the thread has had no failure. Any thread.
///
/// # Safety
///
/// `buf` is null or valid for writes of `cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn w3d_last_error_message(buf: *mut c_char, cap: usize) -> usize {
    match last_error() {
        // SAFETY: forwarded.
        Some(message) => unsafe { copy_string(&message, buf, cap) },
        None => {
            if !buf.is_null() && cap > 0 {
                // SAFETY: at least one writable byte by the caller's contract.
                unsafe { buf.write(0) };
            }
            0
        }
    }
}
