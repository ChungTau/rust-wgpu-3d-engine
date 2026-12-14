//! Shaders: registering validated WGSL source, and removing it.
use std::ffi::{c_char, c_void, CStr};

use engine_ios::ShaderId;

use super::{engine_handle, nonzero, MAX_SHADER_SOURCE};
use crate::guard::{guard, invalid, ui_thread};
use crate::read::{bytes, non_null, out_ptr, write};
use crate::registry::with_engine;
use crate::types::*;

/// Validates WGSL source (`wgsl_len` bytes of UTF-8) and registers it. `name` is a
/// NUL-terminated label, or null.
///
/// # Safety
///
/// `name` is null or a NUL-terminated string; `wgsl` is null or valid for `wgsl_len` bytes;
/// `out_shader` is null or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn w3d_shader_create(
    engine: W3DEngine,
    name: *const c_char,
    wgsl: *const c_char,
    wgsl_len: usize,
    out_shader: *mut W3DShader,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        out_ptr(out_shader, "out_shader")?;
        non_null(wgsl, "wgsl")?;
        if wgsl_len > MAX_SHADER_SOURCE {
            return Err(invalid(format!(
                "wgsl_len {wgsl_len} (at most {MAX_SHADER_SOURCE})"
            )));
        }
        // SAFETY: non-null, `wgsl_len` readable bytes by the caller's contract.
        let source = unsafe { bytes(wgsl.cast::<c_void>(), wgsl_len, "wgsl") }?;
        let source = String::from_utf8(source)
            .map_err(|error| invalid(format!("the WGSL source is not UTF-8: {error}")))?;
        let name = if name.is_null() {
            "shader".to_owned()
        } else {
            // SAFETY: non-null and NUL-terminated by the caller's contract.
            unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned()
        };
        ui_thread()?;
        let id = with_engine(engine, |engine| {
            let id = engine.client.create_shader(&name, &source)?;
            engine.changed();
            Ok(id)
        })?;
        // SAFETY: checked non-null; writable by the caller's contract.
        unsafe { write(out_shader, id.get()) };
        Ok(())
    })
}

/// Removes a shader. The built-in shaders cannot be removed.
#[no_mangle]
pub extern "C" fn w3d_shader_destroy(engine: W3DEngine, shader: W3DShader) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(shader, "shader")?;
        ui_thread()?;
        with_engine(engine, |engine| {
            engine.client.destroy_shader(ShaderId::from_raw(shader))?;
            engine.changed();
            Ok(())
        })
    })
}
