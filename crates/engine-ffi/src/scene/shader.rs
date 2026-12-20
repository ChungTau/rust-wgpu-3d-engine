//! Shaders: registering validated WGSL source, and removing it.
use std::ffi::{CStr, c_char, c_void};

use engine_ios::ShaderId;

use super::{MAX_SHADER_SOURCE, engine_handle, nonzero};
use crate::guard::{Outcome, guard, invalid, ui_thread};
use crate::read::{bytes, non_null, out_ptr, write};
use crate::registry::with_engine;
use crate::types::*;

/// Validates WGSL source (`wgsl_len` bytes of UTF-8) and registers it. `name` is a
/// NUL-terminated label, or null.
///
/// # Safety
///
/// `name` is null or a NUL-terminated string; `wgsl` is null or valid for `wgsl_len` initialized
/// bytes; `out_shader` is null or valid for a write.
#[unsafe(no_mangle)]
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
        check_source(wgsl, wgsl_len, "wgsl")?;
        ui_thread()?;
        let id = with_engine(engine, |engine| {
            engine.client.admits(wgsl_len)?;
            // SAFETY: non-null, `wgsl_len` initialized bytes by the caller's contract.
            let source = unsafe { source(wgsl, wgsl_len, "wgsl") }?;
            // SAFETY: null or NUL-terminated by the caller's contract.
            let name = unsafe { label(name) };
            let id = engine.client.create_shader(&name, &source)?;
            engine.changed();
            Ok(id)
        })?;
        // SAFETY: checked non-null; writable by the caller's contract.
        unsafe { write(out_shader, id.get()) };
        Ok(())
    })
}

/// Experimental: registers a shader whose vertex stage and interface come from WGSL (validated
/// as by `w3d_shader_create`) and whose fragment stage is MSL, passed to Metal unchecked.
/// `W3D_STATUS_UNSUPPORTED`, after the arguments are checked, unless the build has
/// `W3D_CAPABILITY_MSL_FRAGMENT` (`w3d_library_capabilities`): without the `experimental-metal`
/// feature (on by default), off Apple platforms and in the iOS simulator.
///
/// The MSL contract, the same in the C header, the Swift package and `engine-render`:
///
/// * a fragment stage that Metal fails to compile is not a breach of it: the failure is reported
///   later through `w3d_engine_poll_error` and materials using the shader are not drawn;
/// * the caller guarantees that the fragment entry point matches the WGSL vertex outputs and the
///   engine's resource slots, that every resource access stays within what is bound, and that
///   the source is trusted: it runs as native GPU code.
///
/// # Safety
///
/// As for `w3d_shader_create`, and `msl` is null or valid for `msl_len` bytes, every byte
/// initialized. The MSL itself is the caller's responsibility, as above (see
/// `ValidatedShader::with_msl_fragment`).
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_shader_create_with_msl_fragment(
    engine: W3DEngine,
    name: *const c_char,
    wgsl: *const c_char,
    wgsl_len: usize,
    msl: *const c_char,
    msl_len: usize,
    out_shader: *mut W3DShader,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        out_ptr(out_shader, "out_shader")?;
        check_source(wgsl, wgsl_len, "wgsl")?;
        check_source(msl, msl_len, "msl")?;
        ui_thread()?;
        with_engine(engine, |engine| {
            Ok(engine.client.admits(wgsl_len + msl_len)?)
        })?;
        // SAFETY: as the caller's contract states.
        let source = unsafe { source(wgsl, wgsl_len, "wgsl") }?;
        // SAFETY: as the caller's contract states.
        let msl = unsafe { self::source(msl, msl_len, "msl") }?;
        // SAFETY: null or NUL-terminated by the caller's contract.
        let name = unsafe { label(name) };
        #[cfg(not(feature = "experimental-metal"))]
        {
            let _ = (name, source, msl);
            Err(crate::guard::fail(
                W3D_STATUS_UNSUPPORTED,
                "MSL fragment stages need the experimental-metal feature",
            ))
        }
        #[cfg(feature = "experimental-metal")]
        {
            if crate::library::capabilities() & W3D_CAPABILITY_MSL_FRAGMENT == 0 {
                return Err(crate::guard::fail(
                    W3D_STATUS_UNSUPPORTED,
                    "MSL fragment stages need an Apple GPU: not off Apple platforms or in the \
                     iOS simulator",
                ));
            }
            let id = with_engine(engine, |engine| {
                // SAFETY: the C caller vouches for the MSL, as this function's contract states.
                let id = unsafe {
                    engine
                        .client
                        .create_shader_with_msl_fragment(&name, &source, &msl)
                }?;
                engine.changed();
                Ok(id)
            })?;
            // SAFETY: checked non-null; writable by the caller's contract.
            unsafe { write(out_shader, id.get()) };
            Ok(())
        }
    })
}

/// Validates the shader source arguments that do not require reading the source.
fn check_source(text: *const c_char, len: usize, what: &str) -> Outcome {
    non_null(text, what)?;
    if len > MAX_SHADER_SOURCE {
        return Err(invalid(format!(
            "{what}: {len} bytes (at most {MAX_SHADER_SOURCE})"
        )));
    }
    Ok(())
}

/// Copies `len` bytes of UTF-8 shader source.
///
/// # Safety
///
/// `text` is non-null and valid for `len` bytes.
unsafe fn source(text: *const c_char, len: usize, what: &str) -> Outcome<String> {
    // SAFETY: non-null, `len` readable bytes by the caller's contract.
    let bytes = unsafe { bytes(text.cast::<c_void>(), len, what) }?;
    String::from_utf8(bytes).map_err(|error| invalid(format!("`{what}` is not UTF-8: {error}")))
}

/// The label, or "shader" for null.
///
/// # Safety
///
/// `name` is null or a NUL-terminated string.
unsafe fn label(name: *const c_char) -> String {
    if name.is_null() {
        "shader".to_owned()
    } else {
        // SAFETY: non-null and NUL-terminated by the caller's contract.
        unsafe { CStr::from_ptr(name) }
            .to_string_lossy()
            .into_owned()
    }
}

/// Removes a shader. The built-in shaders cannot be removed.
#[unsafe(no_mangle)]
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
