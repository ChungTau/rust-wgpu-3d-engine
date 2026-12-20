//! Application storage buffers: creating, updating and removing them.
use std::ffi::c_void;

use engine_ios::{BufferId, MAX_BUFFER_SIZE};

use super::{engine_handle, nonzero};
use crate::guard::{guard, invalid, ui_thread};
use crate::read::{bytes, non_null, out_ptr, write};
use crate::registry::with_engine;
use crate::types::*;

/// Creates an application storage buffer of `len` bytes: a non-zero multiple of 4.
///
/// # Safety
///
/// `bytes` is null or valid for `len` bytes; `out_buffer` is null or valid for a write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_buffer_create(
    engine: W3DEngine,
    bytes: *const c_void,
    len: usize,
    out_buffer: *mut W3DBuffer,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        out_ptr(out_buffer, "out_buffer")?;
        non_null(bytes, "bytes")?;
        if len == 0 || len > MAX_BUFFER_SIZE || !len.is_multiple_of(4) {
            return Err(invalid(format!(
                "a buffer of {len} bytes: a non-zero multiple of 4, at most {MAX_BUFFER_SIZE}"
            )));
        }
        ui_thread()?;
        let id = with_engine(engine, |engine| {
            engine.client.admits(len)?;
            // SAFETY: non-null, `len` bytes by the caller's contract.
            let data = unsafe { self::bytes(bytes, len, "bytes") }?;
            let id = engine.client.create_buffer(data)?;
            engine.changed();
            Ok(id)
        })?;
        // SAFETY: checked non-null; writable by the caller's contract.
        unsafe { write(out_buffer, id.get()) };
        Ok(())
    })
}

/// Overwrites part of a buffer; `offset` and `len` are multiples of 4.
///
/// # Safety
///
/// `bytes` is null or valid for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_buffer_update(
    engine: W3DEngine,
    buffer: W3DBuffer,
    offset: usize,
    bytes: *const c_void,
    len: usize,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(buffer, "buffer")?;
        if len > MAX_BUFFER_SIZE {
            return Err(invalid(format!("{len} bytes (at most {MAX_BUFFER_SIZE})")));
        }
        if len != 0 {
            non_null(bytes, "bytes")?;
        }
        ui_thread()?;
        with_engine(engine, |engine| {
            let buffer = BufferId::from_raw(buffer);
            engine
                .client
                .check_update_buffer(buffer, offset as u64, len)?;
            // SAFETY: `len` readable bytes by the caller's contract, or no read for zero.
            let data = unsafe { self::bytes(bytes, len, "bytes") }?;
            engine.client.update_buffer(buffer, offset as u64, data)?;
            engine.changed();
            Ok(())
        })
    })
}

/// Removes a buffer.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_buffer_destroy(engine: W3DEngine, buffer: W3DBuffer) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(buffer, "buffer")?;
        ui_thread()?;
        with_engine(engine, |engine| {
            engine.client.destroy_buffer(BufferId::from_raw(buffer))?;
            engine.changed();
            Ok(())
        })
    })
}
