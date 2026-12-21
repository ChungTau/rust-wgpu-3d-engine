//! Reading what C hands over, and writing what it gets back. Reads use byte views, byte
//! copies or `read_unaligned`, so these operations need no pointer alignment.
//!
//! What no check here can establish, and the caller of each entry point therefore guarantees:
//! the memory is live, one allocation covers the whole range, nothing writes to it during the
//! call, and it is initialized: for raw bytes every byte, padding included (a Rust `&[u8]` may
//! not cover an uninitialized byte); for typed values every field. A null check or a finite-value
//! check says nothing about these.
use std::ffi::c_void;

use crate::guard::{Failure, Outcome, fail, invalid};
use crate::types::W3D_STATUS_REFUSED;

/// A copy of `len` bytes that could not be allocated: refused, not aborted.
fn no_memory(len: usize, what: &str) -> Failure {
    fail(
        W3D_STATUS_REFUSED,
        format!("could not allocate {len} bytes for `{what}`"),
    )
}

/// Fails unless `ptr` is non-null.
pub(crate) fn non_null<T>(ptr: *const T, what: &str) -> Outcome {
    if ptr.is_null() {
        Err(invalid(format!("`{what}` is null")))
    } else {
        Ok(())
    }
}

/// Fails unless the output pointer `ptr` is non-null.
pub(crate) fn out_ptr<T>(ptr: *mut T, what: &str) -> Outcome {
    non_null(ptr.cast_const(), what)
}

/// Copies one `T`.
///
/// # Safety
///
/// `ptr` is null or valid for a read of `size_of::<T>()` bytes holding a valid `T`: live, in one
/// allocation, not written during the call, every field initialized (any bit pattern of the
/// plain-data structures of this crate is valid; a typed copy does not read padding).
pub(crate) unsafe fn value<T: Copy>(ptr: *const T, what: &str) -> Outcome<T> {
    non_null(ptr, what)?;
    // SAFETY: non-null, and readable by the caller's contract; no alignment is assumed.
    Ok(unsafe { ptr.read_unaligned() })
}

/// Copies `N` floats.
///
/// # Safety
///
/// `ptr` is null or valid for a read of `N` initialized floats, as for [`value`].
pub(crate) unsafe fn floats<const N: usize>(ptr: *const f32, what: &str) -> Outcome<[f32; N]> {
    // SAFETY: forwarded.
    let values = unsafe { value(ptr.cast::<[f32; N]>(), what) }?;
    if values.iter().all(|value| value.is_finite()) {
        Ok(values)
    } else {
        Err(invalid(format!("`{what}` is not finite")))
    }
}

/// Copies `len` bytes. A null pointer is allowed only with `len` 0. A copy that cannot be
/// allocated is `W3D_STATUS_REFUSED` (as for [`values`] and [`integers`]), not an abort.
///
/// # Safety
///
/// `ptr` is null or valid for a read of `len` bytes: live, in one allocation, not written during
/// the call, and **every byte initialized, padding included** (the bytes are viewed as a
/// `&[u8]` before they are copied). An application that uploads a structure must define its
/// padding bytes, for example by zero-filling the buffer first.
pub(crate) unsafe fn bytes(ptr: *const c_void, len: usize, what: &str) -> Outcome<Vec<u8>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    non_null(ptr, what)?;
    if len > isize::MAX as usize {
        return Err(invalid(format!("`{what}`: {len} bytes")));
    }
    let mut copy = Vec::new();
    copy.try_reserve_exact(len)
        .map_err(|_| no_memory(len, what))?;
    // SAFETY: non-null, readable and initialized for `len <= isize::MAX` bytes in one
    // allocation by the caller's contract; bytes need no alignment.
    copy.extend_from_slice(unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len) });
    Ok(copy)
}

#[cfg(test)]
thread_local! {
    /// Number of nonempty scoped byte reads on this test thread.
    pub(crate) static SCOPED_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Gives `use_bytes` a temporary byte view. Its return value cannot borrow the view.
///
/// # Safety
///
/// As for [`bytes`]. The caller keeps the memory live and unchanged until `use_bytes` returns.
pub(crate) unsafe fn with_bytes<R>(
    ptr: *const c_void,
    len: usize,
    what: &str,
    use_bytes: impl FnOnce(&[u8]) -> Outcome<R>,
) -> Outcome<R> {
    if len == 0 {
        return use_bytes(&[]);
    }
    non_null(ptr, what)?;
    if len > isize::MAX as usize {
        return Err(invalid(format!("`{what}`: {len} bytes")));
    }
    #[cfg(test)]
    SCOPED_READS.with(|reads| reads.set(reads.get() + 1));
    // SAFETY: the caller guarantees a single readable allocation of initialized bytes.
    let source = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len) };
    use_bytes(source)
}

/// The integer types [`integers`] copies: every bit pattern is a valid value.
pub(crate) trait PlainInteger: Copy {}
impl PlainInteger for u16 {}
impl PlainInteger for u32 {}

/// Copies `count` integers straight into their `Vec`, in one allocation and one copy (no byte
/// buffer in between). A null pointer is allowed only with `count` 0.
///
/// # Safety
///
/// `ptr` is null or valid for a read of `count * size_of::<T>()` initialized bytes, as for
/// [`bytes`]; it needs no alignment.
pub(crate) unsafe fn integers<T: PlainInteger>(
    ptr: *const c_void,
    count: usize,
    what: &str,
) -> Outcome<Vec<T>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    non_null(ptr, what)?;
    let len = count
        .checked_mul(std::mem::size_of::<T>())
        .filter(|len| *len <= isize::MAX as usize)
        .ok_or_else(|| invalid(format!("`{what}`: {count} values")))?;
    let mut copy = Vec::<T>::new();
    copy.try_reserve_exact(count)
        .map_err(|_| no_memory(len, what))?;
    // SAFETY: the source is readable for `len` bytes by the caller's contract and the
    // destination has room for `count` values (`len` bytes); a byte copy needs no alignment of
    // the source, and they cannot overlap (the destination was just allocated). Every bit
    // pattern is a valid `T` (`PlainInteger`), so the `count` values are initialized.
    unsafe {
        std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), copy.as_mut_ptr().cast::<u8>(), len);
        copy.set_len(count);
    }
    Ok(copy)
}

/// Copies `count` values of `T`.
///
/// # Safety
///
/// `ptr` is null or valid for a read of `count` values of `T` (plain data), each as for
/// [`value`].
pub(crate) unsafe fn values<T: Copy>(ptr: *const T, count: usize, what: &str) -> Outcome<Vec<T>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    non_null(ptr, what)?;
    let mut copy = Vec::new();
    copy.try_reserve_exact(count)
        .map_err(|_| no_memory(count.saturating_mul(std::mem::size_of::<T>()), what))?;
    for index in 0..count {
        // SAFETY: `index < count`, inside the readable range by the caller's contract.
        copy.push(unsafe { ptr.add(index).read_unaligned() });
    }
    Ok(copy)
}

/// Writes `value` to a checked output pointer.
///
/// # Safety
///
/// `ptr` is non-null and valid for a write of `size_of::<T>()` bytes.
pub(crate) unsafe fn write<T>(ptr: *mut T, value: T) {
    // SAFETY: by the caller's contract; no alignment is assumed.
    unsafe { ptr.write_unaligned(value) }
}

/// A C `bool` read as a byte: non-zero is true.
pub(crate) fn flag(byte: u8) -> bool {
    byte != 0
}

/// Checks a new ABI structure before any access beyond its size and version fields.
///
/// # Safety
///
/// `ptr` is null or points to a readable initialized `u32` size. If that
/// declares the size of `T`, its version must also be readable and initialized.
/// `T` is a C structure that begins with those two `u32` fields.
pub(crate) unsafe fn mobile_header<T>(ptr: *const T, what: &str) -> Outcome {
    non_null(ptr, what)?;
    if !ptr.is_aligned() {
        return Err(invalid(format!("`{what}` is not naturally aligned")));
    }
    // SAFETY: checked alignment, and the first field is readable by contract.
    let size = unsafe { ptr.cast::<u32>().read() } as usize;
    if size != size_of::<T>() {
        return Err(invalid(format!(
            "`{what}` size {size}, expected {}",
            size_of::<T>()
        )));
    }
    // SAFETY: the size matches, so the initialized version field is readable by contract.
    let version = unsafe { ptr.cast::<u32>().add(1).read() };
    if version != crate::types::W3D_MOBILE_STRUCT_VERSION {
        return Err(invalid(format!("`{what}` version {version}")));
    }
    Ok(())
}

/// Reads a checked, versioned input of plain C data.
///
/// # Safety
///
/// As for `mobile_header`. The entire structure must be readable and its
/// fields initialized when both size and version match.
pub(crate) unsafe fn mobile_value<T: Copy>(ptr: *const T, what: &str) -> Outcome<T> {
    // SAFETY: forwarded. No other fields are read before these checks pass.
    unsafe { mobile_header(ptr, what)? };
    // SAFETY: size, version, and alignment were checked.
    Ok(unsafe { ptr.read() })
}
