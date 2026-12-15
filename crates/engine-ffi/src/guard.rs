//! What every entry point does around its body: contains panics, checks the thread, and keeps
//! the calling thread's last error message.
use std::cell::RefCell;
use std::panic::{catch_unwind, AssertUnwindSafe};

use engine_ios::ClientError;

use crate::types::*;

/// A failure: its status code and a description for `w3d_last_error_message`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Failure {
    pub(crate) status: W3DStatus,
    pub(crate) message: String,
}

/// The result of an entry point's body.
pub(crate) type Outcome<T = ()> = Result<T, Failure>;

/// A failure with `status`.
pub(crate) fn fail(status: W3DStatus, message: impl Into<String>) -> Failure {
    Failure {
        status,
        message: message.into(),
    }
}

/// A null pointer, a bad size or an out-of-range value.
pub(crate) fn invalid(message: impl Into<String>) -> Failure {
    fail(W3D_STATUS_INVALID_ARGUMENT, message)
}

/// A zero, stale or foreign handle.
pub(crate) fn bad_handle(what: &str) -> Failure {
    fail(
        W3D_STATUS_INVALID_HANDLE,
        format!("not a live {what} of this engine"),
    )
}

impl From<ClientError> for Failure {
    fn from(error: ClientError) -> Self {
        let status = match &error {
            ClientError::InvalidHandle(_) => W3D_STATUS_INVALID_HANDLE,
            ClientError::InvalidArgument(_) => W3D_STATUS_INVALID_ARGUMENT,
            ClientError::InvalidData(_) => W3D_STATUS_INVALID_DATA,
            ClientError::Shader(_) => W3D_STATUS_SHADER_ERROR,
            // Recoverable: the render thread has not applied enough of what waits yet.
            ClientError::Busy { .. } => W3D_STATUS_REFUSED,
        };
        fail(status, error.to_string())
    }
}

thread_local! {
    /// The calling thread's most recent failure. Not cleared by a success.
    static LAST_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// Tests only: the next guarded call on this thread panics inside its body.
    pub(crate) static PANIC_NEXT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn set_last_error(message: String) {
    // A thread being torn down has no slot any more; the message is then lost.
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut slot) = slot.try_borrow_mut() {
            *slot = Some(message);
        }
    });
}

/// The calling thread's most recent failure message, if any.
pub(crate) fn last_error() -> Option<String> {
    LAST_ERROR
        .try_with(|slot| slot.try_borrow().ok().and_then(|slot| slot.clone()))
        .ok()
        .flatten()
}

/// Whether the calling thread is the UI thread: on Apple platforms the host's own answer (the
/// main thread on iOS, elsewhere the first thread that asked); on other platforms the first
/// thread that asked this library.
pub(crate) fn is_ui_thread() -> bool {
    #[cfg(target_vendor = "apple")]
    {
        engine_ios::is_ui_thread()
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        use std::sync::atomic::{AtomicU64, Ordering};
        static OWNER: AtomicU64 = AtomicU64::new(0);
        static NEXT: AtomicU64 = AtomicU64::new(1);
        thread_local! {
            static ME: u64 = NEXT.fetch_add(1, Ordering::Relaxed);
        }
        let Ok(me) = ME.try_with(|me| *me) else {
            return false;
        };
        match OWNER.compare_exchange(0, me, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => true,
            Err(owner) => owner == me,
        }
    }
}

/// Fails with `W3D_STATUS_WRONG_THREAD` off the UI thread.
pub(crate) fn ui_thread() -> Outcome {
    if is_ui_thread() {
        Ok(())
    } else {
        Err(fail(
            W3D_STATUS_WRONG_THREAD,
            "called from a thread other than the UI thread",
        ))
    }
}

/// Runs an entry point's body: a panic is contained and reported as `W3D_STATUS_PANIC` (on the UI
/// thread it also puts the host in its failed state, for good); a failure is recorded as the
/// thread's last error.
pub(crate) fn guard(body: impl FnOnce() -> Outcome) -> W3DStatus {
    let result = catch_unwind(AssertUnwindSafe(|| {
        #[cfg(test)]
        if PANIC_NEXT.with(|next| next.replace(false)) {
            panic!("a panic injected by a test");
        }
        body()
    }));
    match result {
        Ok(Ok(())) => W3D_STATUS_OK,
        Ok(Err(failure)) => {
            set_last_error(failure.message);
            failure.status
        }
        Err(payload) => {
            note_panic(payload);
            set_last_error("a panic was caught at the C boundary; the host has failed".to_owned());
            W3D_STATUS_PANIC
        }
    }
}

/// On the UI thread, a contained panic makes the host fail for good.
fn note_panic(payload: Box<dyn std::any::Any + Send>) {
    #[cfg(target_vendor = "apple")]
    if engine_ios::is_ui_thread() {
        // Re-raised inside the host's own containment, which records it (no hook runs again).
        let _ = engine_ios::contained(|| std::panic::resume_unwind(payload));
        return;
    }
    drop(payload);
}

/// Copies `text` into a caller's buffer as a NUL-terminated string, truncated at a UTF-8 code
/// point boundary to fit `cap` bytes, and returns the full length without the terminator.
/// Nothing is written if `buf` is null or `cap` is 0.
///
/// # Safety
///
/// `buf` is null or valid for writes of `cap` bytes.
pub(crate) unsafe fn copy_string(text: &str, buf: *mut std::ffi::c_char, cap: usize) -> usize {
    if !buf.is_null() && cap > 0 {
        let mut len = text.len().min(cap - 1);
        while !text.is_char_boundary(len) {
            len -= 1;
        }
        // SAFETY: `buf` holds `cap > len` bytes by the caller's contract; the source is `len`
        // bytes of `text`; the two do not overlap (one is ours).
        unsafe {
            std::ptr::copy_nonoverlapping(text.as_ptr(), buf.cast::<u8>(), len);
            buf.add(len).write(0);
        }
    }
    text.len()
}
