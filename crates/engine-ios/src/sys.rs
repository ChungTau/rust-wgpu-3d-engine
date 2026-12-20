//! Darwin clock and thread calls.
//!
//! One clock for every thread: the UI thread stamps closes with it, the render thread its
//! sections, and the command-buffer handlers their runs. It is `CLOCK_UPTIME_RAW`, the clock of
//! the display link and of the system's own tracing tools; it stops while the device sleeps, which
//! nothing here measures across.
use std::ffi::{c_int, c_uint};

use crate::time::{Clock, Nanos};

const CLOCK_UPTIME_RAW: c_uint = 8;
const QOS_CLASS_USER_INTERACTIVE: c_uint = 0x21;

unsafe extern "C" {
    fn clock_gettime_nsec_np(clock: c_uint) -> u64;
    #[cfg(any(not(target_os = "ios"), test))]
    fn pthread_threadid_np(thread: *mut std::ffi::c_void, id: *mut u64) -> c_int;
    fn pthread_set_qos_class_self_np(class: c_uint, relative_priority: c_int) -> c_int;
    #[cfg(any(target_os = "ios", test))]
    fn pthread_main_np() -> c_int;
}

/// Nanoseconds of `CLOCK_UPTIME_RAW`. Never 0 in practice; a 0 reading is stamped to 1 by
/// [`Nanos::stamp`] where it matters.
pub(crate) fn now_ns() -> u64 {
    // SAFETY: no pointers; the clock id is a constant from <time.h>, valid on every Darwin
    // version this crate supports.
    unsafe { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) }
}

/// The time now on the shared clock.
pub(crate) fn now() -> Nanos {
    Nanos(now_ns()).stamp()
}

/// The shared clock, for the records and the handlers.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Uptime;

impl Clock for Uptime {
    fn now(&self) -> Nanos {
        now()
    }
}

/// The system-wide id of the calling thread.
#[cfg(any(not(target_os = "ios"), test))]
pub(crate) fn thread_id() -> u64 {
    let mut id = 0;
    // SAFETY: a null thread means the calling thread; `id` is a live u64 for the whole call.
    unsafe { pthread_threadid_np(std::ptr::null_mut(), &mut id) };
    id
}

/// Gives the calling thread the QoS of user-interactive work. Returns the error number, 0 on
/// success.
pub(crate) fn raise_qos() -> i32 {
    // SAFETY: no pointers; it affects the calling thread only.
    unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) }
}

/// Whether the calling thread is the process's main thread.
#[cfg(any(target_os = "ios", test))]
pub(crate) fn is_main_thread() -> bool {
    // SAFETY: no arguments; it only reads the calling thread's identity.
    unsafe { pthread_main_np() != 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_clock_advances_and_threads_differ() {
        let before = now();
        std::thread::sleep(std::time::Duration::from_millis(2));
        assert!(now().since(before) >= 1_000_000);
        assert!(Uptime.now().is_set());

        let here = thread_id();
        let there = std::thread::spawn(thread_id).join().unwrap();
        assert_ne!(here, 0);
        assert_ne!(here, there);
        assert!(!std::thread::spawn(is_main_thread).join().unwrap());
        assert_eq!(std::thread::spawn(raise_qos).join().unwrap(), 0);
    }
}
