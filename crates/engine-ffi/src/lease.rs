//! One-time cookies for values lent to a C callback for the duration of the call.
//!
//! [`lend`] puts a value on loan to the calling thread and returns a cookie that names this loan
//! only: a counter, never an address, so a cookie kept from an earlier callback does not match a
//! later loan even if the value sits at the same address. [`with`] gives the value back to code
//! that presents the current cookie on the lending thread, once at a time, and dereferences only
//! the pointer stored by [`lend`], never one the caller passed in. Dropping the [`Guard`] ends the
//! loan and restores the one it replaced (loans nest).

use std::cell::Cell;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The value on loan to this thread.
#[derive(Clone, Copy)]
struct Lease {
    cookie: usize,
    live: *mut c_void,
    /// A [`with`] call is using the value.
    busy: bool,
}

thread_local! {
    /// The loan in progress on this thread, if any.
    static CURRENT: Cell<Option<Lease>> = const { Cell::new(None) };
}

/// The next cookie. Starts at 1; 0 is skipped should the counter ever wrap.
static NEXT_COOKIE: AtomicUsize = AtomicUsize::new(1);

fn next_cookie() -> usize {
    loop {
        let cookie = NEXT_COOKIE.fetch_add(1, Ordering::Relaxed);
        if cookie != 0 {
            return cookie;
        }
    }
}

/// Ends a loan when dropped, restoring the loan it replaced. Not `Send`: it belongs to the
/// lending thread.
#[must_use = "the loan ends when the guard is dropped"]
pub(crate) struct Guard {
    previous: Option<Lease>,
    _thread: PhantomData<*mut c_void>,
}

impl Drop for Guard {
    fn drop(&mut self) {
        CURRENT.with(|current| current.set(self.previous));
    }
}

/// Lends `value` to the calling thread until the guard is dropped; returns the loan's cookie
/// (never 0). Keep the guard in a local of the frame that owns `value`'s borrow.
pub(crate) fn lend<T>(value: &mut T) -> (usize, Guard) {
    let cookie = next_cookie();
    let lease = Lease {
        cookie,
        live: (value as *mut T).cast(),
        busy: false,
    };
    let previous = CURRENT.with(|current| current.replace(Some(lease)));
    (
        cookie,
        Guard {
            previous,
            _thread: PhantomData,
        },
    )
}

/// Clears the busy flag of the loan named by the cookie when dropped (also on unwinding).
struct Release(usize);

impl Drop for Release {
    fn drop(&mut self) {
        CURRENT.with(|current| {
            if let Some(mut lease) = current.get() {
                if lease.cookie == self.0 {
                    lease.busy = false;
                    current.set(Some(lease));
                }
            }
        });
    }
}

/// Runs `body` with the value lent under `cookie`, or returns `None` if `cookie` is not the
/// current loan of this thread or the value is already in use (a nested call).
///
/// # Safety
///
/// `T` is the type that was lent under `cookie` (with any lifetime it had).
pub(crate) unsafe fn with<T, R>(cookie: usize, body: impl FnOnce(&mut T) -> R) -> Option<R> {
    let lease = CURRENT.with(Cell::get)?;
    if cookie == 0 || lease.cookie != cookie || lease.busy {
        return None;
    }
    CURRENT.with(|current| {
        current.set(Some(Lease {
            busy: true,
            ..lease
        }))
    });
    let _release = Release(cookie);
    // SAFETY: `lend` stored a pointer to a `T` (the caller's guarantee) that is exclusively
    // borrowed until its guard is dropped, which has not happened since the loan is still the
    // current one on this thread; `busy` makes this the only reference made from it.
    let value = unsafe { &mut *lease.live.cast::<T>() };
    Some(body(value))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `with` for the `u64` the tests lend.
    fn read(cookie: usize) -> Option<u64> {
        // SAFETY: every test lends a `u64`.
        unsafe { with(cookie, |value: &mut u64| *value) }
    }

    #[test]
    fn a_cookie_of_an_earlier_callback_is_refused_at_the_same_address() {
        let mut value: u64 = 7;
        let (first, guard) = lend(&mut value);
        assert_ne!(first, 0);
        assert_eq!(read(first), Some(7));
        drop(guard);
        assert_eq!(read(first), None, "the loan ended");
        // The same value, at the same address, lent again: a different cookie.
        let (second, _guard) = lend(&mut value);
        assert_ne!(first, second);
        assert_eq!(read(first), None);
        assert_eq!(read(second), Some(7));
        // An address is never a cookie.
        assert_eq!(read(std::ptr::addr_of_mut!(value) as usize), None);
        assert_eq!(read(0), None);
    }

    #[test]
    fn another_thread_gets_nothing() {
        let mut value: u64 = 3;
        let (cookie, _guard) = lend(&mut value);
        let elsewhere = std::thread::spawn(move || read(cookie)).join().unwrap();
        assert_eq!(elsewhere, None);
        assert_eq!(read(cookie), Some(3));
    }

    #[test]
    fn a_nested_use_is_refused() {
        let mut value: u64 = 1;
        let (cookie, _guard) = lend(&mut value);
        // SAFETY: a `u64` was lent.
        let nested = unsafe {
            with(cookie, |value: &mut u64| {
                *value += 1;
                read(cookie)
            })
        };
        assert_eq!(nested, Some(None));
        // Usable again once the outer use returned, also after a panic inside one.
        assert_eq!(read(cookie), Some(2));
        let panicked = std::panic::catch_unwind(|| {
            // SAFETY: a `u64` was lent.
            unsafe { with(cookie, |_: &mut u64| panic!("inside")) }
        });
        assert!(panicked.is_err());
        assert_eq!(read(cookie), Some(2));
    }

    #[test]
    fn the_outer_lease_returns_after_a_nested_callback() {
        let mut outer_value: u64 = 10;
        let mut inner_value: u64 = 20;
        let (outer, outer_guard) = lend(&mut outer_value);
        {
            let (inner, _inner_guard) = lend(&mut inner_value);
            assert_eq!(read(outer), None, "only the innermost loan is current");
            assert_eq!(read(inner), Some(20));
        }
        assert_eq!(read(outer), Some(10));
        drop(outer_guard);
        assert_eq!(read(outer), None);
    }
}
