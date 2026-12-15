//! One-time cookies for values lent to a C callback for the duration of the call.
//!
//! [`with_loan`] puts a value on loan to the calling thread for the duration of a closure and
//! hands the closure a cookie that names this loan only: a counter, never an address, so a
//! cookie kept from an earlier callback does not match a later loan even if the value sits at
//! the same address. [`with`] gives the value back to code that presents the current cookie on
//! the lending thread, once at a time, and dereferences only the pointer stored by
//! [`with_loan`], never one the caller passed in.
//!
//! The loan is scoped: `with_loan` holds the value's exclusive borrow across the whole closure
//! and ends the loan itself when the closure returns or unwinds, restoring the loan it replaced.
//! A loan therefore never outlives its value, and nested loans always end in stack order; no
//! caller can keep a guard alive past its frame or drop guards out of order.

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

mod sealed {
    /// Seals [`super::Lendable`]: only this module's list of types can be lent.
    pub trait Sealed {}
}

/// A type that may be put on loan. Sealed: the types that [`with`] is called with are exactly
/// these, which keeps the "same `T`" half of its contract a short list to check.
pub(crate) trait Lendable: sealed::Sealed {}

impl sealed::Sealed for engine_ios::NativePass<'_> {}
impl Lendable for engine_ios::NativePass<'_> {}

#[cfg(test)]
impl sealed::Sealed for u64 {}
#[cfg(test)]
impl Lendable for u64 {}

/// Ends the loan of [`with_loan`] when dropped, also on unwinding, restoring the loan it
/// replaced. Private: only `with_loan` makes one, in its own frame. Not `Send`.
struct Restore {
    previous: Option<Lease>,
    _thread: PhantomData<*mut c_void>,
}

impl Drop for Restore {
    fn drop(&mut self) {
        CURRENT.with(|current| current.set(self.previous));
    }
}

/// Lends `value` to the calling thread while `body` runs, and passes `body` the loan's cookie
/// (never 0). The loan ends when `body` returns or unwinds; the loan it replaced, if any, is the
/// current one again.
pub(crate) fn with_loan<T: Lendable, R>(value: &mut T, body: impl FnOnce(usize) -> R) -> R {
    let cookie = next_cookie();
    let lease = Lease {
        cookie,
        live: (value as *mut T).cast(),
        busy: false,
    };
    let _restore = Restore {
        previous: CURRENT.with(|current| current.replace(Some(lease))),
        _thread: PhantomData,
    };
    body(cookie)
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
/// A reference is made only if all four of these hold:
///
/// 1. the value was lent as a `T` (with any lifetime it had): **the caller's guarantee**, the
///    only one this function cannot check;
/// 2. the loan is still the current one: checked here, and sufficient because [`with_loan`]
///    keeps the value exclusively borrowed until the loan ends and ends loans in stack order;
/// 3. no other reference was made from it: checked here with the `busy` flag, which a nested
///    call finds set;
/// 4. the calling thread is the lending thread: the loan lives in a thread-local, so another
///    thread finds no loan or a different one.
pub(crate) unsafe fn with<T: Lendable, R>(
    cookie: usize,
    body: impl FnOnce(&mut T) -> R,
) -> Option<R> {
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
    // SAFETY: `with_loan` stored a pointer to a `T` (condition 1, the caller's guarantee) that
    // stays exclusively borrowed for as long as the loan is current (condition 2, checked above
    // on this thread's own loan, condition 4); `busy` makes this the only reference made from it
    // (condition 3).
    let value = unsafe { &mut *lease.live.cast::<T>() };
    Some(body(value))
}

#[cfg(test)]
mod tests {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use super::*;

    /// `with` for the `u64` the tests lend.
    fn read(cookie: usize) -> Option<u64> {
        // SAFETY: every test lends a `u64`.
        unsafe { with(cookie, |value: &mut u64| *value) }
    }

    #[test]
    fn a_stale_cookie_is_refused_after_the_scope() {
        let mut value: u64 = 7;
        let first = with_loan(&mut value, |cookie| {
            assert_ne!(cookie, 0);
            assert_eq!(read(cookie), Some(7));
            cookie
        });
        assert_eq!(read(first), None, "the loan ended with its scope");
        // The same value, at the same address, lent again: a different cookie.
        with_loan(&mut value, |second| {
            assert_ne!(first, second);
            assert_eq!(read(first), None);
            assert_eq!(read(second), Some(7));
        });
        // An address is never a cookie.
        let address = std::ptr::addr_of_mut!(value) as usize;
        with_loan(&mut value, |_| {
            assert_eq!(read(address), None);
            assert_eq!(read(0), None);
        });
    }

    #[test]
    fn nested_loans_restore_in_stack_order() {
        let mut outer_value: u64 = 10;
        let mut inner_value: u64 = 20;
        let outer = with_loan(&mut outer_value, |outer| {
            let inner = with_loan(&mut inner_value, |inner| {
                assert_eq!(read(outer), None, "only the innermost loan is current");
                assert_eq!(read(inner), Some(20));
                inner
            });
            assert_eq!(read(inner), None);
            assert_eq!(read(outer), Some(10), "the outer loan is current again");
            outer
        });
        assert_eq!(read(outer), None);
        assert!(CURRENT.with(Cell::get).is_none(), "no loan is left behind");
    }

    #[test]
    fn a_cookie_is_refused_on_another_thread() {
        let mut value: u64 = 3;
        with_loan(&mut value, |cookie| {
            let elsewhere = std::thread::spawn(move || read(cookie)).join();
            assert_eq!(elsewhere.ok(), Some(None));
            assert_eq!(read(cookie), Some(3));
        });
    }

    #[test]
    fn a_nested_with_is_refused_while_busy() {
        let mut value: u64 = 1;
        with_loan(&mut value, |cookie| {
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
            let panicked = catch_unwind(|| {
                // SAFETY: a `u64` was lent.
                unsafe { with(cookie, |_: &mut u64| panic!("inside")) }
            });
            assert!(panicked.is_err());
            assert_eq!(read(cookie), Some(2));
        });
    }

    #[test]
    fn a_panic_in_the_body_ends_the_loan() {
        let mut outer_value: u64 = 5;
        let mut inner_value: u64 = 6;
        with_loan(&mut outer_value, |outer| {
            let inner = Cell::new(0);
            let panicked = catch_unwind(AssertUnwindSafe(|| {
                with_loan(&mut inner_value, |cookie| {
                    inner.set(cookie);
                    panic!("inside the loan");
                })
            }));
            assert!(panicked.is_err());
            assert_ne!(inner.get(), 0);
            assert_eq!(read(inner.get()), None, "the unwound loan ended");
            assert_eq!(read(outer), Some(5), "the outer loan is current again");
        });
        assert!(CURRENT.with(Cell::get).is_none());
    }

    #[test]
    fn an_early_return_ends_the_loan() {
        fn lend_until(value: &mut u64, stop: bool) -> Result<usize, usize> {
            with_loan(value, |cookie| {
                if stop {
                    return Err(cookie);
                }
                Ok(cookie)
            })
        }
        let mut value: u64 = 9;
        let early = lend_until(&mut value, true).unwrap_err();
        assert_eq!(read(early), None);
        let late = lend_until(&mut value, false).unwrap();
        assert_eq!(read(late), None);
        assert!(CURRENT.with(Cell::get).is_none());
    }
}
