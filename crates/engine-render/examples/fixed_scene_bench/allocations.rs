//! Count Rust allocation requests on the caller's thread within each instrumented span.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

static ENABLED: AtomicBool = AtomicBool::new(false);

pub(crate) fn enable() {
    ENABLED.store(true, Ordering::Relaxed);
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Requests {
    pub(crate) alloc: u64,
    pub(crate) realloc: u64,
    pub(crate) bytes: u64,
}

thread_local! {
    // Const TLS has no heap initializer or destructor.
    static ACTIVE: Cell<Option<Requests>> = const { Cell::new(None) };
}

pub(crate) struct Scope;

impl Scope {
    pub(crate) fn start() -> Self {
        ACTIVE.with(|scope| assert!(scope.replace(Some(Requests::default())).is_none()));
        Self
    }

    pub(crate) fn finish(self) -> Requests {
        ACTIVE.with(|scope| scope.take().expect("active allocation scope"))
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        let _ = ACTIVE.try_with(Cell::take);
    }
}

fn record(bytes: usize, realloc: bool) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let _ = ACTIVE.try_with(|scope| {
        if let Some(mut counts) = scope.get() {
            counts.alloc = counts.alloc.saturating_add(u64::from(!realloc));
            counts.realloc = counts.realloc.saturating_add(u64::from(realloc));
            counts.bytes = counts.bytes.saturating_add(bytes as u64);
            scope.set(Some(counts));
        }
    });
}

pub(crate) struct CountingAllocator;

// SAFETY: All memory operations delegate to System with the caller's unchanged arguments.
// Recording uses only TLS and saturating arithmetic and cannot unwind or allocate.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size(), false);
        // SAFETY: GlobalAlloc's caller supplies a valid layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size(), false);
        // SAFETY: GlobalAlloc's caller supplies a valid layout.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(new_size, true);
        // SAFETY: GlobalAlloc's caller supplies the System allocation and its old layout.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: GlobalAlloc's caller supplies the System allocation and its layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_requests_and_excludes_other_threads_and_inactive_scopes() {
        enable();
        let go = AtomicBool::new(false);
        let done = AtomicBool::new(false);
        std::thread::scope(|threads| {
            threads.spawn(|| {
                while !go.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }
                record(1234, false);
                done.store(true, Ordering::Release);
            });
            record(999, false);
            let scope = Scope::start();
            go.store(true, Ordering::Release);
            while !done.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            record(16, false);
            record(32, true);
            let counts = scope.finish();
            assert_eq!((counts.alloc, counts.realloc, counts.bytes), (1, 1, 48));
        });

        let next = Scope::start().finish();
        assert_eq!((next.alloc, next.realloc, next.bytes), (0, 0, 0));
    }
}
