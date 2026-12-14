//! The gate's tests: admission against closes, the closing record, and both threads at once.
use super::*;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

fn at(ms: u64) -> Nanos {
    Nanos(ms)
}

/// Closes as an event at `t` does; the time is read one unit later.
fn close(gate: &Gate, reason: CloseReason, t: u64) -> Word {
    gate.close(reason, || at(t + 1))
}

#[test]
fn a_close_before_admit_refuses_it_and_one_after_it_sees_the_section() {
    let gate = Gate::new();
    assert!(gate.admit(0).is_none(), "nothing is open yet");
    assert_eq!(gate.open(), Some(1));
    assert!(gate.admit(0).is_none() && gate.admit(2).is_none());

    let section = gate.admit(1).unwrap();
    assert_eq!(section.epoch(), 1);
    assert!(gate.admit(1).is_none(), "one section at a time");
    let before = close(&gate, CloseReason::Resign, 10);
    assert!(before.in_section() && before.is_open());
    assert!(gate.word().in_section() && !gate.word().is_open());
    drop(section);
    assert!(!gate.word().in_section());
    assert!(gate.admit(1).is_none());

    assert_eq!(gate.open(), Some(2));
    assert!(gate.admit(1).is_none(), "a stale epoch");
    assert!(gate.word().admits(2) && !gate.word().admits(1));
    assert!(gate.admit(2).is_some());
}

#[test]
fn opening_an_open_gate_changes_nothing() {
    let gate = Gate::new();
    assert_eq!(gate.open(), Some(1));
    let section = gate.admit(1).unwrap();
    let word = gate.word();
    assert_eq!(gate.open(), None);
    assert_eq!(gate.word(), word);
    drop(section);
}

#[test]
fn an_epoch_too_large_for_the_word_is_never_admitted() {
    let gate = Gate::new();
    gate.open();
    assert!(gate.admit(u64::MAX).is_none());
    assert!(gate.admit(u64::MAX / 4 + 1).is_none());
}

#[test]
fn a_panic_after_the_clear_leaves_the_gate_closed_and_unready() {
    let gate = Gate::new();
    gate.open();
    let closed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gate.close(CloseReason::Resign, || panic!("injected"))
    }));
    assert!(closed.is_err());
    assert!(!gate.word().is_open());
    assert!(gate.admit(1).is_none());
    assert_eq!(gate.closing(1), None, "not to be acknowledged");
    close(&gate, CloseReason::Background, 20);
    assert_eq!(gate.closing(1), None);
}

#[test]
fn the_word_is_cleared_first_and_the_record_is_ready_last() {
    let gate = Gate::new();
    for epoch in 1..=3 {
        gate.open();
        gate.close(CloseReason::Background, || {
            assert!(!gate.word().is_open());
            assert_eq!(gate.closing(epoch), None);
            at(10 * epoch)
        });
        let closing = gate.closing(epoch).unwrap();
        assert_eq!(closing.closed_at, at(10 * epoch));
        assert_eq!(closing.background_at, Some(at(10 * epoch)));
    }
}

#[test]
fn a_panic_in_a_section_ends_it() {
    let gate = Gate::new();
    gate.open();
    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _section = gate.admit(1);
        panic!("injected");
    }));
    assert!(ran.is_err());
    assert!(!gate.word().in_section());
    assert!(gate.admit(1).is_some(), "still open, and free");
}

#[test]
fn the_record_keeps_the_first_close_and_the_first_background_entry() {
    let gate = Gate::new();
    // Before the first open there is nothing to record.
    close(&gate, CloseReason::Background, 1);
    gate.open();
    assert_eq!(gate.closing(1), None, "still open");
    close(&gate, CloseReason::Resign, 10);
    let mut expected = Closing {
        epoch: 1,
        reason: CloseReason::Resign,
        closed_at: at(11),
        background_at: None,
    };
    assert_eq!(gate.closing(1), Some(expected));

    close(&gate, CloseReason::Resign, 20);
    close(&gate, CloseReason::Detach, 21);
    assert_eq!(gate.closing(1), Some(expected), "a later close");

    close(&gate, CloseReason::Background, 30);
    expected.background_at = Some(at(31));
    assert_eq!(gate.closing(1), Some(expected));

    // To the foreground and home again, still closed.
    close(&gate, CloseReason::Background, 40);
    assert_eq!(gate.closing(1), Some(expected), "a later cycle");

    // The next close starts clean; the record of the one before is gone.
    assert_eq!(gate.open(), Some(2));
    assert_eq!(
        gate.closing(1),
        Some(expected),
        "readable until the next close"
    );
    close(&gate, CloseReason::Background, 50);
    let second = gate.closing(2).unwrap();
    assert_eq!(second.reason, CloseReason::Background);
    assert_eq!(
        (second.closed_at, second.background_at),
        (at(51), Some(at(51)))
    );
    assert_eq!(gate.closing(1), None, "replaced, and not mistaken");
}

fn give_up() -> Instant {
    Instant::now() + Duration::from_secs(60)
}

fn spin(until: Instant) {
    assert!(Instant::now() < until, "stuck");
    std::hint::spin_loop();
}

#[test]
fn the_record_is_rewritten_only_after_its_last_reader() {
    const EPOCHS: u64 = 2_000;
    let until = give_up();
    let gate = Gate::new();
    let closed_out = AtomicU64::new(0);
    std::thread::scope(|scope| {
        let render = scope.spawn(|| {
            for epoch in 1..=EPOCHS {
                let closing = loop {
                    if let Some(closing) = gate.closing(epoch) {
                        break closing;
                    }
                    spin(until);
                };
                assert_eq!(closing.reason, CloseReason::Resign);
                assert_eq!(closing.closed_at, at(10 * epoch + 1));
                let entry = closing.background_at.map(Nanos::get);
                assert!(entry.is_none_or(|entry| entry == 10 * epoch + 3));
                closed_out.store(epoch, Ordering::Release);
            }
        });
        for epoch in 1..=EPOCHS {
            while closed_out.load(Ordering::Acquire) != epoch - 1 && !render.is_finished() {
                spin(until);
            }
            assert_eq!(gate.open(), Some(epoch));
            close(&gate, CloseReason::Resign, 10 * epoch);
            close(&gate, CloseReason::Background, 10 * epoch + 2);
        }
    });
}

/// What the protocol does not let happen: a reader that comes too late gets nothing, not a
/// mixture of two closes.
#[test]
fn a_record_that_is_written_again_is_not_read_in_part() {
    const EPOCHS: u64 = 100_001;
    let gate = Gate::new();
    let latest = AtomicU64::new(0);
    let reason = |epoch: u64| {
        if epoch % 4 == 1 {
            CloseReason::Resign
        } else {
            CloseReason::Detach
        }
    };
    std::thread::scope(|scope| {
        let writer = scope.spawn(|| {
            for epoch in (1..=EPOCHS).step_by(2) {
                gate.record.fill(reason(epoch), at(epoch));
                gate.record.background_at.store_first(at(epoch + 1));
                gate.record.make_ready(epoch);
                latest.store(epoch, Ordering::Release);
            }
        });
        let mut seen = 0;
        while !writer.is_finished() || seen == 0 {
            let epoch = latest.load(Ordering::Acquire);
            if let Some(closing) = gate.closing(epoch) {
                assert_eq!(closing.reason, reason(epoch));
                assert_eq!(closing.closed_at, at(epoch));
                assert_eq!(closing.background_at, Some(at(epoch + 1)));
                seen += 1;
            }
        }
    });
}

#[test]
fn what_was_written_before_the_record_was_ready_is_seen_with_it() {
    let gate = Gate::new();
    let data = AtomicU64::new(0);
    gate.open();
    gate.clear();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            data.store(7, Ordering::Relaxed);
            gate.record.fill(CloseReason::Resign, at(2));
            gate.record.make_ready(1);
        });
        while gate.closing(1).is_none() {
            std::hint::spin_loop();
        }
        assert_eq!(data.load(Ordering::Relaxed), 7);
    });
}

/// Ends the other thread, also when a test fails.
struct Finish<'a>(&'a AtomicBool);

impl Drop for Finish<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

#[test]
fn no_section_runs_after_a_close_has_seen_none() {
    const EPOCHS: u64 = 3_000;
    let until = give_up();
    let gate = Gate::new();
    // Relaxed, and not the word: only `admit` may order the render thread after the UI thread.
    let current = AtomicU64::new(0);
    let commits = AtomicU64::new(0);
    let finished = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            while !finished.load(Ordering::Relaxed) {
                if let Some(section) = gate.admit(current.load(Ordering::Relaxed)) {
                    commits.fetch_add(1, Ordering::Relaxed);
                    drop(section);
                }
            }
        });
        let _finish = Finish(&finished);
        for epoch in 1..=EPOCHS {
            let before = commits.load(Ordering::Relaxed);
            assert_eq!(gate.open(), Some(epoch));
            current.store(epoch, Ordering::Relaxed);
            if epoch % 2 == 0 {
                while commits.load(Ordering::Relaxed) == before {
                    spin(until);
                }
            }
            close(&gate, CloseReason::Resign, epoch);
            while gate.word().in_section() {
                spin(until);
            }
            let closed = commits.load(Ordering::Acquire);
            for _ in 0..epoch % 64 {
                std::hint::spin_loop();
            }
            assert_eq!(
                commits.load(Ordering::Relaxed),
                closed,
                "a commit after the close"
            );
            assert_eq!(gate.closing(epoch).unwrap().closed_at, at(epoch + 1));
        }
    });
}
