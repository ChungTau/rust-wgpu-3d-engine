//! Adversarial tests for bounded shared resource accounting.

use std::sync::{Arc, Barrier};

use engine_render::streaming::{Budget, Cost, LimitError};

fn cost(cpu: u64, staging: u64, gpu: u64, slots: u32) -> Cost {
    Cost {
        cpu,
        staging,
        gpu,
        slots,
    }
}

#[test]
fn reservation_is_atomic_across_categories_and_clones() {
    let budget = Budget::new(cost(50, 40, 30, 4));
    let clone = budget.clone();
    let live = budget.reserve(cost(30, 10, 10, 1)).unwrap();
    for request in [
        cost(21, 0, 0, 0),
        cost(10, 31, 0, 0),
        cost(10, 10, 21, 0),
        cost(10, 10, 10, 4),
    ] {
        assert_eq!(clone.reserve(request).unwrap_err(), LimitError::Exceeded);
        assert_eq!(budget.used(), live.cost());
    }
    assert!(budget.same_ledger(&clone));
    assert!(!budget.same_ledger(&Budget::new(budget.cap())));
    let rest = clone.reserve(cost(20, 30, 20, 3)).unwrap();
    assert_eq!(budget.used(), budget.cap());
    drop(live);
    assert_eq!(budget.used(), rest.cost());
    drop(rest);
    assert_eq!(budget.used(), Cost::default());
}

#[test]
fn split_only_transfers_once_and_invalid_split_leaves_parent_unchanged() {
    let budget = Budget::new(cost(11, 13, 17, 3));
    let mut parent = budget.reserve(budget.cap()).unwrap();
    assert_eq!(
        parent.split(cost(5, 14, 1, 1)).unwrap_err(),
        LimitError::ExceedsReservation
    );
    assert_eq!(parent.cost(), budget.cap());
    let mut child = parent.split(cost(7, 11, 13, 2)).unwrap();
    let grandchild = child.split(cost(4, 6, 1, 1)).unwrap();
    assert_eq!(budget.used(), budget.cap());
    drop(child);
    assert_eq!(budget.used(), cost(8, 8, 5, 2));
    drop(parent);
    assert_eq!(budget.used(), grandchild.cost());
    drop(grandchild);
    assert_eq!(budget.used(), Cost::default());
}

#[test]
fn overflow_and_zero_reservation_preserve_every_category() {
    let cap = cost(u64::MAX, u64::MAX, u64::MAX, u32::MAX);
    let budget = Budget::new(cap);
    let full = budget.reserve(cap).unwrap();
    for request in [
        cost(1, 0, 0, 0),
        cost(0, 1, 0, 0),
        cost(0, 0, 1, 0),
        cost(0, 0, 0, 1),
    ] {
        assert_eq!(budget.reserve(request).unwrap_err(), LimitError::Overflow);
        assert_eq!(budget.used(), cap);
    }
    drop(budget.reserve(Cost::default()).unwrap());
    assert_eq!(budget.used(), cap);
    drop(full);
    assert_eq!(budget.used(), Cost::default());
}

#[test]
fn concurrent_reservations_cannot_borrow_another_workers_capacity() {
    let amount = cost(11, 12, 13, 1);
    let budget = Budget::new(amount);
    let before = Arc::new(Barrier::new(12));
    let after = Arc::new(Barrier::new(12));
    let admitted: usize = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..12)
            .map(|_| {
                scope.spawn(|| {
                    before.wait();
                    let token = budget.reserve(amount);
                    after.wait();
                    usize::from(token.is_ok())
                })
            })
            .collect();
        threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .sum()
    });
    assert_eq!(admitted, 1);
    assert_eq!(budget.used(), Cost::default());
}

#[test]
fn category_peaks_are_captured_even_after_short_lived_reservations() {
    let budget = Budget::new(cost(50, 50, 50, 8));
    drop(budget.reserve(cost(47, 2, 17, 1)).unwrap());
    drop(budget.reserve(cost(4, 8, 5, 3)).unwrap());
    drop(budget.reserve(cost(12, 31, 7, 1)).unwrap());
    assert_eq!(budget.used(), Cost::default());
    assert_eq!(budget.peak(), cost(47, 31, 17, 3));
}
