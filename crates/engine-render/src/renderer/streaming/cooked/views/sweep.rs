#[derive(Clone, Copy, Default)]
pub(super) struct Cursor {
    draw: usize,
    lap: u64,
}

impl Cursor {
    fn rebase(self, draws: usize) -> Self {
        Self {
            draw: self.draw.checked_rem(draws).unwrap_or(0),
            lap: self.lap,
        }
    }

    fn at(self, ordinal: usize, draws: usize) -> Self {
        let before_wrap = draws - self.draw;
        if ordinal < before_wrap {
            Self {
                draw: self.draw + ordinal,
                lap: self.lap,
            }
        } else {
            Self {
                draw: ordinal - before_wrap,
                lap: self.lap.wrapping_add(1),
            }
        }
    }
}

enum Phase {
    Probe {
        remaining: usize,
        repeated: Option<(usize, usize)>,
    },
    Drain {
        ordinal: usize,
        last: usize,
        offset: u32,
    },
    Complete,
}

pub(super) struct Traversal {
    draws: usize,
    start: Cursor,
    next_probe: Cursor,
    phase: Phase,
}

impl Traversal {
    pub(super) fn new(draws: usize, next_probe: Cursor) -> Self {
        let start = next_probe.rebase(draws);
        Self {
            draws,
            start,
            next_probe: start,
            phase: if draws == 0 {
                Phase::Complete
            } else {
                Phase::Probe {
                    remaining: draws,
                    repeated: None,
                }
            },
        }
    }

    pub(super) fn next_probe(&self) -> Cursor {
        self.next_probe
    }

    // Charge one visit for every draw probe, skipped draw and projected placement.
    // Following the probe lap, the drain visits only the interval spanning repeats.
    pub(super) fn step(
        &mut self,
        budget: u32,
        mut visit: impl FnMut(usize, Placement) -> u32,
    ) -> bool {
        for _ in 0..budget {
            self.phase = match self.phase {
                Phase::Probe {
                    remaining,
                    mut repeated,
                } => {
                    let ordinal = self.draws - remaining;
                    let cursor = self.next_probe;
                    if visit(
                        cursor.draw,
                        Placement {
                            lap: cursor.lap,
                            offset: 0,
                        },
                    ) > 1
                    {
                        repeated = Some((repeated.map_or(ordinal, |(first, _)| first), ordinal));
                    }
                    self.next_probe = cursor.at(1, self.draws);
                    if remaining > 1 {
                        Phase::Probe {
                            remaining: remaining - 1,
                            repeated,
                        }
                    } else if let Some((ordinal, last)) = repeated {
                        Phase::Drain {
                            ordinal,
                            last,
                            offset: 1,
                        }
                    } else {
                        Phase::Complete
                    }
                }
                Phase::Drain {
                    ordinal,
                    last,
                    offset,
                } => {
                    let cursor = self.start.at(ordinal, self.draws);
                    let count = visit(
                        cursor.draw,
                        Placement {
                            lap: cursor.lap,
                            offset,
                        },
                    );
                    if offset + 1 < count {
                        Phase::Drain {
                            ordinal,
                            last,
                            offset: offset + 1,
                        }
                    } else if ordinal < last {
                        Phase::Drain {
                            ordinal: ordinal + 1,
                            last,
                            offset: 1,
                        }
                    } else {
                        Phase::Complete
                    }
                }
                Phase::Complete => break,
            };
        }
        matches!(self.phase, Phase::Complete)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Placement {
    lap: u64,
    offset: u32,
}

impl Placement {
    pub(super) fn index(self, count: u32) -> Option<usize> {
        if self.offset >= count {
            return None;
        }
        let count = u64::from(count);
        Some(((self.lap % count + u64::from(self.offset)) % count) as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_bounded_walks_match_brute_force() {
        for count in [0, 1, 8, 9, 1_000, 10_000] {
            for budget in [1, 2, 8, 64, 4_096] {
                for start in [0, 5_000, 10_000] {
                    let mut counts = vec![1; 10_001];
                    counts[5_001] = count;
                    // Plain/depth-only draws are visited but project nothing.
                    counts[7] = 0;
                    let mut seen = counts
                        .iter()
                        .map(|&count| vec![false; count as usize])
                        .collect::<Vec<_>>();
                    let mut walk = Traversal::new(
                        counts.len(),
                        Cursor {
                            draw: start,
                            lap: u64::MAX,
                        },
                    );
                    let mut calls = 0;
                    let mut visits = 0;
                    loop {
                        let before = visits;
                        let done = walk.step(budget, |draw, placement| {
                            visits += 1;
                            let count = counts[draw];
                            if let Some(index) = placement.index(count) {
                                assert!(!std::mem::replace(&mut seen[draw][index], true));
                            }
                            count
                        });
                        assert!(visits - before <= budget);
                        calls += 1;
                        if done {
                            break;
                        }
                    }
                    assert!(seen.into_iter().flatten().all(|sampled| sampled));
                    let expected = 10_001 + count.saturating_sub(1);
                    assert_eq!(visits, expected);
                    assert_eq!(calls, expected.div_ceil(budget));
                }
            }
        }
    }

    #[test]
    fn probes_keep_their_lap_across_budget_one_restarts() {
        let counts = [9, 1_000, 10_000, 0, 1];
        let mut seen = counts.map(|count| vec![false; count as usize]);
        let mut cursor = Cursor::default();
        for _ in 0..10_000 * counts.len() {
            let mut walk = Traversal::new(counts.len(), cursor);
            assert!(!walk.step(1, |draw, placement| {
                let count = counts[draw];
                if let Some(index) = placement.index(count) {
                    seen[draw][index] = true;
                }
                count
            }));
            cursor = walk.next_probe();
        }
        assert!(seen.into_iter().flatten().all(|sampled| sampled));
    }

    #[test]
    fn drain_skips_intervening_draws_once_with_wrapping() {
        let counts = [1, 1_000, 0, 9, 1, 1, 0];
        let mut empty = Traversal::new(
            0,
            Cursor {
                draw: usize::MAX,
                lap: u64::MAX,
            },
        );
        assert!(empty.step(1, |_, _| panic!("empty draw list")));
        let mut walk = Traversal::new(
            counts.len(),
            Cursor {
                draw: 2,
                lap: u64::MAX,
            },
        );
        let mut seen = counts.map(|count| vec![false; count as usize]);
        let mut visits = 0;
        while !walk.step(2, |draw, placement| {
            visits += 1;
            let count = counts[draw];
            if let Some(index) = placement.index(count) {
                assert!(!std::mem::replace(&mut seen[draw][index], true));
            }
            count
        }) {}
        assert_eq!(visits, 7 + 8 + 999 + 4);
        assert!(seen.into_iter().flatten().all(|sampled| sampled));
    }
}
