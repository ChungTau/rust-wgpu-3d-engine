//! Both threads' programs against the real gate, one atomic step at a time, in every order.
use super::*;
use crate::gate::{Phase, Settle};

const EPOCHS: u64 = 3;
const SECTIONS: u32 = 2;
const SETTLE: u64 = 50;

fn at(t: u64) -> Nanos {
    Nanos(t)
}

/// The UI thread opens and closes; the render thread runs sections, acknowledges and closes
/// out. `Act` and `Own` are each thread's next step.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Act {
    Activate,
    Open,
    Clear,
    Fill,
    Background,
    Ready,
    Done,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Own {
    Look,
    Admit,
    Commit,
    Leave,
    Acknowledge,
    CloseOut,
}

struct World {
    gate: Gate,
    settle: Settle,
    now: Nanos,
    act: Act,
    own: Own,
    /// The UI thread's own view of its last close: whether it saw a section.
    saw_section: Option<(u64, bool)>,
    /// The render thread's epoch, and how many sections it may still try.
    epoch: u64,
    sections: u32,
    commits: Vec<u64>,
    commits_at_clear: usize,
    acknowledged: u64,
    closed_out: u64,
}

impl World {
    fn new() -> Self {
        Self {
            gate: Gate::new(),
            settle: Settle::new(SETTLE),
            now: at(1),
            act: Act::Activate,
            own: Own::Look,
            saw_section: None,
            epoch: 0,
            sections: SECTIONS,
            commits: Vec::new(),
            commits_at_clear: 0,
            acknowledged: 0,
            closed_out: 0,
        }
    }

    /// Runs the thread's next step; false, with nothing changed, if it cannot run now.
    fn step(&mut self, thread: usize) -> bool {
        if thread == 0 {
            self.act()
        } else {
            self.own()
        }
    }

    fn act(&mut self) -> bool {
        let epoch = self.gate.word().epoch();
        self.act = match self.act {
            Act::Activate => {
                self.now = at(100 * epoch + 1);
                self.settle.activated(self.now);
                if epoch == 0 {
                    assert_eq!(self.settle.settled(Phase::Active, self.now), Some(self.now));
                } else {
                    self.now = self.now.saturating_add(SETTLE - 1);
                    assert_eq!(self.settle.settled(Phase::Active, self.now), None);
                    assert!(!self.gate.word().is_open());
                    self.now = self.now.saturating_add(1);
                }
                Act::Open
            }
            Act::Open if self.closed_out < epoch => return false,
            Act::Open => {
                assert_eq!(self.settle.settled(Phase::Active, self.now), Some(self.now));
                assert_eq!(self.gate.open(), Some(epoch + 1));
                Act::Clear
            }
            Act::Clear => {
                let before = self.gate.clear();
                self.settle.left_active();
                self.saw_section = Some((epoch, before.in_section()));
                self.commits_at_clear = self.commits.len();
                Act::Fill
            }
            Act::Fill => {
                self.gate.record.fill(CloseReason::Resign, at(10 * epoch));
                Act::Background
            }
            Act::Background => {
                self.gate.record.background_at.store_first(at(90 + epoch));
                Act::Ready
            }
            Act::Ready => {
                self.gate.record.make_ready(epoch);
                if epoch == EPOCHS {
                    Act::Done
                } else {
                    Act::Activate
                }
            }
            Act::Done => return false,
        };
        true
    }

    fn check(&self, epoch: u64) {
        let closing = self.gate.closing(epoch).expect("overwritten");
        assert_eq!(closing.epoch, epoch);
        assert_eq!(closing.closed_at, at(10 * epoch));
        assert_eq!(closing.background_at, Some(at(90 + epoch)));
    }

    fn own(&mut self) -> bool {
        self.own = match self.own {
            Own::Look => {
                let word = self.gate.word();
                if word.is_open() && self.sections > 0 {
                    self.epoch = word.epoch();
                    self.sections -= 1;
                    Own::Admit
                } else if !word.is_open() && word.epoch() > self.acknowledged {
                    self.epoch = word.epoch();
                    Own::Acknowledge
                } else {
                    return false;
                }
            }
            Own::Admit => match self.gate.admit(self.epoch) {
                Some(section) => {
                    std::mem::forget(section);
                    Own::Commit
                }
                None => Own::Look,
            },
            Own::Commit => {
                assert!(self.gate.word().in_section());
                assert!(
                    self.epoch > self.acknowledged,
                    "commit after the acknowledgement"
                );
                if let Some((closed, saw)) = self.saw_section {
                    let already = self.commits.len() - self.commits_at_clear;
                    let late = closed == self.epoch;
                    assert!(!late || (saw && already == 0), "admitted after the close");
                }
                self.commits.push(self.epoch);
                Own::Leave
            }
            Own::Leave => {
                self.gate.leave();
                Own::Look
            }
            Own::Acknowledge => {
                if self.gate.closing(self.epoch).is_none() {
                    return false;
                }
                let word = self.gate.word();
                assert!(!word.is_open() && !word.in_section());
                assert_eq!(word.epoch(), self.epoch);
                self.check(self.epoch);
                self.acknowledged = self.epoch;
                Own::CloseOut
            }
            Own::CloseOut => {
                // The record is still the one of this epoch: nothing rewrites it before this.
                self.check(self.epoch);
                self.closed_out = self.acknowledged;
                Own::Look
            }
        };
        true
    }
}

#[test]
fn every_order_of_the_two_threads_keeps_the_rules() {
    let mut script: Vec<usize> = Vec::new();
    let mut runs = 0u32;
    loop {
        let mut world = World::new();
        let mut taken = 0;
        let mut ended = false;
        while !ended {
            let pick = script.get(taken).copied().unwrap_or(0);
            if world.step(pick) {
                if taken == script.len() {
                    script.push(pick);
                }
                taken += 1;
            } else if pick == 0 && world.step(1) {
                // Only the render thread can run here, so there is nothing else to try.
                script.truncate(taken);
                script.push(1);
                taken += 1;
            } else if pick == 0 {
                ended = true;
                assert_eq!(world.closed_out, EPOCHS, "stuck: {script:?}");
                runs += 1;
            } else {
                // The render thread was to run instead of the UI thread, and cannot.
                ended = true;
            }
        }
        script.truncate(taken);
        // Next: the last point where the UI thread ran, with the render thread instead.
        while script.pop_if(|pick| *pick == 1).is_some() {}
        match script.last_mut() {
            Some(pick) => *pick = 1,
            None => break,
        }
    }
    assert!(runs > 1000, "{runs}");
}
