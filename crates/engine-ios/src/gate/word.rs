//! The admission word's bit layout and [`Word`], the word as read at one moment.
//!
//! The layout is described in the [module documentation](super).
#[cfg(doc)]
use super::Gate;

pub(super) const OPEN: u64 = 1;
pub(super) const IN_SECTION: u64 = 2;
pub(super) const EPOCH: u64 = 4;

/// The admission word at one moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Word(pub(super) u64);

impl Word {
    /// How many times the gate was opened; 0 if never.
    pub const fn epoch(self) -> u64 {
        self.0 / EPOCH
    }

    /// Whether sections may be admitted.
    pub const fn is_open(self) -> bool {
        self.0 & OPEN != 0
    }

    /// Whether the render thread is inside an admitted section.
    pub const fn in_section(self) -> bool {
        self.0 & IN_SECTION != 0
    }

    /// Whether work begun in `epoch` may still go on. Advisory only: [`Gate::admit`] alone
    /// decides, because the word may change right after it was read.
    pub const fn admits(self, epoch: u64) -> bool {
        self.is_open() && self.epoch() == epoch
    }
}
