//! The admission gate, the app phase and the activation debounce.
//!
//! One atomic word decides every admission of GPU work. Only the UI thread opens it, closes it and
//! raises its epoch; only the render thread enters and leaves a section. There is no lock, and
//! neither thread ever waits for the other.
//!
//! The word holds three things:
//!
//! * `OPEN` (bit 0): new sections may be admitted.
//! * `IN_SECTION` (bit 1): the render thread is inside an admitted section, between the admission
//!   and the end of the commit-capable calls it admitted.
//! * the epoch (bits 2..): how many times the gate was opened. Epoch 0 was never open.
//!
//! Because the admission is a compare-exchange on the same word that the close clears, every
//! admission is ordered either before the close, which then sees `IN_SECTION`, or after it, and is
//! refused. Work begun in one epoch can never be admitted in a later one: the epoch is part of the
//! value the compare-exchange expects.
//!
//! The parts, one file each:
//!
//! * `word`: the bit layout of the word, and [`Word`], the word at one moment.
//! * `closing`: [`CloseReason`], [`Closing`] and the one closing record that the UI thread
//!   writes and the render thread reads.
//! * `admission`: [`Gate`] (open, close, admit) and [`Section`], the admitted section.
//! * `phase`: [`Phase`] and [`AppPhase`], the app phase as the two threads share it.
//! * `settle`: [`Settle`], the activation debounce.

mod admission;
mod closing;
mod phase;
mod settle;
mod word;

pub use admission::{Gate, Section};
pub use closing::{CloseReason, Closing};
pub use phase::{AppPhase, Phase, PhaseReading};
pub use settle::{Settle, DEFAULT_SETTLE_NS};
pub use word::Word;
