use crate::error::RenderError;

use super::validation::{buffer_clear_refusal, buffer_copy_refusal};
use super::{check, BufferRef, Refusals};

mod pass;

pub use pass::{ComputePass, RenderPass};

/// Records commands into an encoder the engine owns (the frame's, or a
/// stage's). It never finishes or submits it: the host does, inside its
/// frame.
///
/// A handle of an earlier device, or an operation wgpu would reject that the
/// method checks (see each one), is refused: the operation records nothing
/// (an open pass stops recording; see [`RenderPass`]) and a
/// [`RenderError::Extension`] is kept for [`Recorder::take_error`]. In a
/// frame hook, the renderer reports what the hook did not take with
/// [`Renderer::take_errors`](crate::Renderer::take_errors) and the frame is
/// still produced.
pub struct Recorder<'a> {
    encoder: &'a mut wgpu::CommandEncoder,
    generation: u64,
    refusals: Refusals,
}

impl std::fmt::Debug for Recorder<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Recorder")
            .field("generation", &self.generation)
            .field("refusals", &self.refusals)
            .finish_non_exhaustive()
    }
}

impl<'a> Recorder<'a> {
    /// Wraps `encoder`, of a device of generation `generation`. Only code
    /// that holds an encoder can call it, so it is safe.
    pub fn new(encoder: &'a mut wgpu::CommandEncoder, generation: u64) -> Self {
        Self {
            encoder,
            generation,
            refusals: Refusals::default(),
        }
    }

    /// The device generation of the encoder.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The first refused operation since the last call (and how many more
    /// there were), if any.
    pub fn take_error(&mut self) -> Option<RenderError> {
        self.refusals.take()
    }

    /// The raw encoder, for the crate's own helpers and the trusted path.
    pub(crate) fn encoder_mut(&mut self) -> &mut wgpu::CommandEncoder {
        self.encoder
    }

    /// Refuses an operation: records `message` and returns its error.
    pub(crate) fn refuse(&mut self, message: String) -> RenderError {
        self.refusals.refuse(message)
    }

    /// Checks a handle's generation, refusing it if it is stale.
    pub(crate) fn admit(&mut self, what: &str, generation: u64) -> Result<(), RenderError> {
        check(what, generation, self.generation).map_err(|message| self.refuse(message))
    }

    /// Copies `size` bytes from `source` at `source_offset` to
    /// `destination` at `destination_offset`.
    ///
    /// Refused, recording nothing, as wgpu would reject it: a buffer of an
    /// earlier device, the same buffer on both sides, a source without
    /// `COPY_SRC` or a destination without `COPY_DST`, offsets or a size
    /// that are not multiples of 4, or a range past either end. (Not
    /// checked: the WebGL downlevel rule on copies involving index
    /// buffers, which the backends this engine targets do not have.)
    pub fn copy_buffer_to_buffer<'s, 'd>(
        &mut self,
        source: impl Into<BufferRef<'s>>,
        source_offset: u64,
        destination: impl Into<BufferRef<'d>>,
        destination_offset: u64,
        size: u64,
    ) {
        let (source, destination) = (source.into(), destination.into());
        if self.admit("a copy source", source.generation).is_err()
            || self
                .admit("a copy destination", destination.generation)
                .is_err()
        {
            return;
        }
        if let Some(message) =
            buffer_copy_refusal(source, source_offset, destination, destination_offset, size)
        {
            self.refuse(message);
            return;
        }
        self.encoder.copy_buffer_to_buffer(
            source.raw,
            source_offset,
            destination.raw,
            destination_offset,
            size,
        );
    }

    /// Fills `size` bytes of `buffer` from `offset` with zeros (`None` = to
    /// the end).
    ///
    /// Refused, recording nothing, as wgpu would reject it: a buffer of an
    /// earlier device or without `COPY_DST`, an offset or size that is not
    /// a multiple of 4, or a range past the end.
    pub fn clear_buffer<'b>(
        &mut self,
        buffer: impl Into<BufferRef<'b>>,
        offset: u64,
        size: Option<u64>,
    ) {
        let buffer = buffer.into();
        if self.admit("a cleared buffer", buffer.generation).is_err() {
            return;
        }
        match buffer_clear_refusal(buffer, offset, size) {
            Some(message) => {
                self.refuse(message);
            }
            None => self.encoder.clear_buffer(buffer.raw, offset, size),
        }
    }

    /// Opens a debug group.
    pub fn push_debug_group(&mut self, label: &str) {
        self.encoder.push_debug_group(label);
    }

    /// Closes the innermost debug group.
    pub fn pop_debug_group(&mut self) {
        self.encoder.pop_debug_group();
    }

    /// Inserts a debug marker.
    pub fn insert_debug_marker(&mut self, label: &str) {
        self.encoder.insert_debug_marker(label);
    }
}
