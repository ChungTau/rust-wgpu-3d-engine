use crate::error::RenderError;
use crate::upload::{TextureRegion, UploadQueue};

use super::validation::texture_write_fits;
use super::{BufferRef, Refusals, Texture, check};

/// Stages buffer and texture writes through the engine's upload path: the
/// host performs them before the frame's command buffers run.
///
/// It can only add writes: it cannot flush, discard, defer or take what the
/// engine staged. A handle of an earlier device, or a write the queue would
/// reject (out of bounds, no `COPY_DST`, unaligned, a compressed texture
/// region off its blocks; see each method), is refused: nothing is staged
/// and the error is returned and kept for [`Staging::take_error`].
pub struct Staging<'a> {
    pub(crate) uploads: &'a mut UploadQueue,
    generation: u64,
    refusals: Refusals,
}

impl std::fmt::Debug for Staging<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Staging")
            .field("generation", &self.generation)
            .field("pending_bytes", &self.uploads.pending_bytes())
            .finish_non_exhaustive()
    }
}

impl<'a> Staging<'a> {
    pub(crate) fn new(uploads: &'a mut UploadQueue, generation: u64) -> Self {
        Self {
            uploads,
            generation,
            refusals: Refusals::default(),
        }
    }

    /// The device generation writes are staged for.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The first refused write since the last call (and how many more
    /// there were), if any.
    pub fn take_error(&mut self) -> Option<RenderError> {
        self.refusals.take()
    }

    fn refuse(&mut self, message: String) -> RenderError {
        self.refusals.refuse(message)
    }

    /// Stages a copy of `data` for `buffer` at `offset`. Offset and length
    /// must be multiples of 4 ([`RenderError::Unaligned`]); the buffer
    /// needs [`wgpu::BufferUsages::COPY_DST`] and room for the write.
    pub fn stage_buffer<'b>(
        &mut self,
        buffer: impl Into<BufferRef<'b>>,
        offset: u64,
        data: &[u8],
    ) -> Result<(), RenderError> {
        let buffer = buffer.into();
        if let Err(message) = check("a staged buffer", buffer.generation, self.generation) {
            return Err(self.refuse(message));
        }
        if !buffer.raw.usage().contains(wgpu::BufferUsages::COPY_DST) {
            return Err(self.refuse("a staged buffer without COPY_DST".to_owned()));
        }
        let len = data.len() as u64;
        if offset
            .checked_add(len)
            .is_none_or(|end| end > buffer.raw.size())
        {
            return Err(self.refuse(format!(
                "a staged write of {len} bytes at offset {offset} into a buffer of {} bytes",
                buffer.raw.size()
            )));
        }
        let align = wgpu::COPY_BUFFER_ALIGNMENT;
        if !offset.is_multiple_of(align) || !len.is_multiple_of(align) {
            // Returned as `Unaligned`, as the queue's own check says, and
            // kept like every other refusal.
            self.refusals.note(format!(
                "a staged write of {len} bytes at offset {offset}: not a multiple of {align}"
            ));
            return Err(RenderError::Unaligned { offset, len });
        }
        self.uploads.stage_buffer(buffer.raw, offset, data)
    }

    /// Stages a copy of texel rows for `region` of `texture` (a 2D colour
    /// texture with [`wgpu::TextureUsages::COPY_DST`]). `bytes_per_row` is
    /// the row pitch of `data`, in bytes of rows of blocks for a compressed
    /// format.
    ///
    /// Refused as the queue would refuse it: a region that is empty, outside
    /// the mip (whose size counts in whole blocks), or whose origin or size
    /// is not a multiple of the format's block size (4x4 texels for BC, ETC2
    /// and most ASTC formats); `bytes_per_row` shorter than a row of the
    /// region; or `data` shorter than the region needs.
    pub fn stage_texture(
        &mut self,
        texture: &Texture,
        region: TextureRegion,
        bytes_per_row: u32,
        data: &[u8],
    ) -> Result<(), RenderError> {
        if let Err(message) = check("a staged texture", texture.generation, self.generation) {
            return Err(self.refuse(message));
        }
        if let Err(message) = texture_write_fits(&texture.raw, region, bytes_per_row, data.len()) {
            return Err(self.refuse(message));
        }
        self.uploads
            .stage_texture(&texture.raw, region, bytes_per_row, data);
        Ok(())
    }
}

impl UploadQueue {
    /// A [`Staging`] of this queue, for restricted code that should only
    /// add writes (generation `generation`: see [`next_generation`](crate::ext::next_generation)). Safe:
    /// only the queue's owner can call it.
    pub fn staging(&mut self, generation: u64) -> Staging<'_> {
        Staging::new(self, generation)
    }
}
