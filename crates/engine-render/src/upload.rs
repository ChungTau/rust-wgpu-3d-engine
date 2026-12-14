//! CPU-side staging of every buffer and texture write.
//!
//! Encoding a frame never touches a [`wgpu::Queue`]: every write the
//! renderer (or a [`FrameHooks`](crate::FrameHooks) implementation) needs is
//! recorded in an [`UploadQueue`], and [`UploadQueue::flush`] performs them
//! all. Hosts call `flush` right before submitting the frame's command
//! buffer, inside whatever admission section guards their queue.
//!
//! Allocation behaviour: small per-frame data (frame globals, instance
//! records, hook writes) is copied into one byte arena whose capacity is
//! reused across frames; mesh, texture and storage-buffer bytes are not
//! copied at all — the queue holds a reference-counted handle to the
//! scene's CPU copy until the flush. In the steady state staging allocates
//! nothing.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use engine_core::MeshData;

use crate::error::RenderError;
use crate::texture::TextureLevels;

/// Which part of a mesh's CPU data a staged write reads.
#[derive(Clone, Copy, Debug)]
pub(crate) enum MeshPart {
    Vertices,
    Indices,
}

/// Where the bytes of a staged write live.
enum Bytes {
    /// A range of the arena.
    Arena { start: usize, len: usize },
    /// A range of a mesh's vertex or index bytes.
    Mesh {
        mesh: Arc<MeshData>,
        part: MeshPart,
        start: usize,
        len: usize,
    },
    /// One mip level of a texture.
    Level {
        levels: Arc<TextureLevels>,
        level: usize,
    },
    /// A range of a shared byte vector (storage buffers).
    Shared {
        data: Arc<Vec<u8>>,
        start: usize,
        len: usize,
    },
    /// Bytes moved in by the caller.
    Owned(Vec<u8>),
}

impl Bytes {
    fn get<'a>(&'a self, arena: &'a [u8]) -> &'a [u8] {
        match self {
            Bytes::Arena { start, len } => arena.get(*start..start + len).unwrap_or(&[]),
            Bytes::Mesh {
                mesh,
                part,
                start,
                len,
            } => {
                let all = match part {
                    MeshPart::Vertices => mesh.vertex_data.as_slice(),
                    MeshPart::Indices => mesh.indices.as_ref().map_or(&[][..], |i| i.as_bytes()),
                };
                all.get(*start..start + len).unwrap_or(&[])
            }
            Bytes::Level { levels, level } => levels
                .levels
                .get(*level)
                .map_or(&[][..], |l| l.pixels.as_slice()),
            Bytes::Shared { data, start, len } => data.get(*start..start + len).unwrap_or(&[]),
            Bytes::Owned(v) => v,
        }
    }
}

struct BufferWrite {
    buffer: wgpu::Buffer,
    offset: u64,
    bytes: Bytes,
}

/// Destination region of a staged texture write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureRegion {
    /// Mip level.
    pub mip_level: u32,
    /// X origin in texels.
    pub x: u32,
    /// Y origin in texels.
    pub y: u32,
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
}

struct TextureWrite {
    texture: wgpu::Texture,
    region: TextureRegion,
    bytes_per_row: u32,
    bytes: Bytes,
}

/// What a flush wrote.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UploadStats {
    /// Number of buffer writes.
    pub buffer_writes: u32,
    /// Number of texture writes.
    pub texture_writes: u32,
    /// Total bytes written.
    pub bytes: u64,
}

static NEXT_QUEUE_ID: AtomicU64 = AtomicU64::new(1);

/// Staged buffer and texture writes, performed by [`UploadQueue::flush`].
///
/// Writes are applied in staging order (buffer writes first, then texture
/// writes). Flush after every [`Renderer::encode`](crate::Renderer::encode)
/// and before submitting its command buffer.
pub struct UploadQueue {
    id: u64,
    flushes: u64,
    arena: Vec<u8>,
    buffer_writes: Vec<BufferWrite>,
    texture_writes: Vec<TextureWrite>,
    pending_bytes: u64,
}

impl Default for UploadQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for UploadQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UploadQueue")
            .field("buffer_writes", &self.buffer_writes.len())
            .field("texture_writes", &self.texture_writes.len())
            .field("pending_bytes", &self.pending_bytes)
            .field("flushes", &self.flushes)
            .finish()
    }
}

fn check_aligned(offset: u64, len: u64) -> Result<(), RenderError> {
    if offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
        && len.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
    {
        Ok(())
    } else {
        Err(RenderError::Unaligned { offset, len })
    }
}

impl UploadQueue {
    /// An empty queue.
    pub fn new() -> Self {
        Self {
            id: NEXT_QUEUE_ID.fetch_add(1, Ordering::Relaxed),
            flushes: 0,
            arena: Vec::new(),
            buffer_writes: Vec::new(),
            texture_writes: Vec::new(),
            pending_bytes: 0,
        }
    }

    /// Stages a copy of `data` for `buffer` at `offset`. Offset and length
    /// must be multiples of 4.
    pub fn stage_buffer(
        &mut self,
        buffer: &wgpu::Buffer,
        offset: u64,
        data: &[u8],
    ) -> Result<(), RenderError> {
        self.stage_buffer_with(buffer, offset, data.len(), |dst| dst.copy_from_slice(data))
    }

    /// Stages `len` bytes for `buffer` at `offset`, filled in place by
    /// `fill` (avoids an intermediate copy). Offset and length must be
    /// multiples of 4.
    pub fn stage_buffer_with(
        &mut self,
        buffer: &wgpu::Buffer,
        offset: u64,
        len: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<(), RenderError> {
        check_aligned(offset, len as u64)?;
        if len == 0 {
            return Ok(());
        }
        let start = self.arena.len();
        self.arena.resize(start + len, 0);
        fill(&mut self.arena[start..start + len]);
        self.push_buffer(buffer, offset, Bytes::Arena { start, len });
        Ok(())
    }

    /// Stages `data` (moved, not copied) for `buffer` at `offset`. Offset
    /// and length must be multiples of 4.
    pub fn stage_buffer_owned(
        &mut self,
        buffer: &wgpu::Buffer,
        offset: u64,
        data: Vec<u8>,
    ) -> Result<(), RenderError> {
        check_aligned(offset, data.len() as u64)?;
        if !data.is_empty() {
            self.push_buffer(buffer, offset, Bytes::Owned(data));
        }
        Ok(())
    }

    /// Stages a copy of tightly packed texel rows for `region` of
    /// `texture`. `bytes_per_row` is the row pitch of `data`.
    pub fn stage_texture(
        &mut self,
        texture: &wgpu::Texture,
        region: TextureRegion,
        bytes_per_row: u32,
        data: &[u8],
    ) {
        let start = self.arena.len();
        self.arena.extend_from_slice(data);
        self.push_texture(
            texture,
            region,
            bytes_per_row,
            Bytes::Arena {
                start,
                len: data.len(),
            },
        );
    }

    /// Like [`UploadQueue::stage_texture`], moving `data` in.
    pub fn stage_texture_owned(
        &mut self,
        texture: &wgpu::Texture,
        region: TextureRegion,
        bytes_per_row: u32,
        data: Vec<u8>,
    ) {
        self.push_texture(texture, region, bytes_per_row, Bytes::Owned(data));
    }

    fn push_buffer(&mut self, buffer: &wgpu::Buffer, offset: u64, bytes: Bytes) {
        self.pending_bytes += bytes.get(&self.arena).len() as u64;
        self.buffer_writes.push(BufferWrite {
            buffer: buffer.clone(),
            offset,
            bytes,
        });
    }

    fn push_texture(
        &mut self,
        texture: &wgpu::Texture,
        region: TextureRegion,
        bytes_per_row: u32,
        bytes: Bytes,
    ) {
        self.pending_bytes += bytes.get(&self.arena).len() as u64;
        self.texture_writes.push(TextureWrite {
            texture: texture.clone(),
            region,
            bytes_per_row,
            bytes,
        });
    }

    /// Stages a range of a mesh's bytes without copying. A trailing
    /// non-4-byte-aligned remainder (odd 16-bit index counts) is copied
    /// into the arena, zero-padded; the destination buffer must have room
    /// for the padding.
    pub(crate) fn stage_mesh(
        &mut self,
        buffer: &wgpu::Buffer,
        offset: u64,
        mesh: &Arc<MeshData>,
        part: MeshPart,
        start: usize,
        len: usize,
    ) {
        let aligned = len - len % 4;
        if aligned > 0 {
            self.push_buffer(
                buffer,
                offset,
                Bytes::Mesh {
                    mesh: Arc::clone(mesh),
                    part,
                    start,
                    len: aligned,
                },
            );
        }
        if aligned < len {
            let src = Bytes::Mesh {
                mesh: Arc::clone(mesh),
                part,
                start: start + aligned,
                len: len - aligned,
            };
            let mut tail = [0u8; 4];
            let rest = src.get(&self.arena);
            tail[..rest.len()].copy_from_slice(rest);
            // Cannot fail: the offset and the length (4) are aligned.
            let _ = self.stage_buffer(buffer, offset + aligned as u64, &tail);
        }
    }

    /// Stages a range of a shared byte vector without copying (offset and
    /// length are multiples of 4 by construction).
    pub(crate) fn stage_shared(
        &mut self,
        buffer: &wgpu::Buffer,
        offset: u64,
        data: &Arc<Vec<u8>>,
        start: usize,
        len: usize,
    ) {
        if len > 0 {
            self.push_buffer(
                buffer,
                offset,
                Bytes::Shared {
                    data: Arc::clone(data),
                    start,
                    len,
                },
            );
        }
    }

    /// Stages one mip level of a texture without copying.
    pub(crate) fn stage_level(
        &mut self,
        texture: &wgpu::Texture,
        levels: &Arc<TextureLevels>,
        level: usize,
    ) {
        let Some(image) = levels.levels.get(level) else {
            return;
        };
        let region = TextureRegion {
            mip_level: level as u32,
            x: 0,
            y: 0,
            width: image.width,
            height: image.height,
        };
        let bytes_per_row = image.bytes_per_row();
        self.push_texture(
            texture,
            region,
            bytes_per_row,
            Bytes::Level {
                levels: Arc::clone(levels),
                level,
            },
        );
    }

    /// Performs every staged write on `queue`, then clears the queue
    /// (keeping its allocations). This is the only place in the frame path
    /// that touches the queue.
    pub fn flush(&mut self, queue: &wgpu::Queue) -> UploadStats {
        let mut stats = UploadStats::default();
        for write in &self.buffer_writes {
            let data = write.bytes.get(&self.arena);
            if data.is_empty() {
                continue;
            }
            queue.write_buffer(&write.buffer, write.offset, data);
            stats.buffer_writes += 1;
            stats.bytes += data.len() as u64;
        }
        for write in &self.texture_writes {
            let data = write.bytes.get(&self.arena);
            if data.is_empty() {
                continue;
            }
            let r = write.region;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &write.texture,
                    mip_level: r.mip_level,
                    origin: wgpu::Origin3d {
                        x: r.x,
                        y: r.y,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(write.bytes_per_row),
                    rows_per_image: Some(r.height),
                },
                wgpu::Extent3d {
                    width: r.width,
                    height: r.height,
                    depth_or_array_layers: 1,
                },
            );
            stats.texture_writes += 1;
            stats.bytes += data.len() as u64;
        }
        self.discard();
        self.flushes += 1;
        stats
    }

    /// Hands every staged write over to `later`, after the writes it holds
    /// already, and counts as a flush of this queue.
    ///
    /// For hosts that may drop an encoded frame without submitting it (for
    /// example because GPU work stopped being allowed between encoding and
    /// submitting). [`Renderer::encode`](crate::Renderer::encode) assumes
    /// the writes of the frame it encoded reach the GPU before anything that
    /// reads them; after a [`discard`](Self::discard) it re-creates every
    /// GPU resource instead, which loses resources whose CPU copies were
    /// released. Deferring keeps those writes instead: flush `later` first,
    /// then this queue, before submitting the next frame. Writes keep their
    /// order, so a newer write to the same bytes wins.
    pub fn defer_into(&mut self, later: &mut UploadQueue) {
        let base = later.arena.len();
        later.arena.extend_from_slice(&self.arena);
        let rebase = |bytes: Bytes| match bytes {
            Bytes::Arena { start, len } => Bytes::Arena {
                start: start + base,
                len,
            },
            other => other,
        };
        for write in self.buffer_writes.drain(..) {
            later.buffer_writes.push(BufferWrite {
                bytes: rebase(write.bytes),
                ..write
            });
        }
        for write in self.texture_writes.drain(..) {
            later.texture_writes.push(TextureWrite {
                bytes: rebase(write.bytes),
                ..write
            });
        }
        later.pending_bytes += self.pending_bytes;
        self.discard();
        self.flushes += 1;
    }

    /// Drops every staged write without performing it (e.g. when a frame
    /// is abandoned). Allocations are kept.
    pub fn discard(&mut self) {
        self.buffer_writes.clear();
        self.texture_writes.clear();
        self.arena.clear();
        self.pending_bytes = 0;
    }

    /// Returns `true` if nothing is staged.
    pub fn is_empty(&self) -> bool {
        self.buffer_writes.is_empty() && self.texture_writes.is_empty()
    }

    /// Number of staged writes.
    pub fn len(&self) -> usize {
        self.buffer_writes.len() + self.texture_writes.len()
    }

    /// Total bytes staged.
    pub fn pending_bytes(&self) -> u64 {
        self.pending_bytes
    }

    /// Number of completed flushes.
    pub fn flush_count(&self) -> u64 {
        self.flushes
    }

    /// A process-unique id of this queue.
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Current capacities of the internal vectors (for allocation tests).
    pub(crate) fn capacities(&self) -> [usize; 3] {
        [
            self.arena.capacity(),
            self.buffer_writes.capacity(),
            self.texture_writes.capacity(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alignment_is_checked() {
        assert!(check_aligned(4, 8).is_ok());
        assert_eq!(
            check_aligned(2, 8),
            Err(RenderError::Unaligned { offset: 2, len: 8 })
        );
        assert!(check_aligned(0, 6).is_err());
    }

    #[test]
    fn bytes_resolve_ranges() {
        let arena = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let b = Bytes::Arena { start: 4, len: 4 };
        assert_eq!(b.get(&arena), &[5, 6, 7, 8]);
        let bad = Bytes::Arena { start: 6, len: 4 };
        assert!(bad.get(&arena).is_empty(), "out of range yields nothing");
        let mesh = Arc::new(engine_core::primitives::triangle());
        let idx = Bytes::Mesh {
            mesh: Arc::clone(&mesh),
            part: MeshPart::Indices,
            start: 0,
            len: 6,
        };
        assert_eq!(idx.get(&arena).len(), 6);
        let shared = Bytes::Shared {
            data: Arc::new(vec![9; 8]),
            start: 4,
            len: 4,
        };
        assert_eq!(shared.get(&arena), &[9, 9, 9, 9]);
    }
}
