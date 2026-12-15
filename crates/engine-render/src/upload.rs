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
//!
//! Completion: the writes a renderer stages for one frame form a *batch*,
//! whose ticket ([`Batch`]) the renderer keeps. Flushing commits the batch,
//! [`UploadQueue::defer_into`] hands it to the later queue (which commits or
//! discards it in turn), and discarding or dropping the queue discards it.
//! The renderer reads the ticket before its next frame instead of guessing
//! from which queue it is given.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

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

/// What became of a batch of staged writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BatchState {
    /// Staged, and neither flushed, deferred nor discarded yet.
    Pending,
    /// Handed to a later queue by [`UploadQueue::defer_into`]; that queue
    /// commits or discards it.
    Deferred,
    /// Flushed: the writes were performed.
    Committed,
    /// Dropped without being performed.
    Discarded,
}

/// A CPU copy that a scene released when the batch staged its upload
/// ([`ResourceRetention::ReleaseAfterUpload`](crate::ResourceRetention)),
/// kept by the batch until it is committed, so a discarded batch can give it
/// back to the scene.
pub(crate) enum Source {
    /// A mesh's data.
    Mesh {
        /// [`Scene::id`](crate::Scene) of the scene it belongs to.
        scene: u64,
        index: u32,
        generation: u32,
        /// The mesh's revision and vertex revision when it was released.
        revision: u64,
        vertex_revision: u64,
        data: Arc<MeshData>,
    },
    /// A texture's levels.
    Texture {
        /// [`Scene::id`](crate::Scene) of the scene it belongs to.
        scene: u64,
        index: u32,
        generation: u32,
        /// The texture's revision when it was released.
        revision: u64,
        levels: Arc<TextureLevels>,
    },
}

struct BatchInner {
    state: BatchState,
    sources: Vec<Source>,
}

/// The ticket of one batch of staged writes (see the module documentation),
/// shared by the queue holding the writes and the renderer that staged
/// them.
pub(crate) struct Batch {
    inner: Mutex<BatchInner>,
}

impl Batch {
    fn new() -> Self {
        Self {
            inner: Mutex::new(BatchInner {
                state: BatchState::Pending,
                sources: Vec::new(),
            }),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BatchInner> {
        // The data stays consistent whatever panicked while it was held.
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// What became of the batch.
    pub(crate) fn state(&self) -> BatchState {
        self.lock().state
    }

    /// Moves the batch to `state`. Committing releases the CPU copies it
    /// kept: they are on the GPU now.
    fn set(&self, state: BatchState) {
        let mut inner = self.lock();
        inner.state = state;
        if state == BatchState::Committed {
            inner.sources.clear();
        }
    }

    /// Keeps `source` until the batch is committed.
    pub(crate) fn keep(&self, source: Source) {
        let mut inner = self.lock();
        if inner.state == BatchState::Committed {
            return;
        }
        inner.sources.push(source);
    }

    /// The CPU copies kept by the batch (none once committed).
    pub(crate) fn take_sources(&self) -> Vec<Source> {
        std::mem::take(&mut self.lock().sources)
    }

    /// Makes a resolved ticket that nobody else holds pending again.
    fn reset(&self) {
        let mut inner = self.lock();
        inner.state = BatchState::Pending;
        inner.sources.clear();
    }
}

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
    /// The ticket of the writes staged since the last flush, deferral or
    /// discard, once a renderer has asked for it.
    batch: Option<Arc<Batch>>,
    /// The tickets of batches deferred into this queue.
    carried: Vec<Arc<Batch>>,
}

impl Default for UploadQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for UploadQueue {
    /// Writes still staged are never performed: their batches are discarded.
    fn drop(&mut self) {
        self.resolve(BatchState::Discarded);
    }
}

impl std::fmt::Debug for UploadQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UploadQueue")
            .field("id", &self.id)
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
            batch: None,
            carried: Vec::new(),
        }
    }

    /// The ticket of the batch now being staged, made if there is none yet
    /// (from `recycled` if it is given and nobody else holds it: then the
    /// steady state allocates nothing).
    pub(crate) fn observe(&mut self, recycled: &mut Option<Arc<Batch>>) -> Arc<Batch> {
        if let Some(batch) = &self.batch {
            return Arc::clone(batch);
        }
        let batch = match recycled.take() {
            Some(ticket) if Arc::strong_count(&ticket) == 1 => {
                ticket.reset();
                ticket
            }
            _ => Arc::new(Batch::new()),
        };
        self.batch = Some(Arc::clone(&batch));
        batch
    }

    /// Moves the open batch and the carried ones to `state`.
    fn resolve(&mut self, state: BatchState) {
        if let Some(batch) = self.batch.take() {
            batch.set(state);
        }
        for batch in self.carried.drain(..) {
            batch.set(state);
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
        self.resolve(BatchState::Committed);
        self.clear();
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
    /// reads them; after a [`discard`](Self::discard) it re-creates the
    /// resources those writes created or updated instead. Deferring keeps
    /// the writes: flush `later` first, then this queue, before submitting
    /// the next frame. Writes keep their order, so a newer write to the same
    /// bytes wins. The renderer counts deferred writes as on their way;
    /// should `later` be discarded or dropped instead, its next frame
    /// re-creates what they created or updated.
    ///
    /// A queue that holds no bytes to write is committed instead of
    /// deferred, as a flush would: there is nothing to perform, and nothing
    /// a discard of `later` would have to roll back. So frames dropped
    /// while staging nothing do not grow `later` by a ticket each.
    pub fn defer_into(&mut self, later: &mut UploadQueue) {
        if self.pending_bytes == 0 {
            self.resolve(BatchState::Committed);
            self.clear();
            self.flushes += 1;
            return;
        }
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
        if let Some(batch) = self.batch.take() {
            batch.set(BatchState::Deferred);
            later.carried.push(batch);
        }
        later.carried.append(&mut self.carried);
        self.clear();
        self.flushes += 1;
    }

    /// Drops every staged write without performing it (e.g. when a frame
    /// is abandoned). Allocations are kept. The renderer that staged the
    /// writes notices: its next frame re-creates the resources they created
    /// or updated, from the scene's CPU copies (including copies the scene
    /// released after the upload, which the discarded writes still held).
    pub fn discard(&mut self) {
        self.resolve(BatchState::Discarded);
        self.clear();
    }

    /// Empties the queue, keeping its allocations.
    fn clear(&mut self) {
        self.buffer_writes.clear();
        self.texture_writes.clear();
        self.arena.clear();
        self.pending_bytes = 0;
    }

    /// Gives back the memory the queue keeps for reuse beyond what it holds
    /// now (staging keeps the capacity of the largest batch, so that the
    /// steady state allocates nothing). The staged writes and the batches
    /// the queue carries are unchanged: unlike replacing the queue with a
    /// new one, which drops it and so discards its batches (and makes the
    /// renderer re-create what they created or updated).
    pub fn shrink_to_fit(&mut self) {
        self.arena.shrink_to_fit();
        self.buffer_writes.shrink_to_fit();
        self.texture_writes.shrink_to_fit();
        self.carried.shrink_to_fit();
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

    /// A device and its queue, or `None` (test skipped) without a GPU.
    fn gpu() -> Option<crate::GpuContext> {
        match crate::GpuContext::new_headless(&crate::GpuConfig::default()) {
            Ok(context) => Some(context),
            Err(error) => {
                if std::env::var("W3D_REQUIRE_GPU").is_ok_and(|v| v == "1") {
                    panic!("W3D_REQUIRE_GPU=1 but no GPU is available: {error}");
                }
                eprintln!("SKIPPED (no GPU adapter): {error}");
                None
            }
        }
    }

    fn buffer(context: &crate::GpuContext) -> wgpu::Buffer {
        context.device().create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn source() -> (Source, Arc<MeshData>) {
        let data = Arc::new(engine_core::primitives::triangle());
        let source = Source::Mesh {
            scene: 1,
            index: 0,
            generation: 1,
            revision: 1,
            vertex_revision: 1,
            data: Arc::clone(&data),
        };
        (source, data)
    }

    #[test]
    fn a_flush_commits_its_batch() {
        let Some(context) = gpu() else { return };
        let target = buffer(&context);
        let mut uploads = UploadQueue::new();
        let mut recycled = None;
        let batch = uploads.observe(&mut recycled);
        assert!(
            Arc::ptr_eq(&batch, &uploads.observe(&mut recycled)),
            "one per batch"
        );
        let (kept, data) = source();
        batch.keep(kept);
        uploads.stage_buffer(&target, 0, &[1; 16]).unwrap();
        assert_eq!(batch.state(), BatchState::Pending);
        uploads.flush(context.queue());
        assert_eq!(batch.state(), BatchState::Committed);
        assert_eq!(Arc::strong_count(&data), 1, "the CPU copy is released");
        assert!(batch.take_sources().is_empty());
        // The next batch is another one, made from the resolved ticket.
        let mut recycled = Some(batch);
        let next = uploads.observe(&mut recycled);
        assert!(recycled.is_none());
        assert_eq!(next.state(), BatchState::Pending);
    }

    #[test]
    fn a_discard_keeps_the_sources_for_a_rollback() {
        let mut uploads = UploadQueue::new();
        let batch = uploads.observe(&mut None);
        let (kept, data) = source();
        batch.keep(kept);
        uploads.discard();
        assert_eq!(batch.state(), BatchState::Discarded);
        assert_eq!(Arc::strong_count(&data), 2, "kept for the rollback");
        let sources = batch.take_sources();
        assert!(matches!(&sources[..], [Source::Mesh { data: d, .. }] if Arc::ptr_eq(d, &data)));
        // A ticket someone else still holds is not reused.
        let mut held = Some(Arc::clone(&batch));
        let next = uploads.observe(&mut held);
        assert!(!Arc::ptr_eq(&next, &batch));
    }

    #[test]
    fn deferring_transfers_the_batch_to_the_later_queue() {
        let Some(context) = gpu() else { return };
        let target = buffer(&context);
        for commit in [true, false] {
            let mut uploads = UploadQueue::new();
            let mut later = UploadQueue::new();
            let first = uploads.observe(&mut None);
            uploads.stage_buffer(&target, 0, &[1; 16]).unwrap();
            uploads.defer_into(&mut later);
            assert_eq!(first.state(), BatchState::Deferred);
            assert!(uploads.is_empty() && !later.is_empty());
            // A second deferral, through a queue in between.
            let second = uploads.observe(&mut None);
            assert!(!Arc::ptr_eq(&first, &second));
            uploads.stage_buffer(&target, 0, &[2; 16]).unwrap();
            let mut between = UploadQueue::new();
            uploads.defer_into(&mut between);
            between.defer_into(&mut later);
            assert_eq!(second.state(), BatchState::Deferred);
            if commit {
                later.flush(context.queue());
            } else {
                later.discard();
            }
            let expected = if commit {
                BatchState::Committed
            } else {
                BatchState::Discarded
            };
            assert_eq!((first.state(), second.state()), (expected, expected));
        }
    }

    #[test]
    fn shrinking_keeps_the_writes_and_the_batches() {
        let Some(context) = gpu() else { return };
        let target = buffer(&context);
        let mut uploads = UploadQueue::new();
        let mut later = UploadQueue::new();
        let deferred = uploads.observe(&mut None);
        uploads.stage_buffer(&target, 0, &[3; 16]).unwrap();
        uploads.defer_into(&mut later);
        let open = uploads.observe(&mut None);
        for _ in 0..64 {
            uploads.stage_buffer(&target, 0, &[1; 16]).unwrap();
        }
        uploads.flush(context.queue());
        let [arena, buffer_writes, _] = uploads.capacities();
        assert!(arena > 0 && buffer_writes > 0, "kept for reuse");
        uploads.shrink_to_fit();
        later.shrink_to_fit();
        assert_eq!(uploads.capacities(), [0, 0, 0], "the memory is given back");
        assert_eq!((later.len(), later.pending_bytes()), (1, 16));
        assert_eq!(open.state(), BatchState::Committed);
        assert_eq!(deferred.state(), BatchState::Deferred, "still carried");
        later.flush(context.queue());
        assert_eq!(deferred.state(), BatchState::Committed);
        // Writes still staged stay staged.
        uploads.stage_buffer(&target, 0, &[2; 16]).unwrap();
        uploads.shrink_to_fit();
        assert_eq!((uploads.len(), uploads.pending_bytes()), (1, 16));
    }

    #[test]
    fn dropping_a_queue_with_staged_writes_discards_its_batch() {
        let Some(context) = gpu() else { return };
        let target = buffer(&context);
        let mut uploads = UploadQueue::new();
        let open = uploads.observe(&mut None);
        let mut later = UploadQueue::new();
        let mut deferring = UploadQueue::new();
        let carried = deferring.observe(&mut None);
        deferring.stage_buffer(&target, 0, &[1; 16]).unwrap();
        deferring.defer_into(&mut later);
        drop(uploads);
        drop(later);
        assert_eq!(open.state(), BatchState::Discarded);
        assert_eq!(carried.state(), BatchState::Discarded);
        // A resolved queue resolves nothing more when dropped.
        let mut flushed = UploadQueue::new();
        let batch = flushed.observe(&mut None);
        flushed.discard();
        drop(flushed);
        assert_eq!(batch.state(), BatchState::Discarded);
    }

    #[test]
    fn deferring_nothing_commits_instead_of_carrying() {
        // Frames dropped while staging nothing (for example while the host keeps refusing GPU
        // work): `later` must not gain a ticket per frame with no byte count to bound it.
        let (kept, data) = source();
        let mut later = UploadQueue::new();
        let mut tickets = Vec::new();
        for _ in 0..1000 {
            let mut uploads = UploadQueue::new();
            let batch = uploads.observe(&mut None);
            uploads.defer_into(&mut later);
            assert_eq!(uploads.flush_count(), 1, "counts as a flush");
            tickets.push(batch);
        }
        assert!(later.carried.is_empty(), "nothing carried");
        assert!(later.is_empty() && later.pending_bytes() == 0);
        assert!(tickets.iter().all(|t| t.state() == BatchState::Committed));
        // A batch carried through an empty queue in between is committed with it: it had
        // nothing to perform either.
        let mut between = UploadQueue::new();
        let mut uploads = UploadQueue::new();
        let through = uploads.observe(&mut None);
        through.keep(kept);
        uploads.defer_into(&mut between);
        between.defer_into(&mut later);
        assert_eq!(through.state(), BatchState::Committed);
        assert_eq!(
            Arc::strong_count(&data),
            1,
            "a committed batch keeps no copy"
        );
        // A discard of `later` afterwards rolls nothing back.
        later.discard();
        assert!(tickets.iter().all(|t| t.state() == BatchState::Committed));
    }

    #[test]
    fn deferring_writes_still_carries_them_for_a_rollback() {
        let Some(context) = gpu() else { return };
        let target = buffer(&context);
        let mut later = UploadQueue::new();
        let mut uploads = UploadQueue::new();
        let empty = uploads.observe(&mut None);
        uploads.defer_into(&mut later);
        let staged = uploads.observe(&mut None);
        let (kept, data) = source();
        staged.keep(kept);
        uploads.stage_buffer(&target, 0, &[1; 16]).unwrap();
        uploads.defer_into(&mut later);
        assert_eq!(empty.state(), BatchState::Committed);
        assert_eq!(staged.state(), BatchState::Deferred);
        assert_eq!(later.carried.len(), 1);
        later.discard();
        assert_eq!(staged.state(), BatchState::Discarded);
        assert_eq!(Arc::strong_count(&data), 2, "kept for the rollback");
        assert_eq!(
            empty.state(),
            BatchState::Committed,
            "committed stays committed"
        );
    }
}
