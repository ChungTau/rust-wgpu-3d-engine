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

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};

use engine_core::MeshData;

use crate::error::RenderError;
use crate::scene::cooked::CookedCharge;
use crate::streaming::codec::{BlockLayout, TextureFormat};
use crate::streaming::session::{
    AspectMask, ResidentLease, ResourceDescriptor, ResourceShape, SessionError, StagingHold, Usage,
};
use crate::streaming::{Reservation, StreamError};
use crate::texture::TextureLevels;

/// Which part of a mesh's CPU data a staged write reads.
#[derive(Clone, Copy, Debug)]
pub(crate) enum MeshPart {
    Vertices,
    Indices,
}

impl MeshPart {
    fn bytes(self, mesh: &MeshData) -> &[u8] {
        match self {
            Self::Vertices => &mesh.vertex_data,
            Self::Indices => mesh.indices.as_ref().map_or(&[], |i| i.as_bytes()),
        }
    }
}

/// A cooked mesh's upload owners share one pair of references. The data
/// is dropped before its reservation, even after the Scene releases it.
pub(crate) struct ChargedMesh {
    pub(crate) data: Arc<MeshData>,
    pub(crate) charge: Arc<CookedCharge>,
}

/// Source shared by the vertex and index writes for one mesh sync.
pub(crate) struct MeshUpload<'a> {
    data: &'a Arc<MeshData>,
    cooked: Option<Arc<ChargedMesh>>,
}

impl<'a> MeshUpload<'a> {
    pub(crate) fn new(data: &'a Arc<MeshData>, charge: Option<Arc<CookedCharge>>) -> Self {
        let cooked = charge.map(|charge| {
            Arc::new(ChargedMesh {
                data: Arc::clone(data),
                charge,
            })
        });
        Self { data, cooked }
    }

    pub(crate) fn released(&self, key: MeshRelease) -> Source {
        match &self.cooked {
            Some(mesh) => Source::Other(OtherSource::CookedMesh(Box::new(CookedMeshRelease {
                key,
                mesh: Arc::clone(mesh),
            }))),
            None => Source::Mesh {
                key,
                data: Arc::clone(self.data),
            },
        }
    }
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
    /// A range that also keeps the cooked mesh's CPU reservation alive.
    CookedMesh {
        mesh: Arc<ChargedMesh>,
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
            } => part.bytes(mesh).get(*start..start + len).unwrap_or(&[]),
            Bytes::CookedMesh {
                mesh,
                part,
                start,
                len,
            } => part
                .bytes(&mesh.data)
                .get(*start..start + len)
                .unwrap_or(&[]),
            Bytes::Level { levels, level } => levels
                .levels
                .get(*level)
                .map_or(&[][..], |l| l.pixels.as_slice()),
            Bytes::Shared { data, start, len } => data.get(*start..start + len).unwrap_or(&[]),
            Bytes::Owned(v) => v,
        }
    }
}

/// One verified mip payload with matching global and retention charges.
pub(crate) struct MipBytes {
    bytes: Vec<u8>,
    _global: Reservation,
    _retained: Reservation,
}

impl MipBytes {
    pub(crate) fn copy_from_retained(
        bytes: &[u8],
        global: Reservation,
        retained: Reservation,
    ) -> Result<Arc<Self>, SessionError> {
        let len = u64::try_from(bytes.len()).map_err(|_| SessionError::TooLarge)?;
        let charge = global.cost().cpu.min(retained.cost().cpu);
        if len == 0 || len > charge {
            return Err(SessionError::InvalidResource);
        }
        let mut copy = Vec::new();
        copy.try_reserve_exact(bytes.len())
            .map_err(|_| StreamError::Allocation)?;
        let capacity = u64::try_from(copy.capacity()).map_err(|_| SessionError::TooLarge)?;
        if capacity > charge {
            return Err(SessionError::InvalidResource);
        }
        copy.extend_from_slice(bytes);
        Ok(Arc::new(Self {
            bytes: copy,
            _global: global,
            _retained: retained,
        }))
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// One guarded upload of a whole buffer or texture chain. Deferred lists hold
/// weak references so cancellation can release the physical and CPU references
/// even when the renderer cannot see the host's deferred list.
pub(crate) struct StreamUpload {
    armed: AtomicBool,
    consumed: AtomicBool,
    pending: Mutex<Option<StreamWrite>>,
}

enum StreamWrite {
    Buffer(StreamBufferWrite),
    Texture(StreamTextureWrite),
}

struct StreamBufferWrite {
    // Release the physical owners before returning their respective charges.
    buffer: wgpu::Buffer,
    bytes: Vec<u8>,
    split: Option<StreamBufferSplit>,
    _allocation: ResidentLease,
    _staging: StagingHold,
}

struct StreamBufferSplit {
    vertex_offset: u64,
    index_offset: u64,
    vertex_bytes: usize,
}

struct StreamTextureWrite {
    // Release the texture and payload references before their GPU and staging holds.
    texture: wgpu::Texture,
    levels: Vec<Arc<MipBytes>>,
    layouts: Vec<BlockLayout>,
    copy: Option<StreamMipCopy>,
    bytes: u64,
    _allocation: ResidentLease,
    _staging: StagingHold,
}

/// Physical copy description checked before any staged allocation is recorded.
pub(crate) struct StreamMipCopy {
    source: wgpu::Texture,
    prefix: u32,
}

impl StreamMipCopy {
    pub(crate) fn new(
        source: &wgpu::Texture,
        destination: &wgpu::Texture,
        prefix: u32,
    ) -> Option<Self> {
        let dimension = wgpu::TextureDimension::D2;
        (prefix > 0
            && prefix.checked_add(source.mip_level_count()) == Some(destination.mip_level_count())
            && source != destination
            && source.format() == destination.format()
            && source.format().is_compressed()
            && source.dimension() == dimension
            && destination.dimension() == dimension
            && source.sample_count() == 1
            && destination.sample_count() == 1
            && source.depth_or_array_layers() == 1
            && source.size() == destination.size().mip_level_size(prefix, dimension)
            && source.usage().contains(wgpu::TextureUsages::COPY_SRC)
            && destination.usage().contains(wgpu::TextureUsages::COPY_DST))
        .then(|| Self {
            source: source.clone(),
            prefix,
        })
    }

    fn encode(&self, encoder: &mut wgpu::CommandEncoder, destination: &wgpu::Texture) {
        for mip_level in 0..self.source.mip_level_count() {
            let size = self
                .source
                .size()
                .mip_level_size(mip_level, wgpu::TextureDimension::D2)
                .physical_size(self.source.format());
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.source,
                    mip_level,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: destination,
                    mip_level: self.prefix + mip_level,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                size,
            );
        }
    }
}

impl StreamUpload {
    pub(crate) fn encode_texture_copy(&self, encoder: &mut wgpu::CommandEncoder) {
        let pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(StreamWrite::Texture(write)) = pending.as_ref()
            && let Some(copy) = &write.copy
        {
            copy.encode(encoder, &write.texture);
        }
    }

    fn len(&self) -> u64 {
        self.totals().0
    }

    fn write_count(&self) -> usize {
        self.totals().1
    }

    fn totals(&self) -> (u64, usize) {
        self.pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map_or((0, 0), |write| match write {
                StreamWrite::Buffer(write) => (
                    write.bytes.len() as u64,
                    1 + usize::from(write.split.is_some()),
                ),
                StreamWrite::Texture(write) => (write.bytes, write.levels.len()),
            })
    }

    pub(crate) fn arm(&self) {
        self.armed.store(true, Ordering::Release);
    }

    pub(crate) fn consumed(&self) -> bool {
        self.consumed.load(Ordering::Acquire)
    }

    fn take_armed(&self) -> Option<StreamWrite> {
        if self.armed.load(Ordering::Acquire) {
            self.pending
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
        } else {
            None
        }
    }
}

fn stream_texture_layouts(
    size: wgpu::Extent3d,
    mips: u32,
    format: wgpu::TextureFormat,
    allocation: ResourceDescriptor,
    copied_mips: u32,
    mut lengths: impl ExactSizeIterator<Item = usize>,
) -> Result<Vec<BlockLayout>, SessionError> {
    let format = TextureFormat::from_wgpu(format).ok_or(SessionError::InvalidResource)?;
    let (mut width, mut height) = (size.width, size.height);
    let full_mips = u32::BITS - width.max(height).leading_zeros();
    if size.depth_or_array_layers != 1
        || !format.can_be_gpu_base(width, height)
        || mips != full_mips
        || lengths.len() == 0
        || lengths.len().checked_add(copied_mips as usize) != Some(mips as usize)
        || allocation.shape
            != (ResourceShape::Texture {
                mips,
                layers: 1,
                aspects: AspectMask::COLOR,
            })
        || (allocation.usages != (Usage::COPY_DST | Usage::SAMPLED)
            && allocation.usages != (Usage::COPY_SRC | Usage::COPY_DST | Usage::SAMPLED))
    {
        return Err(SessionError::InvalidResource);
    }
    let mut layouts = Vec::new();
    layouts
        .try_reserve_exact(lengths.len())
        .map_err(|_| StreamError::Allocation)?;
    let mut total = 0u64;
    for _ in 0..mips {
        let layout = format
            .block_layout(width, height)
            .ok_or(SessionError::TooLarge)?;
        if let Some(len) = lengths.next() {
            if u64::try_from(len).map_err(|_| SessionError::TooLarge)? != layout.bytes {
                return Err(SessionError::InvalidResource);
            }
            layouts.push(layout);
        }
        total = total
            .checked_add(layout.bytes)
            .ok_or(SessionError::TooLarge)?;
        width = (width / 2).max(1);
        height = (height / 2).max(1);
    }
    if total != allocation.gpu_bytes {
        return Err(SessionError::InvalidResource);
    }
    Ok(layouts)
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

/// One complete, tightly packed layer in a private linear half-float texture.
pub(crate) struct Rgba16Layer<'a> {
    pub(crate) texture: &'a wgpu::Texture,
    pub(crate) mip: u32,
    pub(crate) layer: u32,
    pub(crate) bytes: Vec<u8>,
}

struct TextureWrite {
    texture: wgpu::Texture,
    region: TextureRegion,
    layer: u32,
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

/// Exact Scene entry that a mesh CPU copy was released from.
pub(crate) struct MeshRelease {
    pub(crate) scene: u64,
    pub(crate) index: u32,
    pub(crate) generation: u32,
    pub(crate) revision: u64,
    pub(crate) vertex_revision: u64,
}

/// A CPU copy that a scene released when the batch staged its upload
/// ([`ResourceRetention::ReleaseAfterUpload`](crate::ResourceRetention)),
/// kept by the batch until it is committed, so a discarded batch can give it
/// back to the scene.
pub(crate) enum Source {
    /// A mesh's data.
    Mesh {
        key: MeshRelease,
        data: Arc<MeshData>,
    },
    // Keeping the smaller sources together preserves the ordinary slot size.
    Other(OtherSource),
}

pub(crate) struct CookedMeshRelease {
    pub(crate) key: MeshRelease,
    pub(crate) mesh: Arc<ChargedMesh>,
}

pub(crate) enum OtherSource {
    /// A cooked mesh's data and its CPU reservation.
    CookedMesh(Box<CookedMeshRelease>),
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
/// Ordinary buffer writes, guarded stream writes and ordinary texture writes
/// run in that order. Each group preserves staging order. Flush after every
/// [`Renderer::encode`](crate::Renderer::encode) and before submitting its
/// command buffer.
pub struct UploadQueue {
    id: u64,
    flushes: u64,
    arena: Vec<u8>,
    buffer_writes: Vec<BufferWrite>,
    stream_uploads: Vec<Weak<StreamUpload>>,
    texture_writes: Vec<TextureWrite>,
    pending_bytes: u64,
    last_flush: UploadStats,
    admission: Option<OrdinaryAdmission>,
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
            stream_uploads: Vec::new(),
            texture_writes: Vec::new(),
            pending_bytes: 0,
            last_flush: UploadStats::default(),
            admission: None,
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
        self.admit_ordinary_write(len)?;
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
            self.admit_ordinary_write(data.len())?;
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
        if self.admit_ordinary_write(data.len()).is_err() {
            return;
        }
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
        if self.admit_ordinary_write(data.len()).is_ok() {
            self.push_texture(texture, region, bytes_per_row, Bytes::Owned(data));
        }
    }

    pub(crate) fn stage_stream_buffer(
        &mut self,
        buffer: &wgpu::Buffer,
        bytes: Vec<u8>,
        allocation: ResidentLease,
        staging: StagingHold,
    ) -> Arc<StreamUpload> {
        self.stage_stream_write(StreamWrite::Buffer(StreamBufferWrite {
            buffer: buffer.clone(),
            bytes,
            split: None,
            _allocation: allocation,
            _staging: staging,
        }))
    }

    pub(crate) fn stage_slab_geometry(
        &mut self,
        buffer: &wgpu::Buffer,
        bytes: Vec<u8>,
        vertices: std::ops::Range<u64>,
        indices: std::ops::Range<u64>,
        allocation: ResidentLease,
        staging: StagingHold,
    ) -> Arc<StreamUpload> {
        self.stage_stream_write(StreamWrite::Buffer(StreamBufferWrite {
            buffer: buffer.clone(),
            bytes,
            split: Some(StreamBufferSplit {
                vertex_offset: vertices.start,
                index_offset: indices.start,
                vertex_bytes: (vertices.end - vertices.start) as usize,
            }),
            _allocation: allocation,
            _staging: staging,
        }))
    }

    pub(crate) fn stage_stream_texture(
        &mut self,
        texture: &wgpu::Texture,
        levels: Vec<Arc<MipBytes>>,
        copy: Option<StreamMipCopy>,
        allocation: ResidentLease,
        staging: StagingHold,
    ) -> Result<Arc<StreamUpload>, SessionError> {
        if texture.dimension() != wgpu::TextureDimension::D2
            || texture.sample_count() != 1
            || !texture
                .usage()
                .contains(wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING)
        {
            return Err(SessionError::InvalidResource);
        }
        let descriptor = allocation.descriptor();
        if texture.usage().contains(wgpu::TextureUsages::COPY_SRC)
            != descriptor.usages.contains(Usage::COPY_SRC)
            || copy
                .as_ref()
                .is_some_and(|copy| copy.prefix as usize != levels.len())
        {
            return Err(SessionError::InvalidResource);
        }
        let layouts = stream_texture_layouts(
            texture.size(),
            texture.mip_level_count(),
            texture.format(),
            descriptor,
            copy.as_ref()
                .map_or(0, |copy| copy.source.mip_level_count()),
            levels.iter().map(|level| level.bytes().len()),
        )?;
        self.stream_uploads
            .try_reserve(1)
            .map_err(|_| StreamError::Allocation)?;
        let bytes = layouts.iter().map(|layout| layout.bytes).sum();
        Ok(
            self.stage_stream_write(StreamWrite::Texture(StreamTextureWrite {
                texture: texture.clone(),
                levels,
                layouts,
                bytes,
                copy,
                _allocation: allocation,
                _staging: staging,
            })),
        )
    }

    fn stage_stream_write(&mut self, pending: StreamWrite) -> Arc<StreamUpload> {
        let write = Arc::new(StreamUpload {
            armed: AtomicBool::new(false),
            consumed: AtomicBool::new(false),
            pending: Mutex::new(Some(pending)),
        });
        self.stream_uploads.push(Arc::downgrade(&write));
        write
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
        self.push_texture_layer(texture, region, 0, bytes_per_row, bytes);
    }

    fn push_texture_layer(
        &mut self,
        texture: &wgpu::Texture,
        region: TextureRegion,
        layer: u32,
        bytes_per_row: u32,
        bytes: Bytes,
    ) {
        self.pending_bytes += bytes.get(&self.arena).len() as u64;
        self.texture_writes.push(TextureWrite {
            texture: texture.clone(),
            region,
            layer,
            bytes_per_row,
            bytes,
        });
    }

    /// Validate and admit the complete collection before staging any layer.
    pub(crate) fn stage_rgba16_layers(
        &mut self,
        layers: Vec<Rgba16Layer<'_>>,
    ) -> Result<(), RenderError> {
        let failure =
            || RenderError::ResourceUnavailable("invalid baked texture layer upload".into());
        let validate = |input: &Rgba16Layer<'_>| {
            let texture = input.texture;
            if input.layer >= texture.depth_or_array_layers()
                || input.mip >= texture.mip_level_count()
                || texture.format() != wgpu::TextureFormat::Rgba16Float
                || texture.dimension() != wgpu::TextureDimension::D2
                || texture.sample_count() != 1
                || !texture.usage().contains(wgpu::TextureUsages::COPY_DST)
            {
                return None;
            }
            let size = texture
                .size()
                .mip_level_size(input.mip, wgpu::TextureDimension::D2);
            let row = size.width.checked_mul(8)?;
            let bytes = usize::try_from(u64::from(row) * u64::from(size.height)).ok()?;
            (input.bytes.len() == bytes).then_some((size, row))
        };
        let mut total = 0_usize;
        let mut dimensions = Vec::with_capacity(layers.len());
        for layer in &layers {
            dimensions.push(validate(layer).ok_or_else(failure)?);
            total = total.checked_add(layer.bytes.len()).ok_or_else(failure)?;
        }
        self.admit_ordinary_write(total)?;
        for (source, (size, pitch)) in layers.into_iter().zip(dimensions) {
            let region = TextureRegion {
                mip_level: source.mip,
                x: 0,
                y: 0,
                width: size.width,
                height: size.height,
            };
            self.push_texture_layer(
                source.texture,
                region,
                source.layer,
                pitch,
                Bytes::Owned(source.bytes),
            );
        }
        Ok(())
    }

    /// Stages a range of a mesh's bytes without copying. A trailing
    /// non-4-byte-aligned remainder (odd 16-bit index counts) is copied
    /// into the arena, zero-padded; the destination buffer must have room
    /// for the padding.
    pub(crate) fn stage_mesh(
        &mut self,
        buffer: &wgpu::Buffer,
        offset: u64,
        mesh: &MeshUpload<'_>,
        part: MeshPart,
        start: usize,
        len: usize,
    ) {
        let aligned = len - len % 4;
        if aligned > 0 {
            if self.admit_ordinary_write(aligned).is_err() {
                return;
            }
            let bytes = match &mesh.cooked {
                Some(cooked) => Bytes::CookedMesh {
                    mesh: Arc::clone(cooked),
                    part,
                    start,
                    len: aligned,
                },
                None => Bytes::Mesh {
                    mesh: Arc::clone(mesh.data),
                    part,
                    start,
                    len: aligned,
                },
            };
            self.push_buffer(buffer, offset, bytes);
        }
        if aligned < len {
            let mut tail = [0u8; 4];
            let rest = part
                .bytes(mesh.data)
                .get(start + aligned..start + len)
                .unwrap_or(&[]);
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
        if len > 0 && self.admit_ordinary_write(len).is_ok() {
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
        if self.admit_ordinary_write(image.pixels.len()).is_err() {
            return;
        }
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
        for staged in self.stream_uploads.iter().filter_map(Weak::upgrade) {
            if let Some(write) = staged.take_armed() {
                match &write {
                    StreamWrite::Buffer(write) => {
                        if let Some(split) = &write.split {
                            let (vertices, indices) = write.bytes.split_at(split.vertex_bytes);
                            queue.write_buffer(&write.buffer, split.vertex_offset, vertices);
                            queue.write_buffer(&write.buffer, split.index_offset, indices);
                            stats.buffer_writes += 2;
                        } else {
                            queue.write_buffer(&write.buffer, 0, &write.bytes);
                            stats.buffer_writes += 1;
                        }
                        stats.bytes += write.bytes.len() as u64;
                    }
                    StreamWrite::Texture(write) => {
                        for (level, (bytes, layout)) in
                            write.levels.iter().zip(&write.layouts).enumerate()
                        {
                            queue.write_texture(
                                wgpu::TexelCopyTextureInfo {
                                    texture: &write.texture,
                                    mip_level: level as u32,
                                    origin: wgpu::Origin3d::ZERO,
                                    aspect: wgpu::TextureAspect::All,
                                },
                                bytes.bytes(),
                                wgpu::TexelCopyBufferLayout {
                                    offset: 0,
                                    bytes_per_row: Some(layout.bytes_per_row),
                                    rows_per_image: None,
                                },
                                wgpu::Extent3d {
                                    width: layout.copy_width,
                                    height: layout.copy_height,
                                    depth_or_array_layers: 1,
                                },
                            );
                        }
                        stats.texture_writes += write.levels.len() as u32;
                        stats.bytes += write.bytes;
                    }
                }
                // A panic may take the write out of the queue without finishing it.
                drop(write);
                staged.consumed.store(true, Ordering::Release);
            }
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
                        z: write.layer,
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
        self.last_flush = stats;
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
        if self.pending_bytes() == 0 {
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
        later
            .stream_uploads
            .retain(|write| write.strong_count() != 0);
        later.stream_uploads.append(&mut self.stream_uploads);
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
        self.stream_uploads.clear();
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
        self.stream_uploads.shrink_to_fit();
        self.texture_writes.shrink_to_fit();
        self.carried.shrink_to_fit();
    }

    /// Returns `true` if nothing is staged.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of staged writes.
    pub fn len(&self) -> usize {
        self.buffer_writes.len()
            + self.texture_writes.len()
            + self
                .stream_uploads
                .iter()
                .filter_map(Weak::upgrade)
                .map(|write| write.write_count())
                .sum::<usize>()
    }

    /// Snapshot used by opt-in frame diagnostics. One visit per streamed write.
    pub(crate) fn pending_totals(&self) -> (u64, usize) {
        self.stream_uploads.iter().filter_map(Weak::upgrade).fold(
            (
                self.pending_bytes,
                self.buffer_writes.len() + self.texture_writes.len(),
            ),
            |(bytes, count), write| {
                let (write_bytes, writes) = write.totals();
                (
                    bytes.saturating_add(write_bytes),
                    count.saturating_add(writes),
                )
            },
        )
    }

    /// Total bytes staged.
    pub fn pending_bytes(&self) -> u64 {
        self.stream_uploads
            .iter()
            .filter_map(Weak::upgrade)
            .fold(self.pending_bytes, |sum, write| {
                sum.saturating_add(write.len())
            })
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

impl Batch {
    pub(crate) fn inventory(&self, collector: &mut crate::renderer::budget::Collector) {
        let inner = self.lock();
        for source in &inner.sources {
            match source {
                Source::Mesh { data, .. } => collector.mesh(data),
                Source::Other(OtherSource::Texture { levels, .. }) => collector.levels(levels),
                Source::Other(OtherSource::CookedMesh(_)) => {}
            }
        }
    }
}

impl UploadQueue {
    pub(crate) fn inventory(&self, collector: &mut crate::renderer::budget::Collector) {
        let mut capacity = self.arena.capacity() as u64;
        let writes = self
            .buffer_writes
            .iter()
            .map(|write| &write.bytes)
            .chain(self.texture_writes.iter().map(|write| &write.bytes));
        for bytes in writes {
            match bytes {
                Bytes::Mesh { mesh, .. } => collector.mesh(mesh),
                Bytes::Level { levels, .. } => collector.levels(levels),
                Bytes::Shared { data, .. } => collector.shared_bytes(data),
                Bytes::Owned(data) => capacity = capacity.saturating_add(data.capacity() as u64),
                Bytes::Arena { .. } | Bytes::CookedMesh { .. } => {}
            }
        }
        collector.vec(&self.buffer_writes);
        collector.vec(&self.texture_writes);
        collector.vec(&self.stream_uploads);
        collector.vec(&self.carried);
        for batch in self.batch.iter().chain(&self.carried) {
            batch.inventory(collector);
        }
        collector.upload_stats(crate::UploadInventory {
            owned_capacity_bytes: capacity,
            pending_ordinary_bytes: self.pending_bytes,
            pending_streamed_bytes: self.pending_bytes().saturating_sub(self.pending_bytes),
            last_flush: self.last_flush,
        });
    }
}

struct OrdinaryAdmission {
    cap: u64,
    admitted: u64,
    first_failure: Option<crate::BudgetViolation>,
}

impl UploadQueue {
    pub(crate) fn begin_ordinary_admission(&mut self, cap: Option<u64>) {
        self.admission = cap.map(|cap| OrdinaryAdmission {
            cap,
            admitted: 0,
            first_failure: None,
        });
    }

    pub(crate) fn end_ordinary_admission(&mut self) -> Option<crate::BudgetViolation> {
        self.admission
            .take()
            .and_then(|admission| admission.first_failure)
    }

    pub(crate) fn can_admit_ordinary(&self, bytes: u64) -> bool {
        self.admission.as_ref().is_none_or(|admission| {
            admission.first_failure.is_none()
                && admission
                    .admitted
                    .checked_add(bytes)
                    .is_some_and(|total| total <= admission.cap)
        })
    }

    fn admit_ordinary_write(&mut self, bytes: usize) -> Result<(), RenderError> {
        let Some(admission) = &mut self.admission else {
            return Ok(());
        };
        if let Some(failure) = admission.first_failure {
            return Err(failure.error());
        }
        let required = admission.admitted.checked_add(bytes as u64);
        match required {
            Some(bytes) if bytes <= admission.cap => {
                admission.admitted = bytes;
                Ok(())
            }
            _ => {
                let failure = crate::BudgetViolation {
                    limit: crate::BudgetLimit::OrdinaryUpload,
                    cap: Some(admission.cap),
                    required,
                    operation: "staging ordinary frame writes",
                };
                admission.first_failure = Some(failure);
                Err(failure.error())
            }
        }
    }

    pub(crate) fn arena_capacity(&self) -> u64 {
        self.arena.capacity() as u64
    }

    pub(crate) fn trim_idle_arena(&mut self, cap: u64) -> u64 {
        let before = self.arena_capacity();
        if self.arena.is_empty() && before > cap {
            self.arena = Vec::new();
            return before;
        }
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streaming::{Budget, Cost};

    fn extent(width: u32, height: u32) -> wgpu::Extent3d {
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        }
    }

    fn texture_allocation(mips: u32, gpu_bytes: u64) -> ResourceDescriptor {
        ResourceDescriptor {
            shape: ResourceShape::Texture {
                mips,
                layers: 1,
                aspects: AspectMask::COLOR,
            },
            gpu_bytes,
            usages: Usage::COPY_DST | Usage::SAMPLED,
        }
    }

    #[test]
    fn astc_chain_rounds_copy_extents_without_rounding_logical_mips() {
        let layouts = stream_texture_layouts(
            extent(30, 18),
            5,
            TextureFormat::Astc6x6UnormSrgb.wgpu_format().unwrap(),
            texture_allocation(5, 400),
            0,
            [240, 96, 32, 16, 16].into_iter(),
        )
        .unwrap();
        let copies: Vec<_> = layouts
            .iter()
            .map(|l| {
                (
                    [l.width, l.height],
                    [l.copy_width, l.copy_height],
                    l.bytes_per_row,
                    l.bytes,
                )
            })
            .collect();
        assert_eq!(
            copies,
            [
                ([30, 18], [30, 18], 80, 240),
                ([15, 9], [18, 12], 48, 96),
                ([7, 4], [12, 6], 32, 32),
                ([3, 2], [6, 6], 16, 16),
                ([1, 1], [6, 6], 16, 16),
            ]
        );
    }

    #[test]
    fn bc4_rg8_and_r32_use_their_exact_native_storage() {
        let bc4 = stream_texture_layouts(
            extent(12, 8),
            4,
            wgpu::TextureFormat::Bc4RUnorm,
            texture_allocation(4, 80),
            0,
            [48, 16, 8, 8].into_iter(),
        )
        .unwrap();
        assert_eq!(bc4[1].bytes_per_row, 16);
        assert_eq!((bc4[2].copy_width, bc4[2].copy_height), (4, 4));
        for (format, bytes_per_texel) in [
            (wgpu::TextureFormat::Rg8Unorm, 2),
            (wgpu::TextureFormat::R32Float, 4),
        ] {
            let layouts = stream_texture_layouts(
                extent(3, 5),
                3,
                format,
                texture_allocation(3, 18 * bytes_per_texel as u64),
                0,
                [15, 2, 1]
                    .into_iter()
                    .map(|texels| texels * bytes_per_texel),
            )
            .unwrap();
            assert_eq!(layouts[0].bytes_per_row, 3 * bytes_per_texel as u32);
            assert_eq!((layouts[0].copy_width, layouts[0].copy_height), (3, 5));
            assert_eq!((layouts[1].copy_width, layouts[1].copy_height), (1, 2));
            assert_eq!(layouts[2].bytes, bytes_per_texel as u64);
        }
    }

    #[test]
    fn texture_plan_rejects_invalid_or_incomplete_chains() {
        let format = TextureFormat::Astc6x6Unorm.wgpu_format().unwrap();
        let allocation = texture_allocation(5, 400);
        let plan = |size, mips, format, lengths: &[usize]| {
            stream_texture_layouts(size, mips, format, allocation, 0, lengths.iter().copied())
        };
        for result in [
            plan(extent(15, 9), 5, format, &[240, 96, 32, 16, 16]),
            plan(extent(30, 0), 5, format, &[240, 96, 32, 16, 16]),
            plan(extent(30, 18), 5, format, &[240, 96, 32, 16, 15]),
            plan(extent(30, 18), 5, format, &[240, 96, 32, 16]),
            plan(extent(30, 18), 4, format, &[240, 96, 32, 16]),
            plan(extent(30, 18), 5, format, &[240, 96, 32, 16, 16, 16]),
            plan(
                extent(30, 18),
                5,
                wgpu::TextureFormat::Depth32Float,
                &[240, 96, 32, 16, 16],
            ),
        ] {
            assert!(matches!(result, Err(SessionError::InvalidResource)));
        }
    }

    #[test]
    fn texture_plan_requires_the_exact_resident_descriptor() {
        let allocation = texture_allocation(3, 36);
        for invalid in [
            ResourceDescriptor::buffer(36, Usage::COPY_DST),
            texture_allocation(2, 36),
            texture_allocation(3, 35),
            ResourceDescriptor {
                usages: Usage::COPY_DST,
                ..allocation
            },
            ResourceDescriptor {
                shape: ResourceShape::Texture {
                    mips: 3,
                    layers: 1,
                    aspects: AspectMask::DEPTH,
                },
                ..allocation
            },
            ResourceDescriptor {
                shape: ResourceShape::Texture {
                    mips: 3,
                    layers: 2,
                    aspects: AspectMask::COLOR,
                },
                ..allocation
            },
        ] {
            assert!(matches!(
                stream_texture_layouts(
                    extent(3, 5),
                    3,
                    wgpu::TextureFormat::Rg8Unorm,
                    invalid,
                    0,
                    [30, 4, 2].into_iter(),
                ),
                Err(SessionError::InvalidResource)
            ));
        }
    }

    #[test]
    fn texture_plan_refuses_copy_pitch_overflow() {
        assert!(matches!(
            stream_texture_layouts(
                extent(u32::MAX, 1),
                32,
                wgpu::TextureFormat::R32Float,
                texture_allocation(32, u64::MAX),
                0,
                [0; 32].into_iter(),
            ),
            Err(SessionError::TooLarge)
        ));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn texture_plan_refuses_total_byte_overflow() {
        let lengths = (0..32).map(|level| {
            let side = (u32::MAX >> level) as usize;
            side * side
        });
        assert!(matches!(
            stream_texture_layouts(
                extent(u32::MAX, u32::MAX),
                32,
                wgpu::TextureFormat::R8Unorm,
                texture_allocation(32, u64::MAX),
                0,
                lengths,
            ),
            Err(SessionError::TooLarge)
        ));
    }

    fn mip_budget(bytes: u64) -> Budget {
        Budget::new(Cost {
            cpu: bytes,
            ..Cost::default()
        })
    }

    #[test]
    fn mip_payloads_reject_empty_or_undercharged_bytes() {
        for (bytes, global, retained) in [(&[][..], 4, 4), (&[1; 5], 4, 5), (&[1; 5], 5, 4)] {
            let global = mip_budget(global);
            let retained = mip_budget(retained);
            assert!(matches!(
                MipBytes::copy_from_retained(
                    bytes,
                    global.reserve(global.cap()).unwrap(),
                    retained.reserve(retained.cap()).unwrap(),
                ),
                Err(SessionError::InvalidResource)
            ));
            assert_eq!(global.used(), Cost::default());
            assert_eq!(retained.used(), Cost::default());
        }
    }

    #[test]
    fn mip_payload_clones_keep_both_cpu_charges_until_final_drop() {
        let global = mip_budget(6);
        let retained = mip_budget(6);
        let cost = Cost {
            cpu: 4,
            ..Cost::default()
        };
        let mut reserved_global = global.reserve(global.cap()).unwrap();
        let mut reserved_retained = retained.reserve(retained.cap()).unwrap();
        let first = MipBytes::copy_from_retained(
            &[1, 2, 3, 4],
            reserved_global.split(cost).unwrap(),
            reserved_retained.split(cost).unwrap(),
        )
        .unwrap();
        let second =
            MipBytes::copy_from_retained(&[5, 6], reserved_global, reserved_retained).unwrap();
        let reused = Arc::clone(&second);
        assert!(Arc::ptr_eq(&second, &reused));
        assert_eq!(first.bytes(), &[1, 2, 3, 4]);
        for budget in [&global, &retained] {
            assert_eq!(budget.used().cpu, 6);
        }
        drop(second);
        assert_eq!(reused.bytes(), &[5, 6]);
        for budget in [&global, &retained] {
            assert_eq!(budget.used().cpu, 6);
        }
        drop(first);
        for budget in [&global, &retained] {
            assert_eq!(budget.used().cpu, 2);
        }
        drop(reused);
        for budget in [&global, &retained] {
            assert_eq!(budget.used(), Cost::default());
        }
    }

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
        let source = MeshUpload::new(&data, None).released(MeshRelease {
            scene: 1,
            index: 0,
            generation: 1,
            revision: 1,
            vertex_revision: 1,
        });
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
