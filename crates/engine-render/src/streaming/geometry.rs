//! Lossless, independently readable pages for immutable triangle-list geometry.

use std::ops::Range;

use engine_core::Aabb;
use engine_core::math::Vec3;

use super::manifest::wire::{Reader, Writer};
use super::manifest::{self, AssetKey, Error, GEOMETRY_KIND};
use super::{Entry, Key, PageLease, PayloadMeta, ResourceKey};
use crate::scene::MeshInfo;

mod compile;
mod index;
mod page;
mod proof;
mod runtime;
mod selection;
mod stats;

#[cfg(test)]
mod proof_tests;

pub use compile::{
    AuthoredLevel, CityGroup, CityInstall, CityOptions, CityPlacement, CityPlan, CompiledGeometry,
    GeometryCompiler, InferredLevels, MeshSplits,
};
pub use index::GeometryIndex;
pub use page::GeometryPage;
pub(crate) use proof::GeometryWitness;
pub(crate) use runtime::{
    CutPage, GeometryRuntime, PageId, PageRange, ReceiptFallback, ResidentCut,
};
pub(crate) use selection::GeometrySample;
pub use stats::{
    GeometryFailure, GeometryInfo, GeometrySchedulingStatus, GeometryState, GeometryStats,
};

/// Directory payload of the independent geometry index at part zero.
pub const INDEX_PAYLOAD: PayloadMeta = PayloadMeta {
    layout: 2,
    ..PayloadMeta::BYTES
};

/// Directory payload of each independently readable geometry page.
pub const PAGE_PAYLOAD: PayloadMeta = PayloadMeta {
    layout: 3,
    ..PayloadMeta::BYTES
};

/// Independent bounds for paged geometry. The smallest applicable limit wins.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct GeometryLimits {
    /// Shared manifest limits for layouts, labels, placements and page size.
    pub manifest: manifest::Limits,
    /// Maximum stored index length.
    pub max_index_bytes: u64,
    /// Maximum stored content part length.
    pub max_page_bytes: u64,
    /// Maximum content parts per asset.
    pub max_pages: u32,
    /// Maximum nodes per asset.
    pub max_nodes: u32,
    /// Maximum meshlets per asset.
    pub max_meshlets: u32,
    /// Maximum hierarchy depth, counting roots as depth one.
    pub max_depth: u32,
    /// Maximum retained proof and validation scratch for one authored sibling group.
    pub max_sibling_bytes: u64,
    /// Maximum working and retained bytes of the offline compiler.
    pub max_compile_bytes: u64,
}

impl Default for GeometryLimits {
    fn default() -> Self {
        Self {
            manifest: manifest::Limits::default(),
            max_index_bytes: 1024 * 1024,
            max_page_bytes: 256 * 1024,
            max_pages: 4096,
            max_nodes: 16_384,
            max_meshlets: 262_144,
            max_depth: 12,
            max_sibling_bytes: 4 * 1024 * 1024,
            max_compile_bytes: 256 * 1024 * 1024,
        }
    }
}

impl GeometryLimits {
    fn index_bytes(self) -> u64 {
        self.max_index_bytes.min(self.manifest.max_geometry_bytes)
    }

    fn page_bytes(self) -> u64 {
        self.max_page_bytes.min(self.manifest.max_geometry_bytes)
    }
}

/// Metadata of one shared source mesh at maximum detail.
#[derive(Clone, Debug, PartialEq)]
pub struct GeometryMesh {
    /// Source layout and logical counts, with conservative mesh-wide bounds.
    pub info: MeshInfo,
    /// Minimum triangle UV0 span on each axis.
    pub uv_span: Option<[f32; 2]>,
}

/// A complete patch and its contiguous children and content parts.
#[derive(Clone, Debug, PartialEq)]
pub struct GeometryNode {
    /// Shared mesh index.
    pub mesh: u32,
    /// Conservative object-space bounds for the patch and all descendants.
    pub bounds: Aabb,
    /// Conservative object-space error bound.
    pub error: f32,
    /// Half-open zero-based child node range. Leaves use an empty range at zero.
    pub children: Range<u32>,
    /// Half-open one-based part range.
    pub parts: Range<u32>,
}

/// Sizes and identity needed to request and stage one immutable geometry page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeometryPart {
    /// Versioned source and content address.
    pub key: ResourceKey,
    /// Owning node.
    pub node: u32,
    /// Exact stored length.
    pub stored: u64,
    /// Bytes required to decode the already leased part.
    pub capture_bytes: u64,
    /// Size of the canonical vertex slab at the start of the upload.
    pub vertex_bytes: u64,
    /// Number of consecutive u32 elements in the index slab.
    pub index_count: u32,
    /// Number of meshlets in this part.
    pub meshlets: u32,
}

/// A consecutive subrange of the vertex and index slabs in one geometry page.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Meshlet {
    /// Tight object-space bounds of referenced vertices.
    pub bounds: Aabb,
    /// Minimum UV0 span of the meshlet's triangles on each axis.
    pub uv_span: Option<[f32; 2]>,
    /// Offset in vertex records from the beginning of the page.
    pub first_vertex: u32,
    /// Number of consecutive records owned by this meshlet.
    pub vertex_count: u32,
    /// Offset in u32 elements from the beginning of the index slab.
    pub first_index: u32,
    /// Number of consecutive indices, all local to this meshlet's vertex subrange.
    pub index_count: u32,
}

pub(crate) const MAX_GEOMETRY_BATCH: usize = 4;
pub(crate) const MAX_DENSE_GEOMETRY_UPLOADS: usize = 8;

const MAX_VERTICES: u32 = 64;
const MAX_INDICES: u32 = 126 * 3;
const IDENTITY_BYTES: usize = 32;

fn key(asset: AssetKey, part: u32) -> Key {
    asset.page_key(GEOMETRY_KIND, part)
}

fn check_entry(
    entry: &Entry,
    key: Key,
    payload: PayloadMeta,
    bytes: u64,
    min: u64,
    max: u64,
) -> Result<(), Error> {
    if bytes > max || entry.stored > max {
        return Err(Error::Limit("geometry page bytes"));
    }
    if entry.key != key
        || entry.payload != payload
        || entry.stored != bytes
        || entry.decoded != bytes
        || bytes < min
        || entry.offset.checked_add(bytes).is_none()
    {
        return Err(Error::Directory(key));
    }
    Ok(())
}

fn check_lease(
    address: ResourceKey,
    lease: &PageLease,
    lookup: &mut impl FnMut(ResourceKey) -> Option<Entry>,
) -> Result<Entry, Error> {
    if lease.key() != address
        || lookup(address) != Some(lease.entry())
        || lease.bytes().len() as u64 != lease.entry().stored
    {
        return Err(Error::Directory(address.key));
    }
    Ok(lease.entry())
}

fn standalone(pack: &super::Pack, key: Key) -> Result<Entry, Error> {
    if pack.parent(key).is_some() || pack.dependencies(key) != Some(&[]) {
        return Err(Error::Directory(key));
    }
    pack.entry(key).copied().ok_or(Error::Directory(key))
}

fn read_identity(reader: &mut Reader<'_>, magic: &[u8; 8], key: Key) -> Result<u32, Error> {
    if reader.take(8)? != magic {
        return Err(Error::Invalid("geometry signature"));
    }
    if (reader.u64()?, reader.u64()?, reader.u32()?) != (key.asset, key.revision, key.part) {
        return Err(Error::Directory(key));
    }
    let flags = reader.u32()?;
    if flags & !proof::AUTHORED_FLAG != 0 {
        return Err(Error::Invalid("reserved geometry flags"));
    }
    Ok(flags)
}

fn write_identity(writer: &mut Writer, magic: &[u8; 8], key: Key, flags: u32) -> Result<(), Error> {
    writer.put(magic)?;
    writer.u64(key.asset)?;
    writer.u64(key.revision)?;
    writer.u32(key.part)?;
    writer.u32(flags)
}

fn valid_bounds(bounds: Aabb) -> bool {
    bounds.min.is_finite()
        && bounds.max.is_finite()
        && !bounds.is_empty()
        && bounds.size().is_finite()
        && bounds.center().is_finite()
}

fn contains(parent: Aabb, child: Aabb) -> bool {
    parent.contains_point(child.min) && parent.contains_point(child.max)
}

fn read_bounds(reader: &mut Reader<'_>) -> Result<Aabb, Error> {
    let bounds = Aabb::new(
        Vec3::from_array(reader.floats()?),
        Vec3::from_array(reader.floats()?),
    );
    if !valid_bounds(bounds) {
        return Err(Error::Invalid("geometry bounds"));
    }
    Ok(bounds)
}

fn write_bounds(writer: &mut Writer, bounds: Aabb) -> Result<(), Error> {
    writer.floats(bounds.min.to_array())?;
    writer.floats(bounds.max.to_array())
}

fn read_span(reader: &mut Reader<'_>) -> Result<Option<[f32; 2]>, Error> {
    let present = reader.u32()?;
    let span = reader.floats()?;
    match present {
        0 if span.map(f32::to_bits) == [0, 0] => Ok(None),
        1 if span.iter().all(|value| value.is_finite() && *value >= 0.0) => Ok(Some(span)),
        _ => Err(Error::Invalid("geometry UV span")),
    }
}

fn write_span(writer: &mut Writer, span: Option<[f32; 2]>) -> Result<(), Error> {
    writer.u32(u32::from(span.is_some()))?;
    writer.floats(span.unwrap_or([0.0; 2]))
}

fn read_range(reader: &mut Reader<'_>) -> Result<Range<u32>, Error> {
    Ok(reader.u32()?..reader.u32()?)
}

fn write_range(writer: &mut Writer, range: &Range<u32>) -> Result<(), Error> {
    writer.u32(range.start)?;
    writer.u32(range.end)
}

fn bytes_for<T>(count: usize) -> Result<u64, Error> {
    (count as u64)
        .checked_mul(size_of::<T>() as u64)
        .ok_or(Error::Limit("geometry memory"))
}

fn sum_bytes(lengths: impl IntoIterator<Item = u64>) -> Result<u64, Error> {
    lengths.into_iter().try_fold(0, |total: u64, length| {
        total
            .checked_add(length)
            .ok_or(Error::Limit("geometry memory"))
    })
}

fn addressable(bytes: u64) -> Result<usize, Error> {
    usize::try_from(bytes).map_err(|_| Error::Limit("addressable geometry bytes"))
}
