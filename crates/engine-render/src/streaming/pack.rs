use std::fmt;
use std::io;
use std::mem::size_of;
use std::ops::Range;
use std::sync::Arc;

use super::source::FileSourceChanged;
use super::{Key, Source, SourceId};

mod format;
mod validate;
mod writer;

use format::{ENTRY_BYTES, HEADER_BYTES, Header, crc32};
pub use writer::{PackPayload, PackWriter, PageSpec, write_pack_atomic};

/// Limits on the directory, individual pages, and dependency traversal.
///
/// Set limits for the workload before opening a source. Calculating
/// [`Self::open_peak_bytes`] allows a caller to reserve CPU memory in advance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PackLimits {
    /// Maximum serialized directory size, including dependency indexes.
    pub max_directory_bytes: u64,
    /// Maximum number of directory entries.
    pub max_entries: u32,
    /// Maximum total number of explicit dependency indexes.
    pub max_dependencies: u32,
    /// Maximum stored or delivered byte length of an individual page.
    pub max_page_bytes: u64,
    /// Maximum sum of delivered bytes over all pages in the directory.
    pub max_decoded_bytes: u64,
    /// Maximum number of pages in a parent/dependency chain, including its root.
    pub max_dependency_depth: u32,
}

impl Default for PackLimits {
    fn default() -> Self {
        Self {
            max_directory_bytes: 8 * 1024 * 1024,
            max_entries: 65_536,
            max_dependencies: 262_144,
            max_page_bytes: 64 * 1024 * 1024,
            max_decoded_bytes: 16 * 1024 * 1024 * 1024,
            max_dependency_depth: 128,
        }
    }
}

impl PackLimits {
    /// Upper bound on retained metadata and the largest temporary heap
    /// allocation set while opening a pack with these limits.
    ///
    /// Source backing memory is reported separately by [`Source::external_bytes`].
    pub fn open_peak_bytes(&self) -> Result<u64, PackError> {
        let entries = self.max_entries as u64;
        let dependencies = self.max_dependencies as u64;
        let directory = format::directory_bytes(self.max_entries, self.max_dependencies)
            .min(self.max_directory_bytes);
        let scratch = validate::peak_bytes(entries, self.max_dependency_depth);
        metadata_size(entries, dependencies)
            .checked_add(directory.max(scratch))
            .ok_or(PackError::Limit("opening memory"))
    }
}

/// Versioned interpretation of a page within its application-defined kind.
///
/// Pack v1 transports bytes directly with schema 1 and codec 0. Layout
/// identifiers select structures within a consuming schema. Interpretation
/// such as color, alpha and sampling belongs in the asset's manifest.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PayloadMeta {
    /// Page schema version.
    pub schema: u16,
    /// Codec identifier within the schema (0 is byte-for-byte transport).
    pub codec: u32,
    /// Layout identifier within the schema.
    pub layout: u32,
}

impl PayloadMeta {
    /// Version 1 byte transport with the default layout.
    pub const BYTES: Self = Self {
        schema: 1,
        codec: 0,
        layout: 0,
    };

    fn supported(self, kind: u16) -> bool {
        self.schema == 1
            && self.codec == 0
            && ((kind == 1 && self.layout == 0) || (2..=5).contains(&kind))
    }
}

/// Validated directory record for a single individually readable page.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct Entry {
    /// Address of the page.
    pub key: Key,
    /// Absolute start of the stored bytes.
    pub offset: u64,
    /// Byte length on disk.
    pub stored: u64,
    /// Byte length promised to the consumer.
    pub decoded: u64,
    /// Versioned payload description.
    pub payload: PayloadMeta,
    crc: u32,
    parent: u32,
    dep_first: u32,
    dep_len: u32,
}

impl Entry {
    /// Whether this version can deliver the page's bytes to a typed consumer.
    ///
    /// The consumer still validates the typed layout before publishing it.
    /// Kinds 1 through 5 are bytes, manifest, KTX2 prefix, mip and geometry.
    pub fn is_supported(&self) -> bool {
        self.payload.supported(self.key.kind)
    }

    pub(super) fn verify(&self, bytes: &[u8]) -> Result<(), PackError> {
        if crc32(bytes) != self.crc {
            return Err(PackError::PayloadChecksum(self.key));
        }
        Ok(())
    }
}

/// Failure while opening, building or reading an asset pack.
#[derive(Debug)]
#[non_exhaustive]
pub enum PackError {
    /// Unexpectedly short source read.
    ShortRead(io::Error),
    /// Other source or file operation failed.
    Io(io::Error),
    /// Source identity or length changed after the pack was opened.
    SourceChanged,
    /// Header or index does not conform to the format.
    Invalid(&'static str),
    /// The pack's format version or required flags are unsupported.
    UnsupportedVersion(u16),
    /// The page type or codec is unsupported.
    UnsupportedType(Key),
    /// A configured limit was exceeded or a size cannot be represented.
    Limit(&'static str),
    /// Memory reservation failed.
    Allocation,
    /// Header checksum mismatch.
    HeaderChecksum,
    /// Directory checksum mismatch.
    DirectoryChecksum,
    /// Payload checksum mismatch.
    PayloadChecksum(Key),
    /// The requested key is absent.
    MissingEntry(Key),
    /// The caller supplied the wrong destination length.
    DestinationLength {
        /// Length of the requested page.
        expected: u64,
        /// Length of the supplied destination.
        actual: u64,
    },
}

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShortRead(err) => write!(f, "short pack read: {err}"),
            Self::Io(err) => write!(f, "pack I/O: {err}"),
            Self::SourceChanged => f.write_str("pack source identity or length changed"),
            Self::Invalid(what) => write!(f, "invalid pack {what}"),
            Self::UnsupportedVersion(version) => write!(f, "unsupported pack version {version}"),
            Self::UnsupportedType(key) => write!(f, "unsupported pack page {key:?}"),
            Self::Limit(what) => write!(f, "pack exceeds {what} limit"),
            Self::Allocation => f.write_str("could not reserve pack metadata"),
            Self::HeaderChecksum => f.write_str("pack header checksum mismatch"),
            Self::DirectoryChecksum => f.write_str("pack directory checksum mismatch"),
            Self::PayloadChecksum(key) => write!(f, "pack payload checksum mismatch for {key:?}"),
            Self::MissingEntry(key) => write!(f, "pack page {key:?} is missing"),
            Self::DestinationLength { expected, actual } => {
                write!(
                    f,
                    "pack destination has {actual} bytes, expected {expected}"
                )
            }
        }
    }
}

impl std::error::Error for PackError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ShortRead(err) | Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for PackError {
    fn from(err: io::Error) -> Self {
        if err
            .get_ref()
            .is_some_and(|err| err.is::<FileSourceChanged>())
        {
            Self::SourceChanged
        } else if err.kind() == io::ErrorKind::UnexpectedEof {
            Self::ShortRead(err)
        } else {
            Self::Io(err)
        }
    }
}

/// Index of an immutable random-access asset pack.
///
/// Opening reads only the fixed header and bounded directory. Payloads are
/// checked on demand. Opening and reading can block and belong on a worker
/// or in an offline tool.
pub struct Pack {
    source: Arc<dyn Source>,
    id: SourceId,
    len: u64,
    entries: Vec<Entry>,
    dependencies: Vec<u32>,
}

impl fmt::Debug for Pack {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pack")
            .field("id", &self.id)
            .field("len", &self.len)
            .field("entries", &self.entries.len())
            .field("dependencies", &self.dependencies.len())
            .finish_non_exhaustive()
    }
}

impl Pack {
    /// Validate and index one source revision.
    pub fn open(source: Arc<dyn Source>, limits: PackLimits) -> Result<Self, PackError> {
        let id = source.id();
        let len = source.len();
        let mut raw_header = [0; HEADER_BYTES];
        stable_read(&*source, id, len, 0, &mut raw_header)?;
        let header = Header::parse(raw_header, len, &limits)?;

        let mut directory = allocate(header.directory_bytes)?;
        if !directory.is_empty() {
            stable_read(&*source, id, len, HEADER_BYTES as u64, &mut directory)?;
        }
        if crc32(&directory) != header.directory_crc {
            return Err(PackError::DirectoryChecksum);
        }
        let (raw_entries, raw_dependencies) =
            directory.split_at(header.entries as usize * ENTRY_BYTES);
        let mut entries = reserve(header.entries as usize)?;
        for bytes in raw_entries.as_chunks::<ENTRY_BYTES>().0.iter() {
            entries.push(Entry::parse(bytes)?);
        }
        let mut dependencies = reserve(header.dependencies as usize)?;
        for bytes in raw_dependencies.as_chunks::<4>().0.iter() {
            dependencies.push(format::read_u32(bytes, 0));
        }
        drop(directory);

        validate::index(&entries, &dependencies, &header, &limits)?;
        if source.id() != id || source.len() != len {
            return Err(PackError::SourceChanged);
        }
        Ok(Self {
            source,
            id,
            len,
            entries,
            dependencies,
        })
    }

    /// Versioned identity of the backing source.
    pub fn source_id(&self) -> SourceId {
        self.id
    }

    /// Size of this index and its retained vectors, excluding source backing storage.
    pub fn metadata_bytes(&self) -> u64 {
        metadata_size(
            self.entries.capacity() as u64,
            self.dependencies.capacity() as u64,
        )
    }

    /// Entries ordered by key. Dependency and parent indexes refer to this slice.
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// Find a directory entry without accessing the source.
    pub fn entry(&self, key: Key) -> Option<&Entry> {
        self.entries
            .binary_search_by_key(&key, |entry| entry.key)
            .ok()
            .map(|index| &self.entries[index])
    }

    /// Explicit dependencies, each an index into [`Self::entries`].
    ///
    /// Returns `None` for an absent key.
    pub fn dependencies(&self, key: Key) -> Option<&[u32]> {
        self.entry(key)
            .map(|entry| entry.dependencies(&self.dependencies))
    }

    /// Index of the optional parent in [`Self::entries`].
    pub fn parent(&self, key: Key) -> Option<u32> {
        self.entry(key).and_then(Entry::parent)
    }

    /// Read one supported page into an exactly sized destination and verify
    /// its checksum. On error the destination must be discarded.
    pub fn read_into(&self, key: Key, dst: &mut [u8]) -> Result<(), PackError> {
        let entry = self.entry(key).ok_or(PackError::MissingEntry(key))?;
        if !entry.is_supported() {
            return Err(PackError::UnsupportedType(key));
        }
        let actual = dst.len() as u64;
        if actual != entry.stored {
            return Err(PackError::DestinationLength {
                expected: entry.stored,
                actual,
            });
        }
        self.read_range(entry.offset, dst)?;
        entry.verify(dst)
    }

    pub(super) fn supports_read_ahead(&self) -> bool {
        self.source.supports_read_ahead()
    }

    pub(super) fn validate_read_ahead(&self) -> Result<(), PackError> {
        if self.source.id() != self.id || self.source.len() != self.len {
            return Err(PackError::SourceChanged);
        }
        self.source.validate_read_ahead()?;
        if self.source.id() != self.id || self.source.len() != self.len {
            return Err(PackError::SourceChanged);
        }
        Ok(())
    }

    pub(super) fn read_ahead_range(
        &self,
        first: Entry,
        last_part: u32,
        max_bytes: u64,
    ) -> Option<Range<u64>> {
        use super::geometry::PAGE_PAYLOAD;
        use super::manifest::GEOMETRY_KIND;
        use super::scheduler::GEOMETRY_READ_AHEAD_PAGES;

        if first.key.kind != GEOMETRY_KIND || first.payload != PAGE_PAYLOAD {
            return None;
        }
        let start = self
            .entries
            .binary_search_by_key(&first.key, |row| row.key)
            .ok()?;
        let mut end = first.offset.checked_add(first.stored)?;
        for (distance, next) in self.entries[start + 1..]
            .iter()
            .take(GEOMETRY_READ_AHEAD_PAGES - 1)
            .enumerate()
        {
            let part = first.key.part.checked_add(distance as u32 + 1)?;
            if part > last_part
                || next.key != (Key { part, ..first.key })
                || next.payload != first.payload
                || next.offset.checked_sub(end).is_none_or(|gap| gap > 15)
            {
                break;
            }
            let next_end = next.offset.checked_add(next.stored)?;
            if next_end - first.offset > max_bytes {
                break;
            }
            end = next_end;
        }
        (end - first.offset > first.stored).then_some(first.offset..end)
    }

    pub(super) fn read_range(&self, offset: u64, dst: &mut [u8]) -> Result<(), PackError> {
        stable_read(&*self.source, self.id, self.len, offset, dst)
    }
}

fn stable_read(
    source: &dyn Source,
    id: SourceId,
    len: u64,
    offset: u64,
    dst: &mut [u8],
) -> Result<(), PackError> {
    if source.id() != id || source.len() != len {
        return Err(PackError::SourceChanged);
    }
    if offset
        .checked_add(dst.len() as u64)
        .is_none_or(|end| end > len)
    {
        return Err(PackError::ShortRead(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "read outside source",
        )));
    }
    let result = source.read_exact_at(offset, dst);
    if source.id() != id || source.len() != len {
        return Err(PackError::SourceChanged);
    }
    result.map_err(PackError::from)
}

fn metadata_size(entries: u64, dependencies: u64) -> u64 {
    size_of::<Pack>() as u64 + entries * size_of::<Entry>() as u64 + dependencies * 4
}

fn reserve<T>(count: usize) -> Result<Vec<T>, PackError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| PackError::Allocation)?;
    Ok(values)
}

fn allocate(bytes: u64) -> Result<Vec<u8>, PackError> {
    let count = usize::try_from(bytes).map_err(|_| PackError::Limit("addressable directory"))?;
    let mut data = reserve(count)?;
    data.resize(count, 0);
    Ok(data)
}
