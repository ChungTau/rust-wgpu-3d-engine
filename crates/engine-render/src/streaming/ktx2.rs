//! Native 2D KTX2 containers for texture streaming.
//!
//! A packed variant stores one KTX2 blob with separate R6 directory entries
//! for the prefix and each mip. A runtime consumer checks the directory and
//! prefix before scheduling mip reads. The offline writer also checks the
//! complete file layout, including padding between levels.

use std::ops::Range;

use super::codec::{BlockLayout, EncodingError, TextureFormat};
use super::{Key, PackError};

mod dfd;
mod layout;
mod pack_pages;
mod reader;
mod writer;

pub use pack_pages::{KTX2_MIP_KIND, KTX2_PREFIX_KIND, PackedTexture, TextureVariantKey};
pub use writer::write;

const MAGIC: &[u8; 12] = b"\xABKTX 20\xBB\r\n\x1A\n";
/// Bytes in a fixed KTX2 header including its identifier.
pub const HEADER_BYTES: usize = 80;
/// Bytes in one KTX2 level index entry.
pub const LEVEL_INDEX_BYTES: usize = 24;

/// Admission limits for cooked containers and offline staging files.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Limits {
    /// Largest logical dimension in texels.
    pub max_dimension: u32,
    /// Largest admitted mip count, additionally limited by the dimensions.
    pub max_levels: u32,
    /// Largest prefix, including the level index, metadata and initial padding.
    pub max_prefix_bytes: u64,
    /// Largest individually readable level.
    pub max_level_bytes: u64,
    /// Largest complete container including padding.
    pub max_blob_bytes: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_dimension: 16_384,
            max_levels: 32,
            max_prefix_bytes: 64 * 1024,
            max_level_bytes: 64 * 1024 * 1024,
            max_blob_bytes: 512 * 1024 * 1024,
        }
    }
}

/// Failure to validate a KTX2 candidate or transport page.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// Malformed or inconsistent native layout.
    Invalid(&'static str),
    /// Valid only in an unsupported texture or metadata profile.
    Unsupported(&'static str),
    /// Vulkan format is outside the admitted profile.
    UnsupportedFormat(u32),
    /// An admission limit or representable length was exceeded.
    Limit(&'static str),
    /// Unable to reserve storage within the checked limits.
    Allocation,
    /// Asset manifest's versioned texture identity could not be admitted.
    Encoding(EncodingError),
    /// R6 page is missing or disagrees with the KTX2 range and transport.
    Directory(Key),
    /// R6 pack failed to authenticate or deliver a page.
    Pack(PackError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(field) => write!(f, "invalid KTX2 {field}"),
            Self::Unsupported(field) => write!(f, "unsupported KTX2 {field}"),
            Self::UnsupportedFormat(format) => write!(f, "unsupported KTX2 Vulkan format {format}"),
            Self::Limit(field) => write!(f, "KTX2 exceeds {field} limit"),
            Self::Allocation => f.write_str("could not reserve KTX2 storage"),
            Self::Encoding(error) => error.fmt(f),
            Self::Directory(key) => write!(f, "KTX2 range disagrees with pack page {key:?}"),
            Self::Pack(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Encoding(error) => Some(error),
            Self::Pack(error) => Some(error),
            _ => None,
        }
    }
}

impl From<PackError> for Error {
    fn from(error: PackError) -> Self {
        Self::Pack(error)
    }
}

impl From<EncodingError> for Error {
    fn from(error: EncodingError) -> Self {
        Self::Encoding(error)
    }
}

/// A validated level's logical geometry, copy layout and blob-relative position.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct Level {
    /// Byte offset of the first block relative to the blob start.
    pub offset: u64,
    /// Tightly packed block geometry, stride and byte length.
    pub layout: BlockLayout,
}

impl Level {
    /// Exact range of block bytes, excluding level alignment padding.
    pub fn range(&self) -> Range<u64> {
        self.offset..self.offset + self.layout.bytes
    }
}

/// Checked prefix and immutable level index, independent of the payload bytes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Metadata {
    format: TextureFormat,
    width: u32,
    height: u32,
    prefix_len: u64,
    blob_len: u64,
    levels: Vec<Level>,
}

impl Metadata {
    /// Parse the exact prefix of a complete native chain.
    ///
    /// The prefix includes the initial padding and ends immediately before
    /// the first on-disk block. `blob_len` is the exact immutable blob length
    /// from the outer file or manifest. No image data is accessed. Offline,
    /// use [File::parse] to also verify the bytes of inter-level padding.
    pub fn parse_prefix(prefix: &[u8], blob_len: u64, limits: Limits) -> Result<Self, Error> {
        let (header, metadata) =
            reader::parse_index(prefix, blob_len, limits, reader::Mode::Chain)?;
        if prefix.len() as u64 != metadata.prefix_len {
            return Err(Error::Invalid("prefix length"));
        }
        reader::check_prefix(prefix, &header, &metadata)?;
        Ok(metadata)
    }

    /// Compute the exact prefix range from just the fixed header and level index.
    ///
    /// Read the fixed 80 bytes first, then use [Self::index_end] to size the
    /// index read. This checks all level ranges without touching the DFD,
    /// key/value data or any mip; admit the finished prefix with [Self::parse_prefix].
    pub fn prefix_len_from_index(
        header_and_index: &[u8],
        blob_len: u64,
        limits: Limits,
    ) -> Result<u64, Error> {
        let (_, metadata) =
            reader::parse_index(header_and_index, blob_len, limits, reader::Mode::Chain)?;
        Ok(metadata.prefix_len)
    }

    /// End offset of the level index based on a complete native chain header.
    pub fn index_end(fixed_header: &[u8], blob_len: u64, limits: Limits) -> Result<usize, Error> {
        let header = reader::Header::parse(fixed_header, blob_len, limits, reader::Mode::Chain)?;
        Ok(header.index_end())
    }

    /// Exact Vulkan format and native wgpu mapping.
    pub fn format(&self) -> TextureFormat {
        self.format
    }

    /// Logical dimensions of level 0.
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Indexed levels from largest to smallest, independent of disk order.
    pub fn levels(&self) -> &[Level] {
        &self.levels
    }

    /// Prefix size, excluding the first on-disk mip.
    pub fn prefix_len(&self) -> u64 {
        self.prefix_len
    }

    /// Exact enclosing blob length, including metadata and alignment padding.
    pub fn blob_len(&self) -> u64 {
        self.blob_len
    }

    /// Whether this level can become the top level of a wgpu allocation.
    ///
    /// Device features and device size limits are independent checks.
    pub fn can_be_gpu_base(&self, level: usize) -> bool {
        self.levels.get(level).is_some_and(|level| {
            self.format
                .can_be_gpu_base(level.layout.width, level.layout.height)
        })
    }

    fn is_complete(&self) -> bool {
        self.levels.len() == layout::mip_count(self.width, self.height) as usize
    }
}

/// A checked file borrowed from the caller. No pixels or blocks are copied.
#[derive(Debug)]
pub struct File<'a> {
    bytes: &'a [u8],
    metadata: Metadata,
}

impl<'a> File<'a> {
    /// Parse a complete native mip chain terminating in exactly one 1×1 level.
    pub fn parse(bytes: &'a [u8], limits: Limits) -> Result<Self, Error> {
        Self::parse_with_mode(bytes, limits, reader::Mode::Chain)
    }

    /// Parse exactly one level with explicit dimensions.
    ///
    /// This permits partial blocks and the converter's offline-only
    /// diagnostic formats. A large single-level stage is not a cooked chain.
    pub fn parse_single_level(bytes: &'a [u8], limits: Limits) -> Result<Self, Error> {
        Self::parse_with_mode(bytes, limits, reader::Mode::Single)
    }

    fn parse_with_mode(bytes: &'a [u8], limits: Limits, mode: reader::Mode) -> Result<Self, Error> {
        let (header, metadata) = reader::parse_index(bytes, bytes.len() as u64, limits, mode)?;
        reader::check_prefix(bytes, &header, &metadata)?;
        reader::check_mip_padding(bytes, &metadata)?;
        Ok(Self { bytes, metadata })
    }

    /// Checked metadata and exact level index.
    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// The original complete KTX2 blob.
    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Borrow the tightly packed blocks for the given mip, excluding alignment padding.
    pub fn level_bytes(&self, level: usize) -> Option<&'a [u8]> {
        self.metadata.levels.get(level).map(|level| {
            let range = level.range();
            &self.bytes[range.start as usize..range.end as usize]
        })
    }
}
