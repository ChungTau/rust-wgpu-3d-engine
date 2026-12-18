use super::layout::allocate;
use super::{Error, File, Limits, Metadata};
use crate::streaming::codec::{NativeEncoding, TextureEncoding};
use crate::streaming::{Entry, Key, Pack, PageLease, PageSpec, PayloadMeta, ResourceKey, SourceId};

/// R6 page kind for a native KTX2 prefix.
pub const KTX2_PREFIX_KIND: u16 = 3;
/// R6 page kind for one native KTX2 mip.
pub const KTX2_MIP_KIND: u16 = 4;

/// Identifies one cooked texture variant within an R6 source revision.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct TextureVariantKey {
    /// Asset identifier.
    pub asset: u64,
    /// Asset revision.
    pub revision: u64,
    /// Unique texture variant identifier within the revision.
    pub variant: u32,
}

impl TextureVariantKey {
    /// Header, level index, descriptor, key/value metadata and initial padding.
    pub const fn prefix_key(self) -> Key {
        self.key(KTX2_PREFIX_KIND, 0)
    }

    /// Tightly packed level bytes, indexed from the largest level.
    pub const fn mip_key(self, level: u32) -> Key {
        self.key(KTX2_MIP_KIND, level)
    }

    /// Validate a directory record before an asynchronous prefix request.
    ///
    /// The R6 worker reserves memory using the indexed page size. Preflight
    /// it against the KTX2 prefix limit before submitting that request.
    pub fn check_prefix_entry(
        self,
        entry: &Entry,
        blob_len: u64,
        limits: Limits,
    ) -> Result<(), Error> {
        let key = self.prefix_key();
        if entry.stored > limits.max_prefix_bytes {
            return Err(Error::Limit("prefix bytes"));
        }
        if blob_len > limits.max_blob_bytes {
            return Err(Error::Limit("blob bytes"));
        }
        if !matches_transport(entry, key)
            || entry.stored < super::HEADER_BYTES as u64
            || entry.stored >= blob_len
            || entry.offset.checked_add(blob_len).is_none()
        {
            return Err(Error::Directory(key));
        }
        Ok(())
    }

    const fn key(self, kind: u16, part: u32) -> Key {
        Key {
            asset: self.asset,
            revision: self.revision,
            variant: self.variant,
            kind,
            part,
        }
    }
}

impl File<'_> {
    /// Describe disjoint R6 ranges over [Self::bytes] for one complete chain.
    ///
    /// Pass the returned pages and the same original blob to the R6 writer.
    /// Each mip points to the next coarser mip as its parent, with the prefix
    /// as the coarsest mip's parent. Reads remain individually addressable.
    pub fn pack_pages(&self, variant: TextureVariantKey) -> Result<Vec<PageSpec<'static>>, Error> {
        let metadata = &self.metadata;
        if !metadata.is_complete() || metadata.format.wgpu_format().is_none() {
            return Err(Error::Unsupported(
                "pack requires a complete native mip chain",
            ));
        }
        let prefix_key = variant.prefix_key();
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(metadata.levels.len() + 1)
            .map_err(|_| Error::Allocation)?;
        pages.push(PageSpec::whole(prefix_key, metadata.prefix_len));
        for (index, level) in metadata.levels.iter().enumerate() {
            let parent = if index + 1 == metadata.levels.len() {
                prefix_key
            } else {
                variant.mip_key(index as u32 + 1)
            };
            pages.push(PageSpec {
                key: variant.mip_key(index as u32),
                offset: level.offset,
                bytes: level.layout.bytes,
                payload: PayloadMeta::BYTES,
                parent: Some(parent),
                dependencies: &[],
            });
        }
        Ok(pages)
    }
}

/// An admitted pack variant. This stores only metadata and directory entries.
#[derive(Debug)]
pub struct PackedTexture {
    source: SourceId,
    encoding: NativeEncoding,
    metadata: Metadata,
    entries: Vec<Entry>,
}

impl PackedTexture {
    /// Read one checked prefix using a synchronous R6 pack, then validate its
    /// relative offsets against directory entries. No mip blocks are read.
    pub fn open(
        pack: &Pack,
        variant: TextureVariantKey,
        encoding: TextureEncoding,
        blob_len: u64,
        limits: Limits,
    ) -> Result<Self, Error> {
        let encoding = encoding.validate_native()?;
        let key = variant.prefix_key();
        let entry = pack.entry(key).ok_or(Error::Directory(key))?;
        variant.check_prefix_entry(entry, blob_len, limits)?;
        let mut prefix = allocate(entry.stored)?;
        pack.read_into(key, &mut prefix)?;
        Self::validate(
            pack.source_id(),
            entry,
            encoding,
            blob_len,
            limits,
            &prefix,
            |key| pack.entry(key).copied(),
        )
    }

    /// Admit a checked, budgeted prefix already delivered by the R6 worker.
    ///
    /// Pass a directory lookup from the same source registration (such as
    /// the owning consumer's `entry` method). The lookup is for index entries
    /// only. No I/O, mip lease or copy of the prefix is required.
    pub fn from_prefix_lease(
        source: SourceId,
        variant: TextureVariantKey,
        encoding: TextureEncoding,
        blob_len: u64,
        limits: Limits,
        prefix: &PageLease,
        mut entry: impl FnMut(ResourceKey) -> Option<Entry>,
    ) -> Result<Self, Error> {
        let encoding = encoding.validate_native()?;
        let key = variant.prefix_key();
        let address = ResourceKey { source, key };
        let delivered = prefix.entry();
        variant.check_prefix_entry(&delivered, blob_len, limits)?;
        if prefix.key() != address || entry(address) != Some(delivered) {
            return Err(Error::Directory(key));
        }
        Self::validate(
            source,
            &delivered,
            encoding,
            blob_len,
            limits,
            prefix.bytes(),
            |key| entry(ResourceKey { source, key }),
        )
    }

    fn validate(
        source: SourceId,
        prefix_entry: &Entry,
        encoding: NativeEncoding,
        blob_len: u64,
        limits: Limits,
        prefix: &[u8],
        mut lookup: impl FnMut(Key) -> Option<Entry>,
    ) -> Result<Self, Error> {
        let metadata = Metadata::parse_prefix(prefix, blob_len, limits)?;
        if metadata.format != encoding.format {
            return Err(Error::Invalid("format disagrees with the manifest"));
        }
        let variant = TextureVariantKey {
            asset: prefix_entry.key.asset,
            revision: prefix_entry.key.revision,
            variant: prefix_entry.key.variant,
        };
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(metadata.levels.len())
            .map_err(|_| Error::Allocation)?;
        for (index, level) in metadata.levels.iter().enumerate() {
            let key = variant.mip_key(index as u32);
            let entry = lookup(key).ok_or(Error::Directory(key))?;
            if !matches_transport(&entry, key)
                || entry.stored != level.layout.bytes
                || prefix_entry.offset.checked_add(level.offset) != Some(entry.offset)
            {
                return Err(Error::Directory(key));
            }
            entries.push(entry);
        }
        Ok(Self {
            source,
            encoding,
            metadata,
            entries,
        })
    }

    /// Exact format, decode and sampling contract checked against the container.
    pub fn encoding(&self) -> NativeEncoding {
        self.encoding
    }

    /// Checked format and mip geometry.
    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// Directory record of a mip, including its absolute range in the pack.
    pub fn mip_entry(&self, level: usize) -> Option<&Entry> {
        self.entries.get(level)
    }

    /// Address to request from the R6 worker for one checked mip.
    pub fn mip_address(&self, level: usize) -> Option<ResourceKey> {
        self.mip_entry(level).map(|entry| ResourceKey {
            source: self.source,
            key: entry.key,
        })
    }

    /// Borrow checked native block bytes from the expected R6 mip lease.
    pub fn mip_bytes<'a>(&self, level: usize, lease: &'a PageLease) -> Result<&'a [u8], Error> {
        let entry = self
            .mip_entry(level)
            .ok_or(Error::Invalid("level number"))?;
        if lease.key()
            != (ResourceKey {
                source: self.source,
                key: entry.key,
            })
            || lease.entry() != *entry
            || lease.bytes().len() as u64 != entry.stored
        {
            return Err(Error::Directory(entry.key));
        }
        Ok(lease.bytes())
    }
}

fn matches_transport(entry: &Entry, key: Key) -> bool {
    entry.key == key && entry.payload == PayloadMeta::BYTES && entry.stored == entry.decoded
}
