use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::streaming::{FileSource, Key, SourceId};

use super::format::{
    ENTRY_BYTES, Header, NO_PARENT, crc32, crc32_extend, directory_bytes, write_u32,
};
use super::{Entry, Pack, PackError, PackLimits, PayloadMeta, allocate, reserve, validate};

const ALIGNMENT: u64 = 16;

/// An individually indexed range within one offline payload blob.
#[derive(Clone, Copy, Debug)]
pub struct PageSpec<'a> {
    /// Address of this page.
    pub key: Key,
    /// Start relative to the beginning of its backing blob.
    pub offset: u64,
    /// Length of the indexed range.
    pub bytes: u64,
    /// Versioned payload description.
    pub payload: PayloadMeta,
    /// Optional parent page.
    pub parent: Option<Key>,
    /// Explicit dependencies. The writer sorts these by key.
    pub dependencies: &'a [Key],
}

impl PageSpec<'_> {
    /// Describe a standalone page that covers its entire blob.
    pub fn whole(key: Key, bytes: u64) -> Self {
        Self {
            key,
            offset: 0,
            bytes,
            payload: PayloadMeta::BYTES,
            parent: None,
            dependencies: &[],
        }
    }
}

/// Original bytes and independently readable ranges inside them.
///
/// For KTX2, pass the complete container as one blob and index its prefix
/// and levels as disjoint pages. The caller validates KTX2 and assigns the
/// ranges from its level table. Bytes within a blob are preserved verbatim.
#[derive(Clone, Copy, Debug)]
pub struct PackPayload<'a> {
    /// The complete backing blob, written once.
    pub bytes: &'a [u8],
    /// Disjoint page ranges contained in the backing blob.
    pub pages: &'a [PageSpec<'a>],
}

/// Borrowed inputs for an offline pack. Adding a blob never copies its bytes.
pub struct PackWriter<'a> {
    limits: PackLimits,
    blobs: Vec<PackPayload<'a>>,
    counts: Counts,
}

impl<'a> PackWriter<'a> {
    /// Start collecting blobs within the supplied directory limits.
    pub fn new(limits: PackLimits) -> Self {
        Self {
            limits,
            blobs: Vec::new(),
            counts: Counts::default(),
        }
    }

    /// Add one blob and the ranges to expose as independently readable pages.
    pub fn push_blob(
        &mut self,
        bytes: &'a [u8],
        pages: &'a [PageSpec<'a>],
    ) -> Result<(), PackError> {
        let blob = PackPayload { bytes, pages };
        let mut counts = self.counts;
        counts.add(blob, &self.limits)?;
        self.blobs
            .try_reserve(1)
            .map_err(|_| PackError::Allocation)?;
        self.blobs.push(blob);
        self.counts = counts;
        Ok(())
    }

    /// Write and verify the complete pack before atomically replacing the destination.
    pub fn finish(self, path: impl AsRef<Path>) -> Result<(), PackError> {
        write(
            path.as_ref(),
            &self.blobs,
            self.counts.header(),
            self.limits,
        )
    }
}

/// Write an offline pack next to its destination, verify it and atomically
/// rename it into place. An existing destination remains intact on failure.
///
/// The temporary file is synchronized before replacement. Filesystem policies
/// still govern permissions and durability of the destination directory.
pub fn write_pack_atomic(
    path: impl AsRef<Path>,
    blobs: &[PackPayload<'_>],
    limits: PackLimits,
) -> Result<(), PackError> {
    let mut counts = Counts::default();
    for &blob in blobs {
        counts.add(blob, &limits)?;
    }
    write(path.as_ref(), blobs, counts.header(), limits)
}

#[derive(Clone, Copy, Default)]
struct Counts {
    entries: u32,
    dependencies: u32,
}

impl Counts {
    fn add(&mut self, blob: PackPayload<'_>, limits: &PackLimits) -> Result<(), PackError> {
        if blob.pages.is_empty() || blob.bytes.is_empty() {
            return Err(PackError::Invalid("empty blob or page list"));
        }
        self.entries = add_count(self.entries, blob.pages.len(), "entry count")?;
        for page in blob.pages {
            self.dependencies = add_count(
                self.dependencies,
                page.dependencies.len(),
                "dependency count",
            )?;
        }
        self.header().validate_limits(limits)
    }

    fn header(self) -> Header {
        Header {
            entries: self.entries,
            dependencies: self.dependencies,
            directory_bytes: directory_bytes(self.entries, self.dependencies),
            file_bytes: 0,
            directory_crc: 0,
        }
    }
}

fn add_count(count: u32, added: usize, limit: &'static str) -> Result<u32, PackError> {
    u32::try_from(added)
        .ok()
        .and_then(|added| count.checked_add(added))
        .ok_or(PackError::Limit(limit))
}

struct BlobLayout<'a> {
    bytes: &'a [u8],
    offset: u64,
}

struct PlannedPage<'a> {
    spec: &'a PageSpec<'a>,
    offset: u64,
    bytes: &'a [u8],
}

fn write(
    path: &Path,
    blobs: &[PackPayload<'_>],
    mut header: Header,
    limits: PackLimits,
) -> Result<(), PackError> {
    let mut ordered_blobs = reserve(blobs.len())?;
    for &blob in blobs {
        let key = blob
            .pages
            .iter()
            .map(|page| page.key)
            .min()
            .ok_or(PackError::Invalid("empty page list"))?;
        ordered_blobs.push((key, blob));
    }
    ordered_blobs.sort_unstable_by_key(|&(key, _)| key);

    let mut layouts = reserve(ordered_blobs.len())?;
    let mut pages = reserve(header.entries as usize)?;
    let mut cursor = header.data_start();
    for (_, blob) in ordered_blobs {
        let offset = cursor
            .checked_next_multiple_of(ALIGNMENT)
            .ok_or(PackError::Limit("file bytes"))?;
        cursor = offset
            .checked_add(blob.bytes.len() as u64)
            .ok_or(PackError::Limit("file bytes"))?;
        layouts.push(BlobLayout {
            bytes: blob.bytes,
            offset,
        });
        for spec in blob.pages {
            let end = spec
                .offset
                .checked_add(spec.bytes)
                .filter(|&end| end <= blob.bytes.len() as u64)
                .ok_or(PackError::Invalid("page outside backing blob"))?;
            let bytes = &blob.bytes[spec.offset as usize..end as usize];
            pages.push(PlannedPage {
                spec,
                offset: offset + spec.offset,
                bytes,
            });
        }
    }
    header.file_bytes = cursor;
    pages.sort_unstable_by_key(|page| page.spec.key);
    let mut dependencies = reserve(header.dependencies as usize)?;
    let mut entries = reserve(header.entries as usize)?;
    for page in &pages {
        let first = dependencies.len();
        for key in page.spec.dependencies {
            dependencies.push(resolve(&pages, *key)?);
        }
        dependencies[first..].sort_unstable();
        entries.push(Entry {
            key: page.spec.key,
            offset: page.offset,
            stored: page.spec.bytes,
            decoded: page.spec.bytes,
            payload: page.spec.payload,
            crc: 0,
            parent: page
                .spec
                .parent
                .map(|key| resolve(&pages, key))
                .transpose()?
                .unwrap_or(NO_PARENT),
            dep_first: first as u32,
            dep_len: page.spec.dependencies.len() as u32,
        });
    }
    validate::index(&entries, &dependencies, &header, &limits)?;

    let mut directory = allocate(header.directory_bytes)?;
    let (raw_entries, raw_dependencies) = directory.split_at_mut(entries.len() * ENTRY_BYTES);
    for ((mut entry, page), dst) in entries
        .into_iter()
        .zip(pages)
        .zip(raw_entries.as_chunks_mut::<ENTRY_BYTES>().0.iter_mut())
    {
        entry.crc = crc32(page.bytes);
        entry.encode(dst);
    }
    for (index, dependency) in dependencies.into_iter().enumerate() {
        write_u32(raw_dependencies, index * 4, dependency);
    }
    header.directory_crc = crc32(&directory);
    let (mut temporary, mut file) = Temporary::create(path)?;
    file.write_all(&header.encode())?;
    file.write_all(&directory)?;
    drop(directory);
    let mut cursor = header.data_start();
    let padding = [0; ALIGNMENT as usize];
    for layout in layouts {
        file.write_all(&padding[..(layout.offset - cursor) as usize])?;
        file.write_all(layout.bytes)?;
        cursor = layout.offset + layout.bytes.len() as u64;
    }
    file.sync_all()?;
    drop(file);

    verify(&temporary.path, limits)?;
    temporary.install(path)?;
    Ok(())
}

fn resolve(pages: &[PlannedPage<'_>], key: Key) -> Result<u32, PackError> {
    pages
        .binary_search_by_key(&key, |page| page.spec.key)
        .map(|index| index as u32)
        .map_err(|_| PackError::MissingEntry(key))
}

fn verify(path: &Path, limits: PackLimits) -> Result<(), PackError> {
    let source = FileSource::open(
        SourceId {
            namespace: 0,
            version: 0,
        },
        path,
    )?;
    let pack = Pack::open(Arc::new(source), limits)?;
    let mut scratch = [0; 8192];
    for entry in pack.entries() {
        let mut checked = 0;
        let mut crc = u32::MAX;
        while checked < entry.stored {
            let count = (entry.stored - checked).min(scratch.len() as u64) as usize;
            let chunk = &mut scratch[..count];
            pack.read_range(entry.offset + checked, chunk)?;
            crc = crc32_extend(crc, chunk);
            checked += count as u64;
        }
        if !crc != entry.crc {
            return Err(PackError::PayloadChecksum(entry.key));
        }
    }
    Ok(())
}

static TEMP_ID: AtomicU64 = AtomicU64::new(0);

struct Temporary {
    path: PathBuf,
    installed: bool,
}

impl Temporary {
    fn create(destination: &Path) -> io::Result<(Self, File)> {
        let filename = destination
            .file_name()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing pack file name"))?;
        for _ in 0..128 {
            let id = TEMP_ID.fetch_add(1, Ordering::Relaxed);
            let mut name = filename.to_os_string();
            name.push(format!(".{}.{}.w3d-tmp", std::process::id(), id));
            let path = destination.with_file_name(name);
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(file) => {
                    return Ok((
                        Self {
                            path,
                            installed: false,
                        },
                        file,
                    ));
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
                Err(err) => return Err(err),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "no unique temporary pack file",
        ))
    }

    fn install(&mut self, destination: &Path) -> io::Result<()> {
        fs::rename(&self.path, destination)?;
        self.installed = true;
        Ok(())
    }
}

impl Drop for Temporary {
    fn drop(&mut self) {
        if !self.installed {
            let _ = fs::remove_file(&self.path);
        }
    }
}
