use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::{Arc, Mutex};

use super::SourceId;

/// Random-access view of one immutable source revision.
///
/// Custom implementations must publish a new [`SourceId`] when content
/// changes and keep that identity consistent with `len` and reads. The
/// identity, length, and external byte count must be cheap cached queries.
/// Reads may block. Readers used by workers must eventually return,
/// including after the caller drops interest in a request.
pub trait Source: Send + Sync + 'static {
    /// Versioned identity used to distinguish and deduplicate content.
    fn id(&self) -> SourceId;

    /// Length of the source in bytes.
    fn len(&self) -> u64;

    /// Whether the source contains zero bytes.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Read exactly `dst.len()` bytes starting at `offset`.
    ///
    /// Return `UnexpectedEof` for an incomplete read. An unsuccessful read
    /// may have modified part of `dst`.
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()>;

    /// Whether the worker may coalesce adjacent demanded geometry payloads.
    ///
    /// Opt in only when reading a wider exact range is equivalent to reading
    /// its constituent ranges. The default preserves custom source behavior.
    fn supports_read_ahead(&self) -> bool {
        false
    }

    /// Validate any source-specific invariants before reusing read-ahead bytes.
    ///
    /// The pack separately checks the source ID and length. Override this when
    /// exact reads also validate invariants beyond those cached queries.
    fn validate_read_ahead(&self) -> io::Result<()> {
        Ok(())
    }

    /// Bytes of source-owned backing storage that remain pinned externally.
    fn external_bytes(&self) -> u64 {
        0
    }
}

/// Positional reads from a local file, with one serialized seek/read pair.
///
/// Treat the opened file as immutable. Publish a replacement file under a
/// new source version, and open it separately. A read detects truncation or
/// growth even if the caller accidentally mutates the file in place.
pub struct FileSource {
    file: Mutex<File>,
    id: SourceId,
    len: u64,
}

impl FileSource {
    /// Open a file as the supplied source revision without loading its bytes.
    pub fn open(id: SourceId, path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected a file",
            ));
        }
        Ok(Self {
            file: Mutex::new(file),
            id,
            len: metadata.len(),
        })
    }
}

impl Source for FileSource {
    fn id(&self) -> SourceId {
        self.id
    }

    fn len(&self) -> u64 {
        self.len
    }

    fn supports_read_ahead(&self) -> bool {
        true
    }

    fn validate_read_ahead(&self) -> io::Result<()> {
        let file = self
            .file
            .lock()
            .map_err(|_| io::Error::other("pack source file lock is poisoned"))?;
        check_file_length(&file, self.len)
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        check_range(self.len, offset, dst.len())?;
        let mut file = self
            .file
            .lock()
            .map_err(|_| io::Error::other("pack source file lock is poisoned"))?;
        check_file_length(&file, self.len)?;
        file.seek(SeekFrom::Start(offset))?;
        let result = file.read_exact(dst);
        check_file_length(&file, self.len)?;
        result
    }
}

/// Positional reads from caller-owned immutable memory.
#[derive(Clone)]
pub struct MemorySource {
    id: SourceId,
    bytes: Arc<[u8]>,
}

impl MemorySource {
    /// Share an in-memory source revision without copying its bytes.
    pub fn new(id: SourceId, bytes: Arc<[u8]>) -> Self {
        Self { id, bytes }
    }
}

impl Source for MemorySource {
    fn id(&self) -> SourceId {
        self.id
    }

    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        let end = check_range(self.len(), offset, dst.len())?;
        dst.copy_from_slice(&self.bytes[offset as usize..end as usize]);
        Ok(())
    }

    fn external_bytes(&self) -> u64 {
        self.len()
    }
}

#[derive(Debug)]
pub(super) struct FileSourceChanged;

impl std::fmt::Display for FileSourceChanged {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("source file length changed")
    }
}

impl std::error::Error for FileSourceChanged {}

fn check_file_length(file: &File, len: u64) -> io::Result<()> {
    if file.metadata()?.len() != len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            FileSourceChanged,
        ));
    }
    Ok(())
}

fn check_range(len: u64, offset: u64, bytes: usize) -> io::Result<u64> {
    offset
        .checked_add(bytes as u64)
        .filter(|&end| end <= len)
        .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "read outside source"))
}
