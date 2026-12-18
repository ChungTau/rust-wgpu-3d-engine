use std::{
    collections::HashMap,
    ffi::OsStr,
    fs::{File, Metadata},
    io::{self, Read},
    path::Path,
};

use crate::contract::{Fault, Outcome};
use crate::report::Digest;
use crate::{fail, reserve};

pub(crate) struct LocalSource {
    #[cfg(unix)]
    directory: File,
    remaining: u64,
    seen: HashMap<String, Stamp>,
}

impl LocalSource {
    pub fn read_primary(path: &Path, total: u64, primary: u64) -> Outcome<(Self, Vec<u8>)> {
        let name = path
            .file_name()
            .ok_or_else(|| fail(Fault::Source, "expected a source file name"))?;
        let mut this = Self {
            #[cfg(unix)]
            directory: open_directory(parent(path))?,
            remaining: total,
            seen: HashMap::new(),
        };
        let file = this.open(name, true)?;
        let (bytes, _) = this.read(file, primary)?;
        Ok((this, bytes))
    }

    pub fn read_external(&mut self, path: &str, max_bytes: u64) -> Outcome<Vec<u8>> {
        // Core hands over an already decoded literal. A percent sign here is ordinary.
        if path.len() > 4096 {
            return Err(fail(Fault::Limit, "external path exceeds 4096 bytes"));
        }
        let mut rest = path.split('/').peekable();
        let mut directory = None;
        while let Some(component) = rest.next() {
            if !valid_component(component) {
                return Err(fail(Fault::Source, "invalid external path component"));
            }
            let last = rest.peek().is_none();
            let file = match &directory {
                Some(directory) => open_relative(directory, OsStr::new(component), last),
                None => self.open(OsStr::new(component), last),
            }
            .map_err(|err| fail(err.kind, format!("external {path:?}: {}", err.detail)))?;
            if !last {
                directory = Some(file);
                continue;
            }
            let (bytes, stamp) = self.read(file, max_bytes)?;
            if let Some(previous) = self.seen.get(path) {
                if previous != &stamp {
                    return Err(fail(
                        Fault::Source,
                        format!("external source changed between reads: {path:?}"),
                    ));
                }
            } else {
                self.seen
                    .try_reserve(1)
                    .map_err(|err| fail(Fault::Limit, err))?;
                self.seen.insert(path.to_owned(), stamp);
            }
            return Ok(bytes);
        }
        Err(fail(Fault::Source, "empty external path"))
    }

    pub fn read_bytes(&self, total: u64) -> u64 {
        total - self.remaining
    }

    #[cfg(unix)]
    fn open(&self, name: &OsStr, file: bool) -> Outcome<File> {
        open_relative(&self.directory, name, file)
    }

    #[cfg(not(unix))]
    fn open(&self, _: &OsStr, _: bool) -> Outcome<File> {
        Err(fail(
            Fault::Source,
            "safe directory-handle source admission is unavailable on this host",
        ))
    }

    fn read(&mut self, mut file: File, max_bytes: u64) -> Outcome<(Vec<u8>, Stamp)> {
        let before = file.metadata().map_err(|err| fail(Fault::Source, err))?;
        if !before.is_file() {
            return Err(fail(Fault::Source, "source must be a regular file"));
        }
        let length = before.len();
        if length > max_bytes.min(self.remaining) {
            return Err(fail(
                Fault::Limit,
                format!(
                    "source length {length} exceeds admitted bytes {}",
                    max_bytes.min(self.remaining)
                ),
            ));
        }
        let size = usize::try_from(length).map_err(|err| fail(Fault::Limit, err))?;
        let mut bytes = reserve(size)?;
        bytes.resize(size, 0);
        file.read_exact(&mut bytes)
            .map_err(|err| fail(Fault::Source, err))?;
        let mut one = [0];
        if loop {
            match file.read(&mut one) {
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                result => break result,
            }
        }
        .map_err(|err| fail(Fault::Source, err))?
            != 0
        {
            return Err(fail(Fault::Source, "source grew while being read"));
        }
        let after = file.metadata().map_err(|err| fail(Fault::Source, err))?;
        if metadata_changed(&before, &after) {
            return Err(fail(
                Fault::Source,
                "source metadata changed while being read",
            ));
        }
        self.remaining -= length;
        let mut digest = Digest::new();
        digest.field(b"file", &bytes);
        Ok((
            bytes,
            Stamp {
                metadata: metadata_stamp(&after),
                digest: digest.values(),
            },
        ))
    }
}

#[derive(PartialEq, Eq)]
struct Stamp {
    metadata: Vec<i128>,
    digest: [u64; 2],
}

#[cfg(unix)]
fn metadata_stamp(metadata: &Metadata) -> Vec<i128> {
    use std::os::unix::fs::MetadataExt;

    vec![
        metadata.len().into(),
        metadata.dev().into(),
        metadata.ino().into(),
        metadata.mtime().into(),
        metadata.mtime_nsec().into(),
        metadata.ctime().into(),
        metadata.ctime_nsec().into(),
    ]
}

#[cfg(not(unix))]
fn metadata_stamp(metadata: &Metadata) -> Vec<i128> {
    vec![metadata.len().into()]
}

fn metadata_changed(before: &Metadata, after: &Metadata) -> bool {
    !after.is_file() || metadata_stamp(before) != metadata_stamp(after)
}

fn valid_component(component: &str) -> bool {
    !component.is_empty()
        && component != "."
        && component != ".."
        && !component.contains(['\\', ':', '/', '?', '#'])
        && !component.chars().any(char::is_control)
}

pub(crate) fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

#[cfg(unix)]
pub(crate) fn open_directory(path: &Path) -> Outcome<File> {
    use std::{fs::OpenOptions, os::unix::fs::OpenOptionsExt};

    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
        .map_err(|err| {
            fail(
                Fault::Source,
                format!("cannot open directory {}: {err}", path.display()),
            )
        })
}

#[cfg(unix)]
fn open_relative(dir: &File, name: &OsStr, file: bool) -> Outcome<File> {
    use std::{
        ffi::CString,
        os::fd::{AsRawFd, FromRawFd, OwnedFd},
        os::unix::ffi::OsStrExt,
    };

    let name = CString::new(name.as_bytes()).map_err(|err| fail(Fault::Source, err))?;
    let kind = if file {
        libc::O_NONBLOCK
    } else {
        libc::O_DIRECTORY
    };
    // The live directory owns its descriptor and the NUL-terminated component is valid for this call.
    let fd = unsafe {
        libc::openat(
            dir.as_raw_fd(),
            name.as_ptr(),
            libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | kind,
        )
    };
    if fd < 0 {
        return Err(fail(Fault::Source, io::Error::last_os_error()));
    }
    // A successful openat returns a new, exclusively owned descriptor.
    let descriptor = unsafe { OwnedFd::from_raw_fd(fd) };
    Ok(File::from(descriptor))
}

#[cfg(not(unix))]
fn open_relative(_: &File, _: &OsStr, _: bool) -> Outcome<File> {
    Err(fail(
        Fault::Source,
        "external files require safe directory-handle support",
    ))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::{
        ffi::CString,
        fs,
        os::unix::{ffi::OsStrExt, fs::symlink},
    };

    #[test]
    fn external_cap_is_cumulative_and_percent_is_literal() {
        let root = crate::test_dir();
        fs::write(root.path().join("p"), b"p").unwrap();
        fs::write(root.path().join("leaf%20 叶"), b"123").unwrap();
        let (mut source, _) = LocalSource::read_primary(&root.path().join("p"), 7, 1).unwrap();
        for _ in 0..2 {
            assert_eq!(source.read_external("leaf%20 叶", 3).unwrap(), b"123");
        }
        assert_eq!(
            source.read_external("leaf%20 叶", 3).unwrap_err().kind,
            Fault::Limit
        );
    }

    #[test]
    fn rejects_symlinks_special_files_and_path_segments() {
        let root = crate::test_dir();
        fs::write(root.path().join("p"), b"p").unwrap();
        symlink(root.path(), root.path().join("folder")).unwrap();
        symlink("p", root.path().join("link")).unwrap();
        let fifo = CString::new(root.path().join("fifo").as_os_str().as_bytes()).unwrap();
        // The path is NUL-terminated and remains live for mkfifo.
        assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
        let (mut source, _) = LocalSource::read_primary(&root.path().join("p"), 10, 1).unwrap();
        for path in [
            "../p", "./p", "link", "folder/p", "fifo", "p/", "/p", "a\\b",
        ] {
            assert_eq!(
                source.read_external(path, 10).unwrap_err().kind,
                Fault::Source,
                "{path}"
            );
        }
        assert_eq!(
            LocalSource::read_primary(&root.path().join("link"), 10, 10)
                .err()
                .unwrap()
                .kind,
            Fault::Source
        );
    }

    #[test]
    fn rejects_oversized_primary_before_reserving_bytes() {
        let root = crate::test_dir();
        let file = root.path().join("oversized");
        File::create(&file).unwrap().set_len(8193).unwrap();
        let error = LocalSource::read_primary(&file, 16_384, 8192)
            .err()
            .unwrap();
        assert_eq!(error.kind, Fault::Limit);
    }

    #[test]
    fn rejects_replacement_after_first_read_and_changed_descriptor_length() {
        let root = crate::test_dir();
        fs::write(root.path().join("p"), b"p").unwrap();
        fs::write(root.path().join("image"), b"abc").unwrap();
        let (mut source, _) = LocalSource::read_primary(&root.path().join("p"), 64, 8).unwrap();
        assert_eq!(source.read_external("image", 10).unwrap(), b"abc");
        fs::write(root.path().join("image"), b"abd").unwrap();
        assert_eq!(
            source.read_external("image", 10).unwrap_err().kind,
            Fault::Source
        );

        let file = File::open(root.path().join("image")).unwrap();
        let before = file.metadata().unwrap();
        fs::write(root.path().join("image"), b"a").unwrap();
        assert!(metadata_changed(&before, &file.metadata().unwrap()));
    }
}
