//! Offline pack compatibility, bounds, corruption and source behavior.

use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use engine_render::streaming::{
    FileSource, Key, MemorySource, Pack, PackError, PackLimits, PackPayload, PackWriter, PageSpec,
    PayloadMeta, Source, SourceId, write_pack_atomic,
};

// Independent wire fixture generated with Python struct.pack_into and zlib.crc32.
const GOLDEN: &[u8] = &[
    0x57, 0x33, 0x44, 0x50, 0x41, 0x43, 0x4b, 0x00, 0x01, 0x00, 0x40, 0x00, 0x50, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x50, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x99, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xde, 0x2e, 0x52, 0x89, 0x7c, 0xfd, 0x03, 0xc1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x90, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x09, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x26, 0x39, 0xf4, 0xcb, 0xff, 0xff, 0xff, 0xff,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
];

const ID: SourceId = SourceId {
    namespace: 54,
    version: 2,
};

const fn key(kind: u16, part: u32) -> Key {
    Key {
        asset: 1,
        revision: 1,
        variant: 0,
        kind,
        part,
    }
}

fn memory(bytes: &[u8], limits: PackLimits) -> Result<Pack, PackError> {
    Pack::open(Arc::new(MemorySource::new(ID, bytes.into())), limits)
}

#[test]
fn independent_golden_reads_on_all_sources_and_writes_byte_for_byte() {
    let dir = TestDir::new();
    let path = dir.0.join("golden.w3d");
    fs::write(&path, b"old destination").unwrap();
    let mut writer = PackWriter::new(PackLimits::default());
    let page = [PageSpec::whole(key(1, 0), 9)];
    writer.push_blob(b"123456789", &page).unwrap();
    writer.finish(&path).unwrap();
    assert_eq!(fs::read(&path).unwrap(), GOLDEN);

    let custom = Arc::new(TracingSource::new(GOLDEN));
    let memory = Arc::new(MemorySource::new(ID, GOLDEN.into()));
    assert_eq!(memory.external_bytes(), 153);
    let file = Arc::new(FileSource::open(ID, &path).unwrap());
    assert_eq!(file.external_bytes(), 0);
    let sources: [Arc<dyn Source>; 3] = [file, memory, custom.clone()];
    let limits = PackLimits {
        max_directory_bytes: 80,
        max_entries: 1,
        max_dependencies: 0,
        max_page_bytes: 9,
        max_decoded_bytes: 9,
        max_dependency_depth: 1,
    };
    for source in sources {
        let pack = Pack::open(source, limits).unwrap();
        assert_eq!(pack.source_id(), ID);
        assert!(pack.metadata_bytes() <= limits.open_peak_bytes().unwrap());
        let entry = pack.entry(key(1, 0)).unwrap();
        assert_eq!((entry.offset, entry.stored, entry.decoded), (144, 9, 9));
        let mut dst = [0; 9];
        pack.read_into(entry.key, &mut dst).unwrap();
        assert_eq!(&dst, b"123456789");
    }
    assert_eq!(*custom.reads.lock().unwrap(), [(0, 64), (64, 80), (144, 9)]);
}

#[test]
fn shares_one_backing_blob_and_reads_only_requested_ranges() {
    let dir = TestDir::new();
    let path = dir.0.join("mips.w3d");
    let blob = b"fake KTX prefix!tiny    largest mip     ";
    let prefix = PageSpec::whole(key(3, 0), 16);
    let tail = PageSpec {
        offset: 16,
        parent: Some(prefix.key),
        ..PageSpec::whole(key(4, 1), 4)
    };
    let base = PageSpec {
        offset: 24,
        dependencies: &[prefix.key],
        parent: Some(tail.key),
        ..PageSpec::whole(key(4, 0), 11)
    };
    write_pack_atomic(
        &path,
        &[PackPayload {
            bytes: blob,
            pages: &[tail, base, prefix],
        }],
        PackLimits::default(),
    )
    .unwrap();
    let bytes = fs::read(path).unwrap();
    let custom = Arc::new(TracingSource::new(&bytes));
    let pack = Pack::open(custom.clone(), PackLimits::default()).unwrap();
    assert_eq!(
        pack.entries().iter().map(|e| e.key).collect::<Vec<_>>(),
        [prefix.key, base.key, tail.key]
    );
    let start = pack.entry(prefix.key).unwrap().offset as usize;
    assert_eq!(&bytes[start..], blob);
    assert_eq!(bytes.len(), start + blob.len());
    assert_eq!(pack.parent(base.key), Some(2));
    assert_eq!(pack.dependencies(base.key), Some(&[0][..]));
    let mut dst = [0; 4];
    pack.read_into(tail.key, &mut dst).unwrap();
    assert_eq!(&dst, b"tiny");
    assert_eq!(
        *custom.reads.lock().unwrap(),
        [(0, 64), (64, 244), ((start + 16) as u64, 4)]
    );
}

#[test]
fn rejects_corrupt_header_directory_and_payload_independently() {
    let mut bytes = GOLDEN.to_vec();
    bytes[40] ^= 1;
    assert!(matches!(
        memory(&bytes, PackLimits::default()),
        Err(PackError::HeaderChecksum)
    ));
    let mut bytes = GOLDEN.to_vec();
    bytes[72] ^= 1;
    assert!(matches!(
        memory(&bytes, PackLimits::default()),
        Err(PackError::DirectoryChecksum)
    ));

    let mut bytes = GOLDEN.to_vec();
    bytes[148] ^= 1;
    let pack = memory(&bytes, PackLimits::default()).unwrap();
    assert!(matches!(
        pack.read_into(key(1, 0), &mut [0; 9]),
        Err(PackError::PayloadChecksum(_))
    ));
    assert!(matches!(
        pack.read_into(key(1, 0), &mut [0; 8]),
        Err(PackError::DestinationLength {
            expected: 9,
            actual: 8
        })
    ));
    assert!(matches!(
        pack.read_into(key(1, 1), &mut [0; 9]),
        Err(PackError::MissingEntry(_))
    ));
}

#[test]
fn rejects_rechecksummed_overflow_and_out_of_bounds_dependencies() {
    for (offset, value) in [
        (64 + 32, (u64::MAX - 3).to_le_bytes()),
        (64 + 32, 64u64.to_le_bytes()),
        (64 + 32, 145u64.to_le_bytes()),
        (64 + 48, 10u64.to_le_bytes()),
    ] {
        let mut bytes = GOLDEN.to_vec();
        bytes[offset..offset + 8].copy_from_slice(&value);
        repair_checksums(&mut bytes);
        assert!(matches!(
            memory(&bytes, PackLimits::default()),
            Err(PackError::Invalid(_))
        ));
    }
    for (offset, value) in [
        (64 + 60, 0),
        (64 + 60, 1),
        (64 + 64, 1),
        (64 + 68, u32::MAX),
    ] {
        let mut bytes = GOLDEN.to_vec();
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        repair_checksums(&mut bytes);
        assert!(matches!(
            memory(&bytes, PackLimits::default()),
            Err(PackError::Invalid(_))
        ));
    }
    let mut bytes = GOLDEN.to_vec();
    bytes[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    bytes[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
    bytes[32..40].copy_from_slice(&(84 * u32::MAX as u64).to_le_bytes());
    repair_checksums(&mut bytes);
    let source = Arc::new(TracingSource::new(&bytes));
    assert!(matches!(
        Pack::open(source.clone(), PackLimits::default()),
        Err(PackError::Limit("entry count"))
    ));
    assert_eq!(*source.reads.lock().unwrap(), [(0, 64)]);
}

#[test]
fn checks_limits_before_reading_or_delivering_payload_data() {
    for limits in [
        PackLimits {
            max_directory_bytes: 79,
            ..PackLimits::default()
        },
        PackLimits {
            max_entries: 0,
            ..PackLimits::default()
        },
        PackLimits {
            max_page_bytes: 8,
            ..PackLimits::default()
        },
        PackLimits {
            max_decoded_bytes: 8,
            ..PackLimits::default()
        },
        PackLimits {
            max_dependency_depth: 0,
            ..PackLimits::default()
        },
    ] {
        let source = Arc::new(TracingSource::new(GOLDEN));
        assert!(matches!(
            Pack::open(source.clone(), limits),
            Err(PackError::Limit(_))
        ));
        assert!(
            source
                .reads
                .lock()
                .unwrap()
                .iter()
                .all(|(offset, _)| *offset < 144)
        );
    }
}

#[test]
fn rejects_duplicate_overlapping_and_cyclic_pages_without_replacing_destination() {
    let dir = TestDir::new();
    let path = dir.0.join("existing.w3d");
    fs::write(&path, GOLDEN).unwrap();

    let first = PageSpec::whole(key(1, 1), 8);
    let other = PageSpec {
        offset: 4,
        ..PageSpec::whole(key(1, 2), 4)
    };
    for pages in [
        [
            first,
            PageSpec {
                key: first.key,
                ..other
            },
        ],
        [first, other],
        [
            PageSpec {
                parent: Some(other.key),
                bytes: 4,
                ..first
            },
            PageSpec {
                dependencies: &[first.key],
                ..other
            },
        ],
        [
            PageSpec {
                dependencies: &[other.key, other.key],
                bytes: 4,
                ..first
            },
            other,
        ],
    ] {
        let result = write_pack_atomic(
            &path,
            &[PackPayload {
                bytes: b"12345678",
                pages: &pages,
            }],
            PackLimits::default(),
        );
        assert!(matches!(result, Err(PackError::Invalid(_))));
        assert_eq!(fs::read(&path).unwrap(), GOLDEN);
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1);
    }
}

#[test]
fn handles_shared_dependencies_and_bounds_depth_after_reuse() {
    let dir = TestDir::new();
    let path = dir.0.join("dag.w3d");
    let a = PageSpec::whole(key(5, 0), 4);
    let b = PageSpec {
        offset: 4,
        parent: Some(a.key),
        ..PageSpec::whole(key(5, 1), 4)
    };
    let c = PageSpec {
        offset: 8,
        parent: Some(b.key),
        ..PageSpec::whole(key(5, 2), 4)
    };
    let d = PageSpec {
        offset: 12,
        parent: Some(c.key),
        dependencies: &[b.key, a.key],
        ..PageSpec::whole(key(5, 3), 4)
    };
    let mut writer = PackWriter::new(PackLimits::default());
    let pages = [d, c, b, a];
    writer.push_blob(b"aaaabbbbccccdddd", &pages).unwrap();
    writer.finish(&path).unwrap();
    let bytes = fs::read(path).unwrap();
    let pack = memory(
        &bytes,
        PackLimits {
            max_dependency_depth: 4,
            ..PackLimits::default()
        },
    )
    .unwrap();
    assert_eq!(pack.dependencies(d.key), Some(&[0, 1][..]));
    assert!(matches!(
        memory(
            &bytes,
            PackLimits {
                max_dependency_depth: 3,
                ..PackLimits::default()
            }
        ),
        Err(PackError::Limit("dependency depth"))
    ));
    assert!(matches!(
        memory(
            &bytes,
            PackLimits {
                max_dependencies: 1,
                ..PackLimits::default()
            }
        ),
        Err(PackError::Limit("dependency count"))
    ));
}

#[test]
fn reports_short_reads_and_rejects_source_revisions_changed_during_read() {
    let source = Arc::new(TracingSource::new(GOLDEN));
    let pack = Pack::open(source.clone(), PackLimits::default()).unwrap();
    source.short_at.store(144, Ordering::Relaxed);
    assert!(matches!(
        pack.read_into(key(1, 0), &mut [0; 9]),
        Err(PackError::ShortRead(_))
    ));
    source.mutate_at.store(144, Ordering::Relaxed);
    assert!(matches!(
        pack.read_into(key(1, 0), &mut [0; 9]),
        Err(PackError::SourceChanged)
    ));
    assert!(matches!(
        memory(&GOLDEN[..32], PackLimits::default()),
        Err(PackError::ShortRead(_))
    ));
}

#[test]
fn file_replacement_is_a_new_snapshot_and_truncation_errors() {
    let dir = TestDir::new();
    let path = dir.0.join("replaced.w3d");
    fs::write(&path, GOLDEN).unwrap();
    let pack = Pack::open(
        Arc::new(FileSource::open(ID, &path).unwrap()),
        PackLimits::default(),
    )
    .unwrap();
    let mut replacement = PackWriter::new(PackLimits::default());
    let page = [PageSpec::whole(key(1, 0), 9)];
    replacement.push_blob(b"new bytes", &page).unwrap();
    replacement.finish(&path).unwrap();
    let mut dst = [0; 9];
    pack.read_into(key(1, 0), &mut dst).unwrap();
    assert_eq!(&dst, b"123456789");

    let new_id = SourceId {
        version: ID.version + 1,
        ..ID
    };
    let latest = Pack::open(
        Arc::new(FileSource::open(new_id, &path).unwrap()),
        PackLimits::default(),
    )
    .unwrap();
    assert_eq!(latest.source_id(), new_id);
    latest.read_into(key(1, 0), &mut dst).unwrap();
    assert_eq!(&dst, b"new bytes");
    fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(64)
        .unwrap();
    assert!(matches!(
        latest.read_into(key(1, 0), &mut dst),
        Err(PackError::SourceChanged)
    ));
}

#[test]
fn unsupported_payloads_are_visible_but_do_not_start_a_read() {
    let dir = TestDir::new();
    let path = dir.0.join("future.w3d");
    let neural = PageSpec {
        payload: PayloadMeta {
            schema: 2,
            codec: 77,
            layout: 5,
        },
        ..PageSpec::whole(key(6, 0), 4)
    };
    let mut writer = PackWriter::new(PackLimits::default());
    let page = [neural];
    writer.push_blob(b"ABCD", &page).unwrap();
    writer.finish(&path).unwrap();
    let bytes = fs::read(path).unwrap();
    let source = Arc::new(TracingSource::new(&bytes));
    let pack = Pack::open(source.clone(), PackLimits::default()).unwrap();
    assert_eq!(pack.entry(neural.key).unwrap().payload, neural.payload);
    assert!(matches!(
        pack.read_into(neural.key, &mut [0; 4]),
        Err(PackError::UnsupportedType(_))
    ));
    assert_eq!(*source.reads.lock().unwrap(), [(0, 64), (64, 80)]);
}

fn repair_checksums(bytes: &mut [u8]) {
    let crc = reference_crc32(&bytes[64..144]);
    bytes[48..52].copy_from_slice(&crc.to_le_bytes());
    bytes[52..56].fill(0);
    let crc = reference_crc32(&bytes[..64]);
    bytes[52..56].copy_from_slice(&crc.to_le_bytes());
}

fn reference_crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(u32::MAX, |mut remainder, byte| {
        remainder ^= u32::from(*byte);
        for _ in 0..8 {
            remainder = if remainder % 2 == 0 {
                remainder >> 1
            } else {
                (remainder >> 1) ^ 0xedb8_8320
            };
        }
        remainder
    })
}

struct TracingSource {
    memory: MemorySource,
    reads: Mutex<Vec<(u64, usize)>>,
    version: AtomicU64,
    short_at: AtomicU64,
    mutate_at: AtomicU64,
}

impl TracingSource {
    fn new(bytes: &[u8]) -> Self {
        Self {
            memory: MemorySource::new(ID, bytes.into()),
            reads: Mutex::default(),
            version: AtomicU64::new(ID.version),
            short_at: AtomicU64::new(u64::MAX),
            mutate_at: AtomicU64::new(u64::MAX),
        }
    }
}

impl Source for TracingSource {
    fn id(&self) -> SourceId {
        SourceId {
            version: self.version.load(Ordering::Relaxed),
            ..ID
        }
    }

    fn len(&self) -> u64 {
        self.memory.len()
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        self.reads.lock().unwrap().push((offset, dst.len()));
        if offset == self.mutate_at.load(Ordering::Relaxed) {
            self.version.fetch_add(1, Ordering::Relaxed);
        }
        if offset == self.short_at.load(Ordering::Relaxed) {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "deliberately short",
            ));
        }
        self.memory.read_exact_at(offset, dst)
    }
}

static TEST_DIR_ID: AtomicU64 = AtomicU64::new(0);

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        let id = TEST_DIR_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("w3d-pack-test-{}-{id}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
