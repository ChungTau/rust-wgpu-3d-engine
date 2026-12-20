//! Independent byte fixtures and transport checks for native KTX2.

use engine_render::streaming::codec::{Decode, Sampling, TextureEncoding, TextureFormat};
use engine_render::streaming::ktx2::{
    Error, File, Limits, Metadata, PackedTexture, TextureVariantKey, write,
};
use engine_render::streaming::{
    Budget, Consumer, Cost, Event, Pack, PackError, PackLimits, PackPayload, PageLease, PageSpec,
    PayloadMeta, Priority, ResourceKey, Source, SourceId, StreamHub, StreamLimits, TargetStamp,
    write_pack_atomic,
};
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

const ASTC6_DFD: [u8; 44] = [
    44, 0, 0, 0, 0, 0, 0, 0, 2, 0, 40, 0, 162, 1, 1, 0, 5, 5, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    127, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255,
];
const RG8_DFD: [u8; 60] = [
    60, 0, 0, 0, 0, 0, 0, 0, 2, 0, 56, 0, 1, 1, 1, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 8, 0, 7, 1, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0,
];
const VARIANT: TextureVariantKey = TextureVariantKey {
    asset: 91,
    revision: 4,
    variant: 12,
};
const SOURCE: SourceId = SourceId {
    namespace: 44,
    version: 9,
};
const ENCODING: TextureEncoding = TextureEncoding::native(
    TextureFormat::Astc6x6Unorm,
    Decode::Direct,
    Sampling::Filtering,
);

fn put32(out: &mut [u8], at: usize, value: u32) {
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put64(out: &mut [u8], at: usize, value: u64) {
    out[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn fixture(
    vk: u32,
    dimensions: (u32, u32),
    descriptor: &[u8],
    kvd: &[u8],
    offsets: &[(usize, usize)],
) -> Vec<u8> {
    let dfd_start = 80 + offsets.len() * 24;
    let kvd_start = dfd_start + descriptor.len();
    let mut out = vec![0; offsets[0].0 + offsets[0].1];
    out[..12].copy_from_slice(b"\xABKTX 20\xBB\r\n\x1A\n");
    put32(&mut out, 12, vk);
    put32(&mut out, 16, 1);
    put32(&mut out, 20, dimensions.0);
    put32(&mut out, 24, dimensions.1);
    put32(&mut out, 36, 1);
    put32(&mut out, 40, offsets.len() as u32);
    put32(&mut out, 48, dfd_start as u32);
    put32(&mut out, 52, descriptor.len() as u32);
    out[dfd_start..kvd_start].copy_from_slice(descriptor);
    if !kvd.is_empty() {
        put32(&mut out, 56, kvd_start as u32);
        put32(&mut out, 60, kvd.len() as u32);
        out[kvd_start..kvd_start + kvd.len()].copy_from_slice(kvd);
    }
    for (index, &(at, len)) in offsets.iter().enumerate() {
        let record = 80 + index * 24;
        put64(&mut out, record, at as u64);
        put64(&mut out, record + 8, len as u64);
        put64(&mut out, record + 16, len as u64);
        out[at..at + len].fill(index as u8 + 0x10);
    }
    out
}

fn astc6() -> Vec<u8> {
    fixture(
        165,
        (30, 18),
        &ASTC6_DFD,
        &[],
        &[(416, 240), (320, 96), (288, 32), (272, 16), (256, 16)],
    )
}

#[test]
fn independent_npot_chain_matches_canonical_writer_byte_for_byte() {
    let bytes = astc6();
    let file = File::parse(&bytes, Limits::default()).unwrap();
    let metadata = file.metadata();
    assert_eq!(metadata.format(), TextureFormat::Astc6x6Unorm);
    assert_eq!(metadata.dimensions(), (30, 18));
    assert_eq!(metadata.prefix_len(), 256);
    for (index, (width, height, offset, count)) in [
        (30, 18, 416, 240),
        (15, 9, 320, 96),
        (7, 4, 288, 32),
        (3, 2, 272, 16),
        (1, 1, 256, 16),
    ]
    .into_iter()
    .enumerate()
    {
        let level = metadata.levels()[index];
        assert_eq!((level.layout.width, level.layout.height), (width, height));
        assert_eq!(level.range(), offset..offset + count);
        assert_eq!(metadata.can_be_gpu_base(index), index == 0);
        assert_eq!(
            file.level_bytes(index).unwrap(),
            vec![index as u8 + 0x10; count as usize]
        );
    }
    assert_eq!(file.level_bytes(5), None);
    let payloads: Vec<_> = (0..5)
        .map(|index| file.level_bytes(index).unwrap())
        .collect();
    assert_eq!(
        write(metadata.format(), 30, 18, &payloads, Limits::default()).unwrap(),
        bytes
    );
}

#[test]
fn header_index_and_prefix_can_be_checked_without_any_payload() {
    let bytes = astc6();
    let limits = Limits::default();
    let blob_len = bytes.len() as u64;
    assert_eq!(
        Metadata::index_end(&bytes[..80], blob_len, limits).unwrap(),
        200
    );
    assert_eq!(
        Metadata::prefix_len_from_index(&bytes[..200], blob_len, limits).unwrap(),
        256
    );
    let metadata = Metadata::parse_prefix(&bytes[..256], blob_len, limits).unwrap();
    let full = File::parse(&bytes, limits).unwrap();
    assert_eq!(&metadata, full.metadata());

    for len in 0..256 {
        assert!(
            Metadata::parse_prefix(&bytes[..len], blob_len, limits).is_err(),
            "{len}"
        );
    }
    assert!(Metadata::parse_prefix(&bytes[..257], blob_len, limits).is_err());
    assert!(Metadata::parse_prefix(&bytes[..256], blob_len + 1, limits).is_err());
    assert!(Metadata::parse_prefix(&bytes[..256], blob_len - 1, limits).is_err());
    assert!(Metadata::parse_prefix(&bytes[..256], u64::MAX, limits).is_err());
    assert!(File::parse(&bytes[..256], limits).is_err());
    assert!(File::parse_single_level(&bytes, limits).is_err());
}

#[test]
fn rg8_exact_height_mips_preserve_low_and_high_bytes_and_check_padding() {
    let limits = Limits::default();
    let mut bytes = fixture(16, (3, 3), &RG8_DFD, &[], &[(192, 18), (188, 2)]);
    let values: [u16; 9] = [0, 1, 42, 255, 256, 257, 32768, 65534, 65535];
    for (target, value) in bytes[192..].as_chunks_mut::<2>().0.iter_mut().zip(values) {
        target.copy_from_slice(&value.to_le_bytes());
    }
    let file = File::parse(&bytes, limits).unwrap();
    let base = file.level_bytes(0).unwrap();
    let reconstructed: Vec<_> = base
        .as_chunks::<2>()
        .0
        .iter()
        .map(|rg| u16::from(rg[0]) + (u16::from(rg[1]) << 8))
        .collect();
    assert_eq!(reconstructed, values);
    assert_eq!(file.metadata().prefix_len(), 188);
    assert_eq!(
        write(TextureFormat::Rg8Unorm, 3, 3, &[base, &[0x11; 2]], limits).unwrap(),
        bytes
    );

    bytes[190] = 1;
    // The prefix knows the exact padding range. Only full inspection reads its bytes.
    assert!(Metadata::parse_prefix(&bytes[..188], bytes.len() as u64, limits).is_ok());
    assert!(matches!(
        File::parse(&bytes, limits),
        Err(Error::Invalid("nonzero padding"))
    ));
}

#[test]
fn one_level_tool_staging_checks_kvd_and_preserves_partial_blocks() {
    let limits = Limits::default();
    let kvd = records(&[
        (b"KTXorientation", b"rd\0"),
        (b"KTXswizzle", b"rgba\0"),
        (b"KTXwriter", b"Texture compiler\0"),
        (b"TC_Version", b"5.1.230000\0"),
    ]);
    let bytes = staged(&kvd);
    let file = File::parse_single_level(&bytes, limits).unwrap();
    assert_eq!(file.metadata().dimensions(), (5, 3));
    assert_eq!(file.metadata().levels().len(), 1);
    assert!(!file.metadata().can_be_gpu_base(0));
    assert_eq!(file.level_bytes(0), Some([0x10; 16].as_slice()));
    assert!(File::parse(&bytes, limits).is_err());
    assert!(file.pack_pages(VARIANT).is_err());
    for invalid in [
        records(&[(b"KTXorientation", b"ru\0")]),
        records(&[(b"KTXswizzle", b"rrrg\0")]),
        records(&[(b"KTXastcDecodeMode", b"unorm8\0")]),
        records(&[(b"KTXwriterScParams", b"options\0")]),
        records(&[(b"KTXwriter", b"first\0"), (b"KTXwriter", b"duplicate\0")]),
        records(&[(b"KTXwriter", b"writer\0"), (b"KTXorientation", b"rd\0")]),
        records(&[(b"KTXwriter", b"missing-terminator")]),
        records(&[(b"\xFF", b"invalid-utf8-key\0")]),
        records(&[(b"", b"empty-key\0")]),
        vec![0, 0, 0, 0],
        vec![255, 255, 255, 255],
        vec![1, 0, 0, 0, b'x', 0, 0, 0],
        vec![2, 0, 0, 0, b'x', 0, 1, 0],
    ] {
        assert!(
            File::parse_single_level(&staged(&invalid), limits).is_err(),
            "{invalid:?}"
        );
    }
}

fn records(items: &[(&[u8], &[u8])]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for (key, value) in items {
        let count = key.len() + 1 + value.len();
        bytes.extend_from_slice(&(count as u32).to_le_bytes());
        bytes.extend_from_slice(key);
        bytes.push(0);
        bytes.extend_from_slice(value);
        bytes.resize(bytes.len().next_multiple_of(4), 0);
    }
    bytes
}

fn staged(kvd: &[u8]) -> Vec<u8> {
    let offset = (148 + kvd.len()).next_multiple_of(16);
    fixture(165, (5, 3), &ASTC6_DFD, kvd, &[(offset, 16)])
}

#[test]
fn malformed_headers_descriptors_and_level_ranges_are_rejected() {
    let limits = Limits::default();
    let bytes = astc6();
    for (at, wrong) in [
        (12, 0),
        (12, 166),
        (12, 145),
        (16, 2),
        (20, 0),
        (24, 0),
        (28, 1),
        (32, 1),
        (36, 2),
        (40, 0),
        (40, 4),
        (40, 6),
        (40, u32::MAX),
        (44, 2),
        (48, 201),
        (52, 40),
        (56, 248),
        (60, 3),
        (60, 4),
        (64, 1),
        (72, 1),
    ] {
        let mut bad = bytes.clone();
        put32(&mut bad, at, wrong);
        assert!(File::parse(&bad, limits).is_err(), "field {at} = {wrong}");
    }
    for (at, wrong) in [
        (80, 432),
        (80, 415),
        (80, 256),
        (80, u64::MAX),
        (88, 239),
        (96, 241),
        (104, 288),
        (112, u64::MAX),
        (184, 255),
        (184, 272),
    ] {
        let mut bad = bytes.clone();
        put64(&mut bad, at, wrong);
        assert!(File::parse(&bad, limits).is_err(), "field {at} = {wrong}");
    }
    for at in 200..256 {
        let mut bad = bytes.clone();
        bad[at] ^= 1; // every DFD field and every byte of initial padding is checked
        assert!(
            File::parse(&bad, limits).is_err(),
            "DFD or padding byte {at}"
        );
    }
    for limits in [
        Limits {
            max_dimension: 29,
            ..limits
        },
        Limits {
            max_levels: 4,
            ..limits
        },
        Limits {
            max_prefix_bytes: 255,
            ..limits
        },
        Limits {
            max_level_bytes: 239,
            ..limits
        },
        Limits {
            max_blob_bytes: 655,
            ..limits
        },
    ] {
        assert!(matches!(File::parse(&bytes, limits), Err(Error::Limit(_))));
    }
    assert!(write(TextureFormat::Astc6x6Unorm, 30, 18, &[&[0; 16]], limits).is_err());
    assert!(write(TextureFormat::Astc6x6Unorm, 1, 1, &[&[0; 15]], limits).is_err());
}

#[test]
fn native_pack_embeds_one_blob_and_opens_by_reading_only_the_prefix() {
    let blob = astc6();
    let file = File::parse(&blob, Limits::default()).unwrap();
    let pages = file.pack_pages(VARIANT).unwrap();
    let packed = pack_bytes(&[PackPayload {
        bytes: file.bytes(),
        pages: &pages,
    }]);
    let source = Arc::new(Probe::new(packed));
    let pack = Pack::open(source.clone(), PackLimits::default()).unwrap();
    let root = pack.entry(VARIANT.prefix_key()).unwrap().offset;
    assert_eq!(source.len(), root + blob.len() as u64);
    assert_eq!(&source.bytes[root as usize..], blob);
    assert_eq!(pack.entries().len(), 6);
    assert_eq!(pack.parent(VARIANT.mip_key(4)).unwrap() as usize, 0);
    let metadata = open(&pack).unwrap();
    assert_eq!(
        &*source.reads.lock().unwrap(),
        &[(0, 64), (64, 480), (root, 256)]
    );
    for index in 0..5 {
        let entry = metadata.mip_entry(index).unwrap();
        assert_eq!(entry.offset, root + file.metadata().levels()[index].offset);
        assert_eq!(entry.stored, file.metadata().levels()[index].layout.bytes);
        assert_eq!(entry.payload, PayloadMeta::BYTES);
    }

    let tail = metadata.mip_entry(4).unwrap();
    let mut block = [0; 16];
    pack.read_into(tail.key, &mut block).unwrap();
    assert_eq!(block, [0x14; 16]);
    assert_eq!(source.reads.lock().unwrap().last(), Some(&(root + 256, 16)));
}

#[test]
fn honest_prefix_rejects_missing_wrong_layout_or_detached_mips() {
    let blob = astc6();
    let file = File::parse(&blob, Limits::default()).unwrap();
    let pages = file.pack_pages(VARIANT).unwrap();
    for case in 0..4 {
        let mut broken = pages.clone();
        let mut payloads = Vec::new();
        let detached = &blob[416..656];
        match case {
            0 => {
                broken.pop();
                broken[4].parent = Some(VARIANT.prefix_key());
            }
            1 => broken[2].payload.layout = 7,
            2 => {
                let detached_page = [PageSpec::whole(VARIANT.mip_key(0), 240)];
                broken.remove(1);
                payloads.push(PackPayload {
                    bytes: &blob,
                    pages: &broken,
                });
                payloads.push(PackPayload {
                    bytes: detached,
                    pages: &detached_page,
                });
                let pack = Pack::open(
                    Arc::new(Probe::new(pack_bytes(&payloads))),
                    PackLimits::default(),
                )
                .unwrap();
                assert!(
                    matches!(open(&pack), Err(Error::Directory(key)) if key == VARIANT.mip_key(0))
                );
                continue;
            }
            3 => broken[1].bytes -= 4,
            _ => unreachable!(),
        }
        let pack = Pack::open(
            Arc::new(Probe::new(pack_bytes(&[PackPayload {
                bytes: &blob,
                pages: &broken,
            }]))),
            PackLimits::default(),
        )
        .unwrap();
        assert!(matches!(open(&pack), Err(Error::Directory(_))));
    }
    let overclaim = [PageSpec::whole(VARIANT.prefix_key(), 260)];
    let packed = pack_bytes(&[PackPayload {
        bytes: &blob[..260],
        pages: &overclaim,
    }]);
    let pack = Pack::open(Arc::new(Probe::new(packed)), PackLimits::default()).unwrap();
    assert!(matches!(open(&pack), Err(Error::Invalid("prefix length"))));
}

#[test]
fn budgeted_async_prefix_and_mip_leases_do_not_read_other_payloads() {
    let blob = astc6();
    let file = File::parse(&blob, Limits::default()).unwrap();
    let pages = file.pack_pages(VARIANT).unwrap();
    let source = Arc::new(Probe::new(pack_bytes(&[PackPayload {
        bytes: &blob,
        pages: &pages,
    }])));
    let hub = StreamHub::new(
        Budget::new(Cost {
            cpu: 32 * 1024 * 1024,
            slots: 1024,
            ..Cost::default()
        }),
        StreamLimits::default(),
    )
    .unwrap();
    let (sender, wake) = mpsc::channel();
    let consumer = hub
        .subscribe(Arc::new(move || {
            let _ = sender.send(());
        }))
        .unwrap();
    hub.open(source.clone(), PackLimits::default()).unwrap();
    assert!(matches!(
        receive(&consumer, &wake),
        Event::Open {
            source: SOURCE,
            result: Ok(())
        }
    ));
    let key = ResourceKey {
        source: SOURCE,
        key: VARIANT.prefix_key(),
    };
    let prefix_entry = consumer.entry(key).unwrap();
    assert!(matches!(
        VARIANT.check_prefix_entry(
            &prefix_entry,
            blob.len() as u64,
            Limits {
                max_prefix_bytes: 255,
                ..Limits::default()
            }
        ),
        Err(Error::Limit("prefix bytes")),
    ));
    assert_eq!(source.reads.lock().unwrap().len(), 2);
    VARIANT
        .check_prefix_entry(&prefix_entry, blob.len() as u64, Limits::default())
        .unwrap();
    let prefix = request(&consumer, &wake, key);
    let packed = PackedTexture::from_prefix_lease(
        SOURCE,
        VARIANT,
        ENCODING,
        blob.len() as u64,
        Limits::default(),
        &prefix,
        |key| consumer.entry(key),
    )
    .unwrap();
    let root = prefix.entry().offset;
    assert_eq!(
        &*source.reads.lock().unwrap(),
        &[(0, 64), (64, 480), (root, 256)]
    );
    assert!(packed.mip_bytes(4, &prefix).is_err());
    let mip = request(&consumer, &wake, packed.mip_address(4).unwrap());
    assert!(packed.mip_bytes(3, &mip).is_err());
    assert_eq!(packed.mip_bytes(4, &mip).unwrap(), [0x14; 16]);
    assert_eq!(source.reads.lock().unwrap().last(), Some(&(root + 256, 16)));
    assert_eq!(source.reads.lock().unwrap().len(), 4);

    let wrong_source = SourceId {
        version: SOURCE.version + 1,
        ..SOURCE
    };
    assert!(
        PackedTexture::from_prefix_lease(
            wrong_source,
            VARIANT,
            ENCODING,
            blob.len() as u64,
            Limits::default(),
            &prefix,
            |key| consumer.entry(key),
        )
        .is_err()
    );
}

#[test]
fn corrupt_mip_is_local_to_its_requested_page() {
    let blob = astc6();
    let pages = File::parse(&blob, Limits::default())
        .unwrap()
        .pack_pages(VARIANT)
        .unwrap();
    let mut bytes = pack_bytes(&[PackPayload {
        bytes: &blob,
        pages: &pages,
    }]);
    let tail_byte = bytes.len() - blob.len() + 256;
    bytes[tail_byte] ^= 1;
    let pack = Pack::open(Arc::new(Probe::new(bytes)), PackLimits::default()).unwrap();
    assert!(open(&pack).is_ok());
    let key = VARIANT.mip_key(4);
    let mut data = [0; 16];
    assert!(
        matches!(pack.read_into(key, &mut data), Err(PackError::PayloadChecksum(page)) if page == key)
    );
    pack.read_into(VARIANT.mip_key(3), &mut data).unwrap();
    assert_eq!(data, [0x13; 16]);

    let wrong = TextureEncoding::native(
        TextureFormat::Astc5x5Unorm,
        Decode::Direct,
        Sampling::Filtering,
    );
    assert!(matches!(
        PackedTexture::open(&pack, VARIANT, wrong, blob.len() as u64, Limits::default()),
        Err(Error::Invalid("format disagrees with the manifest")),
    ));
}

fn open(pack: &Pack) -> Result<PackedTexture, Error> {
    PackedTexture::open(pack, VARIANT, ENCODING, 656, Limits::default())
}

struct Probe {
    bytes: Vec<u8>,
    reads: Mutex<Vec<(u64, usize)>>,
}

impl Probe {
    fn new(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            reads: Mutex::new(Vec::new()),
        }
    }
}

impl Source for Probe {
    fn id(&self) -> SourceId {
        SOURCE
    }
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }
    fn read_exact_at(&self, offset: u64, target: &mut [u8]) -> io::Result<()> {
        let start = offset as usize;
        let bytes = self
            .bytes
            .get(start..start + target.len())
            .ok_or(io::ErrorKind::UnexpectedEof)?;
        target.copy_from_slice(bytes);
        self.reads.lock().unwrap().push((offset, target.len()));
        Ok(())
    }
}

struct TempPath(PathBuf);

impl Drop for TempPath {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn pack_bytes(payloads: &[PackPayload<'_>]) -> Vec<u8> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = TempPath(std::env::temp_dir().join(format!(
        "w3d-ktx2-{}-{}.pack",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed),
    )));
    write_pack_atomic(&path.0, payloads, PackLimits::default()).unwrap();
    fs::read(&path.0).unwrap()
}

fn receive(consumer: &Consumer, wake: &mpsc::Receiver<()>) -> Event {
    loop {
        let mut event = None;
        consumer.drain(1, u64::MAX, |next| event = Some(next));
        if let Some(event) = event {
            return event;
        }
        wake.recv_timeout(Duration::from_secs(5)).unwrap();
    }
}

fn request(consumer: &Consumer, wake: &mpsc::Receiver<()>, key: ResourceKey) -> PageLease {
    let target = TargetStamp {
        scene_id: 1,
        slot: 3,
        generation: 4,
        logical_revision: 5,
        device_generation: 6,
        request_epoch: 7,
    };
    let request = consumer.request(key, target, Priority::ROOT).unwrap();
    match receive(consumer, wake) {
        Event::Page {
            key: got_key,
            request: got_request,
            result,
            ..
        } => {
            assert_eq!((got_key, got_request), (key, request));
            result.unwrap()
        }
        other => panic!("expected a page event, received {other:?}"),
    }
}
