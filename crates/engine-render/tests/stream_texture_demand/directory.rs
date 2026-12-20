//! Test oracle for the R6 wire layout using the published byte offsets and
//! block geometry. No production directory, KTX2 or checksum code builds it.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use engine_render::streaming::{Key, MemorySource};

use super::{ASSET, FixtureFile, SOURCE, observed_pack, success};

pub(crate) struct Page {
    pub(crate) range: Range<usize>,
    crc: u32,
}

fn word<const N: usize>(bytes: &[u8], start: usize) -> [u8; N] {
    bytes[start..start + N].try_into().unwrap()
}

fn read_u16(bytes: &[u8], start: usize) -> u16 {
    u16::from_le_bytes(word(bytes, start))
}

fn read_u32(bytes: &[u8], start: usize) -> u32 {
    u32::from_le_bytes(word(bytes, start))
}

fn read_u64(bytes: &[u8], start: usize) -> u64 {
    u64::from_le_bytes(word(bytes, start))
}

pub(crate) fn directory(bytes: &[u8]) -> BTreeMap<Key, Page> {
    assert_eq!(&bytes[..8], b"W3DPACK\0");
    assert_eq!(read_u16(bytes, 8), 1);
    assert_eq!(read_u16(bytes, 10), 64);
    assert_eq!(read_u16(bytes, 12), 80);
    let entries = read_u32(bytes, 16) as usize;
    assert_eq!(read_u64(bytes, 40), bytes.len() as u64);
    bytes[64..64 + entries * 80]
        .as_chunks::<80>()
        .0
        .iter()
        .map(|row| {
            let key = Key {
                asset: read_u64(row, 0),
                revision: read_u64(row, 8),
                variant: read_u32(row, 16),
                kind: read_u16(row, 20),
                part: read_u32(row, 24),
            };
            let start = read_u64(row, 32) as usize;
            let len = read_u64(row, 40) as usize;
            let crc = read_u32(row, 56);
            assert_eq!(len as u64, read_u64(row, 48));
            (
                key,
                Page {
                    range: start..start + len,
                    crc,
                },
            )
        })
        .collect()
}

fn crc(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(u32::MAX, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |value, _| {
            (value >> 1) ^ (0xedb8_8320 & 0_u32.wrapping_sub(value & 1))
        })
    })
}

#[test]
fn fixture_directory_matches_independent_tail_intervals_and_checksums() {
    let file = FixtureFile::new();
    let bytes: Arc<[u8]> = std::fs::read(&file.0).unwrap().into();
    let wire = directory(&bytes);
    assert_eq!(wire.len(), 182);
    let (pack, reads) = observed_pack(MemorySource::new(SOURCE, bytes.clone()));
    let mut expected = vec![success(0, 64), success(64, 182 * 80)];
    let mut summed = [0; 5];
    // Each source level uses a ceiling block count even when smaller than a block.
    for (index, (variant, block)) in [(1, 6), (5, 5), (9, 4), (13, 6), (17, 4)]
        .into_iter()
        .enumerate()
    {
        for level in (2..8).rev() {
            let key = Key {
                asset: ASSET.asset,
                revision: ASSET.revision,
                variant,
                kind: 4,
                part: level,
            };
            let page = &wire[&key];
            let side = 240_usize >> level;
            let len = side.div_ceil(block).pow(2) * 16;
            assert_eq!(page.range.len(), len);
            assert_eq!(page.crc, crc(&bytes[page.range.clone()]));
            let mut actual = vec![0; len];
            pack.read_into(key, &mut actual).unwrap();
            assert_eq!(actual, bytes[page.range.clone()]);
            expected.push(success(page.range.start as u64, len as u64));
            summed[index] += len;
        }
    }
    assert_eq!(summed, [2240, 3120, 4976, 2240, 4976]);
    assert_eq!(reads.snapshot(), expected);
}
