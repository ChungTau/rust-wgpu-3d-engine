use std::ops::Range;

use super::{Entry, Key, PackError, PackLimits, PayloadMeta};

const MAGIC: &[u8; 8] = b"W3DPACK\0";
const VERSION: u16 = 1;
const HEADER_CRC: Range<usize> = 52..56;
pub(super) const HEADER_BYTES: usize = 64;
pub(super) const ENTRY_BYTES: usize = 80;
pub(super) const NO_PARENT: u32 = u32::MAX;

pub(super) struct Header {
    pub entries: u32,
    pub dependencies: u32,
    pub directory_bytes: u64,
    pub file_bytes: u64,
    pub directory_crc: u32,
}

impl Header {
    pub fn parse(
        mut bytes: [u8; HEADER_BYTES],
        len: u64,
        limits: &PackLimits,
    ) -> Result<Self, PackError> {
        if &bytes[..8] != MAGIC {
            return Err(PackError::Invalid("magic"));
        }
        let crc = read_u32(&bytes, HEADER_CRC.start);
        bytes[HEADER_CRC].fill(0);
        if crc32(&bytes) != crc {
            return Err(PackError::HeaderChecksum);
        }
        let version = read_u16(&bytes, 8);
        if version != VERSION || read_u16(&bytes, 14) != 0 {
            return Err(PackError::UnsupportedVersion(version));
        }
        if read_u16(&bytes, 10) as usize != HEADER_BYTES
            || read_u16(&bytes, 12) as usize != ENTRY_BYTES
            || read_u64(&bytes, 24) != HEADER_BYTES as u64
            || read_u64(&bytes, 56) != 0
        {
            return Err(PackError::Invalid("header layout"));
        }
        let header = Self {
            entries: read_u32(&bytes, 16),
            dependencies: read_u32(&bytes, 20),
            directory_bytes: read_u64(&bytes, 32),
            file_bytes: read_u64(&bytes, 40),
            directory_crc: read_u32(&bytes, 48),
        };
        if header.file_bytes != len {
            return Err(PackError::Invalid("file length"));
        }
        header.validate_limits(limits)?;
        if header.data_start() > len {
            return Err(PackError::Invalid("directory range"));
        }
        Ok(header)
    }

    pub fn validate_limits(&self, limits: &PackLimits) -> Result<(), PackError> {
        if self.directory_bytes != directory_bytes(self.entries, self.dependencies) {
            return Err(PackError::Invalid("directory length"));
        }
        if self.entries > limits.max_entries {
            return Err(PackError::Limit("entry count"));
        }
        if self.dependencies > limits.max_dependencies {
            return Err(PackError::Limit("dependency count"));
        }
        if self.directory_bytes > limits.max_directory_bytes {
            return Err(PackError::Limit("directory bytes"));
        }
        Ok(())
    }

    pub fn data_start(&self) -> u64 {
        HEADER_BYTES as u64 + self.directory_bytes
    }

    pub fn encode(&self) -> [u8; HEADER_BYTES] {
        let mut bytes = [0; HEADER_BYTES];
        bytes[..8].copy_from_slice(MAGIC);
        write_u16(&mut bytes, 8, VERSION);
        write_u16(&mut bytes, 10, HEADER_BYTES as u16);
        write_u16(&mut bytes, 12, ENTRY_BYTES as u16);
        write_u32(&mut bytes, 16, self.entries);
        write_u32(&mut bytes, 20, self.dependencies);
        write_u64(&mut bytes, 24, HEADER_BYTES as u64);
        write_u64(&mut bytes, 32, self.directory_bytes);
        write_u64(&mut bytes, 40, self.file_bytes);
        write_u32(&mut bytes, 48, self.directory_crc);
        let crc = crc32(&bytes);
        write_u32(&mut bytes, HEADER_CRC.start, crc);
        bytes
    }
}

/// The input counts are u32, so the products and sum fit in u64.
pub(super) fn directory_bytes(entries: u32, dependencies: u32) -> u64 {
    entries as u64 * ENTRY_BYTES as u64 + dependencies as u64 * 4
}

impl Entry {
    pub(super) fn parse(bytes: &[u8]) -> Result<Self, PackError> {
        if read_u32(bytes, 76) != 0 {
            return Err(PackError::Invalid("entry flags"));
        }
        Ok(Self {
            key: Key {
                asset: read_u64(bytes, 0),
                revision: read_u64(bytes, 8),
                variant: read_u32(bytes, 16),
                kind: read_u16(bytes, 20),
                part: read_u32(bytes, 24),
            },
            payload: PayloadMeta {
                schema: read_u16(bytes, 22),
                codec: read_u32(bytes, 28),
                layout: read_u32(bytes, 72),
            },
            offset: read_u64(bytes, 32),
            stored: read_u64(bytes, 40),
            decoded: read_u64(bytes, 48),
            crc: read_u32(bytes, 56),
            parent: read_u32(bytes, 60),
            dep_first: read_u32(bytes, 64),
            dep_len: read_u32(bytes, 68),
        })
    }

    pub(super) fn encode(&self, bytes: &mut [u8]) {
        write_u64(bytes, 0, self.key.asset);
        write_u64(bytes, 8, self.key.revision);
        write_u32(bytes, 16, self.key.variant);
        write_u16(bytes, 20, self.key.kind);
        write_u16(bytes, 22, self.payload.schema);
        write_u32(bytes, 24, self.key.part);
        write_u32(bytes, 28, self.payload.codec);
        write_u64(bytes, 32, self.offset);
        write_u64(bytes, 40, self.stored);
        write_u64(bytes, 48, self.decoded);
        write_u32(bytes, 56, self.crc);
        write_u32(bytes, 60, self.parent);
        write_u32(bytes, 64, self.dep_first);
        write_u32(bytes, 68, self.dep_len);
        write_u32(bytes, 72, self.payload.layout);
    }

    pub(super) fn dependencies<'a>(&self, dependencies: &'a [u32]) -> &'a [u32] {
        let start = self.dep_first as usize;
        &dependencies[start..start + self.dep_len as usize]
    }

    pub(super) fn parent(&self) -> Option<u32> {
        (self.parent != NO_PARENT).then_some(self.parent)
    }
}

pub(super) fn read_u16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

pub(super) fn read_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn read_u64(bytes: &[u8], at: usize) -> u64 {
    read_u32(bytes, at) as u64 | (read_u32(bytes, at + 4) as u64) << 32
}

fn write_u16(bytes: &mut [u8], at: usize, value: u16) {
    bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

pub(super) fn write_u32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn write_u64(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

pub(super) fn crc32(bytes: &[u8]) -> u32 {
    !crc32_extend(u32::MAX, bytes)
}

pub(super) fn crc32_extend(mut state: u32, bytes: &[u8]) -> u32 {
    for byte in bytes {
        state = CRC_TABLE[((state as u8) ^ byte) as usize] ^ (state >> 8);
    }
    state
}

const CRC_TABLE: [u32; 256] = {
    let mut table = [0; 256];
    let mut index = 0;
    while index < table.len() {
        let mut state = index as u32;
        let mut bit = 0;
        while bit < 8 {
            state = (state >> 1) ^ if state & 1 != 0 { 0xedb8_8320 } else { 0 };
            bit += 1;
        }
        table[index] = state;
        index += 1;
    }
    table
};
