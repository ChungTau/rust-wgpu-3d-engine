use super::dfd;
use super::layout::{allocate, level_geometry, mip_count, position_levels, put_u32, put_u64};
use super::{Error, HEADER_BYTES, LEVEL_INDEX_BYTES, Limits, MAGIC, TextureFormat};

/// Write a canonical native KTX2 blob from precompiled, tightly packed levels.
///
/// Supply the complete chain from largest to smallest, with dimensions
/// defined by successive halving clamped to 1 on each axis. The writer
/// preserves all payload bytes, emits a BT.709 straight-alpha DFD and includes
/// only deterministic zero alignment padding. It neither filters nor encodes
/// texels and does not reproduce descriptive metadata from intermediate files.
pub fn write(
    format: TextureFormat,
    width: u32,
    height: u32,
    payloads: &[&[u8]],
    limits: Limits,
) -> Result<Vec<u8>, Error> {
    if format.wgpu_format().is_none() {
        return Err(Error::UnsupportedFormat(format.vk_format()));
    }
    let count = mip_count(width, height);
    if payloads.len() != count as usize {
        return Err(Error::Invalid("level count"));
    }
    let mut levels = level_geometry(format, width, height, count, limits)?;
    for (level, payload) in levels.iter().zip(payloads) {
        if payload.len() as u64 != level.layout.bytes {
            return Err(Error::Invalid("level byte length"));
        }
    }
    let dfd = dfd::describe(format);
    let dfd = dfd.bytes();
    let dfd_offset = HEADER_BYTES + levels.len() * LEVEL_INDEX_BYTES;
    let metadata_end = dfd_offset + dfd.len();
    let (_, blob_len) = position_levels(&mut levels, format, metadata_end as u64, limits)?;
    let mut bytes = allocate(blob_len)?;
    bytes[..12].copy_from_slice(MAGIC);
    put_u32(&mut bytes, 12, format.vk_format());
    put_u32(&mut bytes, 16, format.type_size());
    put_u32(&mut bytes, 20, width);
    put_u32(&mut bytes, 24, height);
    put_u32(&mut bytes, 36, 1);
    put_u32(&mut bytes, 40, count);
    put_u32(&mut bytes, 48, dfd_offset as u32);
    put_u32(&mut bytes, 52, dfd.len() as u32);
    bytes[dfd_offset..metadata_end].copy_from_slice(dfd);
    for (index, (level, payload)) in levels.iter().zip(payloads).enumerate() {
        let at = HEADER_BYTES + index * LEVEL_INDEX_BYTES;
        put_u64(&mut bytes, at, level.offset);
        put_u64(&mut bytes, at + 8, level.layout.bytes);
        put_u64(&mut bytes, at + 16, level.layout.bytes);
        let range = level.range();
        bytes[range.start as usize..range.end as usize].copy_from_slice(payload);
    }
    Ok(bytes)
}
