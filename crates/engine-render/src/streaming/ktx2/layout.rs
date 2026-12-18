use super::{Error, Level, Limits, TextureFormat};

pub(super) fn mip_count(width: u32, height: u32) -> u32 {
    u32::BITS - width.max(height).leading_zeros()
}

pub(super) fn alignment(format: TextureFormat) -> u64 {
    let bytes = u64::from(format.block_bytes());
    // lcm(block bytes, 4), with only two possible powers of two in 4.
    bytes * (4 >> bytes.trailing_zeros().min(2))
}

pub(super) fn align(offset: u64, alignment: u64) -> Result<u64, Error> {
    offset
        .checked_next_multiple_of(alignment)
        .ok_or(Error::Limit("offset"))
}

pub(super) fn level_geometry(
    format: TextureFormat,
    width: u32,
    height: u32,
    count: u32,
    limits: Limits,
) -> Result<Vec<Level>, Error> {
    if width == 0 || height == 0 {
        return Err(Error::Invalid("zero width or height"));
    }
    if width.max(height) > limits.max_dimension {
        return Err(Error::Limit("dimension"));
    }
    if count == 0 || count > mip_count(width, height) {
        return Err(Error::Invalid("level count"));
    }
    if count > limits.max_levels {
        return Err(Error::Limit("level count"));
    }
    let mut levels = Vec::new();
    levels
        .try_reserve_exact(count as usize)
        .map_err(|_| Error::Allocation)?;
    for index in 0..count {
        let width = (width >> index).max(1);
        let height = (height >> index).max(1);
        let layout = format
            .block_layout(width, height)
            .ok_or(Error::Limit("copy layout"))?;
        if layout.bytes > limits.max_level_bytes {
            return Err(Error::Limit("level bytes"));
        }
        levels.push(Level { offset: 0, layout });
    }
    Ok(levels)
}

/// Canonical layout for this profile. A reader compares to these offsets
/// rather than trusting unbounded gaps or an index-supplied allocation size.
pub(super) fn position_levels(
    levels: &mut [Level],
    format: TextureFormat,
    metadata_end: u64,
    limits: Limits,
) -> Result<(u64, u64), Error> {
    let alignment = alignment(format);
    let prefix_len = align(metadata_end, alignment)?;
    if prefix_len > limits.max_prefix_bytes || usize::try_from(prefix_len).is_err() {
        return Err(Error::Limit("prefix bytes"));
    }
    let mut end = metadata_end;
    for level in levels.iter_mut().rev() {
        level.offset = align(end, alignment)?;
        end = level
            .offset
            .checked_add(level.layout.bytes)
            .ok_or(Error::Limit("blob bytes"))?;
    }
    if end > limits.max_blob_bytes {
        return Err(Error::Limit("blob bytes"));
    }
    Ok((prefix_len, end))
}

pub(super) fn u32_at(data: &[u8], offset: usize) -> Result<u32, Error> {
    data.get(offset..)
        .and_then(|remaining| remaining.first_chunk())
        .map(|bytes| u32::from_le_bytes(*bytes))
        .ok_or(Error::Invalid("short u32 field"))
}

pub(super) fn u64_at(data: &[u8], offset: usize) -> Result<u64, Error> {
    data.get(offset..)
        .and_then(|remaining| remaining.first_chunk())
        .map(|bytes| u64::from_le_bytes(*bytes))
        .ok_or(Error::Invalid("short u64 field"))
}

pub(super) fn put_u32(data: &mut [u8], offset: usize, value: u32) {
    data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

pub(super) fn put_u64(data: &mut [u8], offset: usize, value: u64) {
    data[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

pub(super) fn allocate(bytes: u64) -> Result<Vec<u8>, Error> {
    let count = usize::try_from(bytes).map_err(|_| Error::Limit("addressable bytes"))?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(count)
        .map_err(|_| Error::Allocation)?;
    output.resize(count, 0);
    Ok(output)
}
