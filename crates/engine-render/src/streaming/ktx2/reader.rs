use super::dfd;
use super::layout::{level_geometry, mip_count, position_levels, u32_at, u64_at};
use super::{Error, HEADER_BYTES, LEVEL_INDEX_BYTES, Limits, MAGIC, Metadata, TextureFormat};

#[derive(Clone, Copy)]
pub(super) enum Mode {
    Chain,
    Single,
}

pub(super) struct Header {
    format: TextureFormat,
    width: u32,
    height: u32,
    count: u32,
    dfd_end: u64,
    metadata_end: u64,
}

impl Header {
    pub(super) fn parse(
        bytes: &[u8],
        blob_len: u64,
        limits: Limits,
        mode: Mode,
    ) -> Result<Self, Error> {
        if blob_len > limits.max_blob_bytes {
            return Err(Error::Limit("blob bytes"));
        }
        let bytes = bytes
            .get(..HEADER_BYTES)
            .ok_or(Error::Invalid("short header"))?;
        if &bytes[..12] != MAGIC {
            return Err(Error::Invalid("identifier"));
        }
        let vk = u32_at(bytes, 12)?;
        let format = TextureFormat::from_vk_format(vk).ok_or(Error::UnsupportedFormat(vk))?;
        if matches!(mode, Mode::Chain) && format.wgpu_format().is_none() {
            return Err(Error::UnsupportedFormat(vk));
        }
        if u32_at(bytes, 16)? != format.type_size() {
            return Err(Error::Invalid("type size"));
        }
        let width = u32_at(bytes, 20)?;
        let height = u32_at(bytes, 24)?;
        if width == 0 || height == 0 {
            return Err(Error::Invalid("zero width or height"));
        }
        if width.max(height) > limits.max_dimension {
            return Err(Error::Limit("dimension"));
        }
        if u32_at(bytes, 28)? != 0 || u32_at(bytes, 32)? != 0 || u32_at(bytes, 36)? != 1 {
            return Err(Error::Unsupported("depth, array or faces"));
        }
        let count = u32_at(bytes, 40)?;
        let expected = match mode {
            Mode::Chain => mip_count(width, height),
            Mode::Single => 1,
        };
        if count != expected {
            return Err(Error::Invalid("level count"));
        }
        if count > limits.max_levels {
            return Err(Error::Limit("level count"));
        }
        if u32_at(bytes, 44)? != 0 || u64_at(bytes, 64)? != 0 || u64_at(bytes, 72)? != 0 {
            return Err(Error::Unsupported("supercompression or global data"));
        }
        let dfd_offset = u64::from(u32_at(bytes, 48)?);
        let dfd_len = u64::from(u32_at(bytes, 52)?);
        let kvd_offset = u64::from(u32_at(bytes, 56)?);
        let kvd_len = u64::from(u32_at(bytes, 60)?);
        if dfd_offset != (HEADER_BYTES + count as usize * LEVEL_INDEX_BYTES) as u64
            || dfd_len != dfd::describe(format).bytes().len() as u64
        {
            return Err(Error::Invalid("DFD range"));
        }
        let dfd_end = dfd_offset + dfd_len;
        if kvd_len % 4 != 0 || kvd_offset != if kvd_len == 0 { 0 } else { dfd_end } {
            return Err(Error::Invalid("KVD range"));
        }
        let metadata_end = dfd_end + kvd_len;
        if metadata_end > limits.max_prefix_bytes {
            return Err(Error::Limit("prefix bytes"));
        }
        if metadata_end > blob_len {
            return Err(Error::Invalid("metadata outside blob"));
        }
        Ok(Self {
            format,
            width,
            height,
            count,
            dfd_end,
            metadata_end,
        })
    }

    pub(super) fn index_end(&self) -> usize {
        HEADER_BYTES + self.count as usize * LEVEL_INDEX_BYTES
    }
}

pub(super) fn parse_index(
    bytes: &[u8],
    blob_len: u64,
    limits: Limits,
    mode: Mode,
) -> Result<(Header, Metadata), Error> {
    let header = Header::parse(bytes, blob_len, limits, mode)?;
    let table = bytes
        .get(HEADER_BYTES..header.index_end())
        .ok_or(Error::Invalid("short level index"))?;
    let mut levels = level_geometry(
        header.format,
        header.width,
        header.height,
        header.count,
        limits,
    )?;
    let (prefix_len, end) =
        position_levels(&mut levels, header.format, header.metadata_end, limits)?;
    if end != blob_len {
        return Err(Error::Invalid("blob length"));
    }
    for (record, level) in table.as_chunks::<LEVEL_INDEX_BYTES>().0.iter().zip(&levels) {
        if u64_at(record, 0)? != level.offset {
            return Err(Error::Invalid("level order, offset or alignment"));
        }
        if u64_at(record, 8)? != level.layout.bytes || u64_at(record, 16)? != level.layout.bytes {
            return Err(Error::Invalid("level byte length"));
        }
    }
    let metadata = Metadata {
        format: header.format,
        width: header.width,
        height: header.height,
        prefix_len,
        blob_len,
        levels,
    };
    Ok((header, metadata))
}

pub(super) fn check_prefix(
    bytes: &[u8],
    header: &Header,
    metadata: &Metadata,
) -> Result<(), Error> {
    let prefix = bytes
        .get(..metadata.prefix_len as usize)
        .ok_or(Error::Invalid("short prefix"))?;
    let dfd_end = header.dfd_end as usize;
    let metadata_end = header.metadata_end as usize;
    if &prefix[header.index_end()..dfd_end] != dfd::describe(header.format).bytes() {
        return Err(Error::Invalid(
            "DFD does not match native format and color profile",
        ));
    }
    check_kvd(&prefix[dfd_end..metadata_end])?;
    require_zero_padding(&prefix[metadata_end..])
}

fn check_kvd(mut bytes: &[u8]) -> Result<(), Error> {
    let mut previous = "";
    let mut writer = false;
    while !bytes.is_empty() {
        if bytes.len() < 4 {
            return Err(Error::Invalid("short KVD record"));
        }
        let count = u32_at(bytes, 0)? as usize;
        bytes = &bytes[4..];
        let padded = count
            .checked_next_multiple_of(4)
            .ok_or(Error::Limit("KVD record"))?;
        let record = bytes
            .get(..padded)
            .ok_or(Error::Invalid("KVD record length"))?;
        let end = record[..count]
            .iter()
            .position(|&byte| byte == 0)
            .ok_or(Error::Invalid("KVD key terminator"))?;
        let key =
            std::str::from_utf8(&record[..end]).map_err(|_| Error::Invalid("KVD key text"))?;
        let value = &record[end + 1..count];
        if key <= previous {
            return Err(Error::Invalid("empty, duplicate or unsorted KVD key"));
        }
        previous = key;
        match key {
            "KTXorientation" if value == b"rd\0" => {}
            "KTXswizzle" if value == b"rgba\0" => {}
            "KTXwriter" => {
                check_kvd_text(value)?;
                writer = true;
            }
            "KTXwriterScParams" if writer => check_kvd_text(value)?,
            "TC_Options" | "TC_Version" => check_kvd_text(value)?,
            _ => return Err(Error::Unsupported("KVD key or sampling semantics")),
        }
        require_zero_padding(&record[count..])?;
        bytes = &bytes[padded..];
    }
    Ok(())
}

fn check_kvd_text(value: &[u8]) -> Result<(), Error> {
    let text = value
        .strip_suffix(b"\0")
        .ok_or(Error::Invalid("KVD text terminator"))?;
    if text.contains(&0) || std::str::from_utf8(text).is_err() {
        return Err(Error::Invalid("KVD value text"));
    }
    Ok(())
}

pub(super) fn check_mip_padding(bytes: &[u8], metadata: &Metadata) -> Result<(), Error> {
    let mut end = metadata.prefix_len as usize;
    for level in metadata.levels.iter().rev() {
        require_zero_padding(&bytes[end..level.offset as usize])?;
        end = level.range().end as usize;
    }
    Ok(())
}

fn require_zero_padding(bytes: &[u8]) -> Result<(), Error> {
    if bytes.iter().any(|&byte| byte != 0) {
        return Err(Error::Invalid("nonzero padding"));
    }
    Ok(())
}
