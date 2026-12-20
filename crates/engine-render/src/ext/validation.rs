use std::ops::{Bound, RangeBounds};

use crate::upload::TextureRegion;

use super::BufferRef;

/// The start and end of `range` in a buffer of `size` bytes, if it is a
/// range inside it. An empty range is one (`start == end`, also at the end
/// of the buffer), as for wgpu, which binds an empty vertex or index range.
pub(super) fn byte_range(range: impl RangeBounds<u64>, size: u64) -> Option<(u64, u64)> {
    let start = match range.start_bound() {
        Bound::Included(&s) => s,
        Bound::Excluded(&s) => s.checked_add(1)?,
        Bound::Unbounded => 0,
    };
    let end = match range.end_bound() {
        Bound::Included(&e) => e.checked_add(1)?,
        Bound::Excluded(&e) => e,
        Bound::Unbounded => size,
    };
    (start <= end && end <= size).then_some((start, end))
}

/// Why wgpu would reject copying `size` bytes from `source` at
/// `source_offset` to `destination` at `destination_offset`, if it would
/// (the checks of wgpu-core 31's `copy_buffer_to_buffer`, but the WebGL
/// downlevel rule on index buffers).
pub(super) fn buffer_copy_refusal(
    source: BufferRef<'_>,
    source_offset: u64,
    destination: BufferRef<'_>,
    destination_offset: u64,
    size: u64,
) -> Option<String> {
    let align = wgpu::COPY_BUFFER_ALIGNMENT;
    if source.raw == destination.raw {
        return Some("a buffer copy whose source is its destination".to_owned());
    }
    if !source.raw.usage().contains(wgpu::BufferUsages::COPY_SRC) {
        return Some("a buffer copy from a buffer without COPY_SRC".to_owned());
    }
    if !destination
        .raw
        .usage()
        .contains(wgpu::BufferUsages::COPY_DST)
    {
        return Some("a buffer copy into a buffer without COPY_DST".to_owned());
    }
    if !(size.is_multiple_of(align)
        && source_offset.is_multiple_of(align)
        && destination_offset.is_multiple_of(align))
    {
        return Some(format!(
            "a buffer copy of {size} bytes from offset {source_offset} to offset \
             {destination_offset}: not a multiple of {align}"
        ));
    }
    let inside = |offset: u64, buffer: BufferRef<'_>| {
        offset
            .checked_add(size)
            .is_some_and(|end| end <= buffer.raw.size())
    };
    if !inside(source_offset, source) || !inside(destination_offset, destination) {
        return Some(format!(
            "a buffer copy of {size} bytes from offset {source_offset} of {} bytes to offset \
             {destination_offset} of {} bytes: out of bounds",
            source.raw.size(),
            destination.raw.size()
        ));
    }
    None
}

/// Why wgpu would reject clearing `size` bytes (`None`: to the end) of
/// `buffer` from `offset`, if it would (wgpu-core 31's `clear_buffer`).
pub(super) fn buffer_clear_refusal(
    buffer: BufferRef<'_>,
    offset: u64,
    size: Option<u64>,
) -> Option<String> {
    let align = wgpu::COPY_BUFFER_ALIGNMENT;
    if !buffer.raw.usage().contains(wgpu::BufferUsages::COPY_DST) {
        return Some("a cleared buffer without COPY_DST".to_owned());
    }
    let whole = buffer.raw.size();
    let size = size.unwrap_or(whole.saturating_sub(offset));
    if !offset.is_multiple_of(align) || !size.is_multiple_of(align) {
        return Some(format!(
            "a clear of {size} bytes at offset {offset}: not a multiple of {align}"
        ));
    }
    if offset.checked_add(size).is_none_or(|end| end > whole) {
        return Some(format!(
            "a clear of {size} bytes at offset {offset} of a buffer of {whole} bytes: out of \
             bounds"
        ));
    }
    None
}

/// What [`texture_write_check`] needs of a texture: plain data, so that the
/// rules can be tested without a device (or a device feature such as
/// compressed formats).
#[derive(Clone, Copy, Debug)]
struct TextureFacts {
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
    sample_count: u32,
    dimension: wgpu::TextureDimension,
    size: wgpu::Extent3d,
    mip_level_count: u32,
}

impl TextureFacts {
    fn of(texture: &wgpu::Texture) -> Self {
        Self {
            format: texture.format(),
            usage: texture.usage(),
            sample_count: texture.sample_count(),
            dimension: texture.dimension(),
            size: texture.size(),
            mip_level_count: texture.mip_level_count(),
        }
    }
}

/// Whether the queue would accept a write of `len` bytes with
/// `bytes_per_row` into `region` of `texture`.
pub(super) fn texture_write_fits(
    texture: &wgpu::Texture,
    region: TextureRegion,
    bytes_per_row: u32,
    len: usize,
) -> Result<(), String> {
    texture_write_check(TextureFacts::of(texture), region, bytes_per_row, len)
}

/// Whether wgpu-core 31's `Queue::write_texture` accepts the write that
/// [`UploadQueue::flush`](crate::upload::UploadQueue::flush) makes of `region` (origin `z` 0, one layer, aspect
/// `All`, offset 0, `bytes_per_row` given, `rows_per_image` the region's
/// height) with `len` bytes of data: its `validate_texture_copy_range`,
/// `validate_texture_copy_dst_format`, `validate_texture_buffer_copy` and
/// `validate_linear_texture_data`. Stricter in two places: only 2D colour
/// textures, and an empty region is refused rather than ignored.
fn texture_write_check(
    texture: TextureFacts,
    region: TextureRegion,
    bytes_per_row: u32,
    len: usize,
) -> Result<(), String> {
    let format = texture.format;
    if !texture.usage.contains(wgpu::TextureUsages::COPY_DST)
        || texture.sample_count != 1
        || texture.dimension != wgpu::TextureDimension::D2
        || format.is_depth_stencil_format()
    {
        return Err(
            "a staged texture that is not a single-sampled 2D colour texture with COPY_DST"
                .to_owned(),
        );
    }
    // `None` also for multi-planar formats, whose aspect `All` is not one
    // plane.
    let Some(block_size) = format.block_copy_size(None) else {
        return Err(format!("a staged texture of format {format:?}"));
    };
    let (block_width, block_height) = format.block_dimensions();
    let size = texture.size;
    let fits = region.mip_level < texture.mip_level_count && {
        // The mip's physical size: rounded up to whole blocks, so the last
        // partial block of a small mip of a compressed texture is writable.
        let width = (size.width >> region.mip_level)
            .max(1)
            .div_ceil(block_width)
            * block_width;
        let height = (size.height >> region.mip_level)
            .max(1)
            .div_ceil(block_height)
            * block_height;
        region.width > 0
            && region.height > 0
            && region
                .x
                .checked_add(region.width)
                .is_some_and(|end| end <= width)
            && region
                .y
                .checked_add(region.height)
                .is_some_and(|end| end <= height)
    };
    if !fits {
        return Err(format!(
            "a staged texture region {region:?} outside the texture ({}x{}, {} mips)",
            size.width, size.height, texture.mip_level_count
        ));
    }
    if !(region.x.is_multiple_of(block_width)
        && region.y.is_multiple_of(block_height)
        && region.width.is_multiple_of(block_width)
        && region.height.is_multiple_of(block_height))
    {
        return Err(format!(
            "a staged texture region {region:?} not aligned to the {block_width}x{block_height} \
             blocks of {format:?}"
        ));
    }
    let row = u64::from(region.width / block_width) * u64::from(block_size);
    let rows = u64::from(region.height / block_height);
    let needed = u64::from(bytes_per_row) * (rows - 1) + row;
    if u64::from(bytes_per_row) < row || (len as u64) < needed {
        return Err(format!(
            "a staged texture write of {len} bytes with {bytes_per_row} bytes per row for \
             {region:?} (rows of {row} bytes, {needed} bytes needed)"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_ranges_must_be_inside_and_may_be_empty() {
        assert_eq!(byte_range(.., 16), Some((0, 16)));
        assert_eq!(byte_range(4..8, 16), Some((4, 8)));
        assert_eq!(byte_range(4..=7, 16), Some((4, 8)));
        assert_eq!(byte_range(8.., 16), Some((8, 16)));
        // Empty ranges are legal in wgpu (an empty mesh's vertex buffer).
        assert_eq!(byte_range(8..8, 16), Some((8, 8)));
        assert_eq!(byte_range(16.., 16), Some((16, 16)));
        assert_eq!(byte_range(.., 0), Some((0, 0)));
        assert_eq!(byte_range(..17, 16), None);
        assert_eq!(byte_range(17.., 16), None);
        #[allow(clippy::reversed_empty_ranges)]
        let reversed = 9..8;
        assert_eq!(byte_range(reversed, 16), None);
        assert_eq!(byte_range(..=u64::MAX, 16), None);
    }

    fn facts(format: wgpu::TextureFormat, width: u32, height: u32, mips: u32) -> TextureFacts {
        TextureFacts {
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mips,
        }
    }

    fn region(mip_level: u32, x: u32, y: u32, width: u32, height: u32) -> TextureRegion {
        TextureRegion {
            mip_level,
            x,
            y,
            width,
            height,
        }
    }

    /// wgpu-core rejects a compressed write whose origin or size is not a
    /// multiple of the block (`UnalignedCopyOriginX/Y`, `UnalignedCopyWidth/
    /// Height`): a device error, fatal to a host. Each is refused here.
    #[test]
    fn compressed_writes_must_be_block_aligned() {
        for format in [
            wgpu::TextureFormat::Bc1RgbaUnorm,
            wgpu::TextureFormat::Etc2Rgb8Unorm,
            wgpu::TextureFormat::Astc {
                block: wgpu::AstcBlock::B4x4,
                channel: wgpu::AstcChannel::Unorm,
            },
        ] {
            let texture = facts(format, 16, 16, 1);
            let block = u64::from(format.block_copy_size(None).expect("copyable"));
            let fits = |r: TextureRegion| {
                let blocks = u64::from(r.width.div_ceil(4)) * u64::from(r.height.div_ceil(4));
                let row = (u64::from(r.width.div_ceil(4)) * block) as u32;
                texture_write_check(texture, r, row, (blocks * block) as usize)
            };
            assert_eq!(fits(region(0, 0, 0, 8, 8)), Ok(()), "{format:?}");
            assert_eq!(fits(region(0, 4, 8, 12, 4)), Ok(()), "{format:?}");
            for unaligned in [
                region(0, 0, 0, 6, 8),
                region(0, 0, 0, 8, 6),
                region(0, 2, 0, 8, 8),
                region(0, 0, 2, 8, 8),
                region(0, 0, 0, 1, 1),
            ] {
                let refused = fits(unaligned).expect_err("unaligned");
                assert!(
                    refused.contains("aligned"),
                    "{format:?} {unaligned:?}: {refused}"
                );
            }
        }
    }

    /// A small mip of a compressed texture is smaller than a block: wgpu
    /// measures it in whole blocks, so one block covers it.
    #[test]
    fn a_small_mip_is_written_in_whole_blocks() {
        let bc1 = wgpu::TextureFormat::Bc1RgbaUnorm;
        // 8x8 has mips 8, 4, 2 (physically 4) and 1 (physically 4).
        let texture = facts(bc1, 8, 8, 4);
        for mip in 1..4 {
            assert_eq!(
                texture_write_check(texture, region(mip, 0, 0, 4, 4), 8, 8),
                Ok(()),
                "mip {mip}"
            );
            assert!(texture_write_check(texture, region(mip, 0, 0, 8, 4), 16, 16).is_err());
        }
        assert!(texture_write_check(texture, region(4, 0, 0, 4, 4), 8, 8).is_err());
    }

    #[test]
    fn rows_and_data_must_cover_the_region() {
        let rgba = facts(wgpu::TextureFormat::Rgba8Unorm, 4, 4, 1);
        assert_eq!(
            texture_write_check(rgba, region(0, 0, 0, 4, 4), 16, 64),
            Ok(())
        );
        // A pitch longer than a row: the last row needs only its own bytes.
        assert_eq!(
            texture_write_check(rgba, region(0, 0, 0, 4, 4), 20, 76),
            Ok(())
        );
        assert!(texture_write_check(rgba, region(0, 0, 0, 4, 4), 20, 75).is_err());
        assert!(texture_write_check(rgba, region(0, 0, 0, 4, 4), 12, 64).is_err());
        assert!(texture_write_check(rgba, region(0, 0, 0, 4, 4), 16, 63).is_err());
        assert!(texture_write_check(rgba, region(0, 1, 0, 4, 4), 16, 64).is_err());
        assert!(texture_write_check(rgba, region(0, 0, 0, 0, 4), 16, 64).is_err());
        let bc1 = facts(wgpu::TextureFormat::Bc1RgbaUnorm, 16, 16, 1);
        // Rows of blocks: 8x8 texels are 2 rows of 2 blocks of 8 bytes.
        assert_eq!(
            texture_write_check(bc1, region(0, 0, 0, 8, 8), 16, 32),
            Ok(())
        );
        assert!(texture_write_check(bc1, region(0, 0, 0, 8, 8), 15, 32).is_err());
        assert!(texture_write_check(bc1, region(0, 0, 0, 8, 8), 16, 31).is_err());
    }

    #[test]
    fn only_single_sampled_2d_colour_textures_with_copy_dst_are_written() {
        let rgba = facts(wgpu::TextureFormat::Rgba8Unorm, 4, 4, 1);
        let ok = |t: TextureFacts| texture_write_check(t, region(0, 0, 0, 4, 4), 16, 64);
        assert_eq!(ok(rgba), Ok(()));
        assert!(
            ok(TextureFacts {
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                ..rgba
            })
            .is_err()
        );
        assert!(
            ok(TextureFacts {
                sample_count: 4,
                ..rgba
            })
            .is_err()
        );
        assert!(
            ok(TextureFacts {
                dimension: wgpu::TextureDimension::D3,
                ..rgba
            })
            .is_err()
        );
        assert!(
            ok(TextureFacts {
                format: wgpu::TextureFormat::Depth32Float,
                ..rgba
            })
            .is_err()
        );
        assert!(
            ok(TextureFacts {
                format: wgpu::TextureFormat::NV12,
                ..rgba
            })
            .is_err()
        );
    }
}
