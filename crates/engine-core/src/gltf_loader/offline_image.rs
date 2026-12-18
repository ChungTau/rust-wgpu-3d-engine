use crate::asset::AssetError;

use super::images::{check_image_bound, image_bytes, jpeg_dimensions, png_dimensions, Encoded};
use super::GltfResourceLimits;

pub use gltf::image::{Data as GltfDecodedImage, Format as GltfDecodedImageFormat};

/// Source encodings supported by core glTF.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GltfImageMime {
    /// PNG, including original 16-bit sample precision.
    Png,
    /// Sequential or progressive 8-bit JPEG.
    Jpeg,
}

impl GltfImageMime {
    /// The standard MIME string for this encoding.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
        }
    }
}

/// Checked image header information. Offline tools can inspect this without
/// allocating a pixel buffer. Full payload validation happens at decode time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GltfImageInfo {
    /// Encoding identified from the payload and checked against declared MIME.
    pub mime_type: GltfImageMime,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Original encoded sample or palette-index precision in bits.
    pub bits_per_sample: u8,
    /// Whether an explicit alpha channel or PNG transparency is declared.
    pub has_alpha: bool,
}

/// Inspects a caller-resolved PNG or JPEG without allocating pixels.
///
/// # Errors
///
/// Returns an error for an unsupported encoding, malformed header or
/// exceeded dimension, native pixel, or transient byte bound.
pub fn probe_gltf_image(
    encoded: &[u8],
    limits: &GltfResourceLimits,
) -> Result<GltfImageInfo, AssetError> {
    inspect_gltf_image(encoded, limits).map(|(info, _)| info)
}

/// Explicitly decodes PNG or JPEG to tightly packed native pixels after
/// admitting both the image copy and decoded allocation. For 16-bit PNG,
/// channel values use native endian as returned by the locked decoder.
/// No texture-role colour conversion or precision reduction is applied.
///
/// # Errors
///
/// Returns an error for any failure of the probe or if the admitted image
/// payload cannot be decoded.
pub fn decode_gltf_image(
    encoded: &[u8],
    limits: &GltfResourceLimits,
) -> Result<GltfDecodedImage, AssetError> {
    let (info, native_bytes) = inspect_gltf_image(encoded, limits)?;
    // glTF's buffer-view decoder is its existing in-memory entry point.
    // Give it one checked, purpose-built view. No original URI ever reaches
    // the decoder and only the selected image is copied.
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{len}}}],"bufferViews":[{{"buffer":0,"byteLength":{len}}}],"images":[{{"bufferView":0,"mimeType":"{mime}"}}]}}"#,
        len = encoded.len(),
        mime = info.mime_type.as_str()
    );
    let image_error = |error| AssetError::Parse(format!("glTF source image: {error}"));
    let file =
        gltf::Gltf::from_slice(json.as_bytes()).map_err(|error| image_error(error.to_string()))?;
    let image = file
        .images()
        .next()
        .ok_or_else(|| image_error("missing decoder image".into()))?;
    let pixels = GltfDecodedImage::from_source(
        image.source(),
        None,
        &[gltf::buffer::Data(encoded.to_vec())],
    )
    .map_err(|error| image_error(error.to_string()))?;
    if (pixels.width, pixels.height) != (info.width, info.height)
        || pixels.pixels.len() as u64 > native_bytes
    {
        return Err(image_error(
            "decoded image differs from its admitted header".into(),
        ));
    }
    Ok(pixels)
}

/// Encoded path cost (including the importer view and JPEG internal copy) and
/// an upper bound for the image crate's expanded channel allocation.
pub(super) fn inspect_gltf_image(
    bytes: &[u8],
    limits: &GltfResourceLimits,
) -> Result<(GltfImageInfo, u64), AssetError> {
    let malformed = || AssetError::Parse("invalid or truncated glTF source image header".into());
    let jpeg = bytes.starts_with(&[0xff, 0xd8]);
    let encoded_copies = if jpeg { 2 } else { 1 };
    let encoded = check_image_bound(
        (bytes.len() as u64).checked_mul(encoded_copies),
        limits.max_image_transient_bytes,
        "max_image_transient_bytes",
    )?;
    let data = Encoded::Raw(bytes);
    let (width, height, max_pixel_size) = if jpeg {
        jpeg_dimensions(&data)
    } else if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        png_dimensions(&data)
    } else {
        return Err(AssetError::Unsupported(
            "glTF source image must be PNG or JPEG".into(),
        ));
    }
    .filter(|&(width, height, _)| width != 0 && height != 0)
    .ok_or_else(malformed)?;
    check_image_bound(
        Some(u64::from(width)),
        u64::from(limits.max_image_width),
        "max_image_width",
    )?;
    check_image_bound(
        Some(u64::from(height)),
        u64::from(limits.max_image_height),
        "max_image_height",
    )?;
    let native = image_bytes(width, height, max_pixel_size)? as u64;
    check_image_bound(Some(native), limits.max_image_bytes, "max_image_bytes")?;

    let (mime_type, bits_per_sample, has_alpha) = if jpeg {
        (GltfImageMime::Jpeg, 8, false)
    } else {
        let (bits, alpha) = png_sample_info(bytes).ok_or_else(malformed)?;
        (GltfImageMime::Png, bits, alpha)
    };
    // Converting u16 storage to the public byte buffer may allocate a
    // second native image. Codec scratch and allocator overhead are separate.
    let native_copies = if bits_per_sample == 16 { 2 } else { 1 };
    check_image_bound(
        native
            .checked_mul(native_copies)
            .and_then(|bytes| bytes.checked_add(encoded)),
        limits.max_image_transient_bytes,
        "max_image_transient_bytes",
    )?;
    Ok((
        GltfImageInfo {
            mime_type,
            width,
            height,
            bits_per_sample,
            has_alpha,
        },
        native,
    ))
}

fn png_sample_info(bytes: &[u8]) -> Option<(u8, bool)> {
    // png_dimensions has already checked the fixed-size IHDR.
    let bits = bytes[24];
    let color = bytes[25];
    let valid_channels = match color {
        0 => matches!(bits, 1 | 2 | 4 | 8 | 16),
        2 | 4 | 6 => matches!(bits, 8 | 16),
        3 => matches!(bits, 1 | 2 | 4 | 8),
        _ => false,
    };
    if !valid_channels || bytes[26..28] != [0, 0] || bytes[28] > 1 {
        return None;
    }
    let mut has_alpha = matches!(color, 4 | 6);
    let mut chunk = bytes.get(33..)?;
    loop {
        let length = u32::from_be_bytes(chunk.get(..4)?.try_into().ok()?) as usize;
        let next = chunk.get(length.checked_add(12)?..)?;
        match chunk.get(4..8)? {
            b"IDAT" => return Some((bits, has_alpha)),
            b"tRNS" => has_alpha = true,
            b"IEND" | b"IHDR" => return None,
            _ => {}
        }
        chunk = next;
    }
}
