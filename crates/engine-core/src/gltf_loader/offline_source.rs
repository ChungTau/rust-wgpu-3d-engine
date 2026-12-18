use std::borrow::Cow;

use crate::asset::AssetError;

use super::buffers::decoded_uri_len;

/// Kind of glTF resource requested from an offline resolver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GltfExternalKind {
    /// Binary glTF buffer.
    Buffer,
    /// A source image encoded as PNG or JPEG.
    Image,
}

/// One bounded, already decoded path supplied to an offline resolver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GltfExternalRequest<'a> {
    /// How the file is referenced.
    pub kind: GltfExternalKind,
    /// Portable relative UTF-8 path with slash separators. Use it literally.
    pub path: &'a str,
    /// Maximum number of bytes the resolver may allocate and return.
    pub max_bytes: u64,
}

fn hex(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    }
}

pub(super) fn external_path(uri: &str) -> Result<String, AssetError> {
    fn unsafe_path() -> AssetError {
        AssetError::Unsupported("unsafe glTF external URI".into())
    }

    let mut decoded = Vec::with_capacity(uri.len());
    let mut bytes = uri.bytes();
    while let Some(byte) = bytes.next() {
        let byte = if byte == b'%' {
            let high = bytes.next().and_then(hex).ok_or_else(unsafe_path)?;
            let low = bytes.next().and_then(hex).ok_or_else(unsafe_path)?;
            let decoded = high * 16 + low;
            if decoded == b'/' {
                return Err(unsafe_path());
            }
            decoded
        } else {
            byte
        };
        if byte.is_ascii_control() || matches!(byte, b'\\' | b':' | b'?' | b'#') {
            return Err(unsafe_path());
        }
        decoded.push(byte);
    }
    let path = String::from_utf8(decoded).map_err(|_| unsafe_path())?;
    if path.split('/').any(|s| matches!(s, "" | "." | "..")) || path.chars().any(char::is_control) {
        return Err(unsafe_path());
    }
    Ok(path)
}

pub(super) fn resolve_external(
    kind: GltfExternalKind,
    path: &str,
    max_bytes: u64,
    resolve: &mut impl FnMut(GltfExternalRequest<'_>) -> Result<Vec<u8>, AssetError>,
) -> Result<Vec<u8>, AssetError> {
    let max_bytes = max_bytes.min(isize::MAX as u64);
    let bytes = resolve(GltfExternalRequest {
        kind,
        path,
        max_bytes,
    })?;
    if bytes.len() as u64 > max_bytes {
        return Err(AssetError::Unsupported(format!(
            "glTF external resource {path:?} exceeds the requested bound of {max_bytes} bytes"
        )));
    }
    Ok(bytes)
}

/// The strict offline path accepts standard base64 data URIs. No URI can
/// fall back into the dependency's filesystem resolver.
pub(super) fn embedded_payload(uri: &str) -> Result<(&str, usize), AssetError> {
    let (mime, payload) = uri
        .strip_prefix("data:")
        .and_then(|data| data.split_once(";base64,"))
        .ok_or_else(|| AssetError::Parse("unsupported embedded glTF data URI".into()))?;
    let valid_alphabet = payload
        .trim_end_matches('=')
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/'));
    let len = decoded_uri_len(payload)
        .filter(|_| valid_alphabet)
        .ok_or_else(|| AssetError::Parse("invalid glTF data URI encoding".into()))?;
    Ok((mime, len))
}

pub(super) fn decode_embedded(uri: &str, len: usize) -> Result<Vec<u8>, AssetError> {
    let mut bytes = gltf::buffer::Data::from_source(gltf::buffer::Source::Uri(uri), None)
        .map_err(|error| AssetError::Parse(format!("glTF data URI: {error}")))?
        .0;
    // The importer pads buffers for GPU use. Remove this padding to preserve
    // the original bytes of data URI images.
    bytes.truncate(len);
    Ok(bytes)
}

pub(super) fn geometry_buffers(document: &gltf::Document) -> Vec<bool> {
    let mut needed = vec![false; document.buffers().len()];
    for primitive in document.meshes().flat_map(|mesh| mesh.primitives()) {
        let attributes = primitive.attributes().filter_map(|(semantic, accessor)| {
            use gltf::Semantic;
            matches!(
                semantic,
                Semantic::Positions
                    | Semantic::Normals
                    | Semantic::Tangents
                    | Semantic::TexCoords(0)
                    | Semantic::Colors(0)
            )
            .then_some(accessor)
        });
        for accessor in attributes.chain(primitive.indices()) {
            if let Some(view) = accessor.view() {
                needed[view.buffer().index()] = true;
            }
            if let Some(sparse) = accessor.sparse() {
                needed[sparse.indices().view().buffer().index()] = true;
                needed[sparse.values().view().buffer().index()] = true;
            }
        }
    }
    needed
}

pub(super) fn load_offline_buffers<'a>(
    document: &gltf::Document,
    mut blob: Option<Cow<'a, [u8]>>,
    needed: &[bool],
    max_bytes: u64,
    resolve: &mut impl FnMut(GltfExternalRequest<'_>) -> Result<Vec<u8>, AssetError>,
) -> Result<Vec<Cow<'a, [u8]>>, AssetError> {
    use gltf::buffer::Source;

    let mut remaining = max_bytes;
    let mut buffers = Vec::with_capacity(needed.len());
    for buffer in document.buffers() {
        let index = buffer.index();
        let declared = buffer.length();
        let budget_error = || {
            AssetError::Unsupported(format!(
                "resolved buffers exceed the limit of {max_bytes} bytes (GltfResourceLimits::max_buffer_bytes)"
            ))
        };
        let length_error = || {
            AssetError::Parse(format!(
                "glTF buffer {index} does not match its declared length of {declared} bytes"
            ))
        };
        let bytes = match buffer.source() {
            Source::Bin => {
                let bin = blob.take().filter(|_| index == 0).ok_or_else(|| {
                    AssetError::Parse("GLB BIN must back the first and only URI-less buffer".into())
                })?;
                if bin
                    .len()
                    .checked_sub(declared)
                    .is_none_or(|padding| padding > 3)
                {
                    return Err(length_error());
                }
                bin
            }
            // Geometry-only conversion does not open image-only buffers.
            Source::Uri(_) if !needed[index] => Cow::Borrowed(&[][..]),
            Source::Uri(uri) if uri.starts_with("data:") => {
                let (mime, len) = embedded_payload(uri)?;
                if !matches!(mime, "application/octet-stream" | "application/gltf-buffer") {
                    return Err(AssetError::Unsupported(format!(
                        "glTF buffer data URI MIME {mime:?}"
                    )));
                }
                if len != declared {
                    return Err(length_error());
                }
                if len as u64 > remaining {
                    return Err(budget_error());
                }
                Cow::Owned(decode_embedded(uri, len)?)
            }
            Source::Uri(uri) => {
                if declared as u64 > remaining {
                    return Err(budget_error());
                }
                let path = external_path(uri)?;
                let bytes =
                    resolve_external(GltfExternalKind::Buffer, &path, declared as u64, resolve)?;
                if bytes.len() != declared {
                    return Err(length_error());
                }
                Cow::Owned(bytes)
            }
        };
        if needed[index] {
            remaining = remaining
                .checked_sub(bytes.len() as u64)
                .ok_or_else(budget_error)?;
            buffers.push(bytes);
        } else {
            buffers.push(Cow::Borrowed(&[]));
        }
    }
    if blob.is_some() {
        return Err(AssetError::Parse(
            "GLB contains an unreferenced BIN chunk".into(),
        ));
    }
    Ok(buffers)
}
