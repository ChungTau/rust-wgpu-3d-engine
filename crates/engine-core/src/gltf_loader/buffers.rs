use std::borrow::Cow;

use gltf::accessor::sparse::{IndexType, Indices};

use crate::asset::AssetError;

use super::GltfResourceLimits;

pub(super) trait BufferBytes {
    fn bytes(&self) -> &[u8];
}

impl BufferBytes for gltf::buffer::Data {
    fn bytes(&self) -> &[u8] {
        &self.0
    }
}

impl BufferBytes for Cow<'_, [u8]> {
    fn bytes(&self) -> &[u8] {
        self
    }
}

/// Uses the data URI forms recognized by the locked glTF importer.
pub(super) fn data_uri(uri: &str) -> Option<(Option<&str>, &str)> {
    let mut parts = uri.strip_prefix("data:")?.split(";base64,");
    let first = parts.next().unwrap_or_default();
    Some(match parts.next() {
        Some(payload) => (Some(first), payload),
        None => (None, first),
    })
}

/// Decoded length for standard base64, with optional trailing padding.
/// The dependency still validates alphabet, padding, and unused bits.
pub(super) fn decoded_uri_len(payload: &str) -> Option<usize> {
    let digits = payload.trim_end_matches('=').len();
    let padding = payload.len() - digits;
    let tail = match digits % 4 {
        0 if padding == 0 => 0,
        2 if padding <= 2 => 1,
        3 if padding <= 1 => 2,
        _ => return None,
    };
    Some(digits / 4 * 3 + tail)
}

/// Resolves every buffer from the GLB BIN chunk or an embedded data URI.
/// Each payload is charged before copying or decoding it.
pub(super) fn load_buffers(
    document: &gltf::Document,
    mut blob: Option<Cow<'_, [u8]>>,
    limits: &GltfResourceLimits,
) -> Result<Vec<gltf::buffer::Data>, AssetError> {
    use gltf::buffer::{Data, Source};

    let mut buffers = Vec::with_capacity(document.buffers().len());
    let mut total = 0u64;
    for buffer in document.buffers() {
        let parse_error = |error| AssetError::Parse(format!("buffer {}: {error}", buffer.index()));
        let source = buffer.source();
        let payload_len = match source {
            Source::Bin => blob
                .as_ref()
                .map(|bytes| bytes.len())
                .ok_or_else(|| parse_error("missing GLB BIN chunk".into()))?,
            Source::Uri(uri) => {
                let (_, payload) =
                    data_uri(uri).ok_or_else(|| AssetError::ExternalReference(uri.to_owned()))?;
                decoded_uri_len(payload)
                    .ok_or_else(|| parse_error("invalid data URI length".into()))?
            }
        };
        if payload_len < buffer.length() {
            return Err(parse_error(format!(
                "has {payload_len} bytes but declares {}",
                buffer.length()
            )));
        }
        total = total
            .checked_add(payload_len as u64)
            .filter(|&bytes| bytes <= limits.max_buffer_bytes)
            .ok_or_else(|| AssetError::Unsupported(format!(
                "resolved buffers exceed the limit of {} bytes (GltfResourceLimits::max_buffer_bytes)",
                limits.max_buffer_bytes
            )))?;
        let data = match source {
            Source::Bin => Data(blob.take().expect("BIN payload is present").into_owned()),
            Source::Uri(_) => {
                Data::from_source(source, None).map_err(|error| parse_error(error.to_string()))?
            }
        };
        buffers.push(data);
    }
    Ok(buffers)
}

/// Checks that every buffer view lies inside its buffer and every accessor
/// (and sparse index and value range) inside its view, before anything reads
/// them: the image decoder slices views without checking.
pub(super) fn validate_ranges(document: &gltf::Document) -> Result<(), AssetError> {
    for view in document.views() {
        let available = view.buffer().length();
        let end = view.offset().checked_add(view.length());
        if end.is_none_or(|end| end > available) {
            return Err(AssetError::Parse(format!(
                "buffer view {}: bytes {}..+{} are outside buffer {} of {available} bytes",
                view.index(),
                view.offset(),
                view.length(),
                view.buffer().index()
            )));
        }
    }
    for accessor in document.accessors() {
        let what = || format!("accessor {}", accessor.index());
        let size = accessor.size();
        if let Some(view) = accessor.view() {
            check_range(&view, accessor.offset(), accessor.count(), size, &what)?;
        }
        if let Some(sparse) = accessor.sparse() {
            let indices = sparse.indices();
            let index_size = indices.index_type().size();
            let what_indices = || format!("{} sparse indices", what());
            check_range(
                &indices.view(),
                indices.offset(),
                sparse.count(),
                index_size,
                &what_indices,
            )?;
            let values = sparse.values();
            let what_values = || format!("{} sparse values", what());
            check_range(
                &values.view(),
                values.offset(),
                sparse.count(),
                size,
                &what_values,
            )?;
        }
    }
    Ok(())
}

/// Checks that `count` elements of `size` bytes from `offset`, spaced by the
/// view's stride (or packed), end inside `view`.
fn check_range(
    view: &gltf::buffer::View<'_>,
    offset: usize,
    count: usize,
    size: usize,
    what: &dyn Fn() -> String,
) -> Result<(), AssetError> {
    let stride = view.stride().unwrap_or(size);
    let end = match count.checked_sub(1) {
        None => Some(offset),
        Some(last) => last
            .checked_mul(stride)
            .and_then(|start| start.checked_add(offset))
            .and_then(|start| start.checked_add(size)),
    };
    if end.is_none_or(|end| end > view.length()) {
        return Err(AssetError::Parse(format!(
            "{}: {count} elements of {size} bytes from byte {offset} (stride {stride}) do not fit in buffer view {} of {} bytes",
            what(),
            view.index(),
            view.length()
        )));
    }
    Ok(())
}

/// Validates values from a sparse index stream after validating its view
/// and accessor range. Uses constant space even for dense sparse streams.
pub(super) fn validate_sparse_indices(
    indices: &Indices<'_>,
    count: usize,
    accessor_count: usize,
    buffers: &[impl BufferBytes],
) -> Result<(), String> {
    let view = indices.view();
    let data = &buffers[view.buffer().index()].bytes()[view.offset()..][..view.length()];
    let size = indices.index_type().size();
    let stride = view.stride().unwrap_or(size);
    let mut previous = None;
    for i in 0..count {
        let offset = indices.offset() + i * stride;
        let bytes = &data[offset..offset + size];
        let value = match indices.index_type() {
            IndexType::U8 => u32::from(bytes[0]),
            IndexType::U16 => u32::from(u16::from_le_bytes(bytes.try_into().unwrap())),
            IndexType::U32 => u32::from_le_bytes(bytes.try_into().unwrap()),
        };
        if value as usize >= accessor_count {
            return Err(format!(
                "sparse index {value} is outside accessor count {accessor_count}"
            ));
        }
        if previous.is_some_and(|previous| previous >= value) {
            return Err(format!("sparse index {value} is not strictly increasing"));
        }
        previous = Some(value);
    }
    Ok(())
}
