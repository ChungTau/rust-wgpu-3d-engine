//! Per-node immediate data: the bytes a shader reads from its
//! `var<immediate>` block for one draw.

use crate::error::SceneError;
use crate::shader::MAX_IMMEDIATE_SIZE;

/// Bytes written to a shader's immediate data block (`var<immediate>`)
/// before a node is drawn.
///
/// Immediate data is set per draw call, without a buffer or bind group, so
/// it suits small values that differ from node to node: an index, a colour,
/// a few parameters. On Metal it is passed with `setVertexBytes` and
/// `setFragmentBytes`. It needs a device created with
/// [`GpuConfig::immediate_size`](crate::GpuConfig::immediate_size).
///
/// The data is 4 to [`MAX_IMMEDIATE_SIZE`] bytes and a multiple of 4. It
/// fills the block from its start; bytes the data does not cover are zero.
/// A node whose data is longer than its shader's block is not drawn and is
/// counted in [`RenderStats::nodes_skipped`](crate::RenderStats::nodes_skipped).
/// Nodes with immediate data are never merged with other nodes into one
/// instanced draw (each node's own instances still draw in one call).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ImmediateData(Box<[u8]>);

impl ImmediateData {
    /// Wraps `bytes`, checking the length.
    pub fn new(bytes: impl Into<Vec<u8>>) -> Result<Self, SceneError> {
        let bytes: Vec<u8> = bytes.into();
        let len = bytes.len();
        if len == 0 || !len.is_multiple_of(4) || len > MAX_IMMEDIATE_SIZE as usize {
            return Err(SceneError::InvalidImmediateData { len });
        }
        Ok(Self(bytes.into_boxed_slice()))
    }

    /// The bytes of a plain value (`#[repr(C)]` struct, array, scalar),
    /// laid out as the shader's block expects.
    pub fn from_pod<T: bytemuck::Pod>(value: &T) -> Result<Self, SceneError> {
        Self::new(bytemuck::bytes_of(value).to_vec())
    }

    /// The bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    /// Length in bytes (always 4 to [`MAX_IMMEDIATE_SIZE`]).
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.0.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lengths_are_checked() {
        for len in [4usize, 8, 64, 256] {
            assert_eq!(ImmediateData::new(vec![0u8; len]).unwrap().len(), len);
        }
        for len in [0usize, 1, 3, 6, 258, 260, 1024] {
            assert_eq!(
                ImmediateData::new(vec![0u8; len]),
                Err(SceneError::InvalidImmediateData { len }),
                "{len}"
            );
        }
    }

    #[test]
    fn pod_values_keep_their_layout() {
        let data = ImmediateData::from_pod(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(data.len(), 16);
        assert_eq!(&data.as_bytes()[4..8], &2.0f32.to_ne_bytes());
        assert!(ImmediateData::from_pod(&7u8).is_err());
        assert!(ImmediateData::from_pod(&[0u32; 65]).is_err());
    }
}
