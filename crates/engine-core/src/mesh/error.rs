//! [`MeshError`]: errors produced when building, validating or editing mesh
//! data.

use std::fmt;

#[cfg(doc)]
use super::{Indices, MeshBuilder, VertexLayoutBuilder};
use super::{PrimitiveTopology, VERTEX_ALIGNMENT, VertexFormat, VertexSemantic};

/// Errors produced when building, validating or editing mesh data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MeshError {
    /// The layout has no `Position` attribute.
    MissingPosition,
    /// The `Position` attribute is not `Float32x3`.
    InvalidPositionFormat {
        /// The format found.
        format: VertexFormat,
    },
    /// A semantic appears more than once in the layout.
    DuplicateSemantic {
        /// The repeated semantic.
        semantic: VertexSemantic,
    },
    /// A shader location is used by more than one attribute.
    DuplicateShaderLocation {
        /// The repeated location.
        location: u32,
    },
    /// [`VertexLayoutBuilder::attribute`] was used with a semantic that has
    /// no standard location.
    NoStandardLocation {
        /// The semantic lacking a standard location.
        semantic: VertexSemantic,
    },
    /// The stride is zero or not a multiple of [`VERTEX_ALIGNMENT`].
    InvalidStride {
        /// The offending stride.
        stride: u32,
    },
    /// An attribute offset is not a multiple of [`VERTEX_ALIGNMENT`].
    MisalignedAttribute {
        /// The attribute's semantic.
        semantic: VertexSemantic,
        /// The offending offset.
        offset: u32,
    },
    /// An attribute extends past the end of the vertex.
    AttributeOutOfBounds {
        /// The attribute's semantic.
        semantic: VertexSemantic,
        /// Its offset.
        offset: u32,
        /// Its size.
        size: u32,
        /// The layout stride.
        stride: u32,
    },
    /// The mesh has no vertices, or is indexed with no indices.
    EmptyMesh,
    /// The vertex data length does not equal `stride × vertex_count`.
    VertexDataLength {
        /// `stride × vertex_count`.
        expected: usize,
        /// Actual byte length.
        actual: usize,
    },
    /// The vertex data length is not a multiple of the stride.
    VertexDataNotMultipleOfStride {
        /// Byte length of the data.
        len: usize,
        /// The layout stride.
        stride: u32,
    },
    /// More vertices than fit in a `u32`.
    TooManyVertices {
        /// The vertex count.
        count: usize,
    },
    /// An index refers to a vertex that does not exist.
    IndexOutOfRange {
        /// The offending index value.
        index: u32,
        /// Number of vertices in the mesh.
        vertex_count: u32,
    },
    /// A 16-bit strip ([`PrimitiveTopology::TriangleStrip`] or
    /// [`PrimitiveTopology::LineStrip`]) contains index 65 535, which the GPU
    /// reads as a primitive restart. Use 32-bit indices
    /// ([`Indices::compact`] chooses them).
    StripRestartIndex,
    /// The number of elements (indices, or vertices when not indexed) does
    /// not form whole primitives for the topology (e.g. not a multiple of 3
    /// for a triangle list).
    InvalidElementCount {
        /// The topology.
        topology: PrimitiveTopology,
        /// The element count.
        count: usize,
    },
    /// Attribute streams given to [`MeshBuilder`] have different lengths.
    AttributeCountMismatch {
        /// The stream with the wrong length.
        semantic: VertexSemantic,
        /// The vertex count (number of positions).
        expected: usize,
        /// The stream's length.
        actual: usize,
    },
    /// Raw attribute bytes are not a whole number of elements.
    InvalidAttributeData {
        /// The attribute.
        semantic: VertexSemantic,
        /// Byte length provided.
        byte_len: usize,
        /// Size of one element of the attribute's format.
        element_size: u32,
    },
    /// The mesh has no attribute with this semantic.
    MissingAttribute {
        /// The semantic that was requested.
        semantic: VertexSemantic,
    },
    /// An operation requires the attribute in a specific format.
    AttributeFormatMismatch {
        /// The attribute.
        semantic: VertexSemantic,
        /// The required format.
        expected: VertexFormat,
        /// The format in the layout.
        actual: VertexFormat,
    },
    /// The Rust type used to read or write an attribute has a different
    /// size than the attribute's format.
    AttributeSizeMismatch {
        /// The attribute.
        semantic: VertexSemantic,
        /// The attribute's format.
        format: VertexFormat,
        /// `size_of` the Rust type used.
        type_size: usize,
    },
    /// A vertex index passed to an accessor is out of range.
    VertexOutOfRange {
        /// The first vertex index that does not exist.
        index: u64,
        /// Number of vertices in the mesh.
        vertex_count: u32,
    },
    /// The operation does not support the mesh topology.
    UnsupportedTopology {
        /// The operation that was attempted.
        operation: &'static str,
        /// The mesh topology.
        topology: PrimitiveTopology,
    },
    /// [`MeshBuilder::build_standard`] was given an attribute that the
    /// standard layout cannot store.
    NotInStandardLayout {
        /// The attribute.
        semantic: VertexSemantic,
    },
}

impl fmt::Display for MeshError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MeshError::MissingPosition => f.write_str("vertex layout has no Position attribute"),
            MeshError::InvalidPositionFormat { format } => {
                write!(f, "Position attribute must be Float32x3, found {format:?}")
            }
            MeshError::DuplicateSemantic { semantic } => {
                write!(f, "vertex semantic {semantic} appears more than once")
            }
            MeshError::DuplicateShaderLocation { location } => {
                write!(f, "shader location {location} is used by more than one attribute")
            }
            MeshError::NoStandardLocation { semantic } => write!(
                f,
                "vertex semantic {semantic} has no standard shader location; use attribute_at"
            ),
            MeshError::InvalidStride { stride } => write!(
                f,
                "vertex stride {stride} must be non-zero and a multiple of {VERTEX_ALIGNMENT}"
            ),
            MeshError::MisalignedAttribute { semantic, offset } => write!(
                f,
                "attribute {semantic} offset {offset} is not a multiple of {VERTEX_ALIGNMENT}"
            ),
            MeshError::AttributeOutOfBounds {
                semantic,
                offset,
                size,
                stride,
            } => write!(
                f,
                "attribute {semantic} (offset {offset}, size {size}) exceeds the vertex stride {stride}"
            ),
            MeshError::EmptyMesh => f.write_str("mesh has no vertices or no indices"),
            MeshError::VertexDataLength { expected, actual } => write!(
                f,
                "vertex data is {actual} bytes but stride x vertex count is {expected} bytes"
            ),
            MeshError::VertexDataNotMultipleOfStride { len, stride } => write!(
                f,
                "vertex data length {len} is not a multiple of the stride {stride}"
            ),
            MeshError::TooManyVertices { count } => {
                write!(f, "{count} vertices exceed the u32 vertex limit")
            }
            MeshError::IndexOutOfRange {
                index,
                vertex_count,
            } => write!(
                f,
                "index {index} is out of range for a mesh with {vertex_count} vertices"
            ),
            MeshError::StripRestartIndex => f.write_str(
                "index 65535 in a 16-bit strip is a primitive restart on the GPU; use 32-bit indices (`Indices::compact`)",
            ),
            MeshError::InvalidElementCount { topology, count } => write!(
                f,
                "{count} elements do not form whole primitives for topology {topology:?}"
            ),
            MeshError::AttributeCountMismatch {
                semantic,
                expected,
                actual,
            } => write!(
                f,
                "attribute {semantic} has {actual} values but the mesh has {expected} vertices"
            ),
            MeshError::InvalidAttributeData {
                semantic,
                byte_len,
                element_size,
            } => write!(
                f,
                "attribute {semantic} data of {byte_len} bytes is not a multiple of the element size {element_size}"
            ),
            MeshError::MissingAttribute { semantic } => {
                write!(f, "mesh has no {semantic} attribute")
            }
            MeshError::AttributeFormatMismatch {
                semantic,
                expected,
                actual,
            } => write!(
                f,
                "attribute {semantic} must be {expected:?} for this operation, found {actual:?}"
            ),
            MeshError::AttributeSizeMismatch {
                semantic,
                format,
                type_size,
            } => write!(
                f,
                "attribute {semantic} is {format:?} ({} bytes) but the value type is {type_size} bytes",
                format.size()
            ),
            MeshError::VertexOutOfRange {
                index,
                vertex_count,
            } => write!(
                f,
                "vertex {index} is out of range for a mesh with {vertex_count} vertices"
            ),
            MeshError::UnsupportedTopology {
                operation,
                topology,
            } => write!(f, "{operation} does not support topology {topology:?}"),
            MeshError::NotInStandardLayout { semantic } => write!(
                f,
                "attribute {semantic} cannot be stored in the standard vertex layout"
            ),
        }
    }
}

impl std::error::Error for MeshError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_display_and_are_std_errors() {
        let errors = [
            MeshError::MissingPosition,
            MeshError::IndexOutOfRange {
                index: 9,
                vertex_count: 3,
            },
            MeshError::NotInStandardLayout {
                semantic: VertexSemantic::Custom(4),
            },
            MeshError::StripRestartIndex,
        ];
        for e in errors {
            let boxed: Box<dyn std::error::Error> = Box::new(e.clone());
            assert!(!boxed.to_string().is_empty());
        }
        assert!(
            MeshError::NotInStandardLayout {
                semantic: VertexSemantic::Custom(4)
            }
            .to_string()
            .contains("Custom(4)")
        );
        let restart = MeshError::StripRestartIndex.to_string();
        assert!(restart.contains("restart") && restart.contains("Indices::compact"));
    }
}
