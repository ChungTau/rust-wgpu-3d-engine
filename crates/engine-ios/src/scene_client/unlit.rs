//! Compact vertex data for static meshes drawn by the built-in Unlit shader.

use std::fmt;

use engine_core::{
    Indices, MeshData, MeshError, PrimitiveTopology, StandardVertex, VertexFormat, VertexLayout,
    VertexSemantic,
};

const STANDARD_STRIDE: usize = size_of::<StandardVertex>();
const POSITION_END: usize = std::mem::offset_of!(StandardVertex, normal);
const UV_OFFSET: usize = std::mem::offset_of!(StandardVertex, uv);
const COLOR_OFFSET: usize = std::mem::offset_of!(StandardVertex, color);
const COLOR_ONE: &[u8] = [1.0_f32.to_ne_bytes(); 4].as_flattened();

/// Why a standard vertex buffer could not be packed for use with built-in Unlit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StaticUnlitError {
    /// The vertices, indices or triangle-list topology failed mesh validation.
    Mesh(MeshError),
    /// A native-endian float was NaN or infinite, including a normal component.
    NonFinite {
        /// The zero-based vertex index.
        vertex: u32,
        /// The zero-based float offset in the standard vertex (0 through 11).
        component: u8,
    },
    /// The packed vertex bytes exceed the allocation size limit, or there are too many indices.
    SizeOverflow,
    /// Space for the packed vertex bytes could not be reserved.
    AllocationFailed {
        /// The requested allocation size in bytes.
        bytes: usize,
    },
}

impl fmt::Display for StaticUnlitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mesh(error) => error.fmt(f),
            Self::NonFinite { vertex, component } => {
                write!(f, "vertex {vertex} component {component} is not finite")
            }
            Self::SizeOverflow => f.write_str("packed mesh exceeds the size limit"),
            Self::AllocationFailed { bytes } => {
                write!(f, "could not reserve {bytes} bytes for packed vertices")
            }
        }
    }
}

impl std::error::Error for StaticUnlitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Mesh(error) => Some(error),
            _ => None,
        }
    }
}

/// Owned, validated triangle-list geometry for the built-in Unlit shader.
///
/// The original vertex buffer can be dropped after construction. Keep the source asset if
/// you will need to recreate the mesh with a shader that reads normals.
#[derive(Debug)]
pub struct StaticUnlitMesh(MeshData);

impl StaticUnlitMesh {
    /// Packs native-endian 48-byte [standard vertices](StandardVertex) without an intermediate
    /// copy. Positions are preserved bit for bit and normals are removed. UVs and colours are
    /// preserved in full unless every vertex carries exactly positive-zero UV and unit RGBA,
    /// respectively. Indices are moved through unchanged.
    pub fn from_standard_bytes(
        vertices: &[u8],
        indices: Option<Indices>,
    ) -> Result<Self, StaticUnlitError> {
        if vertices.is_empty() {
            return Err(StaticUnlitError::Mesh(MeshError::EmptyMesh));
        }
        let source_len = vertices.len();
        let (vertices, remainder) = vertices.as_chunks::<STANDARD_STRIDE>();
        if !remainder.is_empty() {
            return Err(StaticUnlitError::Mesh(
                MeshError::VertexDataNotMultipleOfStride {
                    len: source_len,
                    stride: STANDARD_STRIDE as u32,
                },
            ));
        }
        let vertex_count = vertices.len();
        if u32::try_from(vertex_count).is_err() {
            return Err(StaticUnlitError::Mesh(MeshError::TooManyVertices {
                count: vertex_count,
            }));
        }

        if indices
            .as_ref()
            .is_some_and(|indices| u32::try_from(indices.len()).is_err())
        {
            return Err(StaticUnlitError::SizeOverflow);
        }

        let mut keep_uv = false;
        let mut keep_color = false;
        for (vertex_index, vertex) in vertices.iter().enumerate() {
            for (component, bytes) in vertex.as_chunks::<4>().0.iter().enumerate() {
                if !f32::from_ne_bytes(*bytes).is_finite() {
                    return Err(StaticUnlitError::NonFinite {
                        vertex: vertex_index as u32,
                        component: component as u8,
                    });
                }
            }
            keep_uv |= vertex[UV_OFFSET..COLOR_OFFSET] != [0; COLOR_OFFSET - UV_OFFSET];
            keep_color |= &vertex[COLOR_OFFSET..] != COLOR_ONE;
        }

        let mut layout =
            VertexLayout::builder().attribute(VertexSemantic::Position, VertexFormat::Float32x3);
        if keep_uv {
            layout = layout.attribute(VertexSemantic::TexCoord(0), VertexFormat::Float32x2);
        }
        if keep_color {
            layout = layout.attribute(VertexSemantic::Color(0), VertexFormat::Float32x4);
        }
        let layout = layout.build().map_err(StaticUnlitError::Mesh)?;
        let byte_count = vertex_count
            .checked_mul(layout.stride as usize)
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or(StaticUnlitError::SizeOverflow)?;
        let mut packed = Vec::new();
        packed
            .try_reserve_exact(byte_count)
            .map_err(|_| StaticUnlitError::AllocationFailed { bytes: byte_count })?;
        for vertex in vertices {
            packed.extend_from_slice(&vertex[..POSITION_END]);
            if keep_uv {
                packed.extend_from_slice(&vertex[UV_OFFSET..COLOR_OFFSET]);
            }
            if keep_color {
                packed.extend_from_slice(&vertex[COLOR_OFFSET..]);
            }
        }
        MeshData::new(layout, packed, indices, PrimitiveTopology::TriangleList)
            .map(Self)
            .map_err(StaticUnlitError::Mesh)
    }

    /// Packed vertex stride in bytes (12, 20, 28 or 36).
    pub fn stride(&self) -> u32 {
        self.0.layout.stride
    }

    /// Number of vertices.
    pub fn vertex_count(&self) -> u32 {
        self.0.vertex_count
    }

    /// Number of packed vertex bytes.
    pub fn vertex_bytes(&self) -> usize {
        self.0.vertex_data.len()
    }

    /// Number of index bytes, or zero for non-indexed geometry.
    pub fn index_bytes(&self) -> usize {
        self.0
            .indices
            .as_ref()
            .map_or(0, |indices| indices.as_bytes().len())
    }

    pub(super) fn into_mesh(self) -> MeshData {
        self.0
    }
}
