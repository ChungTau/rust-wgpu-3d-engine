//! [`MeshBuilder`]: builds a [`MeshData`] from separate attribute streams.

use super::{
    Indices, MeshData, MeshError, PrimitiveTopology, StandardVertex, VertexFormat, VertexLayout,
    VertexSemantic,
};

#[derive(Clone, Debug)]
struct CustomStream {
    id: u16,
    format: VertexFormat,
    shader_location: u32,
    bytes: Vec<u8>,
}

/// Builds a [`MeshData`] from separate attribute streams, interleaving them.
///
/// ```
/// use engine_core::{MeshBuilder, VertexFormat, VertexSemantic};
///
/// let mesh = MeshBuilder::new()
///     .positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
///     .custom(1, VertexFormat::Float32, 8, bytemuck::cast_slice(&[0.0f32, 0.5, 1.0]))
///     .indices_u16(&[0, 1, 2])
///     .build()
///     .unwrap();
/// assert_eq!(mesh.vertex_count, 3);
/// assert_eq!(mesh.layout.stride, 16);
/// assert!(mesh.layout.find(VertexSemantic::Custom(1)).is_some());
/// ```
#[derive(Clone, Debug, Default)]
pub struct MeshBuilder {
    positions: Option<Vec<[f32; 3]>>,
    normals: Option<Vec<[f32; 3]>>,
    uvs: Option<Vec<[f32; 2]>>,
    colors: Option<Vec<[f32; 4]>>,
    tangents: Option<Vec<[f32; 4]>>,
    custom: Vec<CustomStream>,
    indices: Option<Indices>,
    topology: PrimitiveTopology,
}

impl MeshBuilder {
    /// Creates an empty builder (triangle-list topology).
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets vertex positions (required). Their count defines the vertex
    /// count.
    #[must_use]
    pub fn positions(mut self, positions: &[[f32; 3]]) -> Self {
        self.positions = Some(positions.to_vec());
        self
    }

    /// Sets vertex normals (`Float32x3`, location 1).
    #[must_use]
    pub fn normals(mut self, normals: &[[f32; 3]]) -> Self {
        self.normals = Some(normals.to_vec());
        self
    }

    /// Sets texture coordinates set 0 (`Float32x2`, location 2).
    #[must_use]
    pub fn uvs(mut self, uvs: &[[f32; 2]]) -> Self {
        self.uvs = Some(uvs.to_vec());
        self
    }

    /// Sets linear vertex colours set 0 (`Float32x4`, location 3).
    #[must_use]
    pub fn colors(mut self, colors: &[[f32; 4]]) -> Self {
        self.colors = Some(colors.to_vec());
        self
    }

    /// Sets tangents (`Float32x4`, location 4).
    #[must_use]
    pub fn tangents(mut self, tangents: &[[f32; 4]]) -> Self {
        self.tangents = Some(tangents.to_vec());
        self
    }

    /// Adds an opaque application-defined attribute
    /// ([`VertexSemantic::Custom`]`(id)`) from raw bytes: one element of
    /// `format` per vertex, tightly packed, at the given shader location.
    /// The bytes are copied verbatim.
    #[must_use]
    pub fn custom(
        mut self,
        id: u16,
        format: VertexFormat,
        shader_location: u32,
        bytes: &[u8],
    ) -> Self {
        self.custom.push(CustomStream {
            id,
            format,
            shader_location,
            bytes: bytes.to_vec(),
        });
        self
    }

    /// Sets the index buffer.
    #[must_use]
    pub fn indices(mut self, indices: Indices) -> Self {
        self.indices = Some(indices);
        self
    }

    /// Sets 16-bit indices.
    #[must_use]
    pub fn indices_u16(self, indices: &[u16]) -> Self {
        self.indices(Indices::U16(indices.to_vec()))
    }

    /// Sets 32-bit indices.
    #[must_use]
    pub fn indices_u32(self, indices: &[u32]) -> Self {
        self.indices(Indices::U32(indices.to_vec()))
    }

    /// Sets the primitive topology (default: triangle list).
    #[must_use]
    pub fn topology(mut self, topology: PrimitiveTopology) -> Self {
        self.topology = topology;
        self
    }

    /// Checks that every provided stream has one element per position and
    /// returns the vertex count.
    fn check_counts(&self) -> Result<usize, MeshError> {
        let n = self
            .positions
            .as_ref()
            .ok_or(MeshError::MissingPosition)?
            .len();
        let check = |semantic, len: Option<usize>| match len {
            Some(actual) if actual != n => Err(MeshError::AttributeCountMismatch {
                semantic,
                expected: n,
                actual,
            }),
            _ => Ok(()),
        };
        check(VertexSemantic::Normal, self.normals.as_ref().map(Vec::len))?;
        check(VertexSemantic::TexCoord(0), self.uvs.as_ref().map(Vec::len))?;
        check(VertexSemantic::Color(0), self.colors.as_ref().map(Vec::len))?;
        check(
            VertexSemantic::Tangent,
            self.tangents.as_ref().map(Vec::len),
        )?;
        for stream in &self.custom {
            let semantic = VertexSemantic::Custom(stream.id);
            let size = stream.format.size() as usize;
            if stream.bytes.len() % size != 0 {
                return Err(MeshError::InvalidAttributeData {
                    semantic,
                    byte_len: stream.bytes.len(),
                    element_size: stream.format.size(),
                });
            }
            check(semantic, Some(stream.bytes.len() / size))?;
        }
        Ok(n)
    }

    /// Interleaves the streams into a mesh whose layout contains exactly the
    /// provided attributes, in the order position, normal, uv, colour,
    /// tangent, then custom attributes (in insertion order). Standard
    /// semantics use their standard shader locations.
    pub fn build(self) -> Result<MeshData, MeshError> {
        let n = self.check_counts()?;
        let mut builder =
            VertexLayout::builder().attribute(VertexSemantic::Position, VertexFormat::Float32x3);
        if self.normals.is_some() {
            builder = builder.attribute(VertexSemantic::Normal, VertexFormat::Float32x3);
        }
        if self.uvs.is_some() {
            builder = builder.attribute(VertexSemantic::TexCoord(0), VertexFormat::Float32x2);
        }
        if self.colors.is_some() {
            builder = builder.attribute(VertexSemantic::Color(0), VertexFormat::Float32x4);
        }
        if self.tangents.is_some() {
            builder = builder.attribute(VertexSemantic::Tangent, VertexFormat::Float32x4);
        }
        for stream in &self.custom {
            builder = builder.attribute_at(
                VertexSemantic::Custom(stream.id),
                stream.format,
                stream.shader_location,
            );
        }
        let layout = builder.build()?;
        let stride = layout.stride as usize;
        let len = stride
            .checked_mul(n)
            .ok_or(MeshError::TooManyVertices { count: n })?;
        let mut data = vec![0u8; len];

        let mut write = |semantic: VertexSemantic, bytes: &[u8]| {
            if let Some(attr) = layout.find(semantic) {
                let (offset, size) = (attr.offset as usize, attr.format.size() as usize);
                for (vertex, value) in data.chunks_exact_mut(stride).zip(bytes.chunks_exact(size)) {
                    vertex[offset..offset + size].copy_from_slice(value);
                }
            }
        };
        if let Some(p) = &self.positions {
            write(VertexSemantic::Position, bytemuck::cast_slice(p));
        }
        if let Some(v) = &self.normals {
            write(VertexSemantic::Normal, bytemuck::cast_slice(v));
        }
        if let Some(v) = &self.uvs {
            write(VertexSemantic::TexCoord(0), bytemuck::cast_slice(v));
        }
        if let Some(v) = &self.colors {
            write(VertexSemantic::Color(0), bytemuck::cast_slice(v));
        }
        if let Some(v) = &self.tangents {
            write(VertexSemantic::Tangent, bytemuck::cast_slice(v));
        }
        for stream in &self.custom {
            write(VertexSemantic::Custom(stream.id), &stream.bytes);
        }
        MeshData::new(layout, data, self.indices, self.topology)
    }

    /// Builds a mesh in the [standard layout](VertexLayout::standard),
    /// filling missing attributes with defaults:
    ///
    /// * normals — computed for triangle topologies (smooth, area-weighted
    ///   normals for indexed meshes; this equals flat normals for
    ///   non-indexed triangle lists), otherwise +Y;
    /// * texture coordinates — `(0, 0)`;
    /// * colours — opaque white.
    ///
    /// Tangents and custom attributes cannot be stored in the standard layout
    /// and cause [`MeshError::NotInStandardLayout`].
    pub fn build_standard(self) -> Result<MeshData, MeshError> {
        if self.tangents.is_some() {
            return Err(MeshError::NotInStandardLayout {
                semantic: VertexSemantic::Tangent,
            });
        }
        if let Some(stream) = self.custom.first() {
            return Err(MeshError::NotInStandardLayout {
                semantic: VertexSemantic::Custom(stream.id),
            });
        }
        let n = self.check_counts()?;
        let positions = self.positions.as_deref().unwrap_or_default();
        let vertices: Vec<StandardVertex> = (0..n)
            .map(|i| StandardVertex {
                position: positions[i],
                normal: self.normals.as_ref().map_or([0.0, 1.0, 0.0], |v| v[i]),
                uv: self.uvs.as_ref().map_or([0.0, 0.0], |v| v[i]),
                color: self.colors.as_ref().map_or([1.0; 4], |v| v[i]),
            })
            .collect();
        let mut mesh =
            MeshData::from_standard_vertices_with_topology(vertices, self.indices, self.topology)?;
        if self.normals.is_none() && mesh.topology.is_triangles() {
            mesh.compute_smooth_normals()?;
        }
        Ok(mesh)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::test_support::{quad_positions, triangle_builder};

    #[test]
    fn builder_stream_errors() {
        assert_eq!(MeshBuilder::new().build(), Err(MeshError::MissingPosition));
        assert_eq!(
            MeshBuilder::new().build_standard(),
            Err(MeshError::MissingPosition)
        );
        assert_eq!(
            MeshBuilder::new().positions(&[]).build(),
            Err(MeshError::EmptyMesh)
        );
        assert_eq!(
            triangle_builder().normals(&[[0.0, 0.0, 1.0]]).build(),
            Err(MeshError::AttributeCountMismatch {
                semantic: VertexSemantic::Normal,
                expected: 3,
                actual: 1
            })
        );
        assert_eq!(
            triangle_builder().uvs(&[[0.0; 2]; 4]).build_standard(),
            Err(MeshError::AttributeCountMismatch {
                semantic: VertexSemantic::TexCoord(0),
                expected: 3,
                actual: 4
            })
        );
        assert_eq!(
            triangle_builder()
                .custom(9, VertexFormat::Float32x2, 6, &[0u8; 20])
                .build(),
            Err(MeshError::InvalidAttributeData {
                semantic: VertexSemantic::Custom(9),
                byte_len: 20,
                element_size: 8
            })
        );
        assert_eq!(
            triangle_builder()
                .custom(9, VertexFormat::Float32, 6, &[0u8; 8])
                .build(),
            Err(MeshError::AttributeCountMismatch {
                semantic: VertexSemantic::Custom(9),
                expected: 3,
                actual: 2
            })
        );
        assert_eq!(
            triangle_builder()
                .custom(9, VertexFormat::Float32, 1, &[0u8; 12])
                .normals(&[[0.0; 3]; 3])
                .build(),
            Err(MeshError::DuplicateShaderLocation { location: 1 })
        );
        assert_eq!(
            triangle_builder().tangents(&[[0.0; 4]; 3]).build_standard(),
            Err(MeshError::NotInStandardLayout {
                semantic: VertexSemantic::Tangent
            })
        );
        assert_eq!(
            triangle_builder()
                .custom(2, VertexFormat::Float32, 9, &[0u8; 12])
                .build_standard(),
            Err(MeshError::NotInStandardLayout {
                semantic: VertexSemantic::Custom(2)
            })
        );
    }

    #[test]
    fn interleaving_is_correct() {
        let positions = quad_positions();
        let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        let colors = [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0; 4],
        ];
        let mesh = MeshBuilder::new()
            .positions(&positions)
            .uvs(&uvs)
            .colors(&colors)
            .indices_u16(&[0, 1, 2, 0, 2, 3])
            .build()
            .unwrap();
        assert_eq!(mesh.layout.stride, 12 + 8 + 16);
        assert_eq!(mesh.vertex_count, 4);
        assert_eq!(mesh.triangle_count(), 2);
        assert_eq!(mesh.find_offset(VertexSemantic::TexCoord(0)), 12);
        assert_eq!(mesh.find_offset(VertexSemantic::Color(0)), 20);
        assert_eq!(
            mesh.layout
                .find(VertexSemantic::Color(0))
                .unwrap()
                .shader_location,
            3
        );
        for i in 0..4 {
            let v = &mesh.vertex_data[i * 36..(i + 1) * 36];
            let floats: Vec<f32> = v
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_ne_bytes(*b))
                .collect();
            assert_eq!(&floats[0..3], &positions[i]);
            assert_eq!(&floats[3..5], &uvs[i]);
            assert_eq!(&floats[5..9], &colors[i]);
        }
        let read: Vec<[f32; 2]> = mesh
            .read_attribute(VertexSemantic::TexCoord(0))
            .unwrap()
            .collect();
        assert_eq!(read, uvs);
        let raw: Vec<&[u8]> = mesh
            .attribute_bytes(VertexSemantic::Color(0))
            .unwrap()
            .collect();
        assert_eq!(raw[1], bytemuck::bytes_of(&colors[1]));
    }

    impl MeshData {
        fn find_offset(&self, s: VertexSemantic) -> u32 {
            self.layout.find(s).unwrap().offset
        }
    }

    #[test]
    fn custom_attribute_round_trip() {
        let bytes: Vec<u8> = (0u8..12).collect();
        let mesh = triangle_builder()
            .normals(&[[0.0, 0.0, 1.0]; 3])
            .custom(42, VertexFormat::Unorm8x4, 9, &bytes)
            .build()
            .unwrap();
        let attr = mesh.layout.find(VertexSemantic::Custom(42)).unwrap();
        assert_eq!(attr.shader_location, 9);
        assert_eq!(attr.format, VertexFormat::Unorm8x4);
        assert_eq!(attr.offset, 24);
        let read: Vec<[u8; 4]> = mesh
            .read_attribute(VertexSemantic::Custom(42))
            .unwrap()
            .collect();
        assert_eq!(read, vec![[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]);
        let flat: Vec<u8> = mesh
            .attribute_bytes(VertexSemantic::Custom(42))
            .unwrap()
            .flatten()
            .copied()
            .collect();
        assert_eq!(flat, bytes);
    }

    #[test]
    fn build_standard_fills_defaults() {
        let mesh = triangle_builder()
            .indices_u32(&[0, 1, 2])
            .build_standard()
            .unwrap();
        assert!(mesh.layout.is_standard());
        let v: &[StandardVertex] = bytemuck::cast_slice(&mesh.vertex_data);
        for vertex in v {
            assert_eq!(vertex.normal, [0.0, 0.0, 1.0], "computed smooth normal");
            assert_eq!(vertex.uv, [0.0, 0.0]);
            assert_eq!(vertex.color, [1.0; 4]);
        }
        let points = triangle_builder()
            .topology(PrimitiveTopology::PointList)
            .build_standard()
            .unwrap();
        let v: &[StandardVertex] = bytemuck::cast_slice(&points.vertex_data);
        assert!(v.iter().all(|v| v.normal == [0.0, 1.0, 0.0]));
        assert_eq!(points.topology, PrimitiveTopology::PointList);
        let given = triangle_builder()
            .normals(&[[1.0, 0.0, 0.0]; 3])
            .build_standard()
            .unwrap();
        let v: &[StandardVertex] = bytemuck::cast_slice(&given.vertex_data);
        assert!(v.iter().all(|v| v.normal == [1.0, 0.0, 0.0]));
    }
}
