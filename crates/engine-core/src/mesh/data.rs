//! [`MeshData`]: the geometry container, its constructors, validation and
//! primitive iteration.

use super::{Indices, MeshError, PrimitiveTopology, StandardVertex, VertexLayout};

/// CPU-side geometry: interleaved vertex bytes, optional indices and a
/// topology.
///
/// Fields are public for zero-cost access by renderers; after editing them
/// directly, call [`MeshData::validate`]. Accessors that read through the
/// layout return errors instead of panicking on inconsistent data.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshData {
    /// Describes how each vertex is laid out in `vertex_data`.
    pub layout: VertexLayout,
    /// Interleaved vertex bytes (`layout.stride × vertex_count` bytes,
    /// native endian).
    pub vertex_data: Vec<u8>,
    /// Number of vertices.
    pub vertex_count: u32,
    /// Optional index buffer.
    pub indices: Option<Indices>,
    /// How elements form primitives.
    pub topology: PrimitiveTopology,
}

impl MeshData {
    /// Creates a mesh from raw interleaved bytes and validates it. The vertex
    /// count is `vertex_data.len() / layout.stride`.
    pub fn new(
        layout: VertexLayout,
        vertex_data: Vec<u8>,
        indices: Option<Indices>,
        topology: PrimitiveTopology,
    ) -> Result<Self, MeshError> {
        layout.validate()?;
        let stride = layout.stride as usize;
        if !vertex_data.len().is_multiple_of(stride) {
            return Err(MeshError::VertexDataNotMultipleOfStride {
                len: vertex_data.len(),
                stride: layout.stride,
            });
        }
        let count = vertex_data.len() / stride;
        let vertex_count =
            u32::try_from(count).map_err(|_| MeshError::TooManyVertices { count })?;
        let mesh = Self {
            layout,
            vertex_data,
            vertex_count,
            indices,
            topology,
        };
        mesh.validate()?;
        Ok(mesh)
    }

    /// Creates a triangle-list mesh in the [standard
    /// layout](VertexLayout::standard) and validates it.
    pub fn from_standard_vertices(
        vertices: Vec<StandardVertex>,
        indices: Option<Indices>,
    ) -> Result<Self, MeshError> {
        Self::from_standard_vertices_with_topology(
            vertices,
            indices,
            PrimitiveTopology::TriangleList,
        )
    }

    /// Like [`MeshData::from_standard_vertices`] with an explicit topology.
    pub fn from_standard_vertices_with_topology(
        vertices: Vec<StandardVertex>,
        indices: Option<Indices>,
        topology: PrimitiveTopology,
    ) -> Result<Self, MeshError> {
        let vertex_data = bytemuck::cast_slice::<StandardVertex, u8>(&vertices).to_vec();
        Self::new(VertexLayout::standard(), vertex_data, indices, topology)
    }

    /// Builds a standard-layout mesh without validation. Used by the
    /// procedural generators, whose output is validated by tests.
    pub(crate) fn from_standard_unchecked(vertices: &[StandardVertex], indices: Vec<u32>) -> Self {
        Self {
            layout: VertexLayout::standard(),
            vertex_data: bytemuck::cast_slice(vertices).to_vec(),
            vertex_count: vertices.len() as u32,
            indices: Some(Indices::from_u32_compact(indices)),
            topology: PrimitiveTopology::TriangleList,
        }
    }

    /// Checks the mesh for consistency:
    ///
    /// * the layout is [valid](VertexLayout::validate);
    /// * there is at least one vertex (and at least one index if indexed);
    /// * `vertex_data.len() == stride × vertex_count`;
    /// * every index is `< vertex_count`;
    /// * a 16-bit [`TriangleStrip`](PrimitiveTopology::TriangleStrip) or
    ///   [`LineStrip`](PrimitiveTopology::LineStrip) has no index 65 535,
    ///   which the GPU reads as a primitive restart
    ///   ([`MeshError::StripRestartIndex`]; use [`Indices::compact`]);
    /// * the element count forms whole primitives: a multiple of 3 for
    ///   triangle lists, of 2 for line lists, at least 3 for triangle strips
    ///   and at least 2 for line strips.
    pub fn validate(&self) -> Result<(), MeshError> {
        self.layout.validate()?;
        if self.vertex_count == 0 {
            return Err(MeshError::EmptyMesh);
        }
        let expected = u64::from(self.layout.stride) * u64::from(self.vertex_count);
        if expected != self.vertex_data.len() as u64 {
            return Err(MeshError::VertexDataLength {
                expected: usize::try_from(expected).unwrap_or(usize::MAX),
                actual: self.vertex_data.len(),
            });
        }
        if let Some(indices) = &self.indices {
            if indices.is_empty() {
                return Err(MeshError::EmptyMesh);
            }
            if let Some(index) = indices.iter().find(|&i| i >= self.vertex_count) {
                return Err(MeshError::IndexOutOfRange {
                    index,
                    vertex_count: self.vertex_count,
                });
            }
            // 32-bit strips need no check: the range check above already
            // rules out 0xFFFF_FFFF, because `vertex_count` is a `u32`.
            let strip = matches!(
                self.topology,
                PrimitiveTopology::TriangleStrip | PrimitiveTopology::LineStrip
            );
            if strip {
                if let Indices::U16(values) = indices {
                    if values.contains(&u16::MAX) {
                        return Err(MeshError::StripRestartIndex);
                    }
                }
            }
        }
        let count = self.element_count();
        let whole = match self.topology {
            PrimitiveTopology::PointList => true,
            PrimitiveTopology::LineList => count.is_multiple_of(2),
            PrimitiveTopology::LineStrip => count >= 2,
            PrimitiveTopology::TriangleList => count.is_multiple_of(3),
            PrimitiveTopology::TriangleStrip => count >= 3,
        };
        if !whole {
            return Err(MeshError::InvalidElementCount {
                topology: self.topology,
                count,
            });
        }
        Ok(())
    }

    /// Number of elements the GPU draws: the index count when indexed,
    /// otherwise the vertex count.
    #[inline]
    pub fn element_count(&self) -> usize {
        match &self.indices {
            Some(indices) => indices.len(),
            None => self.vertex_count as usize,
        }
    }

    /// Number of triangles (0 for point and line topologies).
    pub fn triangle_count(&self) -> usize {
        let n = self.element_count();
        match self.topology {
            PrimitiveTopology::TriangleList => n / 3,
            PrimitiveTopology::TriangleStrip => n.saturating_sub(2),
            _ => 0,
        }
    }

    /// Iterates over triangles as vertex-index triples, with strip winding
    /// normalised so every triangle has the facing of the first. Empty for
    /// point and line topologies.
    pub fn triangles(&self) -> impl Iterator<Item = [u32; 3]> + Clone + '_ {
        let strip = self.topology == PrimitiveTopology::TriangleStrip;
        (0..self.triangle_count()).map(move |t| {
            if strip {
                let (a, b, c) = (self.element(t), self.element(t + 1), self.element(t + 2));
                if t % 2 == 0 {
                    [a, b, c]
                } else {
                    [b, a, c]
                }
            } else {
                [
                    self.element(3 * t),
                    self.element(3 * t + 1),
                    self.element(3 * t + 2),
                ]
            }
        })
    }

    /// The vertex index of element `i` (identity when not indexed).
    #[inline]
    fn element(&self, i: usize) -> u32 {
        match &self.indices {
            Some(indices) => indices.get(i).unwrap_or(0),
            None => i as u32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;
    use glam::Vec3;

    #[test]
    fn mesh_validation_errors() {
        let layout = VertexLayout::standard();
        let one_triangle = vec![StandardVertex::zeroed(); 3];

        assert_eq!(
            MeshData::from_standard_vertices(vec![], None),
            Err(MeshError::EmptyMesh)
        );
        assert_eq!(
            MeshData::from_standard_vertices(one_triangle.clone(), Some(Indices::U16(vec![]))),
            Err(MeshError::EmptyMesh)
        );
        assert_eq!(
            MeshData::new(
                layout.clone(),
                vec![0; 50],
                None,
                PrimitiveTopology::TriangleList
            ),
            Err(MeshError::VertexDataNotMultipleOfStride {
                len: 50,
                stride: 48
            })
        );
        assert_eq!(
            MeshData::from_standard_vertices(
                one_triangle.clone(),
                Some(Indices::U32(vec![0, 1, 3]))
            ),
            Err(MeshError::IndexOutOfRange {
                index: 3,
                vertex_count: 3
            })
        );
        assert_eq!(
            MeshData::from_standard_vertices(
                one_triangle.clone(),
                Some(Indices::U16(vec![0, 1, 2, 0]))
            ),
            Err(MeshError::InvalidElementCount {
                topology: PrimitiveTopology::TriangleList,
                count: 4
            })
        );
        assert_eq!(
            MeshData::from_standard_vertices(vec![StandardVertex::zeroed(); 4], None),
            Err(MeshError::InvalidElementCount {
                topology: PrimitiveTopology::TriangleList,
                count: 4
            })
        );
        assert_eq!(
            MeshData::from_standard_vertices_with_topology(
                one_triangle.clone(),
                None,
                PrimitiveTopology::LineList
            ),
            Err(MeshError::InvalidElementCount {
                topology: PrimitiveTopology::LineList,
                count: 3
            })
        );
        assert_eq!(
            MeshData::from_standard_vertices_with_topology(
                vec![StandardVertex::zeroed(); 2],
                None,
                PrimitiveTopology::TriangleStrip
            ),
            Err(MeshError::InvalidElementCount {
                topology: PrimitiveTopology::TriangleStrip,
                count: 2
            })
        );
        assert_eq!(
            MeshData::from_standard_vertices_with_topology(
                vec![StandardVertex::zeroed(); 1],
                None,
                PrimitiveTopology::LineStrip
            ),
            Err(MeshError::InvalidElementCount {
                topology: PrimitiveTopology::LineStrip,
                count: 1
            })
        );
        // Inconsistent public fields.
        let mut mesh = MeshData::from_standard_vertices(one_triangle, None).unwrap();
        mesh.vertex_count = 6;
        assert_eq!(
            mesh.validate(),
            Err(MeshError::VertexDataLength {
                expected: 288,
                actual: 144
            })
        );
        mesh.vertex_count = 3;
        mesh.layout.stride = 0;
        assert_eq!(mesh.validate(), Err(MeshError::InvalidStride { stride: 0 }));
        // Points need no particular count.
        assert!(MeshData::from_standard_vertices_with_topology(
            vec![StandardVertex::zeroed(); 5],
            None,
            PrimitiveTopology::PointList
        )
        .is_ok());
    }

    #[test]
    fn strip_triangles_keep_facing() {
        let mesh = MeshData::from_standard_vertices_with_topology(
            [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [2.0, 0.0]]
                .iter()
                .map(|&[x, y]| {
                    StandardVertex::new([x, y, 0.0], [0.0, 0.0, 1.0], [0.0; 2], [1.0; 4])
                })
                .collect(),
            None,
            PrimitiveTopology::TriangleStrip,
        )
        .unwrap();
        let tris: Vec<[u32; 3]> = mesh.triangles().collect();
        assert_eq!(tris, vec![[0, 1, 2], [2, 1, 3], [2, 3, 4]]);
        let p: Vec<Vec3> = mesh.positions().collect();
        let facing: Vec<f32> = tris
            .iter()
            .map(|t| {
                (p[t[1] as usize] - p[t[0] as usize])
                    .cross(p[t[2] as usize] - p[t[0] as usize])
                    .z
            })
            .collect();
        assert!(facing.iter().all(|&z| z < 0.0) || facing.iter().all(|&z| z > 0.0));
        assert_eq!(mesh.triangle_count(), 3);
    }

    #[test]
    fn sixteen_bit_strips_reject_the_restart_index() {
        // 65 536 vertices, so index 65 535 passes the range check.
        let vertices = vec![StandardVertex::zeroed(); 1 << 16];
        let strips = [
            PrimitiveTopology::TriangleStrip,
            PrimitiveTopology::LineStrip,
        ];
        let lists = [
            PrimitiveTopology::TriangleList,
            PrimitiveTopology::LineList,
            PrimitiveTopology::PointList,
        ];
        let make = |indices: Indices, topology| {
            MeshData::from_standard_vertices_with_topology(
                vertices.clone(),
                Some(indices),
                topology,
            )
        };
        let lists_indices = || Indices::U16(vec![0, 1, 65535, 2, 3, 65535]);

        for topology in strips {
            // Through `new`.
            assert_eq!(
                make(Indices::U16(vec![0, 1, 65535]), topology),
                Err(MeshError::StripRestartIndex),
                "{topology:?}"
            );
            // Through `validate` on edited public fields.
            let mut mesh = make(Indices::U16(vec![0, 1, 2]), topology).unwrap();
            mesh.indices = Some(Indices::U16(vec![0, 1, 65535]));
            assert_eq!(mesh.validate(), Err(MeshError::StripRestartIndex));
            // 32-bit strips keep 65 535 as an ordinary vertex.
            let mesh = make(Indices::U32(vec![0, 1, 65535]), topology).unwrap();
            assert_eq!(mesh.validate(), Ok(()));
            if topology == PrimitiveTopology::TriangleStrip {
                assert_eq!(mesh.triangles().collect::<Vec<_>>(), vec![[0, 1, 65535]]);
            }
            // `Indices::compact` picks 32-bit indices for it.
            let compact = Indices::compact(vec![0, 1, 65535], topology);
            assert!(matches!(compact, Indices::U32(_)));
            assert!(make(compact, topology).is_ok());
        }
        // Lists have no restart: 65 535 is an ordinary 16-bit index.
        for topology in lists {
            assert!(make(lists_indices(), topology).is_ok(), "{topology:?}");
        }
    }
}
