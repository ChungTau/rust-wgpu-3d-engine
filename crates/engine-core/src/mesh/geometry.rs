//! In-place geometry processing on [`MeshData`]: flat and smooth normal
//! generation, tangent generation, winding flips and affine transforms.

use glam::{Mat3, Mat4, Vec2, Vec3};

use super::{MeshData, MeshError, PrimitiveTopology, VertexFormat, VertexSemantic};

impl MeshData {
    /// Replaces the normals with per-face (flat) normals.
    ///
    /// Requires a `TriangleList` mesh with `Float32x3` position and normal
    /// attributes. Indexed meshes are first *unwelded*: every triangle gets
    /// its own three vertices and the index buffer is removed, because a
    /// shared vertex cannot carry different normals for different faces.
    /// Degenerate triangles get a +Y normal.
    pub fn compute_flat_normals(&mut self) -> Result<(), MeshError> {
        if self.topology != PrimitiveTopology::TriangleList {
            return Err(MeshError::UnsupportedTopology {
                operation: "compute_flat_normals",
                topology: self.topology,
            });
        }
        let positions = self.checked_positions()?;
        self.slot_with_format(VertexSemantic::Normal, VertexFormat::Float32x3)?;
        // One normal per element, in element order. After unwelding, element
        // `i` is vertex `i`, so the list maps 1:1 onto the new vertices.
        let normals: Vec<[f32; 3]> = self
            .triangles()
            .flat_map(|tri| {
                let [a, b, c] = tri.map(|i| positions[i as usize]);
                let n = (b - a).cross(c - a).normalize_or(Vec3::Y).to_array();
                [n, n, n]
            })
            .collect();
        if self.indices.is_some() {
            self.unweld();
        }
        self.write_attribute(VertexSemantic::Normal, 0, &normals)
    }

    /// Replaces the normals with smooth, area-weighted vertex normals.
    ///
    /// Requires a triangle topology with `Float32x3` position and normal
    /// attributes. Only vertices shared through the index buffer are
    /// smoothed; duplicated vertices (e.g. at UV seams) are treated
    /// independently. Vertices not used by any non-degenerate triangle get
    /// a +Y normal.
    pub fn compute_smooth_normals(&mut self) -> Result<(), MeshError> {
        if !self.topology.is_triangles() {
            return Err(MeshError::UnsupportedTopology {
                operation: "compute_smooth_normals",
                topology: self.topology,
            });
        }
        let positions = self.checked_positions()?;
        self.slot_with_format(VertexSemantic::Normal, VertexFormat::Float32x3)?;
        let mut accum = vec![Vec3::ZERO; positions.len()];
        for tri in self.triangles() {
            let [a, b, c] = tri.map(|i| positions[i as usize]);
            let face = (b - a).cross(c - a);
            for i in tri {
                accum[i as usize] += face;
            }
        }
        let normals: Vec<[f32; 3]> = accum
            .into_iter()
            .map(|n| n.normalize_or(Vec3::Y).to_array())
            .collect();
        self.write_attribute(VertexSemantic::Normal, 0, &normals)
    }

    /// Computes per-vertex tangents for normal mapping.
    ///
    /// Requires a triangle topology and `Position: Float32x3`,
    /// `Normal: Float32x3`, `TexCoord(0): Float32x2` and `Tangent: Float32x4`
    /// attributes. Per-triangle tangents (direction of increasing u) and
    /// bitangents (direction of increasing v) are accumulated per vertex,
    /// then the tangent is orthogonalised against the normal (Gram–Schmidt).
    /// The `w` component (±1) is chosen so that
    /// `cross(normal, tangent.xyz) * w` points towards increasing v. Vertices
    /// without usable UVs get an arbitrary tangent perpendicular to the
    /// normal and `w = 1`.
    pub fn compute_tangents(&mut self) -> Result<(), MeshError> {
        if !self.topology.is_triangles() {
            return Err(MeshError::UnsupportedTopology {
                operation: "compute_tangents",
                topology: self.topology,
            });
        }
        let positions = self.checked_positions()?;
        self.slot_with_format(VertexSemantic::Normal, VertexFormat::Float32x3)?;
        self.slot_with_format(VertexSemantic::TexCoord(0), VertexFormat::Float32x2)?;
        self.slot_with_format(VertexSemantic::Tangent, VertexFormat::Float32x4)?;
        let normals: Vec<Vec3> = self
            .read_attribute::<[f32; 3]>(VertexSemantic::Normal)?
            .map(Vec3::from_array)
            .collect();
        let uvs: Vec<Vec2> = self
            .read_attribute::<[f32; 2]>(VertexSemantic::TexCoord(0))?
            .map(Vec2::from_array)
            .collect();

        let mut tangents = vec![Vec3::ZERO; positions.len()];
        let mut bitangents = vec![Vec3::ZERO; positions.len()];
        for tri in self.triangles() {
            let [i0, i1, i2] = tri.map(|i| i as usize);
            let e1 = positions[i1] - positions[i0];
            let e2 = positions[i2] - positions[i0];
            let d1 = uvs[i1] - uvs[i0];
            let d2 = uvs[i2] - uvs[i0];
            let det = d1.x * d2.y - d2.x * d1.y;
            if det.abs() <= f32::EPSILON {
                continue;
            }
            let r = 1.0 / det;
            let t = (e1 * d2.y - e2 * d1.y) * r;
            let b = (e2 * d1.x - e1 * d2.x) * r;
            for i in [i0, i1, i2] {
                tangents[i] += t;
                bitangents[i] += b;
            }
        }
        let out: Vec<[f32; 4]> = normals
            .iter()
            .zip(tangents.iter().zip(&bitangents))
            .map(|(&n, (&t, &b))| {
                let n = n.normalize_or(Vec3::Y);
                let tangent = (t - n * n.dot(t))
                    .try_normalize()
                    .unwrap_or_else(|| n.any_orthonormal_vector());
                let w = if n.cross(tangent).dot(b) < 0.0 {
                    -1.0
                } else {
                    1.0
                };
                tangent.extend(w).to_array()
            })
            .collect();
        self.write_attribute(VertexSemantic::Tangent, 0, &out)
    }

    /// A copy of this mesh whose layout also has a `Tangent: Float32x4`
    /// attribute (at the standard tangent location, after the existing
    /// attributes), filled with zeros. Returns an unchanged copy if the
    /// layout has a tangent already. Fill it with
    /// [`MeshData::compute_tangents`] or
    /// [`write_attribute`](MeshData::write_attribute).
    pub fn with_tangent_attribute(&self) -> Result<MeshData, MeshError> {
        if self.layout.find(VertexSemantic::Tangent).is_some() {
            return Ok(self.clone());
        }
        let mut builder = super::VertexLayout::builder();
        for attribute in &self.layout.attributes {
            builder = builder.attribute_at(
                attribute.semantic,
                attribute.format,
                attribute.shader_location,
            );
        }
        let layout = builder
            .attribute(VertexSemantic::Tangent, VertexFormat::Float32x4)
            .build()?;
        let (old, new) = (self.layout.stride as usize, layout.stride as usize);
        let count = self.vertex_count as usize;
        let mut data = vec![
            0u8;
            new.checked_mul(count)
                .ok_or(MeshError::TooManyVertices { count })?
        ];
        for (src, dst) in self
            .vertex_data
            .chunks_exact(old)
            .zip(data.chunks_exact_mut(new))
        {
            for (from, to) in self.layout.attributes.iter().zip(&layout.attributes) {
                let size = from.format.size() as usize;
                let (a, b) = (from.offset as usize, to.offset as usize);
                dst[b..b + size].copy_from_slice(&src[a..a + size]);
            }
        }
        MeshData::new(layout, data, self.indices.clone(), self.topology)
    }

    /// Reverses the winding of every triangle (front faces become back
    /// faces). Normals are not changed. No-op for points and lines;
    /// triangle strips are not supported.
    pub fn flip_winding(&mut self) -> Result<(), MeshError> {
        match self.topology {
            PrimitiveTopology::PointList
            | PrimitiveTopology::LineList
            | PrimitiveTopology::LineStrip => Ok(()),
            PrimitiveTopology::TriangleStrip => Err(MeshError::UnsupportedTopology {
                operation: "flip_winding",
                topology: self.topology,
            }),
            PrimitiveTopology::TriangleList => {
                self.validate()?;
                let triangles = self.triangle_count();
                match &mut self.indices {
                    Some(indices) => {
                        for t in 0..triangles {
                            indices.swap(3 * t + 1, 3 * t + 2);
                        }
                    }
                    None => {
                        let stride = self.layout.stride as usize;
                        for tri in self.vertex_data.chunks_exact_mut(3 * stride) {
                            let (_, rest) = tri.split_at_mut(stride);
                            let (b, c) = rest.split_at_mut(stride);
                            b.swap_with_slice(c);
                        }
                    }
                }
                Ok(())
            }
        }
    }

    /// Applies an affine transform to the geometry in place (e.g. a
    /// [`conversion_matrix`](crate::coords::conversion_matrix) or a baked
    /// node transform).
    ///
    /// Positions are transformed as points, `Float32x3` normals with the
    /// normal matrix (and re-normalised), and `Float32x4` tangents with the
    /// upper 3×3 (re-normalised). If the matrix mirrors geometry (negative
    /// determinant), triangle winding is reversed and tangent handedness
    /// flipped so front faces and tangent frames stay correct. Attributes in
    /// other formats are left unchanged. Triangle strips cannot be mirrored.
    pub fn transform(&mut self, matrix: &Mat4) -> Result<(), MeshError> {
        let positions = self.checked_positions()?;
        let linear = Mat3::from_mat4(*matrix);
        let mirrored = linear.determinant() < 0.0;
        if mirrored && self.topology == PrimitiveTopology::TriangleStrip {
            return Err(MeshError::UnsupportedTopology {
                operation: "transform (mirroring)",
                topology: self.topology,
            });
        }
        let new_positions: Vec<[f32; 3]> = positions
            .iter()
            .map(|&p| matrix.transform_point3(p).to_array())
            .collect();
        self.write_attribute(VertexSemantic::Position, 0, &new_positions)?;

        if self
            .slot_with_format(VertexSemantic::Normal, VertexFormat::Float32x3)
            .is_ok()
        {
            let normal_matrix = crate::transform::normal_matrix(matrix);
            let normals: Vec<[f32; 3]> = self
                .read_attribute::<[f32; 3]>(VertexSemantic::Normal)?
                .map(|n| {
                    (normal_matrix * Vec3::from_array(n))
                        .normalize_or_zero()
                        .to_array()
                })
                .collect();
            self.write_attribute(VertexSemantic::Normal, 0, &normals)?;
        }
        if self
            .slot_with_format(VertexSemantic::Tangent, VertexFormat::Float32x4)
            .is_ok()
        {
            let sign = if mirrored { -1.0 } else { 1.0 };
            let tangents: Vec<[f32; 4]> = self
                .read_attribute::<[f32; 4]>(VertexSemantic::Tangent)?
                .map(|[x, y, z, w]| {
                    let t = (linear * Vec3::new(x, y, z)).normalize_or_zero();
                    t.extend(w * sign).to_array()
                })
                .collect();
            self.write_attribute(VertexSemantic::Tangent, 0, &tangents)?;
        }
        if mirrored {
            self.flip_winding()?;
        }
        Ok(())
    }

    /// Duplicates vertices so that every element has its own vertex, then
    /// drops the index buffer. Assumes a validated mesh.
    fn unweld(&mut self) {
        let Some(indices) = self.indices.take() else {
            return;
        };
        let stride = self.layout.stride as usize;
        let mut data = Vec::with_capacity(indices.len() * stride);
        for i in indices.iter() {
            let start = i as usize * stride;
            data.extend_from_slice(&self.vertex_data[start..start + stride]);
        }
        self.vertex_data = data;
        // `validate` guarantees indices.len() fits the original u32 range of
        // index buffers produced by this crate; saturate defensively.
        self.vertex_count = u32::try_from(indices.len()).unwrap_or(u32::MAX);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::MeshBuilder;
    use crate::mesh::test_support::{quad_positions, triangle_builder};
    use crate::test_util::*;

    #[test]
    fn known_triangle_normals() {
        // CCW in the XY plane seen from +Z: normal +Z.
        let mut mesh = triangle_builder().normals(&[[0.0; 3]; 3]).build().unwrap();
        mesh.compute_flat_normals().unwrap();
        let normals: Vec<[f32; 3]> = mesh
            .read_attribute(VertexSemantic::Normal)
            .unwrap()
            .collect();
        assert_eq!(normals, vec![[0.0, 0.0, 1.0]; 3]);

        // Reverse winding: -Z.
        let mut mesh = triangle_builder()
            .normals(&[[0.0; 3]; 3])
            .indices_u16(&[0, 2, 1])
            .build()
            .unwrap();
        mesh.compute_smooth_normals().unwrap();
        let normals: Vec<[f32; 3]> = mesh
            .read_attribute(VertexSemantic::Normal)
            .unwrap()
            .collect();
        assert_eq!(normals, vec![[0.0, 0.0, -1.0]; 3]);
    }

    #[test]
    fn smooth_normals_average_shared_vertices() {
        // Two triangles folded at 90° along the X axis share vertices 0 and 1.
        let mut mesh = MeshBuilder::new()
            .positions(&[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ])
            .normals(&[[0.0; 3]; 4])
            .indices_u16(&[0, 1, 2, 0, 3, 1])
            .build()
            .unwrap();
        mesh.compute_smooth_normals().unwrap();
        let n: Vec<Vec3> = mesh
            .read_attribute::<[f32; 3]>(VertexSemantic::Normal)
            .unwrap()
            .map(Vec3::from_array)
            .collect();
        assert_vec3(n[2], Vec3::Z, EPS);
        assert_vec3(n[3], Vec3::Y, EPS);
        assert_vec3(n[0], Vec3::new(0.0, 1.0, 1.0).normalize(), EPS);
        assert_vec3(n[1], Vec3::new(0.0, 1.0, 1.0).normalize(), EPS);
    }

    #[test]
    fn flat_normals_unweld_indexed_meshes() {
        let mut mesh = MeshBuilder::new()
            .positions(&[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ])
            .indices_u16(&[0, 1, 2, 0, 3, 1])
            .build_standard()
            .unwrap();
        mesh.compute_flat_normals().unwrap();
        assert!(mesh.indices.is_none());
        assert_eq!(mesh.vertex_count, 6);
        assert!(mesh.validate().is_ok());
        let n: Vec<[f32; 3]> = mesh
            .read_attribute(VertexSemantic::Normal)
            .unwrap()
            .collect();
        assert_eq!(&n[..3], &[[0.0, 0.0, 1.0]; 3]);
        assert_eq!(&n[3..], &[[0.0, 1.0, 0.0]; 3]);
        let p: Vec<Vec3> = mesh.positions().collect();
        assert_eq!(p[3], Vec3::ZERO);
        assert_eq!(p[4], Vec3::Z);
    }

    #[test]
    fn tangents_on_quad() {
        let mut mesh = MeshBuilder::new()
            .positions(&quad_positions())
            .normals(&[[0.0, 0.0, 1.0]; 4])
            .uvs(&[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
            .tangents(&[[0.0; 4]; 4])
            .indices_u16(&[0, 1, 2, 0, 2, 3])
            .build()
            .unwrap();
        mesh.compute_tangents().unwrap();
        let tangents: Vec<[f32; 4]> = mesh
            .read_attribute(VertexSemantic::Tangent)
            .unwrap()
            .collect();
        for [x, y, z, w] in tangents {
            let t = Vec3::new(x, y, z);
            // u increases along +X.
            assert_vec3(t, Vec3::X, EPS);
            // v increases downwards (-Y): bitangent = cross(N, T) * w = -Y.
            assert_vec3(Vec3::Z.cross(t) * w, Vec3::NEG_Y, EPS);
        }

        // Missing Tangent attribute.
        let mut standard = MeshBuilder::new()
            .positions(&quad_positions())
            .indices_u16(&[0, 1, 2, 0, 2, 3])
            .build_standard()
            .unwrap();
        assert_eq!(
            standard.compute_tangents(),
            Err(MeshError::MissingAttribute {
                semantic: VertexSemantic::Tangent
            })
        );
    }

    #[test]
    fn a_tangent_attribute_is_added_without_touching_the_rest() {
        let standard = MeshBuilder::new()
            .positions(&quad_positions())
            .uvs(&[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
            .indices_u16(&[0, 1, 2, 0, 2, 3])
            .build_standard()
            .unwrap();
        let mut mesh = standard.with_tangent_attribute().unwrap();
        assert_eq!(mesh.vertex_count, standard.vertex_count);
        assert_eq!(mesh.indices, standard.indices);
        assert_eq!(mesh.layout.stride, standard.layout.stride + 16);
        let tangent = mesh.layout.find(VertexSemantic::Tangent).unwrap();
        assert_eq!(tangent.shader_location, crate::mesh::LOCATION_TANGENT);
        for semantic in [
            VertexSemantic::Position,
            VertexSemantic::Normal,
            VertexSemantic::TexCoord(0),
            VertexSemantic::Color(0),
        ] {
            let a: Vec<[f32; 4]> = standard
                .layout
                .find(semantic)
                .map(|_| read4(&standard, semantic))
                .unwrap();
            assert_eq!(read4(&mesh, semantic), a, "{semantic}");
        }
        assert!(
            mesh.read_attribute::<[f32; 4]>(VertexSemantic::Tangent)
                .unwrap()
                .all(|t| t == [0.0; 4])
        );
        mesh.compute_tangents().unwrap();
        // u grows along +X on this quad.
        for [x, y, z, w] in mesh
            .read_attribute::<[f32; 4]>(VertexSemantic::Tangent)
            .unwrap()
        {
            assert_f32(x, 1.0, EPS);
            assert_f32(y.abs() + z.abs(), 0.0, EPS);
            assert_eq!(w.abs(), 1.0);
        }
        // A mesh that has tangents is returned unchanged.
        assert_eq!(mesh.with_tangent_attribute().unwrap(), mesh);
    }

    /// The first (up to) four floats of `semantic` in every vertex.
    fn read4(mesh: &MeshData, semantic: VertexSemantic) -> Vec<[f32; 4]> {
        let attribute = mesh.layout.find(semantic).unwrap();
        let floats = attribute.format.size() as usize / 4;
        mesh.vertex_data
            .chunks_exact(mesh.layout.stride as usize)
            .map(|v| {
                let mut out = [0.0; 4];
                for (i, slot) in out.iter_mut().enumerate().take(floats) {
                    let at = attribute.offset as usize + i * 4;
                    *slot = f32::from_ne_bytes([v[at], v[at + 1], v[at + 2], v[at + 3]]);
                }
                out
            })
            .collect()
    }

    #[test]
    fn tangents_with_degenerate_uvs_are_perpendicular() {
        let mut mesh = MeshBuilder::new()
            .positions(&quad_positions()[..3])
            .normals(&[[0.0, 0.0, 1.0]; 3])
            .uvs(&[[0.0, 0.0]; 3])
            .tangents(&[[0.0; 4]; 3])
            .build()
            .unwrap();
        mesh.compute_tangents().unwrap();
        for [x, y, z, w] in mesh
            .read_attribute::<[f32; 4]>(VertexSemantic::Tangent)
            .unwrap()
        {
            let t = Vec3::new(x, y, z);
            assert_f32(t.length(), 1.0, EPS);
            assert_f32(t.dot(Vec3::Z), 0.0, EPS);
            assert_eq!(w, 1.0);
        }
    }

    #[test]
    fn flip_winding_indexed_and_not() {
        let mut indexed = triangle_builder()
            .indices_u16(&[0, 1, 2])
            .build_standard()
            .unwrap();
        indexed.flip_winding().unwrap();
        assert_eq!(
            indexed.indices.as_ref().unwrap().iter().collect::<Vec<_>>(),
            vec![0, 2, 1]
        );

        let mut plain = triangle_builder().build_standard().unwrap();
        plain.flip_winding().unwrap();
        let p: Vec<Vec3> = plain.positions().collect();
        assert_eq!(p, vec![Vec3::ZERO, Vec3::Y, Vec3::X]);
    }

    #[test]
    fn transform_mirrors_correctly() {
        let mut mesh = MeshBuilder::new()
            .positions(&quad_positions())
            .normals(&[[0.0, 0.0, 1.0]; 4])
            .uvs(&[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
            .tangents(&[[0.0; 4]; 4])
            .indices_u16(&[0, 1, 2, 0, 2, 3])
            .build()
            .unwrap();
        mesh.compute_tangents().unwrap();
        // Mirror across the XY plane: the quad now faces -Z.
        let mirror = Mat4::from_scale(Vec3::new(1.0, 1.0, -1.0))
            * Mat4::from_translation(Vec3::new(0.0, 0.0, 2.0));
        mesh.transform(&mirror).unwrap();
        let p: Vec<Vec3> = mesh.positions().collect();
        assert_vec3(p[0], Vec3::new(-1.0, -1.0, -2.0), EPS);
        let normals: Vec<Vec3> = mesh
            .read_attribute::<[f32; 3]>(VertexSemantic::Normal)
            .unwrap()
            .map(Vec3::from_array)
            .collect();
        for (tri, n) in mesh.triangles().zip(normals.iter()) {
            let [a, b, c] = tri.map(|i| p[i as usize]);
            let face = (b - a).cross(c - a).normalize();
            assert_vec3(face, Vec3::NEG_Z, EPS);
            assert_vec3(*n, Vec3::NEG_Z, EPS);
        }
        // Tangent frame still satisfies the documented convention.
        for [x, y, z, w] in mesh
            .read_attribute::<[f32; 4]>(VertexSemantic::Tangent)
            .unwrap()
        {
            let t = Vec3::new(x, y, z);
            assert_vec3(t, Vec3::X, EPS);
            assert_vec3(Vec3::NEG_Z.cross(t) * w, Vec3::NEG_Y, EPS);
        }

        // A plain rotation keeps winding.
        let mut rotated = triangle_builder()
            .indices_u16(&[0, 1, 2])
            .build_standard()
            .unwrap();
        rotated
            .transform(&Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2))
            .unwrap();
        assert_eq!(
            rotated.indices.as_ref().unwrap().iter().collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        let n: Vec<[f32; 3]> = rotated
            .read_attribute(VertexSemantic::Normal)
            .unwrap()
            .collect();
        assert_vec3(Vec3::from_array(n[0]), Vec3::X, EPS);
    }
}
