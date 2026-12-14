//! Attribute access on [`MeshData`]: reading positions and bounds, and
//! reading or writing individual attributes through the layout.

use std::mem::size_of;

use bytemuck::Pod;
use glam::{Mat4, Vec3};

use super::{MeshData, MeshError, VertexFormat, VertexSemantic};
use crate::bounds::{Aabb, BoundingSphere};

/// Location of one attribute within each vertex, checked against the stride.
#[derive(Clone, Copy)]
pub(super) struct AttributeSlot {
    offset: usize,
    size: usize,
    format: VertexFormat,
}

impl MeshData {
    /// Iterates over vertex positions. Yields nothing if the layout has no
    /// `Float32x3` position attribute.
    pub fn positions(&self) -> impl Iterator<Item = Vec3> + Clone + '_ {
        let slot = self
            .slot(VertexSemantic::Position)
            .ok()
            .filter(|s| s.format == VertexFormat::Float32x3);
        let (data, offset): (&[u8], usize) = match slot {
            Some(s) => (&self.vertex_data, s.offset),
            None => (&[], 0),
        };
        data.chunks_exact((self.layout.stride as usize).max(1))
            .map(move |v| Vec3::from_array(read_pod::<[f32; 3]>(v, offset)))
    }

    /// The axis-aligned bounds of all vertex positions.
    pub fn bounds(&self) -> Aabb {
        Aabb::from_points(self.positions())
    }

    /// The exact axis-aligned bounds of all vertex positions after
    /// `transform` (an affine matrix), computed from the transformed
    /// positions themselves; `None` if the mesh has no positions.
    ///
    /// Unlike `self.bounds().transformed(transform)`, which encloses the
    /// transformed *box* and grows under rotation, this is the tightest box
    /// around the transformed geometry. It visits every vertex.
    pub fn bounds_transformed(&self, transform: &Mat4) -> Option<Aabb> {
        let bounds = Aabb::from_points(self.positions().map(|p| transform.transform_point3(p)));
        (!bounds.is_empty()).then_some(bounds)
    }

    /// A bounding sphere of all vertex positions (see
    /// [`BoundingSphere::from_points`]).
    pub fn bounding_sphere(&self) -> BoundingSphere {
        BoundingSphere::from_points(self.positions())
    }

    /// Looks up an attribute and checks it fits within the stride.
    fn slot(&self, semantic: VertexSemantic) -> Result<AttributeSlot, MeshError> {
        let attr = self
            .layout
            .find(semantic)
            .ok_or(MeshError::MissingAttribute { semantic })?;
        let (offset, size) = (attr.offset as usize, attr.format.size() as usize);
        if self.layout.stride == 0 || offset + size > self.layout.stride as usize {
            return Err(MeshError::AttributeOutOfBounds {
                semantic,
                offset: attr.offset,
                size: attr.format.size(),
                stride: self.layout.stride,
            });
        }
        Ok(AttributeSlot {
            offset,
            size,
            format: attr.format,
        })
    }

    /// Like [`MeshData::slot`], additionally requiring a specific format.
    pub(super) fn slot_with_format(
        &self,
        semantic: VertexSemantic,
        expected: VertexFormat,
    ) -> Result<AttributeSlot, MeshError> {
        let slot = self.slot(semantic)?;
        if slot.format != expected {
            return Err(MeshError::AttributeFormatMismatch {
                semantic,
                expected,
                actual: slot.format,
            });
        }
        Ok(slot)
    }

    /// Like [`MeshData::slot`], additionally requiring `size_of::<T>()` to
    /// equal the format size.
    fn slot_for_type<T>(&self, semantic: VertexSemantic) -> Result<AttributeSlot, MeshError> {
        let slot = self.slot(semantic)?;
        if slot.size != size_of::<T>() {
            return Err(MeshError::AttributeSizeMismatch {
                semantic,
                format: slot.format,
                type_size: size_of::<T>(),
            });
        }
        Ok(slot)
    }

    /// Iterates over the raw bytes of one attribute, one slice per vertex.
    pub fn attribute_bytes(
        &self,
        semantic: VertexSemantic,
    ) -> Result<impl ExactSizeIterator<Item = &[u8]> + '_, MeshError> {
        let slot = self.slot(semantic)?;
        Ok(self
            .vertex_data
            .chunks_exact(self.layout.stride as usize)
            .map(move |v| &v[slot.offset..slot.offset + slot.size]))
    }

    /// Reads one attribute of every vertex as `T`, which must have the same
    /// size as the attribute format (e.g. `[f32; 3]` for `Float32x3`,
    /// `[u8; 4]` for `Unorm8x4`). Unaligned data is handled.
    pub fn read_attribute<T: Pod>(
        &self,
        semantic: VertexSemantic,
    ) -> Result<impl ExactSizeIterator<Item = T> + '_, MeshError> {
        let slot = self.slot_for_type::<T>(semantic)?;
        Ok(self
            .vertex_data
            .chunks_exact(self.layout.stride as usize)
            .map(move |v| read_pod::<T>(v, slot.offset)))
    }

    /// Overwrites one attribute for the consecutive vertices starting at
    /// `first_vertex` with `values` (for dynamic geometry updates). `T` must
    /// have the same size as the attribute format.
    pub fn write_attribute<T: Pod>(
        &mut self,
        semantic: VertexSemantic,
        first_vertex: u32,
        values: &[T],
    ) -> Result<(), MeshError> {
        let slot = self.slot_for_type::<T>(semantic)?;
        if values.is_empty() {
            return Ok(());
        }
        let end = u64::from(first_vertex) + values.len() as u64;
        if end > u64::from(self.vertex_count) {
            return Err(MeshError::VertexOutOfRange {
                index: end - 1,
                vertex_count: self.vertex_count,
            });
        }
        let stride = self.layout.stride as usize;
        let start = first_vertex as usize * stride;
        let available = self.vertex_data.len().saturating_sub(start) / stride;
        if available < values.len() {
            return Err(MeshError::VertexDataLength {
                expected: stride * self.vertex_count as usize,
                actual: self.vertex_data.len(),
            });
        }
        for (vertex, value) in self.vertex_data[start..]
            .chunks_exact_mut(stride)
            .zip(values)
        {
            vertex[slot.offset..slot.offset + slot.size].copy_from_slice(bytemuck::bytes_of(value));
        }
        Ok(())
    }

    /// Sets the position of vertex `index`.
    pub fn set_position(&mut self, index: u32, position: Vec3) -> Result<(), MeshError> {
        self.slot_with_format(VertexSemantic::Position, VertexFormat::Float32x3)?;
        self.write_attribute(VertexSemantic::Position, index, &[position.to_array()])
    }

    /// Reads all `Float32x3` positions into a vector, validating the mesh
    /// first so triangle indices can be used safely.
    pub(super) fn checked_positions(&self) -> Result<Vec<Vec3>, MeshError> {
        self.validate()?;
        self.slot_with_format(VertexSemantic::Position, VertexFormat::Float32x3)?;
        Ok(self.positions().collect())
    }
}

/// Reads a `T` from `bytes[offset..]` (unaligned). The caller guarantees the
/// range is in bounds (checked via `AttributeSlot`).
#[inline]
fn read_pod<T: Pod>(bytes: &[u8], offset: usize) -> T {
    bytemuck::pod_read_unaligned(&bytes[offset..offset + size_of::<T>()])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::test_support::triangle_builder;
    use crate::mesh::{MeshBuilder, PrimitiveTopology, StandardVertex};
    use bytemuck::Zeroable;
    use glam::Mat4;

    #[test]
    fn accessor_errors() {
        let mut mesh = triangle_builder().build().unwrap();
        assert!(matches!(
            mesh.read_attribute::<[f32; 3]>(VertexSemantic::Normal),
            Err(MeshError::MissingAttribute {
                semantic: VertexSemantic::Normal
            })
        ));
        assert!(matches!(
            mesh.read_attribute::<[f32; 2]>(VertexSemantic::Position),
            Err(MeshError::AttributeSizeMismatch {
                semantic: VertexSemantic::Position,
                format: VertexFormat::Float32x3,
                type_size: 8
            })
        ));
        assert_eq!(
            mesh.set_position(3, Vec3::ONE),
            Err(MeshError::VertexOutOfRange {
                index: 3,
                vertex_count: 3
            })
        );
        assert_eq!(
            mesh.write_attribute(VertexSemantic::Position, 2, &[[0f32; 3]; 2]),
            Err(MeshError::VertexOutOfRange {
                index: 3,
                vertex_count: 3
            })
        );
        assert_eq!(
            mesh.compute_smooth_normals(),
            Err(MeshError::MissingAttribute {
                semantic: VertexSemantic::Normal
            })
        );
        let mut colored = triangle_builder()
            .custom(3, VertexFormat::Float32x2, 5, &[0u8; 24])
            .build()
            .unwrap();
        // Relabel the Float32x2 custom attribute as Normal: wrong format for normals.
        colored.layout.attributes[1].semantic = VertexSemantic::Normal;
        assert_eq!(
            colored.compute_smooth_normals(),
            Err(MeshError::AttributeFormatMismatch {
                semantic: VertexSemantic::Normal,
                expected: VertexFormat::Float32x3,
                actual: VertexFormat::Float32x2
            })
        );
        let mut lines = MeshData::from_standard_vertices_with_topology(
            vec![StandardVertex::zeroed(); 2],
            None,
            PrimitiveTopology::LineList,
        )
        .unwrap();
        assert_eq!(
            lines.compute_smooth_normals(),
            Err(MeshError::UnsupportedTopology {
                operation: "compute_smooth_normals",
                topology: PrimitiveTopology::LineList
            })
        );
        assert!(lines.flip_winding().is_ok());
        let mut strip = MeshData::from_standard_vertices_with_topology(
            vec![StandardVertex::zeroed(); 4],
            None,
            PrimitiveTopology::TriangleStrip,
        )
        .unwrap();
        assert!(matches!(
            strip.compute_flat_normals(),
            Err(MeshError::UnsupportedTopology { .. })
        ));
        assert!(matches!(
            strip.flip_winding(),
            Err(MeshError::UnsupportedTopology { .. })
        ));
        assert!(matches!(
            strip.transform(&Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0))),
            Err(MeshError::UnsupportedTopology { .. })
        ));
    }

    #[test]
    fn bounds_and_sphere() {
        let mesh = MeshBuilder::new()
            .positions(&[[-1.0, 2.0, 0.0], [3.0, -2.0, 1.0], [0.0, 0.0, -4.0]])
            .build()
            .unwrap();
        let b = mesh.bounds();
        assert_eq!(b.min, Vec3::new(-1.0, -2.0, -4.0));
        assert_eq!(b.max, Vec3::new(3.0, 2.0, 1.0));
        let s = mesh.bounding_sphere();
        for p in mesh.positions() {
            assert!(s.radius + 1e-5 >= p.distance(s.center));
        }
        assert_eq!(mesh.positions().count(), 3);
    }

    #[test]
    fn transformed_bounds_are_exact() {
        // A unit sphere rotated 45° about Y: the exact bounds stay (about)
        // the unit cube, while the transformed box grows by √2 in x and z.
        let sphere = crate::primitives::uv_sphere(1.0, 64, 32);
        let rotation = Mat4::from_rotation_y(std::f32::consts::FRAC_PI_4);
        let exact = sphere.bounds_transformed(&rotation).unwrap();
        let conservative = sphere.bounds().transformed(&rotation);
        assert!(
            exact.max.x <= 1.0 + 1e-4 && exact.min.x >= -1.0 - 1e-4,
            "{exact:?}"
        );
        assert!(conservative.max.x > 1.4, "{conservative:?}");
        // Identity: the plain bounds.
        assert_eq!(
            sphere.bounds_transformed(&Mat4::IDENTITY),
            Some(sphere.bounds())
        );
        // Translation moves the box exactly.
        let t = Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0));
        let moved = sphere.bounds_transformed(&t).unwrap();
        assert!((moved.min.y - 1.0).abs() < 1e-5 && (moved.max.y - 3.0).abs() < 1e-5);
        // No vertices (public fields edited by hand): no bounds.
        let mut empty = sphere.clone();
        empty.vertex_data.clear();
        empty.vertex_count = 0;
        empty.indices = None;
        assert_eq!(empty.bounds_transformed(&rotation), None);
    }

    #[test]
    fn dynamic_position_update() {
        let mut mesh = MeshData::from_standard_vertices(
            vec![
                StandardVertex::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0], [1.0; 4]),
                StandardVertex::new([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0], [1.0; 4]),
                StandardVertex::new([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0], [1.0; 4]),
            ],
            None,
        )
        .unwrap();
        mesh.set_position(1, Vec3::new(5.0, 0.0, -2.0)).unwrap();
        assert_eq!(mesh.positions().nth(1), Some(Vec3::new(5.0, 0.0, -2.0)));
        assert_eq!(mesh.bounds().max.x, 5.0);
        assert_eq!(mesh.bounds().min.z, -2.0);
        // Other attributes of that vertex are untouched.
        let v: &StandardVertex = bytemuck::from_bytes(&mesh.vertex_data[48..96]);
        assert_eq!(v.uv, [1.0, 0.0]);
        assert_eq!(v.normal, [0.0, 0.0, 1.0]);
        // Bulk write.
        mesh.write_attribute(VertexSemantic::Color(0), 0, &[[0.5f32; 4]; 3])
            .unwrap();
        let colors: Vec<[f32; 4]> = mesh
            .read_attribute(VertexSemantic::Color(0))
            .unwrap()
            .collect();
        assert_eq!(colors, vec![[0.5; 4]; 3]);
        assert!(mesh.validate().is_ok());
    }

    #[test]
    fn positions_empty_without_position_attribute() {
        let mut mesh = triangle_builder().build().unwrap();
        mesh.layout.attributes.clear();
        assert_eq!(mesh.positions().count(), 0);
        assert!(mesh.bounds().is_empty());
    }
}
