//! Exact source associations and an opt-in mesh copy with UV1.

use super::{BakedAsset, BakedError, BakedPlacement, MAX_TRIANGLES};
use crate::{MeshHandle, Scene, Scoped};
use engine_core::glam::{Mat4, Vec2};
use engine_core::{
    Indices, MeshData, PrimitiveTopology, VertexAttribute, VertexFormat, VertexSemantic,
};
use std::collections::BTreeMap;

/// The private baked PBR vertex input location appended to eligible meshes.
pub const UV1_LOCATION: u32 = 5;
const UV1: VertexSemantic = VertexSemantic::TexCoord(1);
const MAX_MESH_BYTES: usize = 64 << 20;

/// Stable source mesh identity and revision, independent of runtime handles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshSource {
    /// Nonzero source mesh ID assigned by the asset owner.
    pub id: u64,
    /// Nonzero source content revision assigned by the asset owner.
    pub revision: u64,
    /// Content fingerprint of layout, original vertex bytes and index data.
    pub fingerprint: u64,
}

impl MeshSource {
    /// Builds a source descriptor from the exact mesh before UV1 is added.
    /// Layout, vertex bytes, index format and index order are tracked.
    pub fn of(id: u64, revision: u64, mesh: &MeshData) -> Result<Self, BakedError> {
        validate_source_mesh(mesh)?;
        if id == 0 || revision == 0 {
            return Err(BakedError::Invalid("source ID or revision"));
        }
        Ok(Self {
            id,
            revision,
            fingerprint: fingerprint(mesh),
        })
    }

    pub(super) fn valid(self) -> bool {
        self.id != 0 && self.revision != 0
    }
}

impl BakedAsset {
    /// Verifies source ID, revision, mesh contents, original corner indices
    /// and transform, then returns an opt-in UV1 geometry copy.
    ///
    /// Existing attributes, their bytes, triangle order and bounds survive
    /// unchanged. A different UV at an explicitly remapped corner appends a
    /// duplicate vertex. U16 indices widen only if a split needs it.
    pub fn mesh_with_uv1(
        &self,
        placement: u64,
        source: MeshSource,
        mesh: &MeshData,
        world_from_local: Mat4,
    ) -> Result<MeshData, BakedError> {
        let placement = self.placement(placement).ok_or(BakedError::StaleSource)?;
        check_association(placement, source, mesh, world_from_local)?;
        copy_with_uv1(placement, mesh)
    }

    /// Checks that the original mesh is live and belongs to this scene
    /// before applying the same verification as [Self::mesh_with_uv1].
    pub fn scene_mesh_with_uv1(
        &self,
        placement: u64,
        source: MeshSource,
        scene: &Scene,
        mesh: Scoped<MeshHandle>,
        world_from_local: Mat4,
    ) -> Result<MeshData, BakedError> {
        let mesh = scene
            .resolve(mesh)
            .ok()
            .and_then(|handle| scene.mesh(handle))
            .ok_or(BakedError::StaleSource)?;
        self.mesh_with_uv1(placement, source, mesh, world_from_local)
    }
}

pub(super) fn check_association(
    placement: &BakedPlacement,
    reported: MeshSource,
    mesh: &MeshData,
    world_from_local: Mat4,
) -> Result<(), BakedError> {
    if reported != placement.source || world_from_local != placement.world_from_local {
        return Err(BakedError::StaleSource);
    }
    if MeshSource::of(reported.id, reported.revision, mesh)? != reported
        || placement.triangles.len() != mesh.triangle_count()
        || !mesh
            .triangles()
            .zip(&placement.triangles)
            .all(|(indices, triangle)| {
                indices == triangle.corners.map(|corner| corner.source_vertex)
            })
    {
        return Err(BakedError::StaleSource);
    }
    Ok(())
}

fn validate_source_mesh(mesh: &MeshData) -> Result<(), BakedError> {
    if mesh.vertex_data.len() > MAX_MESH_BYTES
        || mesh.triangle_count() > MAX_TRIANGLES
        || mesh.layout.stride > 2040
        || mesh.layout.attributes.len() > 11
    {
        return Err(BakedError::Limit("UV1 source mesh"));
    }
    if mesh.topology != PrimitiveTopology::TriangleList
        || Scene::validate_mesh(mesh).is_err()
        || mesh
            .layout
            .attributes
            .iter()
            .any(|a| a.semantic == UV1 || a.shader_location == UV1_LOCATION)
        || !mesh.positions().all(|p| p.is_finite())
    {
        return Err(BakedError::Invalid(
            "source topology, vertex layout or UV1 collision",
        ));
    }
    Ok(())
}

fn copy_with_uv1(placement: &BakedPlacement, mesh: &MeshData) -> Result<MeshData, BakedError> {
    let old_stride = mesh.layout.stride as usize;
    let mut layout = mesh.layout.clone();
    layout.attributes.push(VertexAttribute {
        semantic: UV1,
        format: VertexFormat::Float32x2,
        offset: layout.stride,
        shader_location: UV1_LOCATION,
    });
    layout.stride += 8;
    let stride = layout.stride as usize;
    let vertex_count = mesh.vertex_count as usize;
    let mut remap = BTreeMap::new();
    let mut first_uv = BTreeMap::new();
    let mut extras = Vec::new();
    let mut indices = Vec::with_capacity(mesh.element_count());

    // Retain every original vertex slot, including those outside the index
    // stream that contribute to the original bounds.
    for corner in placement
        .triangles
        .iter()
        .flat_map(|triangle| triangle.corners)
    {
        let original = corner.source_vertex;
        let key = (original, corner.uv.to_array().map(f32::to_bits));
        let index = *remap.entry(key).or_insert_with(|| {
            if let std::collections::btree_map::Entry::Vacant(entry) = first_uv.entry(original) {
                entry.insert(corner.uv);
                original
            } else {
                let new_index = (vertex_count + extras.len()) as u32;
                extras.push(corner);
                new_index
            }
        });
        indices.push(index);
    }

    let byte_count = (vertex_count + extras.len())
        .checked_mul(stride)
        .filter(|&n| n <= MAX_MESH_BYTES)
        .ok_or(BakedError::Limit("UV1 output bytes"))?;
    let mut bytes = Vec::with_capacity(byte_count);
    for (i, vertex) in mesh.vertex_data.chunks_exact(old_stride).enumerate() {
        append_vertex(
            &mut bytes,
            vertex,
            first_uv.get(&(i as u32)).copied().unwrap_or(Vec2::ZERO),
        );
    }
    for corner in extras {
        let start = corner.source_vertex as usize * old_stride;
        append_vertex(
            &mut bytes,
            &mesh.vertex_data[start..start + old_stride],
            corner.uv,
        );
    }
    let indices = match mesh.indices {
        None => None,
        Some(Indices::U16(_)) => Some(Indices::from_u32_compact(indices)),
        Some(Indices::U32(_)) => Some(Indices::U32(indices)),
    };
    MeshData::new(layout, bytes, indices, mesh.topology)
        .map_err(|_| BakedError::Invalid("UV1 mesh copy"))
}

fn append_vertex(output: &mut Vec<u8>, vertex: &[u8], uv: Vec2) {
    output.extend_from_slice(vertex);
    for coordinate in uv.to_array() {
        output.extend_from_slice(&coordinate.to_ne_bytes());
    }
}

fn fingerprint(mesh: &MeshData) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut bytes = |values: &[u8]| {
        for &byte in values {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
    };
    let index_format = match mesh.indices {
        None => 0,
        Some(Indices::U16(_)) => 16,
        Some(Indices::U32(_)) => 32,
    };
    for word in [
        mesh.layout.stride,
        mesh.vertex_count,
        mesh.element_count() as u32,
        mesh.layout.attributes.len() as u32,
        index_format,
    ] {
        bytes(&word.to_le_bytes());
    }
    for a in &mesh.layout.attributes {
        let semantic = match a.semantic {
            VertexSemantic::Position => 0,
            VertexSemantic::Normal => 1,
            VertexSemantic::Tangent => 2,
            VertexSemantic::TexCoord(index) => 0x100 + u32::from(index),
            VertexSemantic::Color(index) => 0x200 + u32::from(index),
            VertexSemantic::Custom(id) => 0x1_0000 + u32::from(id),
        };
        for word in [semantic, format_code(a.format), a.offset, a.shader_location] {
            bytes(&word.to_le_bytes());
        }
    }
    // The sidecar is little endian. This fingerprint tracks the exact
    // native vertex bytes supplied by the mesh importer.
    bytes(&mesh.vertex_data);
    if let Some(indices) = &mesh.indices {
        for index in indices.iter() {
            bytes(&index.to_le_bytes());
        }
    }
    hash
}

fn format_code(format: VertexFormat) -> u32 {
    use VertexFormat::*;
    match format {
        Uint8x4 => 1,
        Unorm8x4 => 2,
        Snorm8x4 => 3,
        Uint16x2 => 4,
        Uint16x4 => 5,
        Sint16x2 => 6,
        Sint16x4 => 7,
        Unorm16x2 => 8,
        Unorm16x4 => 9,
        Float16x2 => 10,
        Float16x4 => 11,
        Float32 => 12,
        Float32x2 => 13,
        Float32x3 => 14,
        Float32x4 => 15,
        Uint32 => 16,
        Uint32x2 => 17,
        Uint32x3 => 18,
        Uint32x4 => 19,
        Sint32 => 20,
        Sint32x2 => 21,
        Sint32x3 => 22,
        Sint32x4 => 23,
    }
}
