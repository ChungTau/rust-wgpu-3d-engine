//! Scene meshes: [`MeshUsage`], [`MeshInfo`], the mesh entry and the
//! [`Scene`] methods that add, update, replace and remove meshes.

use std::sync::Arc;

use engine_core::{Aabb, IndexFormat, MeshData, PrimitiveTopology, VertexLayout};

use super::{DirtySpan, ResourceChange, Scene};
use crate::error::SceneError;
use crate::handle::MeshHandle;
use crate::uniforms::MAX_MESH_LOCATION;

/// How a mesh is expected to change.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum MeshUsage {
    /// Uploaded once; may still be replaced wholesale with
    /// [`Scene::replace_mesh`].
    #[default]
    Static,
    /// Vertices change often; enables [`Scene::update_mesh_vertices`] and
    /// grows GPU buffers geometrically on replacement.
    Dynamic,
}

/// Metadata of a scene mesh (available even after its bytes were released).
#[derive(Clone, Debug, PartialEq)]
pub struct MeshInfo {
    /// Vertex layout.
    pub layout: VertexLayout,
    /// Number of vertices.
    pub vertex_count: u32,
    /// Number of indices (0 when not indexed).
    pub index_count: u32,
    /// Index format, when indexed.
    pub index_format: Option<IndexFormat>,
    /// Primitive topology.
    pub topology: PrimitiveTopology,
    /// Object-space bounds.
    pub bounds: Aabb,
    /// Update pattern.
    pub usage: MeshUsage,
}

impl MeshInfo {
    fn of(mesh: &MeshData, usage: MeshUsage) -> Self {
        Self {
            layout: mesh.layout.clone(),
            vertex_count: mesh.vertex_count,
            index_count: mesh.indices.as_ref().map_or(0, |i| i.len() as u32),
            index_format: mesh.indices.as_ref().map(|i| i.format()),
            topology: mesh.topology,
            bounds: mesh.bounds(),
            usage,
        }
    }

    /// Size of the vertex data in bytes.
    pub fn vertex_bytes(&self) -> u64 {
        u64::from(self.layout.stride) * u64::from(self.vertex_count)
    }

    /// Number of triangles drawn per instance.
    pub fn triangle_count(&self) -> u64 {
        let elements = u64::from(if self.index_format.is_some() {
            self.index_count
        } else {
            self.vertex_count
        });
        match self.topology {
            PrimitiveTopology::TriangleList => elements / 3,
            PrimitiveTopology::TriangleStrip => elements.saturating_sub(2),
            _ => 0,
        }
    }
}

pub(crate) struct MeshEntry {
    /// CPU copy. Paged geometry and released meshes have no copy.
    pub data: Option<Arc<MeshData>>,
    pub info: MeshInfo,
    /// Scene revision of the last wholesale (re)definition.
    pub revision: u64,
    /// Scene revision of the last vertex change.
    pub vertex_revision: u64,
    pub dirty: Option<DirtySpan>,
    /// Vertex revision before the first pending patch of a released mesh.
    pub patch_base_revision: Option<u64>,
    /// Partial updates of a released mesh, waiting for upload.
    pub patches: Vec<(u64, Vec<u8>)>,
}

impl Scene {
    /// Checks a mesh exactly as [`Scene::add_mesh_with`] and
    /// [`Scene::replace_mesh`] do, without adding it: it must
    /// [validate](MeshData::validate) and use shader locations 0..=10 only.
    /// Lets a host that edits its scene on another thread report the error
    /// on the calling thread.
    pub fn validate_mesh(mesh: &MeshData) -> Result<(), SceneError> {
        Self::check_mesh(mesh)
    }

    fn check_mesh(mesh: &MeshData) -> Result<(), SceneError> {
        mesh.validate()?;
        Self::check_mesh_locations(&mesh.layout)
    }

    fn check_mesh_locations(layout: &VertexLayout) -> Result<(), SceneError> {
        if let Some(a) = layout
            .attributes
            .iter()
            .find(|a| a.shader_location > MAX_MESH_LOCATION)
        {
            return Err(SceneError::ReservedLocation {
                location: a.shader_location,
            });
        }
        Ok(())
    }

    /// Adds a static mesh.
    pub fn add_mesh(&mut self, mesh: MeshData) -> Result<MeshHandle, SceneError> {
        self.add_mesh_with(mesh, MeshUsage::Static)
    }

    /// Adds a static mesh, retaining the shared geometry without copying it.
    ///
    /// Validates the mesh and shader locations as [`Scene::add_mesh`] does.
    /// Reuse the returned handle on each node that draws this mesh.
    pub fn add_shared_mesh(&mut self, mesh: Arc<MeshData>) -> Result<MeshHandle, SceneError> {
        self.add_mesh_data(mesh, MeshUsage::Static)
    }

    /// Adds a mesh with an explicit [`MeshUsage`]. Fails if the mesh does
    /// not [validate](MeshData::validate) or uses shader locations above 10
    /// (11–15 carry instance data).
    pub fn add_mesh_with(
        &mut self,
        mesh: MeshData,
        usage: MeshUsage,
    ) -> Result<MeshHandle, SceneError> {
        self.add_mesh_data(Arc::new(mesh), usage)
    }

    fn add_mesh_data(
        &mut self,
        mesh: Arc<MeshData>,
        usage: MeshUsage,
    ) -> Result<MeshHandle, SceneError> {
        Self::check_mesh(&mesh)?;
        Ok(self.insert_mesh(MeshInfo::of(&mesh, usage), Some(mesh)))
    }

    pub(super) fn insert_paged_mesh(
        &mut self,
        mut info: MeshInfo,
    ) -> Result<MeshHandle, SceneError> {
        info.layout.validate()?;
        Self::check_mesh_locations(&info.layout)?;
        info.usage = MeshUsage::Static;
        Ok(self.insert_mesh(info, None))
    }

    fn insert_mesh(&mut self, info: MeshInfo, data: Option<Arc<MeshData>>) -> MeshHandle {
        let revision = self.bump_resource();
        let (index, generation) = self.meshes.insert(MeshEntry {
            info,
            data,
            revision,
            vertex_revision: revision,
            dirty: None,
            patch_base_revision: None,
            patches: Vec::new(),
        });
        MeshHandle::from_raw_parts(index, generation)
    }

    /// Overwrites vertices of a [`MeshUsage::Dynamic`] mesh, starting at
    /// `first_vertex`. `bytes` must hold whole vertices in the mesh layout.
    /// A renderer with the matching base revision can upload only the changed
    /// byte range. A renderer that missed an earlier update needs the full CPU
    /// copy. Returns whether anything changed: bytes equal to the CPU copy
    /// change nothing (a mesh whose bytes were released cannot be compared
    /// and always changes).
    pub fn update_mesh_vertices(
        &mut self,
        handle: MeshHandle,
        first_vertex: u32,
        bytes: &[u8],
    ) -> Result<bool, SceneError> {
        let entry = self
            .meshes
            .get(handle.index(), handle.generation())
            .ok_or(SceneError::StaleHandle)?;
        if entry.info.usage != MeshUsage::Dynamic {
            return Err(SceneError::NotDynamic);
        }
        let stride = u64::from(entry.info.layout.stride);
        let offset = u64::from(first_vertex) * stride;
        let len = bytes.len() as u64;
        let size = entry.info.vertex_bytes();
        if !len.is_multiple_of(stride) {
            return Err(SceneError::InvalidMesh(
                engine_core::MeshError::VertexDataNotMultipleOfStride {
                    len: bytes.len(),
                    stride: entry.info.layout.stride,
                },
            ));
        }
        if offset.checked_add(len).is_none_or(|end| end > size) {
            return Err(SceneError::OutOfRange { offset, len, size });
        }
        let unchanged = entry.data.as_ref().is_some_and(|data| {
            let start = offset as usize;
            data.vertex_data.get(start..start + bytes.len()) == Some(bytes)
        });
        if len == 0 || unchanged {
            return Ok(false);
        }
        let revision = self.bump_resource_change(ResourceChange::MeshVertices);
        let Some(entry) = self.meshes.get_mut(handle.index(), handle.generation()) else {
            return Err(SceneError::StaleHandle);
        };
        match &mut entry.data {
            Some(data) => {
                let start = offset as usize;
                Arc::make_mut(data).vertex_data[start..start + bytes.len()].copy_from_slice(bytes);
                DirtySpan::union(
                    &mut entry.dirty,
                    entry.vertex_revision,
                    offset,
                    offset + len,
                );
            }
            None => {
                entry
                    .patch_base_revision
                    .get_or_insert(entry.vertex_revision);
                entry.patches.push((offset, bytes.to_vec()));
            }
        }
        entry.vertex_revision = revision;
        Ok(true)
    }

    /// Replaces a mesh wholesale (layout, vertices, indices may all change).
    pub fn replace_mesh(&mut self, handle: MeshHandle, mesh: MeshData) -> Result<(), SceneError> {
        Self::check_mesh(&mesh)?;
        if self
            .meshes
            .get(handle.index(), handle.generation())
            .is_none()
        {
            return Err(SceneError::StaleHandle);
        }
        let revision = self.bump_resource();
        let Some(entry) = self.meshes.get_mut(handle.index(), handle.generation()) else {
            return Err(SceneError::StaleHandle);
        };
        entry.info = MeshInfo::of(&mesh, entry.info.usage);
        entry.data = Some(Arc::new(mesh));
        entry.revision = revision;
        entry.vertex_revision = revision;
        entry.dirty = None;
        entry.patch_base_revision = None;
        entry.patches.clear();
        self.forget_cooked_mesh(handle);
        Ok(())
    }

    /// Removes a mesh. Nodes still referring to it are skipped.
    pub fn remove_mesh(&mut self, handle: MeshHandle) -> Result<(), SceneError> {
        self.meshes
            .remove(handle.index(), handle.generation())
            .ok_or(SceneError::StaleHandle)?;
        self.forget_cooked_mesh(handle);
        self.bump_removal();
        Ok(())
    }

    /// The mesh's CPU data (`None` for a stale handle, released data or paged geometry).
    pub fn mesh(&self, handle: MeshHandle) -> Option<&MeshData> {
        self.meshes
            .get(handle.index(), handle.generation())?
            .data
            .as_deref()
    }

    /// The mesh's metadata.
    pub fn mesh_info(&self, handle: MeshHandle) -> Option<&MeshInfo> {
        Some(&self.meshes.get(handle.index(), handle.generation())?.info)
    }

    /// Number of live meshes.
    pub fn mesh_count(&self) -> usize {
        self.meshes.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::{VertexFormat, VertexSemantic, primitives};

    #[test]
    fn dynamic_updates_track_dirty_ranges() {
        let mut scene = Scene::new();
        let quad = primitives::quad(engine_core::glam::Vec2::ONE);
        let stride = quad.layout.stride as usize;
        let static_mesh = scene.add_mesh(quad.clone()).unwrap();
        assert_eq!(
            scene.update_mesh_vertices(static_mesh, 0, &vec![0; stride]),
            Err(SceneError::NotDynamic)
        );
        let h = scene.add_mesh_with(quad, MeshUsage::Dynamic).unwrap();
        let before = scene
            .meshes
            .get(h.index(), h.generation())
            .unwrap()
            .vertex_revision;
        scene.update_mesh_vertices(h, 1, &vec![7; stride]).unwrap();
        scene.update_mesh_vertices(h, 3, &vec![9; stride]).unwrap();
        let entry = scene.meshes.get(h.index(), h.generation()).unwrap();
        assert!(entry.vertex_revision > before);
        assert_eq!(
            entry.dirty,
            Some(DirtySpan {
                base_revision: before,
                start: stride as u64,
                end: 4 * stride as u64,
            })
        );
        let data = scene.mesh(h).unwrap();
        assert_eq!(data.vertex_data[stride], 7);
        assert_eq!(data.vertex_data[3 * stride], 9);
        // Out of range / partial vertices are rejected.
        assert!(matches!(
            scene.update_mesh_vertices(h, 4, &vec![0; stride]),
            Err(SceneError::OutOfRange { .. })
        ));
        assert!(scene.update_mesh_vertices(h, 0, &[0; 3]).is_err());
    }

    #[test]
    fn shared_mesh_keeps_the_original_allocation() {
        let mut scene = Scene::new();
        let mesh = Arc::new(primitives::triangle());
        let handle = scene.add_shared_mesh(Arc::clone(&mesh)).unwrap();
        let stored = scene
            .meshes
            .get(handle.index(), handle.generation())
            .unwrap();
        assert!(Arc::ptr_eq(&mesh, stored.data.as_ref().unwrap()));
        assert_eq!(stored.info.usage, MeshUsage::Static);

        let mut invalid = primitives::triangle();
        invalid.vertex_count = 0;
        assert_eq!(
            scene.add_shared_mesh(Arc::new(invalid)),
            Err(SceneError::InvalidMesh(engine_core::MeshError::EmptyMesh))
        );
        assert_eq!(scene.mesh_count(), 1);
    }

    #[test]
    fn reserved_locations_are_rejected() {
        let layout = VertexLayout::builder()
            .attribute(VertexSemantic::Position, VertexFormat::Float32x3)
            .attribute_at(VertexSemantic::Custom(0), VertexFormat::Float32, 11)
            .build()
            .unwrap();
        let mesh = MeshData::new(
            layout,
            vec![0; 16 * 3],
            None,
            engine_core::PrimitiveTopology::TriangleList,
        )
        .unwrap();
        let mut scene = Scene::new();
        assert_eq!(
            scene.add_mesh(mesh.clone()),
            Err(SceneError::ReservedLocation { location: 11 })
        );
        assert_eq!(
            scene.add_shared_mesh(Arc::new(mesh)),
            Err(SceneError::ReservedLocation { location: 11 })
        );
    }
}
