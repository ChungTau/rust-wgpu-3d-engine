//! The CPU-only scene description.
//!
//! A [`Scene`] is plain data: it never touches a device, is `Send`, and can
//! be built or mutated on any thread. A [`Renderer`](crate::Renderer)
//! realises it lazily on a device, keeping GPU mirrors keyed by handle, and
//! re-uploads only what changed (tracked through per-resource revisions and
//! dirty byte ranges). Because the scene owns the CPU copies, it can be
//! re-realised on a new device after device loss, unless
//! [`ResourceRetention::ReleaseAfterUpload`] is used.

use std::sync::Arc;

use engine_core::glam::Mat4;
use engine_core::{
    Aabb, AmbientLight, Camera, Color, DirectionalLight, ImageData, IndexFormat, MeshData,
    PixelFormat, PrimitiveTopology, VertexLayout,
};

use crate::error::{SceneError, ShaderError};
use crate::handle::{
    BufferHandle, MaterialHandle, MeshHandle, NodeHandle, ShaderHandle, Slots, TextureHandle,
};
use crate::material::Material;
use crate::shader::{self, ShaderInfo};
use crate::texture::{TextureLevels, TextureOptions};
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

/// Whether the scene keeps CPU copies of mesh and texture data after they
/// have been uploaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum ResourceRetention {
    /// Keep CPU copies (the default). Resources can be re-uploaded
    /// automatically after device loss
    /// ([`Renderer::invalidate_device`](crate::Renderer::invalidate_device)).
    #[default]
    KeepCpuCopies,
    /// Free mesh and texture bytes after their first upload (less memory).
    /// Such resources **cannot** be re-realised after device loss: they
    /// are skipped (and reported) until the application replaces them
    /// with [`Scene::replace_mesh`] / [`Scene::update_texture`]. Partial
    /// vertex updates of released meshes are still possible; they are
    /// staged as patches.
    ReleaseAfterUpload,
}

/// One instance of an instanced node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InstanceTransform {
    /// Instance placement, applied before the node transform
    /// (`world = node.transform × instance.transform`).
    pub transform: Mat4,
    /// Per-instance tint, multiplied with the node tint.
    pub tint: Color,
}

impl InstanceTransform {
    /// An untinted instance.
    #[inline]
    pub fn new(transform: Mat4) -> Self {
        Self {
            transform,
            tint: Color::WHITE,
        }
    }

    /// Sets the tint.
    #[inline]
    #[must_use]
    pub fn with_tint(mut self, tint: Color) -> Self {
        self.tint = tint;
        self
    }
}

/// A drawable: a mesh drawn with a material at a placement.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    /// The geometry.
    pub mesh: MeshHandle,
    /// How it is shaded.
    pub material: MaterialHandle,
    /// World-from-object matrix.
    pub transform: Mat4,
    /// Linear RGBA tint (multiplied with the material colour by the
    /// built-in shaders).
    pub tint: Color,
    /// Hidden nodes are skipped.
    pub visible: bool,
    /// With `Some`, the mesh is drawn once per instance (one instanced
    /// draw call); `Some(vec![])` draws nothing.
    pub instances: Option<Vec<InstanceTransform>>,
}

impl Node {
    /// A visible, untinted node at the origin.
    pub fn new(mesh: MeshHandle, material: MaterialHandle) -> Self {
        Self {
            mesh,
            material,
            transform: Mat4::IDENTITY,
            tint: Color::WHITE,
            visible: true,
            instances: None,
        }
    }

    /// Sets the transform.
    #[must_use]
    pub fn with_transform(mut self, transform: Mat4) -> Self {
        self.transform = transform;
        self
    }

    /// Sets the tint.
    #[must_use]
    pub fn with_tint(mut self, tint: Color) -> Self {
        self.tint = tint;
        self
    }

    /// Sets the visibility.
    #[must_use]
    pub fn with_visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }

    /// Makes the node instanced.
    #[must_use]
    pub fn with_instances(mut self, instances: Vec<InstanceTransform>) -> Self {
        self.instances = Some(instances);
        self
    }

    /// Number of instances drawn (1 for non-instanced nodes).
    pub fn instance_count(&self) -> usize {
        self.instances.as_ref().map_or(1, Vec::len)
    }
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

/// Metadata of a scene texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureInfo {
    /// Width of level 0 in pixels.
    pub width: u32,
    /// Height of level 0 in pixels.
    pub height: u32,
    /// Pixel format.
    pub format: PixelFormat,
    /// Number of mip levels.
    pub mip_level_count: u32,
    /// Creation options.
    pub options: TextureOptions,
}

pub(crate) struct MeshEntry {
    /// CPU copy; `None` once released.
    pub data: Option<Arc<MeshData>>,
    pub info: MeshInfo,
    /// Scene revision of the last wholesale (re)definition.
    pub revision: u64,
    /// Scene revision of the last vertex change.
    pub vertex_revision: u64,
    /// Byte range changed since the renderer last took it.
    pub dirty: Option<(u64, u64)>,
    /// Partial updates of a released mesh, waiting for upload.
    pub patches: Vec<(u64, Vec<u8>)>,
}

pub(crate) struct TextureEntry {
    pub levels: Option<Arc<TextureLevels>>,
    pub info: TextureInfo,
    pub revision: u64,
}

pub(crate) struct BufferEntry {
    pub data: Arc<Vec<u8>>,
    /// GPU buffer size (≥ 16, multiple of 4).
    pub size: u64,
    /// Scene revision of the last size-changing replacement.
    pub revision: u64,
    /// Scene revision of the last write.
    pub write_revision: u64,
    pub dirty: Option<(u64, u64)>,
}

pub(crate) struct ShaderEntry {
    pub source: Arc<str>,
    pub info: Arc<ShaderInfo>,
}

pub(crate) struct MaterialEntry {
    pub material: Material,
    pub revision: u64,
}

/// A CPU-only, device-free scene: resources (meshes, textures, shaders,
/// storage buffers, materials), nodes, a camera and lights.
///
/// All handles are generational: a handle to a removed resource is stale
/// and every operation on it fails with [`SceneError::StaleHandle`] (or
/// returns `None`), never panics. Every mutation bumps
/// [`Scene::revision`], which drives on-demand rendering.
pub struct Scene {
    pub(crate) meshes: Slots<MeshEntry>,
    pub(crate) textures: Slots<TextureEntry>,
    pub(crate) materials: Slots<MaterialEntry>,
    pub(crate) nodes: Slots<Node>,
    pub(crate) shaders: Slots<ShaderEntry>,
    pub(crate) buffers: Slots<BufferEntry>,
    camera: Camera,
    ambient: AmbientLight,
    directional: DirectionalLight,
    clear_color: Color,
    retention: ResourceRetention,
    revision: u64,
    /// Revision of the last resource (non-node) mutation.
    pub(crate) resource_revision: u64,
    /// Bumped whenever any resource is removed.
    pub(crate) removal_epoch: u64,
}

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for Scene {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Scene")
            .field("revision", &self.revision)
            .field("meshes", &self.meshes.len())
            .field("textures", &self.textures.len())
            .field("materials", &self.materials.len())
            .field("nodes", &self.nodes.len())
            .field("shaders", &self.shaders.len())
            .field("buffers", &self.buffers.len())
            .finish_non_exhaustive()
    }
}

fn builtin_entry(unlit: bool) -> ShaderEntry {
    let (name, source) = if unlit {
        ("unlit", shader::UNLIT_WGSL)
    } else {
        ("standard", shader::STANDARD_WGSL)
    };
    // The built-in shaders are validated by unit tests; should reflection
    // ever fail, the entry still exists and the device reports the error.
    let info = shader::builtin_info(unlit)
        .cloned()
        .unwrap_or_else(|_| ShaderInfo {
            name: name.to_owned(),
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_main".to_owned()),
            ..ShaderInfo::default()
        });
    ShaderEntry {
        source: Arc::from(source),
        info: Arc::new(info),
    }
}

fn union(range: Option<(u64, u64)>, start: u64, end: u64) -> Option<(u64, u64)> {
    Some(match range {
        Some((a, b)) => (a.min(start), b.max(end)),
        None => (start, end),
    })
}

impl Scene {
    /// An empty scene with the built-in shaders, a default camera at the
    /// origin, default lights and a dark grey clear colour.
    pub fn new() -> Self {
        let mut shaders = Slots::default();
        let unlit = shaders.insert(builtin_entry(true));
        let standard = shaders.insert(builtin_entry(false));
        debug_assert_eq!(
            (unlit, standard),
            (
                (
                    ShaderHandle::UNLIT.index(),
                    ShaderHandle::UNLIT.generation()
                ),
                (
                    ShaderHandle::STANDARD.index(),
                    ShaderHandle::STANDARD.generation()
                )
            )
        );
        Self {
            meshes: Slots::default(),
            textures: Slots::default(),
            materials: Slots::default(),
            nodes: Slots::default(),
            shaders,
            buffers: Slots::default(),
            camera: Camera::default(),
            ambient: AmbientLight::default(),
            directional: DirectionalLight::default(),
            clear_color: Color::rgb(0.02, 0.02, 0.025),
            retention: ResourceRetention::default(),
            revision: 1,
            resource_revision: 1,
            removal_epoch: 0,
        }
    }

    /// A monotonically increasing counter bumped by every mutation
    /// (including `*_mut` accessors, which assume a change).
    #[inline]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    fn bump(&mut self) -> u64 {
        self.revision += 1;
        self.revision
    }

    fn bump_resource(&mut self) -> u64 {
        let r = self.bump();
        self.resource_revision = r;
        r
    }

    fn bump_removal(&mut self) {
        self.bump_resource();
        self.removal_epoch += 1;
    }

    /// The CPU-copy retention policy.
    #[inline]
    pub fn retention(&self) -> ResourceRetention {
        self.retention
    }

    /// Changes the retention policy for resources uploaded from now on.
    pub fn set_retention(&mut self, retention: ResourceRetention) {
        self.retention = retention;
        self.bump();
    }

    // ---------------------------------------------------------------- meshes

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
        if let Some(a) = mesh
            .layout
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

    /// Adds a mesh with an explicit [`MeshUsage`]. Fails if the mesh does
    /// not [validate](MeshData::validate) or uses shader locations above 10
    /// (11–15 carry instance data).
    pub fn add_mesh_with(
        &mut self,
        mesh: MeshData,
        usage: MeshUsage,
    ) -> Result<MeshHandle, SceneError> {
        Self::check_mesh(&mesh)?;
        let revision = self.bump_resource();
        let (index, generation) = self.meshes.insert(MeshEntry {
            info: MeshInfo::of(&mesh, usage),
            data: Some(Arc::new(mesh)),
            revision,
            vertex_revision: revision,
            dirty: None,
            patches: Vec::new(),
        });
        Ok(MeshHandle::from_raw_parts(index, generation))
    }

    /// Overwrites vertices of a [`MeshUsage::Dynamic`] mesh, starting at
    /// `first_vertex`. `bytes` must hold whole vertices in the mesh layout.
    /// Only the changed byte range is re-uploaded.
    pub fn update_mesh_vertices(
        &mut self,
        handle: MeshHandle,
        first_vertex: u32,
        bytes: &[u8],
    ) -> Result<(), SceneError> {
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
        if len == 0 {
            return Ok(());
        }
        let revision = self.bump_resource();
        let Some(entry) = self.meshes.get_mut(handle.index(), handle.generation()) else {
            return Err(SceneError::StaleHandle);
        };
        entry.vertex_revision = revision;
        match &mut entry.data {
            Some(data) => {
                let start = offset as usize;
                Arc::make_mut(data).vertex_data[start..start + bytes.len()].copy_from_slice(bytes);
                entry.dirty = union(entry.dirty, offset, offset + len);
            }
            None => entry.patches.push((offset, bytes.to_vec())),
        }
        Ok(())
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
        entry.patches.clear();
        Ok(())
    }

    /// Removes a mesh. Nodes still referring to it are skipped.
    pub fn remove_mesh(&mut self, handle: MeshHandle) -> Result<(), SceneError> {
        self.meshes
            .remove(handle.index(), handle.generation())
            .ok_or(SceneError::StaleHandle)?;
        self.bump_removal();
        Ok(())
    }

    /// The mesh's CPU data (`None` if stale or released).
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

    // -------------------------------------------------------------- textures

    /// Adds a texture. Mipmaps (if requested) are generated here, on the
    /// calling thread.
    pub fn add_texture(
        &mut self,
        image: ImageData,
        options: TextureOptions,
    ) -> Result<TextureHandle, SceneError> {
        image.validate()?;
        let levels = TextureLevels::new(image, options.mipmaps);
        let info = Self::make_texture_info(&levels, options);
        let revision = self.bump_resource();
        let (index, generation) = self.textures.insert(TextureEntry {
            levels: Some(Arc::new(levels)),
            info,
            revision,
        });
        Ok(TextureHandle::from_raw_parts(index, generation))
    }

    fn make_texture_info(levels: &TextureLevels, options: TextureOptions) -> TextureInfo {
        let base = &levels.levels[0];
        TextureInfo {
            width: base.width,
            height: base.height,
            format: base.format,
            mip_level_count: levels.levels.len() as u32,
            options,
        }
    }

    /// Replaces a texture's pixels (the size and format may change).
    pub fn update_texture(
        &mut self,
        handle: TextureHandle,
        image: ImageData,
    ) -> Result<(), SceneError> {
        image.validate()?;
        let options = self
            .textures
            .get(handle.index(), handle.generation())
            .ok_or(SceneError::StaleHandle)?
            .info
            .options;
        let levels = TextureLevels::new(image, options.mipmaps);
        let info = Self::make_texture_info(&levels, options);
        let revision = self.bump_resource();
        let Some(entry) = self.textures.get_mut(handle.index(), handle.generation()) else {
            return Err(SceneError::StaleHandle);
        };
        entry.levels = Some(Arc::new(levels));
        entry.info = info;
        entry.revision = revision;
        Ok(())
    }

    /// Removes a texture. Materials still referring to it bind the default
    /// white texture instead.
    pub fn remove_texture(&mut self, handle: TextureHandle) -> Result<(), SceneError> {
        self.textures
            .remove(handle.index(), handle.generation())
            .ok_or(SceneError::StaleHandle)?;
        self.bump_removal();
        Ok(())
    }

    /// The texture's level-0 image (`None` if stale or released).
    pub fn texture(&self, handle: TextureHandle) -> Option<&ImageData> {
        self.textures
            .get(handle.index(), handle.generation())?
            .levels
            .as_deref()
            .and_then(|l| l.levels.first())
    }

    /// The texture's metadata.
    pub fn texture_info(&self, handle: TextureHandle) -> Option<TextureInfo> {
        Some(self.textures.get(handle.index(), handle.generation())?.info)
    }

    /// Number of live textures.
    pub fn texture_count(&self) -> usize {
        self.textures.len()
    }

    // --------------------------------------------------------------- shaders

    /// Registers a WGSL material shader. The source is parsed and
    /// validated immediately on the CPU and checked against the engine
    /// interface (see `shaders/standard.wgsl`), so invalid WGSL is an
    /// error here and never reaches a device.
    pub fn add_shader(&mut self, name: &str, wgsl: &str) -> Result<ShaderHandle, ShaderError> {
        Ok(self.add_validated_shader(shader::ValidatedShader::new(name, wgsl)?))
    }

    /// Registers a material shader that was validated already, possibly on
    /// another thread (see [`ValidatedShader`](shader::ValidatedShader)).
    /// Cannot fail.
    pub fn add_validated_shader(&mut self, shader: shader::ValidatedShader) -> ShaderHandle {
        let (source, info) = shader.into_parts();
        self.bump_resource();
        let (index, generation) = self.shaders.insert(ShaderEntry {
            source,
            info: Arc::new(info),
        });
        ShaderHandle::from_raw_parts(index, generation)
    }

    /// Removes a registered shader (built-ins cannot be removed).
    /// Materials still using it are skipped.
    pub fn remove_shader(&mut self, handle: ShaderHandle) -> Result<(), SceneError> {
        if handle.is_builtin() {
            return Err(SceneError::BuiltinShader);
        }
        self.shaders
            .remove(handle.index(), handle.generation())
            .ok_or(SceneError::StaleHandle)?;
        self.bump_removal();
        Ok(())
    }

    /// Reflection data of a shader.
    pub fn shader_info(&self, handle: ShaderHandle) -> Option<&ShaderInfo> {
        Some(&self.shaders.get(handle.index(), handle.generation())?.info)
    }

    // --------------------------------------------------------------- buffers

    fn padded_buffer(mut bytes: Vec<u8>) -> (Vec<u8>, u64) {
        let size = (bytes.len() as u64).max(16).next_multiple_of(4);
        bytes.resize(size as usize, 0);
        (bytes, size)
    }

    /// Adds an opaque application storage buffer, bound read-only in
    /// `@group(2)` of materials listing it in
    /// [`Material::buffers`]. The engine never interprets the bytes. The
    /// buffer is zero-padded to a multiple of 4 bytes (minimum 16).
    pub fn add_buffer(&mut self, bytes: Vec<u8>) -> BufferHandle {
        let (data, size) = Self::padded_buffer(bytes);
        let revision = self.bump_resource();
        let (index, generation) = self.buffers.insert(BufferEntry {
            data: Arc::new(data),
            size,
            revision,
            write_revision: revision,
            dirty: None,
        });
        BufferHandle::from_raw_parts(index, generation)
    }

    /// Overwrites part of a storage buffer. `offset` and the length must be
    /// multiples of 4.
    pub fn update_buffer(
        &mut self,
        handle: BufferHandle,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), SceneError> {
        let len = bytes.len() as u64;
        let size = self
            .buffers
            .get(handle.index(), handle.generation())
            .ok_or(SceneError::StaleHandle)?
            .size;
        if !offset.is_multiple_of(4) || !len.is_multiple_of(4) {
            return Err(SceneError::Unaligned { offset, len });
        }
        if offset.checked_add(len).is_none_or(|end| end > size) {
            return Err(SceneError::OutOfRange { offset, len, size });
        }
        if len == 0 {
            return Ok(());
        }
        let revision = self.bump_resource();
        let Some(entry) = self.buffers.get_mut(handle.index(), handle.generation()) else {
            return Err(SceneError::StaleHandle);
        };
        let start = offset as usize;
        Arc::make_mut(&mut entry.data)[start..start + bytes.len()].copy_from_slice(bytes);
        entry.write_revision = revision;
        entry.dirty = union(entry.dirty, offset, offset + len);
        Ok(())
    }

    /// Replaces a storage buffer's contents (the size may change).
    pub fn replace_buffer(
        &mut self,
        handle: BufferHandle,
        bytes: Vec<u8>,
    ) -> Result<(), SceneError> {
        if self
            .buffers
            .get(handle.index(), handle.generation())
            .is_none()
        {
            return Err(SceneError::StaleHandle);
        }
        let (data, size) = Self::padded_buffer(bytes);
        let revision = self.bump_resource();
        let Some(entry) = self.buffers.get_mut(handle.index(), handle.generation()) else {
            return Err(SceneError::StaleHandle);
        };
        entry.data = Arc::new(data);
        entry.size = size;
        entry.revision = revision;
        entry.write_revision = revision;
        entry.dirty = None;
        Ok(())
    }

    /// Removes a storage buffer.
    pub fn remove_buffer(&mut self, handle: BufferHandle) -> Result<(), SceneError> {
        self.buffers
            .remove(handle.index(), handle.generation())
            .ok_or(SceneError::StaleHandle)?;
        self.bump_removal();
        Ok(())
    }

    /// The storage buffer's bytes (including padding).
    pub fn buffer_data(&self, handle: BufferHandle) -> Option<&[u8]> {
        Some(
            self.buffers
                .get(handle.index(), handle.generation())?
                .data
                .as_slice(),
        )
    }

    // ------------------------------------------------------------- materials

    /// Adds a material after checking its CPU-side invariants
    /// ([`Material::validate`]). Referenced resources are resolved at render
    /// time.
    pub fn add_material(&mut self, material: Material) -> Result<MaterialHandle, SceneError> {
        material.validate().map_err(SceneError::InvalidMaterial)?;
        let revision = self.bump_resource();
        let (index, generation) = self.materials.insert(MaterialEntry { material, revision });
        Ok(MaterialHandle::from_raw_parts(index, generation))
    }

    /// The material.
    pub fn material(&self, handle: MaterialHandle) -> Option<&Material> {
        Some(
            &self
                .materials
                .get(handle.index(), handle.generation())?
                .material,
        )
    }

    /// Mutable access to a material (assumed modified: bumps the revision).
    /// Invalid edits are reported at render time and the material's nodes
    /// are skipped.
    pub fn material_mut(&mut self, handle: MaterialHandle) -> Option<&mut Material> {
        self.materials.get(handle.index(), handle.generation())?;
        let revision = self.bump_resource();
        let entry = self
            .materials
            .get_mut(handle.index(), handle.generation())?;
        entry.revision = revision;
        Some(&mut entry.material)
    }

    /// Replaces a material after validating it.
    pub fn set_material(
        &mut self,
        handle: MaterialHandle,
        material: Material,
    ) -> Result<(), SceneError> {
        material.validate().map_err(SceneError::InvalidMaterial)?;
        let slot = self.material_mut(handle).ok_or(SceneError::StaleHandle)?;
        *slot = material;
        Ok(())
    }

    /// Removes a material. Nodes still using it are skipped.
    pub fn remove_material(&mut self, handle: MaterialHandle) -> Result<(), SceneError> {
        self.materials
            .remove(handle.index(), handle.generation())
            .ok_or(SceneError::StaleHandle)?;
        self.bump_removal();
        Ok(())
    }

    /// Number of live materials.
    pub fn material_count(&self) -> usize {
        self.materials.len()
    }

    // ----------------------------------------------------------------- nodes

    /// Adds a node. Its mesh and material are resolved at render time;
    /// nodes with stale references are skipped.
    pub fn add_node(&mut self, node: Node) -> NodeHandle {
        self.bump();
        let (index, generation) = self.nodes.insert(node);
        NodeHandle::from_raw_parts(index, generation)
    }

    /// The node.
    pub fn node(&self, handle: NodeHandle) -> Option<&Node> {
        self.nodes.get(handle.index(), handle.generation())
    }

    /// Mutable access to a node (assumed modified: bumps the revision).
    pub fn node_mut(&mut self, handle: NodeHandle) -> Option<&mut Node> {
        self.nodes.get(handle.index(), handle.generation())?;
        self.bump();
        self.nodes.get_mut(handle.index(), handle.generation())
    }

    /// Sets a node's transform.
    pub fn set_node_transform(
        &mut self,
        handle: NodeHandle,
        transform: Mat4,
    ) -> Result<(), SceneError> {
        self.node_mut(handle)
            .ok_or(SceneError::StaleHandle)?
            .transform = transform;
        Ok(())
    }

    /// Removes a node.
    pub fn remove_node(&mut self, handle: NodeHandle) -> Result<(), SceneError> {
        self.nodes
            .remove(handle.index(), handle.generation())
            .ok_or(SceneError::StaleHandle)?;
        self.bump();
        Ok(())
    }

    /// Iterates over all nodes.
    pub fn nodes(&self) -> impl Iterator<Item = (NodeHandle, &Node)> + '_ {
        self.nodes
            .iter()
            .map(|(i, g, n)| (NodeHandle::from_raw_parts(i, g), n))
    }

    /// Number of live nodes.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    // ------------------------------------------------------- camera & lights

    /// The camera.
    #[inline]
    pub fn camera(&self) -> &Camera {
        &self.camera
    }

    /// Mutable camera (assumed modified: bumps the revision).
    pub fn camera_mut(&mut self) -> &mut Camera {
        self.bump();
        &mut self.camera
    }

    /// Replaces the camera.
    pub fn set_camera(&mut self, camera: Camera) {
        *self.camera_mut() = camera;
    }

    /// The ambient light.
    #[inline]
    pub fn ambient(&self) -> &AmbientLight {
        &self.ambient
    }

    /// Replaces the ambient light.
    pub fn set_ambient(&mut self, ambient: AmbientLight) {
        self.bump();
        self.ambient = ambient;
    }

    /// The directional light.
    #[inline]
    pub fn directional(&self) -> &DirectionalLight {
        &self.directional
    }

    /// Replaces the directional light.
    pub fn set_directional(&mut self, light: DirectionalLight) {
        self.bump();
        self.directional = light;
    }

    /// The colour the target is cleared to (linear).
    #[inline]
    pub fn clear_color(&self) -> Color {
        self.clear_color
    }

    /// Sets the clear colour (linear).
    pub fn set_clear_color(&mut self, color: Color) {
        self.bump();
        self.clear_color = color;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::{primitives, VertexFormat, VertexSemantic};

    fn assert_send<T: Send>() {}

    #[test]
    fn scene_is_send() {
        assert_send::<Scene>();
    }

    #[test]
    fn builtins_exist_and_cannot_be_removed() {
        let mut scene = Scene::new();
        assert!(scene.shader_info(ShaderHandle::UNLIT).is_some());
        assert_eq!(
            scene.shader_info(ShaderHandle::STANDARD).unwrap().name,
            "standard"
        );
        assert_eq!(
            scene.remove_shader(ShaderHandle::STANDARD),
            Err(SceneError::BuiltinShader)
        );
    }

    #[test]
    fn handles_are_generational() {
        let mut scene = Scene::new();
        let a = scene.add_mesh(primitives::cube(1.0)).unwrap();
        scene.remove_mesh(a).unwrap();
        assert_eq!(scene.remove_mesh(a), Err(SceneError::StaleHandle));
        let b = scene.add_mesh(primitives::cube(2.0)).unwrap();
        assert_eq!(a.index(), b.index(), "slot reused");
        assert_ne!(a, b);
        assert!(scene.mesh(a).is_none());
        assert!(scene.mesh(b).is_some());
        assert_eq!(
            scene.update_mesh_vertices(a, 0, &[]),
            Err(SceneError::StaleHandle)
        );
        assert!(scene.node_mut(NodeHandle::from_raw_parts(5, 1)).is_none());
        assert!(scene
            .material_mut(MaterialHandle::from_raw_parts(0, 9))
            .is_none());
    }

    #[test]
    fn revisions_track_every_mutation() {
        let mut scene = Scene::new();
        let r0 = scene.revision();
        let mesh = scene.add_mesh(primitives::cube(1.0)).unwrap();
        let r1 = scene.revision();
        assert!(r1 > r0);
        assert_eq!(scene.resource_revision, r1);
        let mat = scene.add_material(Material::lit(Color::RED)).unwrap();
        let node = scene.add_node(Node::new(mesh, mat));
        let r2 = scene.revision();
        assert!(r2 > r1);
        assert!(scene.resource_revision < r2, "nodes are not resources");
        scene
            .set_node_transform(node, Mat4::from_scale(engine_core::glam::Vec3::splat(2.0)))
            .unwrap();
        scene.camera_mut();
        scene.set_clear_color(Color::BLACK);
        assert_eq!(scene.revision(), r2 + 3);
        // Failed mutations do not bump.
        let r3 = scene.revision();
        assert!(scene.remove_node(NodeHandle::from_raw_parts(9, 9)).is_err());
        assert_eq!(scene.revision(), r3);
        let epoch = scene.removal_epoch;
        scene.remove_material(mat).unwrap();
        assert_eq!(scene.removal_epoch, epoch + 1);
    }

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
        assert_eq!(entry.dirty, Some((stride as u64, 4 * stride as u64)));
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
            scene.add_mesh(mesh),
            Err(SceneError::ReservedLocation { location: 11 })
        );
    }

    #[test]
    fn buffers_pad_and_check_alignment() {
        let mut scene = Scene::new();
        let b = scene.add_buffer(vec![1, 2, 3]);
        assert_eq!(scene.buffer_data(b).unwrap().len(), 16);
        assert_eq!(
            scene.update_buffer(b, 2, &[0; 4]),
            Err(SceneError::Unaligned { offset: 2, len: 4 })
        );
        assert!(matches!(
            scene.update_buffer(b, 16, &[0; 4]),
            Err(SceneError::OutOfRange { .. })
        ));
        scene.update_buffer(b, 4, &[5; 8]).unwrap();
        assert_eq!(
            &scene.buffer_data(b).unwrap()[..12],
            &[1, 2, 3, 0, 5, 5, 5, 5, 5, 5, 5, 5]
        );
        scene.replace_buffer(b, vec![0; 64]).unwrap();
        assert_eq!(scene.buffer_data(b).unwrap().len(), 64);
    }

    #[test]
    fn invalid_inputs_are_errors() {
        let mut scene = Scene::new();
        let bad_image = ImageData {
            width: 2,
            height: 2,
            format: PixelFormat::Rgba8Unorm,
            pixels: vec![0; 3],
        };
        assert!(matches!(
            scene.add_texture(bad_image, TextureOptions::default()),
            Err(SceneError::InvalidImage(_))
        ));
        let mut mesh = primitives::cube(1.0);
        mesh.vertex_count += 1;
        assert!(matches!(
            scene.add_mesh(mesh),
            Err(SceneError::InvalidMesh(_))
        ));
        assert!(matches!(
            scene.add_material(Material::custom(ShaderHandle::UNLIT).with_params(vec![0; 3])),
            Err(SceneError::InvalidMaterial(_))
        ));
        assert!(scene.add_shader("bad", "not wgsl").is_err());
    }

    #[test]
    fn textures_generate_mips_and_update() {
        let mut scene = Scene::new();
        let img = ImageData::solid(Color::RED, 16, 8).unwrap();
        let t = scene.add_texture(img, TextureOptions::default()).unwrap();
        assert_eq!(scene.texture_info(t).unwrap().mip_level_count, 5);
        let small = ImageData::solid(Color::BLUE, 2, 2).unwrap();
        scene.update_texture(t, small).unwrap();
        let info = scene.texture_info(t).unwrap();
        assert_eq!((info.width, info.height, info.mip_level_count), (2, 2, 2));
        scene.remove_texture(t).unwrap();
        assert!(scene.texture(t).is_none());
    }
}
