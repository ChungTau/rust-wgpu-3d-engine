use std::collections::HashMap;
use std::sync::Arc;

use engine_core::math::Mat4;
use engine_core::mesh::LOCATION_TANGENT;
use engine_core::{
    Indices, MeshData, ModelData, ModelPrimitive, PrimitiveTopology, VertexAttribute, VertexFormat,
    VertexLayout, VertexSemantic,
};

use super::super::{Entry, Key, Pack, PageLease, ResourceKey, SourceId};
use super::wire::{Reader, Writer, check_label, count, reserve};
use super::{
    AssetKey, AssetManifest, EncodedPage, Error, GEOMETRY_KIND, Limits, check_entry, check_lease,
    read_page,
};

const MAGIC: &[u8; 8] = b"W3DGEOM1";
const HEADER_BYTES: u64 = 40;
const MESH_HEADER_BYTES: usize = 11;
const PRIMITIVE_BYTES: usize = 73;

/// A geometry page in the same asset revision as its manifest.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GeometryRef {
    /// Independent geometry part. The V1 compiler writes part zero.
    pub part: u32,
    /// Exact indexed bytes in the geometry page.
    pub bytes: u64,
}

impl GeometryRef {
    /// Compute the Kind 5 page address.
    pub const fn page_key(self, asset: AssetKey) -> Key {
        asset.page_key(GEOMETRY_KIND, self.part)
    }

    /// Validate a directory record before an asynchronous request.
    pub fn check_entry(self, asset: AssetKey, entry: &Entry, limits: Limits) -> Result<(), Error> {
        self.validate(limits)?;
        check_entry(
            entry,
            self.page_key(asset),
            HEADER_BYTES,
            limits.max_geometry_bytes,
            Some(self.bytes),
        )
    }

    /// Read only this checked geometry page from a synchronous pack.
    pub fn read(self, pack: &Pack, asset: AssetKey, limits: Limits) -> Result<Geometry, Error> {
        let key = self.page_key(asset);
        let entry = pack.entry(key).ok_or(Error::Directory(key))?;
        self.check_entry(asset, entry, limits)?;
        Geometry::decode(&read_page(pack, entry)?, asset, self.part, limits)
    }

    /// Decode this geometry from an authenticated, already budgeted R6 lease.
    pub fn from_lease(
        self,
        source: SourceId,
        asset: AssetKey,
        limits: Limits,
        lease: &PageLease,
        lookup: impl FnMut(ResourceKey) -> Option<Entry>,
    ) -> Result<Geometry, Error> {
        let entry = check_lease(source, self.page_key(asset), lease, lookup)?;
        self.check_entry(asset, &entry, limits)?;
        Geometry::decode(lease.bytes(), asset, self.part, limits)
    }

    pub(super) fn validate(self, limits: Limits) -> Result<(), Error> {
        if self.bytes < HEADER_BYTES {
            return Err(Error::Invalid("geometry page length"));
        }
        if self.bytes > limits.max_geometry_bytes {
            return Err(Error::Limit("geometry page bytes"));
        }
        Ok(())
    }
}

/// A primitive placement referencing one of the geometry page's shared meshes.
#[derive(Clone, Debug, PartialEq)]
pub struct GeometryPrimitive {
    /// Index into [`Geometry::meshes`].
    pub mesh: u32,
    /// Index into the manifest materials, or the engine's default material.
    pub material: Option<u32>,
    /// Finite model-space placement with the affine column-vector convention.
    pub transform: Mat4,
    /// Optional author-provided primitive label.
    pub name: Option<String>,
}

/// Checked CPU geometry with a single mesh allocation per authored mesh identity.
///
/// V1 stores the engine's standard vertex layout, optionally extended with the
/// glTF loader's tangent attribute. The mesh table is distinct from its placements
/// so another geometry layout can distribute shared meshes among independent pages.
#[derive(Clone, Debug)]
pub struct Geometry {
    meshes: Vec<Arc<MeshData>>,
    primitives: Vec<GeometryPrimitive>,
    origin: Option<(AssetKey, GeometryRef)>,
}

impl Geometry {
    /// Cook the checked geometry portion of an engine model, sharing mesh Arc allocations.
    ///
    /// Meshes keep first-appearance order. Texture data and image indices are ignored;
    /// the material slots will come from the separately constructed manifest.
    pub fn from_model(model: &ModelData, limits: Limits) -> Result<Self, Error> {
        count(
            model.primitives.len(),
            limits.max_primitives,
            "geometry primitives",
        )?;
        count(model.materials.len(), limits.max_materials, "materials")?;
        let mut meshes = Vec::new();
        let mut mesh_ids = HashMap::new();
        let mut primitives = reserve(model.primitives.len())?;
        for primitive in &model.primitives {
            let pointer = Arc::as_ptr(&primitive.mesh);
            let id = if let Some(&id) = mesh_ids.get(&pointer) {
                id
            } else {
                let mesh_count = count(meshes.len() + 1, limits.max_meshes, "geometry meshes")?;
                let id = mesh_count - 1;
                meshes.try_reserve(1).map_err(|_| Error::Allocation)?;
                mesh_ids.try_reserve(1).map_err(|_| Error::Allocation)?;
                mesh_ids.insert(pointer, id);
                meshes.push(Arc::clone(&primitive.mesh));
                id
            };
            let material = primitive
                .material
                .map(u32::try_from)
                .transpose()
                .map_err(|_| Error::Invalid("primitive material reference"))?;
            if material.is_some_and(|material| material as usize >= model.materials.len()) {
                return Err(Error::Invalid("primitive material reference"));
            }
            check_label(primitive.name.as_deref(), limits.max_label_bytes)?;
            primitives.push(GeometryPrimitive {
                mesh: id,
                material,
                transform: primitive.transform,
                name: primitive.name.clone(),
            });
        }
        let geometry = Self {
            meshes,
            primitives,
            origin: None,
        };
        geometry.check_limits(limits)?;
        for mesh in &geometry.meshes {
            validate_mesh(mesh)?;
        }
        Ok(geometry)
    }

    /// Read-only access to checked, distinct mesh allocations.
    pub fn meshes(&self) -> &[Arc<MeshData>] {
        &self.meshes
    }

    /// Read-only access to primitive placements and references.
    pub fn primitives(&self) -> &[GeometryPrimitive] {
        &self.primitives
    }

    /// Reconstruct a checked engine model with material factors and no source images.
    ///
    /// Texture bindings remain in the manifest for the cooked renderer. Primitives
    /// which reference the same geometry table entry share one Arc allocation.
    pub fn to_model(&self, manifest: &AssetManifest, limits: Limits) -> Result<ModelData, Error> {
        let bytes = self.check_limits(limits)?;
        manifest.validate(limits)?;
        let reference = manifest
            .geometry
            .ok_or(Error::Invalid("missing scene geometry reference"))?;
        if reference.bytes != bytes
            || self
                .origin
                .is_some_and(|origin| origin != (manifest.key, reference))
        {
            return Err(Error::Directory(reference.page_key(manifest.key)));
        }
        let mut primitives = reserve(self.primitives.len())?;
        for primitive in &self.primitives {
            let material = primitive.material.map(|id| id as usize);
            if material.is_some_and(|id| id >= manifest.materials.len()) {
                return Err(Error::Invalid("primitive material reference"));
            }
            primitives.push(ModelPrimitive {
                mesh: Arc::clone(&self.meshes[primitive.mesh as usize]),
                material,
                transform: primitive.transform,
                name: primitive.name.clone(),
            });
        }
        let mut materials = reserve(manifest.materials.len())?;
        materials.extend(
            manifest
                .materials
                .iter()
                .map(|material| material.factors.clone()),
        );
        Ok(ModelData {
            primitives,
            materials,
            images: Vec::new(),
        })
    }

    /// Encode independently readable geometry for the named asset and part.
    pub fn encode(&self, asset: AssetKey, part: u32, limits: Limits) -> Result<Vec<u8>, Error> {
        self.check_limits(limits)?;
        let mut writer = Writer::new(MAGIC, limits.max_geometry_bytes)?;
        writer.u64(asset.asset)?;
        writer.u64(asset.revision)?;
        writer.u32(part)?;
        writer.u32(self.meshes.len() as u32)?;
        writer.u32(self.primitives.len() as u32)?;
        for mesh in &self.meshes {
            write_mesh(&mut writer, mesh)?;
        }
        for primitive in &self.primitives {
            writer.u32(primitive.mesh)?;
            writer.maybe_u32(primitive.material)?;
            writer.floats(primitive.transform.to_cols_array())?;
            writer.label(primitive.name.as_deref(), limits.max_label_bytes)?;
        }
        Ok(writer.bytes)
    }

    /// Decode one bounded V1 geometry page for its expected asset and part.
    pub fn decode(bytes: &[u8], asset: AssetKey, part: u32, limits: Limits) -> Result<Self, Error> {
        let mut reader = Reader::new(bytes, MAGIC, limits.max_geometry_bytes)?;
        let (id, revision, encoded_part) = (reader.u64()?, reader.u64()?, reader.u32()?);
        if (id, revision, encoded_part) != (asset.asset, asset.revision, part) {
            return Err(Error::Directory(asset.page_key(GEOMETRY_KIND, part)));
        }
        let meshes_count =
            reader.count(limits.max_meshes, MESH_HEADER_BYTES + 48, "geometry meshes")?;
        let primitive_count = reader.count(
            limits.max_primitives,
            PRIMITIVE_BYTES,
            "geometry primitives",
        )?;
        let mut meshes = reserve(meshes_count)?;
        for _ in 0..meshes_count {
            meshes.push(Arc::new(read_mesh(&mut reader)?));
        }
        let mut primitives = reserve(primitive_count)?;
        for _ in 0..primitive_count {
            let mesh = reader.u32()?;
            let material = reader.maybe_u32()?;
            let transform = Mat4::from_cols_array(&reader.floats()?);
            let name = reader.label(limits.max_label_bytes)?;
            primitives.push(GeometryPrimitive {
                mesh,
                material,
                transform,
                name,
            });
        }
        reader.finish()?;
        let origin = Some((
            asset,
            GeometryRef {
                part,
                bytes: bytes.len() as u64,
            },
        ));
        let geometry = Self {
            meshes,
            primitives,
            origin,
        };
        geometry.check_limits(limits)?;
        Ok(geometry)
    }

    /// Encode V1 scene geometry as an independent Kind 5 pack page at part zero.
    pub fn encode_page(
        &self,
        asset: AssetKey,
        limits: Limits,
    ) -> Result<(GeometryRef, EncodedPage), Error> {
        let part = 0;
        let bytes = self.encode(asset, part, limits)?;
        let reference = GeometryRef {
            part,
            bytes: bytes.len() as u64,
        };
        Ok((
            reference,
            EncodedPage::new(reference.page_key(asset), bytes),
        ))
    }

    fn check_limits(&self, limits: Limits) -> Result<u64, Error> {
        count(self.meshes.len(), limits.max_meshes, "geometry meshes")?;
        count(
            self.primitives.len(),
            limits.max_primitives,
            "geometry primitives",
        )?;
        let mut bytes = HEADER_BYTES;
        let mut add = |span: u64| {
            bytes = bytes
                .checked_add(span)
                .filter(|&len| len <= limits.max_geometry_bytes)
                .ok_or(Error::Limit("geometry page bytes"))?;
            Ok::<_, Error>(())
        };
        add(0)?;
        for mesh in &self.meshes {
            add(MESH_HEADER_BYTES as u64)?;
            add(mesh.vertex_data.len() as u64)?;
            if let Some(indices) = &mesh.indices {
                count(indices.len(), u32::MAX, "geometry indices")?;
                add(indices.as_bytes().len() as u64)?;
            }
        }
        for primitive in &self.primitives {
            check_label(primitive.name.as_deref(), limits.max_label_bytes)?;
            if primitive.mesh as usize >= self.meshes.len() {
                return Err(Error::Invalid("primitive mesh reference"));
            }
            if !primitive.transform.is_finite()
                || primitive.transform.row(3).to_array() != [0.0, 0.0, 0.0, 1.0]
            {
                return Err(Error::Invalid("primitive affine transform"));
            }
            add(PRIMITIVE_BYTES as u64)?;
            if primitive.material.is_some() {
                add(4)?;
            }
            add(primitive.name.as_ref().map_or(0, |name| name.len() as u64))?;
        }
        Ok(bytes)
    }
}

fn tangent_layout() -> Result<VertexLayout, Error> {
    let mut layout = VertexLayout::standard();
    layout
        .attributes
        .try_reserve_exact(1)
        .map_err(|_| Error::Allocation)?;
    let semantic = VertexSemantic::Tangent;
    let format = VertexFormat::Float32x4;
    layout.attributes.push(VertexAttribute {
        semantic,
        format,
        offset: layout.stride,
        shader_location: LOCATION_TANGENT,
    });
    layout.stride += format.size();
    Ok(layout)
}

pub(in crate::streaming) fn layout_id(layout: &VertexLayout) -> Result<u8, Error> {
    if layout.is_standard() {
        Ok(0)
    } else if *layout == tangent_layout()? {
        Ok(1)
    } else {
        Err(Error::Invalid("nonstandard cooked vertex layout"))
    }
}

pub(in crate::streaming) fn validate_mesh(mesh: &MeshData) -> Result<(), Error> {
    layout_id(&mesh.layout)?;
    mesh.validate()?;
    if mesh
        .vertex_data
        .as_chunks::<4>()
        .0
        .iter()
        .any(|word| !f32::from_ne_bytes([word[0], word[1], word[2], word[3]]).is_finite())
    {
        return Err(Error::Invalid("nonfinite vertex attribute"));
    }
    Ok(())
}

fn write_mesh(writer: &mut Writer, mesh: &MeshData) -> Result<(), Error> {
    writer.u8(layout_id(&mesh.layout)?)?;
    writer.u8(match mesh.topology {
        PrimitiveTopology::PointList => 0,
        PrimitiveTopology::LineList => 1,
        PrimitiveTopology::LineStrip => 2,
        PrimitiveTopology::TriangleList => 3,
        PrimitiveTopology::TriangleStrip => 4,
    })?;
    let index_width = match &mesh.indices {
        None => 0,
        Some(Indices::U16(_)) => 2,
        Some(Indices::U32(_)) => 4,
    };
    writer.u8(index_width)?;
    writer.u32(mesh.vertex_count)?;
    writer.u32(
        mesh.indices
            .as_ref()
            .map_or(0, |indices| indices.len() as u32),
    )?;
    write_words(writer, &mesh.vertex_data, 4)?;
    if let Some(indices) = &mesh.indices {
        write_words(writer, indices.as_bytes(), usize::from(index_width))?;
    }
    Ok(())
}

fn write_words(writer: &mut Writer, bytes: &[u8], word_bytes: usize) -> Result<(), Error> {
    if cfg!(target_endian = "little") {
        return writer.put(bytes);
    }
    let mut word = [0; 4];
    for source in bytes.chunks_exact(word_bytes) {
        let reversed = &mut word[..word_bytes];
        reversed.copy_from_slice(source);
        reversed.reverse();
        writer.put(reversed)?;
    }
    Ok(())
}

pub(in crate::streaming) fn read_layout(id: u8) -> Result<VertexLayout, Error> {
    match id {
        0 => Ok(VertexLayout::standard()),
        1 => tangent_layout(),
        _ => Err(Error::Invalid("cooked vertex layout ID")),
    }
}

fn read_mesh(reader: &mut Reader<'_>) -> Result<MeshData, Error> {
    let layout = read_layout(reader.u8()?)?;
    let topology = match reader.u8()? {
        0 => PrimitiveTopology::PointList,
        1 => PrimitiveTopology::LineList,
        2 => PrimitiveTopology::LineStrip,
        3 => PrimitiveTopology::TriangleList,
        4 => PrimitiveTopology::TriangleStrip,
        _ => return Err(Error::Invalid("primitive topology")),
    };
    let index_width = usize::from(reader.u8()?);
    let vertex_count = reader.u32()?;
    let index_count = reader.u32()? as usize;
    if !matches!(index_width, 0 | 2 | 4)
        || (index_width == 0) != (index_count == 0)
        || vertex_count == 0
    {
        return Err(Error::Invalid("vertex or index header"));
    }
    let vertex_bytes = (vertex_count as usize)
        .checked_mul(layout.stride as usize)
        .ok_or(Error::Limit("vertex bytes"))?;
    let index_bytes = index_count
        .checked_mul(index_width)
        .ok_or(Error::Limit("index bytes"))?;
    let raw_vertices = reader.take(vertex_bytes)?;
    let raw_indices = reader.take(index_bytes)?;
    let mut vertex_data = reserve(raw_vertices.len())?;
    vertex_data.extend_from_slice(raw_vertices);
    if cfg!(target_endian = "big") {
        for word in vertex_data.as_chunks_mut::<4>().0.iter_mut() {
            word.reverse();
        }
    }
    let indices = match index_width {
        2 => Some(Indices::U16(read_indices(raw_indices, u16::from_le_bytes)?)),
        4 => Some(Indices::U32(read_indices(raw_indices, u32::from_le_bytes)?)),
        _ => None,
    };
    let mesh = MeshData {
        layout,
        vertex_data,
        vertex_count,
        indices,
        topology,
    };
    validate_mesh(&mesh)?;
    Ok(mesh)
}

fn read_indices<T, const N: usize>(
    bytes: &[u8],
    convert: impl Fn([u8; N]) -> T,
) -> Result<Vec<T>, Error> {
    let mut indices = reserve(bytes.len() / N)?;
    for word in bytes.as_chunks::<N>().0 {
        indices.push(convert(*word));
    }
    Ok(indices)
}
