use std::ops::Range;

use engine_core::VertexAttribute;

use super::super::manifest::wire::reserve;
use super::super::manifest::{self, AssetKey, GeometryPrimitive, GeometryRef};
use super::super::{Entry, Pack, PageLease, ResourceKey, SourceId};
use super::page::{MIN_BYTES, PageInput, Shape};
use super::{
    Error, GeometryLimits, GeometryMesh, GeometryNode, GeometryPart, IDENTITY_BYTES, INDEX_PAYLOAD,
    PAGE_PAYLOAD, Reader, Writer, addressable, bytes_for, check_entry, check_lease, key,
    read_identity, standalone, sum_bytes, write_identity,
};

mod authored;
mod records;
mod siblings;

use super::proof::AUTHORED_FLAG;
pub(super) use authored::{
    AUTHORED_NODE_BYTES, AuthoredIndex, AuthoredNode, LEVEL_MESH_BYTES, LevelMesh, Siblings,
};

use records::{MESH_BYTES, NODE_BYTES, PART_BYTES, PRIMITIVE_MIN_BYTES};

const MAGIC: &[u8; 8] = b"W3DGTRE1";
const HEADER: usize = IDENTITY_BYTES + 4 * 4;

/// Immutable mesh, placement, node and part metadata from one checked directory.
#[derive(Debug)]
pub struct GeometryIndex {
    records: IndexRecords,
    index_entry: Entry,
    authored: Option<AuthoredIndex>,
    pages: Vec<GeometryPart>,
    entries: Vec<Entry>,
    triangle_starts: Vec<u32>,
    retained_bytes: u64,
}

#[derive(Debug)]
pub(super) struct IndexRecords {
    pub(super) meshes: Vec<GeometryMesh>,
    pub(super) primitives: Vec<GeometryPrimitive>,
    pub(super) roots: Vec<Range<u32>>,
    pub(super) nodes: Vec<GeometryNode>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PartRecord {
    pub(super) node: u32,
    pub(super) stored: u64,
    pub(super) vertex_bytes: u64,
    pub(super) index_count: u32,
    pub(super) meshlets: u32,
    pub(super) triangle_start: u32,
}

impl GeometryIndex {
    /// Validate a manifest reference before requesting the independent index.
    pub fn check_entry(
        asset: AssetKey,
        reference: GeometryRef,
        entry: &Entry,
        limits: manifest::Limits,
    ) -> Result<(), Error> {
        if reference.part != 0 {
            return Err(Error::Invalid("geometry index is not part zero"));
        }
        check_entry(
            entry,
            key(asset, 0),
            INDEX_PAYLOAD,
            reference.bytes,
            HEADER as u64,
            limits.max_geometry_bytes,
        )
    }

    /// Conservative decode allocation bound, excluding the already charged index lease.
    pub fn capture_bytes(index_bytes: u64, limits: GeometryLimits) -> Result<u64, Error> {
        if index_bytes > limits.index_bytes() {
            return Err(Error::Limit("geometry index bytes"));
        }
        if index_bytes < HEADER as u64 {
            return Err(Error::Invalid("geometry index length"));
        }
        let mesh = size_of::<GeometryMesh>()
            + size_of::<Range<u32>>()
            + 5 * size_of::<VertexAttribute>()
            + size_of::<bool>()
            + size_of::<u32>();
        let node = size_of::<GeometryNode>() + size_of::<u32>();
        let part = size_of::<GeometryPart>() + size_of::<Entry>() + size_of::<u32>();
        let overhead = [
            mesh.div_ceil(MESH_BYTES),
            node.div_ceil(NODE_BYTES),
            part.div_ceil(PART_BYTES),
            size_of::<GeometryPrimitive>().div_ceil(PRIMITIVE_MIN_BYTES),
        ]
        .into_iter()
        .fold(1, usize::max) as u64;
        let capture = (index_bytes - HEADER as u64)
            .checked_mul(overhead)
            .ok_or(Error::Limit("geometry index capture"))?;
        sum_bytes([capture, size_of::<Self>() as u64])
    }

    /// Read only the index bytes and verify the part metadata against the directory.
    pub fn read(
        pack: &Pack,
        asset: AssetKey,
        reference: GeometryRef,
        limits: GeometryLimits,
    ) -> Result<Self, Error> {
        let entry = standalone(pack, reference.page_key(asset))?;
        Self::check_entry(asset, reference, &entry, limits.manifest)?;
        Self::capture_bytes(reference.bytes, limits)?;
        let size = addressable(entry.stored)?;
        let mut bytes = reserve(size)?;
        bytes.resize(size, 0);
        pack.read_into(entry.key, &mut bytes)?;
        Self::decode(&bytes, pack.source_id(), entry, limits, |address| {
            standalone(pack, address.key).ok()
        })
    }

    /// Decode an authenticated index without reading any content part.
    ///
    /// The caller checks that the index and referenced parts have no Pack parent
    /// or dependencies. A directory-only lookup cannot inspect those relationships.
    pub fn from_lease(
        source: SourceId,
        asset: AssetKey,
        reference: GeometryRef,
        limits: GeometryLimits,
        lease: &PageLease,
        mut lookup: impl FnMut(ResourceKey) -> Option<Entry>,
    ) -> Result<Self, Error> {
        let address = ResourceKey {
            source,
            key: reference.page_key(asset),
        };
        let entry = check_lease(address, lease, &mut lookup)?;
        Self::check_entry(asset, reference, &entry, limits.manifest)?;
        Self::capture_bytes(reference.bytes, limits)?;
        Self::decode(lease.bytes(), source, entry, limits, lookup)
    }

    /// Mesh metadata in first placement order.
    pub fn meshes(&self) -> &[GeometryMesh] {
        &self.records.meshes
    }

    /// Primitive placements in original draw order.
    pub fn primitives(&self) -> &[GeometryPrimitive] {
        &self.records.primitives
    }

    /// Independently readable parts. Part n is at index n - 1.
    pub fn pages(&self) -> &[GeometryPart] {
        &self.pages
    }

    /// Nodes in breadth-first order.
    pub fn nodes(&self) -> &[GeometryNode] {
        &self.records.nodes
    }

    /// The complete root set for the given mesh.
    pub fn roots(&self, mesh: u32) -> Option<Range<u32>> {
        self.records.roots.get(mesh as usize).cloned()
    }

    /// Zero-based source level of a node, in coarsest-to-finest order.
    pub fn node_level(&self, node: u32) -> Option<u32> {
        self.records.nodes.get(node as usize)?;
        Some(
            self.authored
                .as_ref()
                .map_or(0, |authored| authored.nodes[node as usize].level),
        )
    }

    /// Number of authored source levels. Lossless root-only packs have one level.
    pub fn levels(&self) -> u32 {
        self.authored.as_ref().map_or(1, |authored| authored.levels)
    }

    /// Retained capacity of the index, including labels and layouts.
    pub fn retained_bytes(&self) -> u64 {
        self.retained_bytes
    }

    fn decode(
        bytes: &[u8],
        source: SourceId,
        index_entry: Entry,
        limits: GeometryLimits,
        mut lookup: impl FnMut(ResourceKey) -> Option<Entry>,
    ) -> Result<Self, Error> {
        let mut reader = Reader::raw(bytes);
        let asset = AssetKey {
            asset: index_entry.key.asset,
            revision: index_entry.key.revision,
        };
        let flags = read_identity(&mut reader, MAGIC, key(asset, 0))?;
        let counts = [
            reader.count(limits.manifest.max_meshes, MESH_BYTES, "geometry meshes")?,
            reader.count(
                limits.manifest.max_primitives,
                PRIMITIVE_MIN_BYTES,
                "geometry primitives",
            )?,
            reader.count(limits.max_nodes, NODE_BYTES, "geometry nodes")?,
            reader.count(limits.max_pages, PART_BYTES, "geometry parts")?,
        ];
        let [mesh_count, primitive_count, node_count, part_count] = counts;
        let min_body = sum_bytes(
            counts
                .into_iter()
                .zip([MESH_BYTES, PRIMITIVE_MIN_BYTES, NODE_BYTES, PART_BYTES])
                .map(|(count, size)| count as u64 * size as u64),
        )?;
        if counts.contains(&0) || min_body > (bytes.len() - HEADER) as u64 {
            return Err(Error::Invalid("geometry index counts"));
        }
        let mut meshes = reserve(mesh_count)?;
        let mut roots = reserve(mesh_count)?;
        let mut primitives = reserve(primitive_count)?;
        let mut nodes = reserve(node_count)?;
        for _ in 0..mesh_count {
            let (mesh, mesh_roots) = records::read_mesh(&mut reader)?;
            meshes.push(mesh);
            roots.push(mesh_roots);
        }
        for _ in 0..primitive_count {
            primitives.push(records::read_primitive(&mut reader, limits)?);
        }
        for _ in 0..node_count {
            nodes.push(records::read_node(&mut reader)?);
        }
        let records = IndexRecords {
            meshes,
            primitives,
            roots,
            nodes,
        };
        let authored = (flags == AUTHORED_FLAG)
            .then(|| AuthoredIndex::read(&mut reader, mesh_count, node_count, limits))
            .transpose()?;
        records.validate(part_count, limits, authored.is_some())?;
        if let Some(authored) = &authored {
            authored.validate(&records)?;
        }
        let mut pages = reserve(part_count)?;
        let mut entries = reserve(part_count)?;
        let mut triangle_starts = reserve(part_count)?;
        let mut triangles = reserve(mesh_count)?;
        triangles.resize(mesh_count, 0u32);
        let mut meshlet_total = 0u32;
        for (node_id, node) in records.nodes.iter().enumerate() {
            let mesh = &records.meshes[node.mesh as usize];
            let mut authored_start = 0;
            let (next_triangle, source_triangles) = if let Some(authored) = &authored {
                let range = &authored.nodes[node_id].triangles;
                authored_start = range.start;
                (&mut authored_start, range.end)
            } else {
                (
                    &mut triangles[node.mesh as usize],
                    mesh.info.triangle_count() as u32,
                )
            };
            for part in node.parts.clone() {
                let wire = PartRecord::read(&mut reader)?;
                if wire.node as usize != node_id || wire.triangle_start != *next_triangle {
                    return Err(Error::Invalid("geometry part owner or triangle order"));
                }
                meshlet_total = meshlet_total
                    .checked_add(wire.meshlets)
                    .filter(|&count| count <= limits.max_meshlets)
                    .ok_or(Error::Limit("geometry meshlets"))?;
                *next_triangle = next_triangle
                    .checked_add(wire.index_count / 3)
                    .filter(|&count| count <= source_triangles)
                    .ok_or(Error::Invalid("geometry part triangle count"))?;
                let shape = wire.shape(mesh.info.layout.stride, authored.is_some())?;
                let part_key = ResourceKey {
                    source,
                    key: key(asset, part),
                };
                let entry = lookup(part_key).ok_or(Error::Directory(part_key.key))?;
                check_entry(
                    &entry,
                    part_key.key,
                    PAGE_PAYLOAD,
                    wire.stored,
                    MIN_BYTES,
                    limits.page_bytes(),
                )?;
                pages.push(GeometryPart {
                    key: part_key,
                    node: wire.node,
                    stored: wire.stored,
                    capture_bytes: shape.capture()?,
                    vertex_bytes: wire.vertex_bytes,
                    index_count: wire.index_count,
                    meshlets: wire.meshlets,
                });
                entries.push(entry);
                triangle_starts.push(wire.triangle_start);
            }
            if authored.is_some() && authored_start != source_triangles {
                return Err(Error::Invalid("authored geometry part coverage"));
            }
        }
        if authored.is_none()
            && triangles
                .into_iter()
                .zip(&records.meshes)
                .any(|(count, mesh)| u64::from(count) != mesh.info.triangle_count())
        {
            return Err(Error::Invalid("geometry root triangle coverage"));
        }
        reader.finish()?;
        let retained_bytes = sum_bytes([
            size_of::<Self>() as u64,
            records.retained_bytes()?,
            authored
                .as_ref()
                .map(AuthoredIndex::retained_bytes)
                .transpose()?
                .unwrap_or(0),
            bytes_for::<GeometryPart>(pages.capacity())?,
            bytes_for::<Entry>(entries.capacity())?,
            bytes_for::<u32>(triangle_starts.capacity())?,
        ])?;
        let checked = Self {
            records,
            index_entry,
            authored,
            pages,
            entries,
            triangle_starts,
            retained_bytes,
        };
        if checked.authored.is_some() {
            checked.validate_group_sizes(limits.max_sibling_bytes)?;
        }
        Ok(checked)
    }

    pub(super) fn page_input(&self, part: u32) -> Result<PageInput<'_>, Error> {
        let index = part
            .checked_sub(1)
            .map(|part| part as usize)
            .filter(|&index| index < self.pages.len())
            .ok_or(Error::Invalid("geometry part number"))?;
        let part = &self.pages[index];
        let node_id = part.node as usize;
        let node = &self.records.nodes[node_id];
        let mesh = &self.records.meshes[node.mesh as usize];
        let stride = mesh.info.layout.stride;
        Ok(PageInput {
            part,
            node,
            mesh,
            level_mesh: self.authored.as_ref().map_or_else(
                || LevelMesh::from_info(&mesh.info),
                |a| a.mesh(&self.records, node_id),
            ),
            authored: self.authored.as_ref().map(|a| &a.nodes[node_id]),
            entry: self.entries[index],
            triangle_start: self.triangle_starts[index],
            shape: Shape {
                stride,
                vertices: (part.vertex_bytes / u64::from(stride)) as u32,
                indices: part.index_count,
                meshlets: part.meshlets,
                authored: self.authored.is_some(),
            },
        })
    }
}

impl IndexRecords {
    pub(super) fn encoded_bytes(&self, part_count: usize) -> Result<u64, Error> {
        let placements = sum_bytes(self.primitives.iter().map(|primitive| {
            PRIMITIVE_MIN_BYTES as u64
                + u64::from(primitive.material.is_some()) * 4
                + primitive.name.as_ref().map_or(0, |name| name.len() as u64)
        }))?;
        sum_bytes([
            HEADER as u64,
            self.meshes.len() as u64 * MESH_BYTES as u64,
            self.nodes.len() as u64 * NODE_BYTES as u64,
            part_count as u64 * PART_BYTES as u64,
            placements,
        ])
    }

    pub(super) fn encode(
        &self,
        asset: AssetKey,
        limits: GeometryLimits,
        parts: impl ExactSizeIterator<Item = PartRecord>,
        authored: Option<&AuthoredIndex>,
    ) -> Result<Vec<u8>, Error> {
        let part_count = parts.len();
        let size = sum_bytes([
            self.encoded_bytes(part_count)?,
            authored
                .map(AuthoredIndex::stored)
                .transpose()?
                .unwrap_or(0),
        ])?;
        if size > limits.index_bytes() {
            return Err(Error::Limit("geometry index bytes"));
        }
        let mut writer = Writer::exact(addressable(size)?)?;
        write_identity(
            &mut writer,
            MAGIC,
            key(asset, 0),
            if authored.is_some() { AUTHORED_FLAG } else { 0 },
        )?;
        writer.u32(self.meshes.len() as u32)?;
        writer.u32(self.primitives.len() as u32)?;
        writer.u32(self.nodes.len() as u32)?;
        writer.u32(part_count as u32)?;
        for (mesh, roots) in self.meshes.iter().zip(&self.roots) {
            records::write_mesh(&mut writer, mesh, roots)?;
        }
        for primitive in &self.primitives {
            records::write_primitive(&mut writer, primitive, limits)?;
        }
        for node in &self.nodes {
            records::write_node(&mut writer, node)?;
        }
        if let Some(authored) = authored {
            authored.write(&mut writer)?;
        }
        for part in parts {
            part.write(&mut writer)?;
        }
        debug_assert_eq!(writer.bytes.len() as u64, size);
        Ok(writer.bytes)
    }
}

impl PartRecord {
    pub(super) fn shape(self, stride: u32, authored: bool) -> Result<Shape, Error> {
        if !self.vertex_bytes.is_multiple_of(u64::from(stride)) {
            return Err(Error::Invalid("geometry vertex stride"));
        }
        let vertices = u32::try_from(self.vertex_bytes / u64::from(stride))
            .map_err(|_| Error::Limit("geometry part vertices"))?;
        let shape = Shape {
            stride,
            vertices,
            indices: self.index_count,
            meshlets: self.meshlets,
            authored,
        };
        shape.check()?;
        if self.stored != shape.stored() {
            return Err(Error::Invalid("geometry part length"));
        }
        Ok(shape)
    }
}

pub(super) fn record_sizes() -> (usize, usize, usize, usize, usize) {
    (
        HEADER,
        MESH_BYTES,
        PRIMITIVE_MIN_BYTES,
        NODE_BYTES,
        PART_BYTES,
    )
}
