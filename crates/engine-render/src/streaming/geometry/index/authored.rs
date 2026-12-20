use std::ops::Range;

use engine_core::{Aabb, IndexFormat};

use super::super::super::manifest::wire::reserve;
use super::super::{
    Error, GeometryLimits, GeometryNode, GeometryWitness, Reader, Writer, addressable, bytes_for,
    contains, read_bounds, read_range, sum_bytes, write_bounds, write_range,
};
use super::IndexRecords;
use crate::scene::MeshInfo;

pub(in crate::streaming::geometry) const LEVEL_MESH_BYTES: usize = 12;
pub(in crate::streaming::geometry) const AUTHORED_NODE_BYTES: usize = 36;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::streaming::geometry) struct LevelMesh {
    pub(in crate::streaming::geometry) vertices: u32,
    pub(in crate::streaming::geometry) indices: u32,
    pub(in crate::streaming::geometry) index_format: Option<IndexFormat>,
}

impl LevelMesh {
    pub(in crate::streaming::geometry) fn from_info(info: &MeshInfo) -> Self {
        Self {
            vertices: info.vertex_count,
            indices: info.index_count,
            index_format: info.index_format,
        }
    }

    pub(in crate::streaming::geometry) fn triangles(self) -> u32 {
        if self.index_format.is_some() {
            self.indices / 3
        } else {
            self.vertices / 3
        }
    }

    fn read(reader: &mut Reader<'_>) -> Result<Self, Error> {
        let vertices = reader.u32()?;
        let indices = reader.u32()?;
        let index_format = match reader.u32()? {
            0 => None,
            2 => Some(IndexFormat::Uint16),
            4 => Some(IndexFormat::Uint32),
            _ => return Err(Error::Invalid("authored geometry index format")),
        };
        let elements = if index_format.is_some() {
            indices
        } else {
            vertices
        };
        if index_format.is_none() != (indices == 0)
            || vertices == 0
            || vertices > elements
            || !elements.is_multiple_of(3)
            || (index_format == Some(IndexFormat::Uint16) && vertices > u32::from(u16::MAX) + 1)
        {
            return Err(Error::Invalid("authored geometry source counts"));
        }
        Ok(Self {
            vertices,
            indices,
            index_format,
        })
    }

    fn write(self, writer: &mut Writer) -> Result<(), Error> {
        writer.u32(self.vertices)?;
        writer.u32(self.indices)?;
        writer.u32(match self.index_format {
            None => 0,
            Some(IndexFormat::Uint16) => 2,
            Some(IndexFormat::Uint32) => 4,
        })
    }
}

#[derive(Clone, Debug)]
pub(in crate::streaming::geometry) struct AuthoredNode {
    pub(in crate::streaming::geometry) level: u32,
    pub(in crate::streaming::geometry) triangles: Range<u32>,
    pub(in crate::streaming::geometry) local_bounds: Aabb,
}

#[derive(Debug)]
pub(in crate::streaming::geometry) struct AuthoredIndex {
    pub(in crate::streaming::geometry) levels: u32,
    pub(in crate::streaming::geometry) meshes: Vec<LevelMesh>,
    pub(in crate::streaming::geometry) nodes: Vec<AuthoredNode>,
}

impl AuthoredIndex {
    pub(super) fn read(
        reader: &mut Reader<'_>,
        meshes: usize,
        nodes: usize,
        limits: GeometryLimits,
    ) -> Result<Self, Error> {
        let levels = reader.u32()?;
        if levels > limits.max_depth {
            return Err(Error::Limit("authored geometry levels"));
        }
        if levels < 2 {
            return Err(Error::Invalid("authored geometry level count"));
        }
        let count = meshes
            .checked_mul(levels as usize)
            .ok_or(Error::Limit("authored geometry mesh count"))?;
        let mesh_bytes = (count as u64)
            .checked_mul(LEVEL_MESH_BYTES as u64)
            .ok_or(Error::Limit("authored geometry mesh bytes"))?;
        let node_bytes = (nodes as u64)
            .checked_mul(AUTHORED_NODE_BYTES as u64)
            .ok_or(Error::Limit("authored geometry node bytes"))?;
        let all = reader.take(addressable(sum_bytes([mesh_bytes, node_bytes])?)?)?;
        let mut reader = Reader::raw(all);
        let mut meshes = reserve(count)?;
        for _ in 0..count {
            meshes.push(LevelMesh::read(&mut reader)?);
        }
        let mut authored_nodes = reserve(nodes)?;
        for _ in 0..nodes {
            authored_nodes.push(AuthoredNode {
                level: reader.u32()?,
                triangles: read_range(&mut reader)?,
                local_bounds: read_bounds(&mut reader)?,
            });
        }
        reader.finish()?;
        Ok(Self {
            levels,
            meshes,
            nodes: authored_nodes,
        })
    }

    pub(super) fn write(&self, writer: &mut Writer) -> Result<(), Error> {
        writer.u32(self.levels)?;
        for mesh in &self.meshes {
            mesh.write(writer)?;
        }
        for node in &self.nodes {
            writer.u32(node.level)?;
            write_range(writer, &node.triangles)?;
            write_bounds(writer, node.local_bounds)?;
        }
        Ok(())
    }

    pub(in crate::streaming::geometry) fn stored(&self) -> Result<u64, Error> {
        sum_bytes([
            4,
            self.meshes.len() as u64 * LEVEL_MESH_BYTES as u64,
            self.nodes.len() as u64 * AUTHORED_NODE_BYTES as u64,
        ])
    }

    pub(super) fn retained_bytes(&self) -> Result<u64, Error> {
        sum_bytes([
            bytes_for::<LevelMesh>(self.meshes.capacity())?,
            bytes_for::<AuthoredNode>(self.nodes.capacity())?,
        ])
    }

    pub(super) fn mesh(&self, records: &IndexRecords, node: usize) -> LevelMesh {
        self.meshes[self.nodes[node].level as usize * records.meshes.len()
            + records.nodes[node].mesh as usize]
    }

    pub(in crate::streaming::geometry) fn validate(
        &self,
        records: &IndexRecords,
    ) -> Result<(), Error> {
        let mesh_count = records.meshes.len();
        let mut next_triangle = reserve(self.meshes.len())?;
        next_triangle.resize(self.meshes.len(), 0u32);
        let mut root_end = 0usize;
        for (mesh, roots) in records.roots.iter().enumerate() {
            let bounds = records.nodes[roots.start as usize..roots.end as usize]
                .iter()
                .fold(Aabb::EMPTY, |bounds, root| bounds.union(&root.bounds));
            if bounds != records.meshes[mesh].info.bounds {
                return Err(Error::Invalid("authored geometry mesh bounds"));
            }
            root_end = roots.end as usize;
        }

        for (node_id, (authored, node)) in self.nodes.iter().zip(&records.nodes).enumerate() {
            if authored.level >= self.levels || (node_id < root_end) != (authored.level == 0) {
                return Err(Error::Invalid("authored geometry node level"));
            }
            let mesh = authored.level as usize * mesh_count + node.mesh as usize;
            let next = &mut next_triangle[mesh];
            if authored.triangles.start != *next
                || authored.triangles.is_empty()
                || authored.triangles.end > self.meshes[mesh].triangles()
                || !contains(node.bounds, authored.local_bounds)
            {
                return Err(Error::Invalid(
                    "authored geometry node bounds or triangle range",
                ));
            }
            *next = authored.triangles.end;
            if node.children.is_empty() != (authored.level == self.levels - 1) {
                return Err(Error::Invalid("authored geometry level continuity"));
            }
            let mut bounds = authored.local_bounds;
            for child in node.children.clone() {
                let child = child as usize;
                if self.nodes[child].level != authored.level + 1 {
                    return Err(Error::Invalid("authored geometry child level"));
                }
                bounds = bounds.union(&records.nodes[child].bounds);
            }
            if bounds != node.bounds {
                return Err(Error::Invalid("authored geometry descendant bounds"));
            }
        }
        if next_triangle
            .into_iter()
            .zip(&self.meshes)
            .any(|(end, mesh)| end != mesh.triangles())
        {
            return Err(Error::Invalid("authored geometry level coverage"));
        }
        let fine = &self.meshes[(self.levels as usize - 1) * mesh_count..];
        if fine
            .iter()
            .zip(&records.meshes)
            .any(|(&level, mesh)| level != LevelMesh::from_info(&mesh.info))
        {
            return Err(Error::Invalid("authored geometry finest source counts"));
        }
        Ok(())
    }
}

pub(in crate::streaming::geometry) struct Siblings {
    pub(in crate::streaming::geometry) parent: Range<u32>,
    pub(in crate::streaming::geometry) children: Range<u32>,
}

impl Siblings {
    pub(in crate::streaming::geometry) fn new(
        nodes: &[GeometryNode],
        parent: u32,
    ) -> Result<Self, Error> {
        let node = nodes
            .get(parent as usize)
            .ok_or(Error::Invalid("geometry sibling parent"))?;
        if node.children.is_empty() {
            return Err(Error::Invalid("geometry sibling parent has no children"));
        }
        Ok(Self {
            parent: node.parts.clone(),
            children: nodes[node.children.start as usize].parts.start
                ..nodes[node.children.end as usize - 1].parts.end,
        })
    }

    pub(in crate::streaming::geometry) fn parts(&self) -> impl Iterator<Item = u32> + use<> {
        self.parent.clone().chain(self.children.clone())
    }

    pub(in crate::streaming::geometry) fn len(&self) -> usize {
        self.parent.len() + self.children.len()
    }

    pub(in crate::streaming::geometry) fn scratch_bytes(&self) -> Result<u64, Error> {
        bytes_for::<(u32, &GeometryWitness)>(self.len())
    }
}
