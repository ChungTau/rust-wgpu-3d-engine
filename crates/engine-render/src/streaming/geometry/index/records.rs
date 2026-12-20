use std::ops::Range;

use engine_core::math::Mat4;
use engine_core::{IndexFormat, PrimitiveTopology, VertexAttribute};

use super::super::super::manifest::geometry::{layout_id, read_layout};
use super::super::super::manifest::wire::reserve;
use super::super::{
    Error, GeometryLimits, GeometryMesh, GeometryNode, Reader, Writer, bytes_for, contains,
    read_bounds, read_range, read_span, sum_bytes, valid_bounds, write_bounds, write_range,
    write_span,
};
use super::{GeometryPrimitive, IndexRecords, PartRecord};
use crate::scene::{MeshInfo, MeshUsage};

pub(super) const MESH_BYTES: usize = 56;
pub(super) const PRIMITIVE_MIN_BYTES: usize = 73;
pub(super) const NODE_BYTES: usize = 48;
pub(super) const PART_BYTES: usize = 32;

pub(super) fn read_mesh(reader: &mut Reader<'_>) -> Result<(GeometryMesh, Range<u32>), Error> {
    let layout = read_layout(reader.u8()?)?;
    let index_format = match reader.u8()? {
        0 => None,
        2 => Some(IndexFormat::Uint16),
        4 => Some(IndexFormat::Uint32),
        _ => return Err(Error::Invalid("geometry source index format")),
    };
    if reader.u16()? != 0 {
        return Err(Error::Invalid("reserved geometry mesh flags"));
    }
    let vertex_count = reader.u32()?;
    let index_count = reader.u32()?;
    let elements = if index_format.is_some() {
        index_count
    } else {
        vertex_count
    };
    if index_format.is_none() != (index_count == 0)
        || vertex_count == 0
        || vertex_count > elements
        || !elements.is_multiple_of(3)
        || (index_format == Some(IndexFormat::Uint16) && vertex_count > u32::from(u16::MAX) + 1)
    {
        return Err(Error::Invalid("geometry source mesh counts"));
    }
    let bounds = read_bounds(reader)?;
    let uv_span = read_span(reader)?;
    if uv_span.is_none() {
        return Err(Error::Invalid("missing geometry mesh UV span"));
    }
    let info = MeshInfo {
        layout,
        vertex_count,
        index_count,
        index_format,
        topology: PrimitiveTopology::TriangleList,
        usage: MeshUsage::Static,
        bounds,
    };
    Ok((GeometryMesh { info, uv_span }, read_range(reader)?))
}

pub(super) fn write_mesh(
    writer: &mut Writer,
    mesh: &GeometryMesh,
    roots: &Range<u32>,
) -> Result<(), Error> {
    let info = &mesh.info;
    writer.u8(layout_id(&info.layout)?)?;
    writer.u8(match info.index_format {
        None => 0,
        Some(IndexFormat::Uint16) => 2,
        Some(IndexFormat::Uint32) => 4,
    })?;
    writer.u16(0)?;
    writer.u32(info.vertex_count)?;
    writer.u32(info.index_count)?;
    write_bounds(writer, info.bounds)?;
    write_span(writer, mesh.uv_span)?;
    write_range(writer, roots)
}

pub(super) fn read_primitive(
    reader: &mut Reader<'_>,
    limits: GeometryLimits,
) -> Result<GeometryPrimitive, Error> {
    let mesh = reader.u32()?;
    let material = reader.maybe_u32()?;
    let transform = Mat4::from_cols_array(&reader.floats()?);
    let name = reader.label(limits.manifest.max_label_bytes)?;
    if material.is_some_and(|material| material >= limits.manifest.max_materials) {
        return Err(Error::Limit("geometry primitive material"));
    }
    Ok(GeometryPrimitive {
        mesh,
        material,
        transform,
        name,
    })
}

pub(super) fn write_primitive(
    writer: &mut Writer,
    primitive: &GeometryPrimitive,
    limits: GeometryLimits,
) -> Result<(), Error> {
    writer.u32(primitive.mesh)?;
    writer.maybe_u32(primitive.material)?;
    writer.floats(primitive.transform.to_cols_array())?;
    writer.label(primitive.name.as_deref(), limits.manifest.max_label_bytes)
}

pub(super) fn read_node(reader: &mut Reader<'_>) -> Result<GeometryNode, Error> {
    let node = GeometryNode {
        mesh: reader.u32()?,
        bounds: read_bounds(reader)?,
        error: reader.f32()?,
        children: read_range(reader)?,
        parts: read_range(reader)?,
    };
    if !node.error.is_finite() || node.error < 0.0 {
        return Err(Error::Invalid("geometry node error"));
    }
    Ok(node)
}

pub(super) fn write_node(writer: &mut Writer, node: &GeometryNode) -> Result<(), Error> {
    writer.u32(node.mesh)?;
    write_bounds(writer, node.bounds)?;
    writer.f32(node.error)?;
    write_range(writer, &node.children)?;
    write_range(writer, &node.parts)
}

impl PartRecord {
    pub(super) fn read(reader: &mut Reader<'_>) -> Result<Self, Error> {
        Ok(Self {
            node: reader.u32()?,
            stored: reader.u64()?,
            vertex_bytes: reader.u64()?,
            index_count: reader.u32()?,
            meshlets: reader.u32()?,
            triangle_start: reader.u32()?,
        })
    }

    pub(super) fn write(self, writer: &mut Writer) -> Result<(), Error> {
        writer.u32(self.node)?;
        writer.u64(self.stored)?;
        writer.u64(self.vertex_bytes)?;
        writer.u32(self.index_count)?;
        writer.u32(self.meshlets)?;
        writer.u32(self.triangle_start)
    }
}

impl IndexRecords {
    pub(in crate::streaming::geometry) fn validate(
        &self,
        parts: usize,
        limits: GeometryLimits,
        authored: bool,
    ) -> Result<(), Error> {
        if limits.max_depth == 0 {
            return Err(Error::Limit("geometry depth"));
        }
        let mut placed = reserve(self.meshes.len())?;
        placed.resize(self.meshes.len(), false);
        let mut next_mesh = 0;
        for primitive in &self.primitives {
            let mesh = self
                .meshes
                .get(primitive.mesh as usize)
                .ok_or(Error::Invalid("geometry placement mesh"))?;
            let seen = &mut placed[primitive.mesh as usize];
            if !*seen {
                if primitive.mesh != next_mesh {
                    return Err(Error::Invalid("geometry mesh order"));
                }
                *seen = true;
                next_mesh += 1;
            }
            let transform = &primitive.transform;
            if !transform.is_finite()
                || transform.row(3).to_array() != [0.0, 0.0, 0.0, 1.0]
                || !valid_bounds(mesh.info.bounds.transformed(transform))
                || mesh
                    .info
                    .bounds
                    .corners()
                    .into_iter()
                    .any(|point| !transform.transform_point3(point).is_finite())
            {
                return Err(Error::Invalid("geometry placement transform"));
            }
        }
        if next_mesh as usize != self.meshes.len() {
            return Err(Error::Invalid("unused geometry mesh"));
        }

        let mut root_end = 0;
        for (mesh_id, roots) in self.roots.iter().enumerate() {
            if roots.start != root_end || roots.is_empty() || roots.end as usize > self.nodes.len()
            {
                return Err(Error::Invalid("geometry root range"));
            }
            let nodes = &self.nodes[roots.start as usize..roots.end as usize];
            if nodes.iter().any(|node| node.mesh as usize != mesh_id) {
                return Err(Error::Invalid("geometry root mesh"));
            }
            root_end = roots.end;
        }
        let mut depth = reserve(self.nodes.len())?;
        depth.resize(self.nodes.len(), 0u32);
        depth[..root_end as usize].fill(1);
        let mut next_child = root_end;
        let mut next_part = 1;
        for (node_id, node) in self.nodes.iter().enumerate() {
            let mesh = self
                .meshes
                .get(node.mesh as usize)
                .ok_or(Error::Invalid("geometry node mesh"))?;
            if depth[node_id] == 0 || !contains(mesh.info.bounds, node.bounds) {
                return Err(Error::Invalid("orphan or out-of-bounds geometry node"));
            }
            if node.parts.start != next_part
                || node.parts.is_empty()
                || (node.parts.end - 1) as usize > parts
            {
                return Err(Error::Invalid("geometry node part range"));
            }
            next_part = node.parts.end;
            if node.children == (0..0) {
                if node.error != 0.0 {
                    return Err(Error::Invalid("geometry leaf error"));
                }
                continue;
            }
            if node.children.start != next_child
                || node.children.start as usize <= node_id
                || node.children.is_empty()
                || node.children.end as usize > self.nodes.len()
            {
                return Err(Error::Invalid("geometry child range"));
            }
            let child_depth = depth[node_id]
                .checked_add(1)
                .filter(|&depth| depth <= limits.max_depth)
                .ok_or(Error::Limit("geometry depth"))?;
            for child in node.children.clone() {
                let row = &self.nodes[child as usize];
                if row.mesh != node.mesh
                    || !contains(node.bounds, row.bounds)
                    || row.error > node.error
                {
                    return Err(Error::Invalid("geometry child bounds or error"));
                }
                depth[child as usize] = child_depth;
            }
            next_child = node.children.end;
        }
        if next_child as usize != self.nodes.len() || (next_part - 1) as usize != parts {
            return Err(Error::Invalid("unreferenced geometry nodes or parts"));
        }
        if !authored && root_end != next_child {
            return Err(Error::Invalid("missing authored geometry correspondence"));
        }
        Ok(())
    }

    pub(in crate::streaming::geometry) fn retained_bytes(&self) -> Result<u64, Error> {
        let layouts = sum_bytes(self.meshes.iter().map(|mesh| {
            mesh.info.layout.attributes.capacity() as u64 * size_of::<VertexAttribute>() as u64
        }))?;
        let labels = sum_bytes(
            self.primitives
                .iter()
                .map(|p| p.name.as_ref().map_or(0, |name| name.capacity() as u64)),
        )?;
        sum_bytes([
            bytes_for::<GeometryMesh>(self.meshes.capacity())?,
            bytes_for::<Range<u32>>(self.roots.capacity())?,
            bytes_for::<GeometryPrimitive>(self.primitives.capacity())?,
            bytes_for::<GeometryNode>(self.nodes.capacity())?,
            layouts,
            labels,
        ])
    }
}
