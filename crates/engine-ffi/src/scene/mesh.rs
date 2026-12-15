//! Meshes: reading a `W3DMeshDesc` (layout, formats, indices) into a checked mesh, and the
//! functions that create, update and remove meshes.
use std::ffi::c_void;

use engine_core::{
    Indices, MeshData, PrimitiveTopology, VertexAttribute, VertexFormat, VertexLayout,
    VertexSemantic,
};
use engine_ios::MeshId;
use engine_render::MeshUsage;

use super::{engine_handle, nonzero, MAX_ATTRIBUTES, MAX_MESH_BYTES};
use crate::guard::{fail, guard, invalid, ui_thread, Outcome};
use crate::read::{bytes, out_ptr, value, values, write};
use crate::registry::with_engine;
use crate::types::*;

/// A `W3DMeshUsage`.
pub(crate) fn mesh_usage(usage: u32) -> Outcome<MeshUsage> {
    match usage {
        W3D_MESH_USAGE_STATIC => Ok(MeshUsage::Static),
        W3D_MESH_USAGE_DYNAMIC => Ok(MeshUsage::Dynamic),
        other => Err(invalid(format!("{other} is not a W3DMeshUsage"))),
    }
}

fn topology(topology: u32) -> Outcome<PrimitiveTopology> {
    Ok(match topology {
        W3D_TOPOLOGY_POINT_LIST => PrimitiveTopology::PointList,
        W3D_TOPOLOGY_LINE_LIST => PrimitiveTopology::LineList,
        W3D_TOPOLOGY_LINE_STRIP => PrimitiveTopology::LineStrip,
        W3D_TOPOLOGY_TRIANGLE_LIST => PrimitiveTopology::TriangleList,
        W3D_TOPOLOGY_TRIANGLE_STRIP => PrimitiveTopology::TriangleStrip,
        other => return Err(invalid(format!("{other} is not a W3DTopology"))),
    })
}

fn vertex_format(format: u32) -> Outcome<VertexFormat> {
    use VertexFormat as F;
    Ok(match format {
        W3D_VERTEX_FORMAT_FLOAT32 => F::Float32,
        W3D_VERTEX_FORMAT_FLOAT32X2 => F::Float32x2,
        W3D_VERTEX_FORMAT_FLOAT32X3 => F::Float32x3,
        W3D_VERTEX_FORMAT_FLOAT32X4 => F::Float32x4,
        W3D_VERTEX_FORMAT_UINT8X4 => F::Uint8x4,
        W3D_VERTEX_FORMAT_UNORM8X4 => F::Unorm8x4,
        W3D_VERTEX_FORMAT_SNORM8X4 => F::Snorm8x4,
        W3D_VERTEX_FORMAT_UINT16X2 => F::Uint16x2,
        W3D_VERTEX_FORMAT_UINT16X4 => F::Uint16x4,
        W3D_VERTEX_FORMAT_UNORM16X2 => F::Unorm16x2,
        W3D_VERTEX_FORMAT_UNORM16X4 => F::Unorm16x4,
        W3D_VERTEX_FORMAT_SINT16X2 => F::Sint16x2,
        W3D_VERTEX_FORMAT_SINT16X4 => F::Sint16x4,
        W3D_VERTEX_FORMAT_UINT32 => F::Uint32,
        W3D_VERTEX_FORMAT_UINT32X2 => F::Uint32x2,
        W3D_VERTEX_FORMAT_UINT32X3 => F::Uint32x3,
        W3D_VERTEX_FORMAT_UINT32X4 => F::Uint32x4,
        W3D_VERTEX_FORMAT_SINT32 => F::Sint32,
        W3D_VERTEX_FORMAT_SINT32X2 => F::Sint32x2,
        W3D_VERTEX_FORMAT_SINT32X3 => F::Sint32x3,
        W3D_VERTEX_FORMAT_SINT32X4 => F::Sint32x4,
        W3D_VERTEX_FORMAT_FLOAT16X2 => F::Float16x2,
        W3D_VERTEX_FORMAT_FLOAT16X4 => F::Float16x4,
        other => return Err(invalid(format!("{other} is not a W3DVertexFormat"))),
    })
}

fn semantic(semantic: u32, index: u32) -> Outcome<VertexSemantic> {
    let small = |limit: u32| {
        if index <= limit {
            Ok(index)
        } else {
            Err(invalid(format!("semantic index {index} (at most {limit})")))
        }
    };
    let none = || {
        if index == 0 {
            Ok(())
        } else {
            Err(invalid(format!(
                "semantic index {index}: only texture coordinates, colours and custom data have one"
            )))
        }
    };
    Ok(match semantic {
        W3D_VERTEX_SEMANTIC_POSITION => none().map(|()| VertexSemantic::Position)?,
        W3D_VERTEX_SEMANTIC_NORMAL => none().map(|()| VertexSemantic::Normal)?,
        W3D_VERTEX_SEMANTIC_TANGENT => none().map(|()| VertexSemantic::Tangent)?,
        W3D_VERTEX_SEMANTIC_TEXCOORD => VertexSemantic::TexCoord(small(255)? as u8),
        W3D_VERTEX_SEMANTIC_COLOR => VertexSemantic::Color(small(255)? as u8),
        W3D_VERTEX_SEMANTIC_CUSTOM => VertexSemantic::Custom(small(65_535)? as u16),
        other => return Err(invalid(format!("{other} is not a W3DVertexSemantic"))),
    })
}

/// Indices from bytes of `format`.
fn indices(raw: Vec<u8>, format: u32) -> Outcome<Indices> {
    match format {
        W3D_INDEX_FORMAT_UINT16 => Ok(Indices::U16(
            raw.chunks_exact(2)
                .map(|pair| u16::from_ne_bytes([pair[0], pair[1]]))
                .collect(),
        )),
        W3D_INDEX_FORMAT_UINT32 => Ok(Indices::U32(
            raw.chunks_exact(4)
                .map(|quad| u32::from_ne_bytes([quad[0], quad[1], quad[2], quad[3]]))
                .collect(),
        )),
        other => Err(invalid(format!(
            "index format {other}: UINT16 or UINT32 with indices"
        ))),
    }
}

/// A mesh from its C description: everything copied and checked.
///
/// # Safety
///
/// The pointers of `desc` are null or valid for the sizes it states.
unsafe fn mesh_from_desc(desc: &W3DMeshDesc) -> Outcome<(MeshData, MeshUsage)> {
    let usage = mesh_usage(desc.usage)?;
    let topology = topology(desc.topology)?;
    if desc.attribute_count == 0 || desc.attribute_count > MAX_ATTRIBUTES {
        return Err(invalid(format!(
            "attribute_count {}: 1..={MAX_ATTRIBUTES}",
            desc.attribute_count
        )));
    }
    if desc.vertex_bytes > MAX_MESH_BYTES {
        return Err(invalid(format!(
            "vertex_bytes {} (at most {MAX_MESH_BYTES})",
            desc.vertex_bytes
        )));
    }
    let index_size = match desc.index_format {
        W3D_INDEX_FORMAT_NONE => 0,
        W3D_INDEX_FORMAT_UINT16 => 2,
        W3D_INDEX_FORMAT_UINT32 => 4,
        other => return Err(invalid(format!("{other} is not a W3DIndexFormat"))),
    };
    if !desc.indices.is_null() && index_size == 0 {
        return Err(invalid("indices given with W3D_INDEX_FORMAT_NONE"));
    }
    let index_bytes = (desc.index_count as usize).saturating_mul(index_size);
    if index_bytes > MAX_MESH_BYTES {
        return Err(invalid(format!(
            "{} indices (at most {MAX_MESH_BYTES} bytes)",
            desc.index_count
        )));
    }
    // SAFETY: `attributes` is null or holds `attribute_count` attributes by the contract.
    let raw = unsafe { values(desc.attributes, desc.attribute_count as usize, "attributes") }?;
    let mut attributes = Vec::with_capacity(raw.len());
    for attribute in &raw {
        attributes.push(VertexAttribute {
            semantic: semantic(attribute.semantic, attribute.semantic_index)?,
            format: vertex_format(attribute.format)?,
            offset: attribute.offset,
            shader_location: attribute.shader_location,
        });
    }
    let position = attributes
        .iter()
        .find(|attribute| attribute.semantic == VertexSemantic::Position);
    let at_zero = position.is_some_and(|position| {
        position.format == VertexFormat::Float32x3 && position.shader_location == 0
    });
    if !at_zero {
        return Err(fail(
            W3D_STATUS_INVALID_DATA,
            "a FLOAT32X3 position at location 0 is required",
        ));
    }
    let layout = VertexLayout {
        attributes,
        stride: desc.vertex_stride,
    };
    if desc.vertex_bytes == 0 {
        return Err(fail(W3D_STATUS_INVALID_DATA, "a mesh needs vertices"));
    }
    // SAFETY: `vertices` is null or holds `vertex_bytes` bytes by the contract.
    let vertex_data = unsafe { bytes(desc.vertices, desc.vertex_bytes, "vertices") }?;
    let indices = if desc.indices.is_null() {
        None
    } else {
        // SAFETY: non-null, holds `index_count` indices of `index_size` bytes by the contract.
        let raw = unsafe { bytes(desc.indices, index_bytes, "indices") }?;
        Some(indices(raw, desc.index_format)?)
    };
    let mesh = MeshData::new(layout, vertex_data, indices, topology)
        .map_err(|error| fail(W3D_STATUS_INVALID_DATA, error.to_string()))?;
    Ok((mesh, usage))
}

/// Sends a mesh and writes its handle.
///
/// # Safety
///
/// `out` is non-null and writable.
pub(super) unsafe fn create_mesh(
    engine: W3DEngine,
    mesh: MeshData,
    usage: MeshUsage,
    out: *mut W3DMesh,
) -> Outcome {
    let id = with_engine(engine, |engine| {
        let id = engine.client.create_mesh(mesh, usage)?;
        engine.changed();
        Ok(id)
    })?;
    // SAFETY: by the caller's contract.
    unsafe { write(out, id.get()) };
    Ok(())
}

/// Creates a mesh from interleaved vertices with an arbitrary layout.
///
/// # Safety
///
/// `desc` is null or a `W3DMeshDesc` whose pointers are valid for the sizes it states;
/// `out_mesh` is null or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn w3d_mesh_create(
    engine: W3DEngine,
    desc: *const W3DMeshDesc,
    out_mesh: *mut W3DMesh,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        out_ptr(out_mesh, "out_mesh")?;
        // SAFETY: null or a W3DMeshDesc by the caller's contract.
        let desc = unsafe { value(desc, "desc") }?;
        // Answer a wrong thread or engine before copying the payload.
        ui_thread()?;
        with_engine(engine, |_| Ok(()))?;
        // SAFETY: its pointers are valid by the caller's contract.
        let (mesh, usage) = unsafe { mesh_from_desc(&desc) }?;
        // SAFETY: checked non-null; writable by the caller's contract.
        unsafe { create_mesh(engine, mesh, usage, out_mesh) }
    })
}

/// Creates a mesh in the standard layout; `indices` (32-bit) may be null. Triangle list.
///
/// # Safety
///
/// `vertices` is null or holds `vertex_count` vertices; `indices` is null or holds
/// `index_count` indices; `out_mesh` is null or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn w3d_mesh_create_standard(
    engine: W3DEngine,
    vertices: *const W3DStandardVertex,
    vertex_count: u32,
    indices: *const u32,
    index_count: u32,
    usage: u32,
    out_mesh: *mut W3DMesh,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        out_ptr(out_mesh, "out_mesh")?;
        let usage = mesh_usage(usage)?;
        let stride = std::mem::size_of::<W3DStandardVertex>();
        let vertex_bytes = (vertex_count as usize).saturating_mul(stride);
        let index_bytes = (index_count as usize).saturating_mul(4);
        if vertex_bytes > MAX_MESH_BYTES || index_bytes > MAX_MESH_BYTES {
            return Err(invalid(format!("a mesh of at most {MAX_MESH_BYTES} bytes")));
        }
        if vertex_count == 0 {
            return Err(fail(W3D_STATUS_INVALID_DATA, "a mesh needs vertices"));
        }
        // Answer a wrong thread or engine before copying the payload.
        ui_thread()?;
        with_engine(engine, |_| Ok(()))?;
        // SAFETY: null or `vertex_count` vertices by the caller's contract.
        let vertex_data = unsafe { bytes(vertices.cast(), vertex_bytes, "vertices") }?;
        let indices = if indices.is_null() {
            None
        } else {
            // SAFETY: non-null, `index_count` indices by the caller's contract.
            let raw = unsafe { bytes(indices.cast(), index_bytes, "indices") }?;
            Some(self::indices(raw, W3D_INDEX_FORMAT_UINT32)?)
        };
        let mesh = MeshData::new(
            VertexLayout::standard(),
            vertex_data,
            indices,
            PrimitiveTopology::TriangleList,
        )
        .map_err(|error| fail(W3D_STATUS_INVALID_DATA, error.to_string()))?;
        // SAFETY: checked non-null; writable by the caller's contract.
        unsafe { create_mesh(engine, mesh, usage, out_mesh) }
    })
}

/// Overwrites vertices of a dynamic mesh from `first_vertex` on.
///
/// # Safety
///
/// `bytes` is null or valid for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn w3d_mesh_update_vertices(
    engine: W3DEngine,
    mesh: W3DMesh,
    first_vertex: u32,
    bytes: *const c_void,
    len: usize,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(mesh, "mesh")?;
        if len > MAX_MESH_BYTES {
            return Err(invalid(format!("{len} bytes (at most {MAX_MESH_BYTES})")));
        }
        // Answer a wrong thread or engine before copying the payload.
        ui_thread()?;
        with_engine(engine, |_| Ok(()))?;
        // SAFETY: null or `len` bytes by the caller's contract.
        let data = unsafe { self::bytes(bytes, len, "bytes") }?;
        with_engine(engine, |engine| {
            engine
                .client
                .update_mesh_vertices(MeshId::from_raw(mesh), first_vertex, data)?;
            engine.changed();
            Ok(())
        })
    })
}

/// Removes a mesh.
#[no_mangle]
pub extern "C" fn w3d_mesh_destroy(engine: W3DEngine, mesh: W3DMesh) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(mesh, "mesh")?;
        ui_thread()?;
        with_engine(engine, |engine| {
            engine.client.destroy_mesh(MeshId::from_raw(mesh))?;
            engine.changed();
            Ok(())
        })
    })
}
