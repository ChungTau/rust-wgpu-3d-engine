//! Meshes: reading a `W3DMeshDesc` (layout, formats, indices) into a checked mesh, and the
//! functions that create, update and remove meshes.
use std::ffi::c_void;
use std::ops::Range;

use engine_core::{
    Indices, MeshData, PrimitiveTopology, VertexAttribute, VertexFormat, VertexLayout,
    VertexSemantic,
};
use engine_ios::{MeshId, StaticUnlitError, StaticUnlitMesh};
use engine_render::MeshUsage;

use super::{MAX_ATTRIBUTES, MAX_MESH_BYTES, engine_handle, nonzero};
use crate::guard::{Outcome, fail, guard, invalid, ui_thread};
use crate::read::{bytes, integers, non_null, out_ptr, value, values, with_bytes, write};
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

/// Indices read straight from `ptr` into their typed `Vec`: one copy.
///
/// # Safety
///
/// `ptr` is null or holds `count` indices of `format` (UINT16 or UINT32).
unsafe fn indices(ptr: *const c_void, count: usize, format: u32) -> Outcome<Indices> {
    // SAFETY: forwarded.
    unsafe {
        match format {
            W3D_INDEX_FORMAT_UINT16 => Ok(Indices::U16(integers(ptr, count, "indices")?)),
            W3D_INDEX_FORMAT_UINT32 => Ok(Indices::U32(integers(ptr, count, "indices")?)),
            other => Err(invalid(format!(
                "index format {other}: UINT16 or UINT32 with indices"
            ))),
        }
    }
}

/// A mesh from its C description: everything copied and checked. `admit` is called once with
/// the payload's size (vertex and index bytes), after every check that needs no copy and
/// before the first byte of the payload is read; a failure from it is returned as is.
///
/// # Safety
///
/// The pointers of `desc` are null or valid for the sizes it states.
unsafe fn mesh_from_desc(
    desc: &W3DMeshDesc,
    admit: impl FnOnce(usize) -> Outcome,
) -> Outcome<(MeshData, MeshUsage)> {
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
    let copied_index_bytes = if desc.indices.is_null() {
        0
    } else {
        index_bytes
    };
    // Both are at most `MAX_MESH_BYTES`: no overflow.
    admit(desc.vertex_bytes + copied_index_bytes)?;
    // SAFETY: `vertices` is null or holds `vertex_bytes` bytes by the contract.
    let vertex_data = unsafe { bytes(desc.vertices, desc.vertex_bytes, "vertices") }?;
    let indices = if desc.indices.is_null() {
        None
    } else {
        // SAFETY: non-null, holds `index_count` indices of `index_format` by the contract.
        Some(unsafe { indices(desc.indices, desc.index_count as usize, desc.index_format) }?)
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
#[unsafe(no_mangle)]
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
        // Answer a wrong thread or engine before reading the description's arrays, and a full
        // queue before copying the payload: a refused call allocates no payload and never
        // reads `vertices` or `indices`.
        ui_thread()?;
        with_engine(engine, |_| Ok(()))?;
        let admit = |payload| with_engine(engine, |engine| Ok(engine.client.admits(payload)?));
        // SAFETY: its pointers are valid by the caller's contract.
        let (mesh, usage) = unsafe { mesh_from_desc(&desc, admit) }?;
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
#[unsafe(no_mangle)]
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
        // Answer a wrong thread, a wrong engine or a full queue before copying the payload: a
        // refused call allocates nothing and never reads `vertices` or `indices`.
        ui_thread()?;
        let payload = vertex_bytes + if indices.is_null() { 0 } else { index_bytes };
        with_engine(engine, |engine| Ok(engine.client.admits(payload)?))?;
        // SAFETY: null or `vertex_count` vertices by the caller's contract.
        let vertex_data = unsafe { bytes(vertices.cast(), vertex_bytes, "vertices") }?;
        let indices = if indices.is_null() {
            None
        } else {
            // SAFETY: non-null, `index_count` indices by the caller's contract.
            Some(unsafe {
                self::indices(
                    indices.cast(),
                    index_count as usize,
                    W3D_INDEX_FORMAT_UINT32,
                )
            }?)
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

fn address_range<T>(ptr: *const T, len: usize, what: &str) -> Outcome<Range<usize>> {
    let start = ptr.addr();
    let end = start
        .checked_add(len)
        .ok_or_else(|| invalid(format!("`{what}` address range overflows")))?;
    Ok(start..end)
}

fn overlaps(first: &Range<usize>, second: &Range<usize>) -> bool {
    !first.is_empty() && !second.is_empty() && first.start < second.end && second.start < first.end
}

/// Creates a static triangle-list mesh restricted to the built-in Unlit shader.
///
/// # Safety
///
/// If the pointers and lengths pass structural validation, inputs must each be backed by
/// one allocation of the stated size, fully initialized and unchanged throughout the call.
/// Outputs must be writable for their value sizes. Overlap between an output and either input
/// or the other output is rejected. No pointer alignment is required.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_mesh_create_static_unlit(
    engine: W3DEngine,
    standard_vertices: *const c_void,
    vertex_bytes: usize,
    indices: *const u32,
    index_count: u32,
    out_mesh: *mut W3DMesh,
    out_stride: *mut u32,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        out_ptr(out_mesh, "out_mesh")?;
        out_ptr(out_stride, "out_stride")?;
        non_null(standard_vertices, "standard_vertices")?;
        let stride = size_of::<W3DStandardVertex>();
        let max_bytes = MAX_MESH_BYTES.min(isize::MAX as usize);
        if vertex_bytes == 0 || !vertex_bytes.is_multiple_of(stride) || vertex_bytes > max_bytes {
            return Err(invalid(format!(
                "vertex_bytes {vertex_bytes}: a nonzero multiple of {stride}, at most {max_bytes}"
            )));
        }
        if indices.is_null() != (index_count == 0) {
            return Err(invalid(
                "`indices` must be null exactly when `index_count` is zero",
            ));
        }
        let index_bytes = (index_count as usize)
            .checked_mul(size_of::<u32>())
            .filter(|len| *len <= max_bytes)
            .ok_or_else(|| invalid(format!("{index_count} indices (at most {max_bytes} bytes)")))?;
        let source_bytes = vertex_bytes
            .checked_add(index_bytes)
            .ok_or_else(|| invalid("mesh source size overflows"))?;
        let mesh_output = address_range(out_mesh, size_of::<W3DMesh>(), "out_mesh")?;
        let stride_output = address_range(out_stride, size_of::<u32>(), "out_stride")?;
        if overlaps(&mesh_output, &stride_output) {
            return Err(invalid("mesh and stride outputs overlap"));
        }
        for input in [
            address_range(standard_vertices, vertex_bytes, "standard_vertices")?,
            address_range(indices, index_bytes, "indices")?,
        ] {
            if overlaps(&input, &mesh_output) || overlaps(&input, &stride_output) {
                return Err(invalid("mesh input and output overlap"));
            }
        }

        // Preflight on the original size before borrowing or allocating any payload.
        ui_thread()?;
        with_engine(engine, |engine| Ok(engine.client.admits(source_bytes)?))?;
        // SAFETY: the ranges were checked for size and overlap. The caller guarantees that
        // the inputs are readable and initialized. Both are used only within this closure.
        let mesh = unsafe {
            with_bytes(
                standard_vertices,
                vertex_bytes,
                "standard_vertices",
                |source| {
                    let indices = if index_count == 0 {
                        None
                    } else {
                        Some(Indices::U32(integers(
                            indices.cast(),
                            index_count as usize,
                            "indices",
                        )?))
                    };
                    StaticUnlitMesh::from_standard_bytes(source, indices).map_err(|error| {
                        let status = match error {
                            StaticUnlitError::AllocationFailed { .. } => W3D_STATUS_REFUSED,
                            _ => W3D_STATUS_INVALID_DATA,
                        };
                        fail(status, error.to_string())
                    })
                },
            )
        }?;
        let stride = mesh.stride();
        let id = with_engine(engine, |engine| {
            let id = engine.client.create_static_unlit_mesh(mesh)?;
            engine.changed();
            Ok(id)
        })?;
        // SAFETY: checked non-null and non-overlapping, and writable by the caller's contract.
        unsafe {
            write(out_mesh, id.get());
            write(out_stride, stride);
        }
        Ok(())
    })
}

/// Overwrites vertices of a dynamic mesh from `first_vertex` on.
///
/// # Safety
///
/// `bytes` is null or valid for `len` bytes.
#[unsafe(no_mangle)]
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
        if len != 0 {
            non_null(bytes, "bytes")?;
        }
        ui_thread()?;
        with_engine(engine, |engine| {
            let mesh = MeshId::from_raw(mesh);
            engine
                .client
                .check_update_mesh_vertices(mesh, first_vertex, len)?;
            // SAFETY: `len` readable bytes by the caller's contract, or no read for zero.
            let data = unsafe { self::bytes(bytes, len, "bytes") }?;
            engine
                .client
                .update_mesh_vertices(mesh, first_vertex, data)?;
            engine.changed();
            Ok(())
        })
    })
}

/// Removes a mesh.
#[unsafe(no_mangle)]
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

#[cfg(test)]
pub(super) mod tests {
    //! `mesh_from_desc` on its own: no engine, no UI thread. The allocator of this test binary
    //! counts the bytes each thread allocates while it asks, which shows how many copies of a
    //! payload a call makes.
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::ptr::{NonNull, null};

    use super::*;

    struct Counting;

    thread_local! {
        /// Bytes allocated by this thread while counting; `None` when not counting.
        static ALLOCATED: Cell<Option<usize>> = const { Cell::new(None) };
    }

    fn note(bytes: usize) {
        let _ = ALLOCATED.try_with(|count| {
            if let Some(total) = count.get() {
                count.set(Some(total + bytes));
            }
        });
    }

    // SAFETY: forwards to the system allocator; counting touches only a const thread-local.
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            note(layout.size());
            // SAFETY: forwarded.
            unsafe { System.alloc(layout) }
        }
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            note(layout.size());
            // SAFETY: forwarded.
            unsafe { System.alloc_zeroed(layout) }
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: forwarded.
            unsafe { System.dealloc(ptr, layout) }
        }
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            note(new_size);
            // SAFETY: forwarded.
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    #[global_allocator]
    static ALLOCATOR: Counting = Counting;

    /// Runs `body` and returns its result with the bytes this thread allocated meanwhile.
    pub(crate) fn counted<T>(body: impl FnOnce() -> T) -> (T, usize) {
        ALLOCATED.with(|count| count.set(Some(0)));
        let result = body();
        let bytes = ALLOCATED.with(|count| count.take()).unwrap();
        (result, bytes)
    }

    const POSITION: W3DVertexAttribute = W3DVertexAttribute {
        semantic: W3D_VERTEX_SEMANTIC_POSITION,
        semantic_index: 0,
        format: W3D_VERTEX_FORMAT_FLOAT32X3,
        offset: 0,
        shader_location: 0,
    };

    fn desc(vertices: &[f32], indices: *const c_void, count: u32, format: u32) -> W3DMeshDesc {
        W3DMeshDesc {
            vertices: vertices.as_ptr().cast(),
            vertex_bytes: std::mem::size_of_val(vertices),
            vertex_stride: 12,
            attribute_count: 1,
            attributes: &POSITION,
            indices,
            index_count: count,
            index_format: format,
            topology: W3D_TOPOLOGY_TRIANGLE_LIST,
            usage: W3D_MESH_USAGE_STATIC,
        }
    }

    /// `values` written at an odd address of a fresh buffer, as raw native-endian bytes.
    fn unaligned<const N: usize>(values: impl Iterator<Item = [u8; N]>) -> Vec<u8> {
        let mut bytes = vec![0xAB];
        values.for_each(|value| bytes.extend_from_slice(&value));
        bytes
    }

    #[test]
    fn indices_from_an_unaligned_address_round_trip() {
        let vertices = [0.0f32; 9];
        let wanted16: Vec<u16> = (0..300).map(|i| i % 3).collect();
        let bytes = unaligned(wanted16.iter().map(|i| i.to_ne_bytes()));
        let pointer = bytes[1..].as_ptr().cast::<c_void>();
        assert_eq!(pointer as usize % 2, 1, "odd address");
        let d = desc(&vertices, pointer, 300, W3D_INDEX_FORMAT_UINT16);
        // SAFETY: every pointer holds what the description states.
        let (mesh, _) = unsafe { mesh_from_desc(&d, |_| Ok(())) }.unwrap();
        assert_eq!(mesh.indices, Some(Indices::U16(wanted16)));

        let wanted32: Vec<u32> = (0..300).map(|i| 2 - i % 3).collect();
        let bytes = unaligned(wanted32.iter().map(|i| i.to_ne_bytes()));
        let pointer = bytes[1..].as_ptr().cast::<c_void>();
        let d = desc(&vertices, pointer, 300, W3D_INDEX_FORMAT_UINT32);
        // SAFETY: as above.
        let (mesh, _) = unsafe { mesh_from_desc(&d, |_| Ok(())) }.unwrap();
        assert_eq!(mesh.indices, Some(Indices::U32(wanted32)));
    }

    #[test]
    fn indices_are_copied_once() {
        // 3 MiB of 32-bit indices (whole triangles) over three vertices.
        let count = 3 << 18;
        let index_bytes = count * 4;
        let vertices = [0.0f32; 9];
        let indices: Vec<u32> = (0..count as u32).map(|i| i % 3).collect();
        let d = desc(
            &vertices,
            indices.as_ptr().cast(),
            count as u32,
            W3D_INDEX_FORMAT_UINT32,
        );
        let mut admitted = None;
        // SAFETY: every pointer holds what the description states.
        let (result, allocated) = counted(|| unsafe {
            mesh_from_desc(&d, |payload| {
                admitted = Some(payload);
                Ok(())
            })
        });
        let (mesh, _) = result.unwrap();
        assert_eq!(admitted, Some(36 + index_bytes), "the payload asked for");
        assert_eq!(mesh.indices, Some(Indices::U32(indices)));
        // One copy of the indices and of the vertices, plus a little bookkeeping; a byte copy
        // converted into a second, typed copy would double the index share.
        assert!(
            (index_bytes..index_bytes + 4096).contains(&allocated),
            "{allocated} bytes allocated for {index_bytes} bytes of indices"
        );
    }

    #[test]
    fn a_refused_admission_reads_and_copies_no_payload() {
        // Dangling, never read: the admission fails first.
        let dangling = NonNull::<u32>::dangling()
            .as_ptr()
            .cast_const()
            .cast::<c_void>();
        let vertices = [0.0f32; 9];
        let mut d = desc(&vertices, dangling, 1 << 20, W3D_INDEX_FORMAT_UINT32);
        d.vertices = dangling;
        d.vertex_bytes = 12 << 20;
        let refuse = |payload| {
            assert_eq!(payload, (12 << 20) + (4 << 20));
            Err(fail(W3D_STATUS_REFUSED, "busy"))
        };
        // SAFETY: the admission fails before any payload pointer is read.
        let (result, allocated) = counted(|| unsafe { mesh_from_desc(&d, refuse) });
        assert_eq!(result.unwrap_err().status, W3D_STATUS_REFUSED);
        assert!(allocated < 4096, "{allocated} bytes allocated");
        // Without indices, only the vertices count.
        d.indices = null();
        let refuse = |payload| {
            assert_eq!(payload, 12 << 20);
            Err(fail(W3D_STATUS_REFUSED, "busy"))
        };
        // SAFETY: as above.
        let result = unsafe { mesh_from_desc(&d, refuse) };
        assert_eq!(result.unwrap_err().status, W3D_STATUS_REFUSED);
    }
}
