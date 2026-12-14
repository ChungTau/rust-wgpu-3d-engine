//! Scene resources: shaders, meshes, textures, buffers, materials and nodes. UI thread.
//!
//! Every function copies what it is given, validates it on the calling thread (so data errors
//! are reported synchronously) and queues the change for the render thread.
use std::ffi::{c_char, c_void, CStr};

use engine_core::glam::{Mat4, Vec2, Vec3};
use engine_core::{
    primitives, Color, ImageData, Indices, MeshData, PixelFormat, PrimitiveTopology,
    VertexAttribute, VertexFormat, VertexLayout, VertexSemantic,
};
use engine_ios::{
    BufferId, MaterialId, MaterialSpec, MeshId, NodeId, ShaderId, TextureId, MAX_BUFFER_SIZE,
    MAX_TEXTURE_SIZE,
};
use engine_render::{
    AddressMode, BlendMode, CullMode, FilterMode, InstanceTransform, MeshUsage, RenderState,
    SamplerDesc, TextureOptions,
};

use crate::guard::{bad_handle, fail, guard, invalid, ui_thread, Outcome};
use crate::read::{bytes, flag, floats, non_null, out_ptr, value, values, write};
use crate::registry::with_engine;
use crate::types::*;

/// The most vertex or index bytes one mesh may have.
pub const MAX_MESH_BYTES: usize = 256 << 20;
/// The most attributes of one vertex layout.
pub const MAX_ATTRIBUTES: u32 = 16;
/// The most bytes of WGSL source.
pub const MAX_SHADER_SOURCE: usize = 4 << 20;
/// The most bytes of a material's uniform block.
pub const MAX_PARAMS: usize = 256;
/// The most instances of one node.
pub const MAX_INSTANCES: u32 = 1 << 20;

fn engine_handle(engine: W3DEngine) -> Outcome {
    if engine == 0 {
        Err(bad_handle("engine"))
    } else {
        Ok(())
    }
}

fn nonzero(handle: u64, what: &str) -> Outcome {
    if handle == 0 {
        Err(bad_handle(what))
    } else {
        Ok(())
    }
}

/// A linear colour from four floats.
fn rgba([r, g, b, a]: [f32; 4]) -> Color {
    Color::new(r, g, b, a)
}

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
unsafe fn create_mesh(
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

/// Validates WGSL source (`wgsl_len` bytes of UTF-8) and registers it. `name` is a
/// NUL-terminated label, or null.
///
/// # Safety
///
/// `name` is null or a NUL-terminated string; `wgsl` is null or valid for `wgsl_len` bytes;
/// `out_shader` is null or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn w3d_shader_create(
    engine: W3DEngine,
    name: *const c_char,
    wgsl: *const c_char,
    wgsl_len: usize,
    out_shader: *mut W3DShader,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        out_ptr(out_shader, "out_shader")?;
        non_null(wgsl, "wgsl")?;
        if wgsl_len > MAX_SHADER_SOURCE {
            return Err(invalid(format!(
                "wgsl_len {wgsl_len} (at most {MAX_SHADER_SOURCE})"
            )));
        }
        // SAFETY: non-null, `wgsl_len` readable bytes by the caller's contract.
        let source = unsafe { bytes(wgsl.cast::<c_void>(), wgsl_len, "wgsl") }?;
        let source = String::from_utf8(source)
            .map_err(|error| invalid(format!("the WGSL source is not UTF-8: {error}")))?;
        let name = if name.is_null() {
            "shader".to_owned()
        } else {
            // SAFETY: non-null and NUL-terminated by the caller's contract.
            unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned()
        };
        ui_thread()?;
        let id = with_engine(engine, |engine| {
            let id = engine.client.create_shader(&name, &source)?;
            engine.changed();
            Ok(id)
        })?;
        // SAFETY: checked non-null; writable by the caller's contract.
        unsafe { write(out_shader, id.get()) };
        Ok(())
    })
}

/// Removes a shader. The built-in shaders cannot be removed.
#[no_mangle]
pub extern "C" fn w3d_shader_destroy(engine: W3DEngine, shader: W3DShader) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(shader, "shader")?;
        ui_thread()?;
        with_engine(engine, |engine| {
            engine.client.destroy_shader(ShaderId::from_raw(shader))?;
            engine.changed();
            Ok(())
        })
    })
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
        // SAFETY: its pointers are valid by the caller's contract.
        let (mesh, usage) = unsafe { mesh_from_desc(&desc) }?;
        ui_thread()?;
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
        ui_thread()?;
        // SAFETY: checked non-null; writable by the caller's contract.
        unsafe { create_mesh(engine, mesh, usage, out_mesh) }
    })
}

/// One parameter of a primitive: `params[index]`, or `default` if it was not given.
fn param(params: &[f32], index: usize, default: f32) -> f32 {
    params.get(index).copied().unwrap_or(default)
}

/// A size: finite, above 0, at most a million.
fn size(value: f32, what: &str) -> Outcome<f32> {
    if value.is_finite() && value > 0.0 && value <= 1e6 {
        Ok(value)
    } else {
        Err(invalid(format!("{what} {value}: above 0, at most 1e6")))
    }
}

/// A count: a whole number in `min..=MAX_SEGMENTS`.
fn count(value: f32, min: u32, what: &str) -> Outcome<u32> {
    let max = primitives::MAX_SEGMENTS;
    let whole = value.is_finite() && value.fract() == 0.0;
    if whole && value >= min as f32 && value <= max as f32 {
        Ok(value as u32)
    } else {
        Err(invalid(format!(
            "{what} {value}: a whole number in {min}..={max}"
        )))
    }
}

/// A procedural mesh; `params` are as the header describes each kind.
fn primitive(kind: u32, params: &[f32]) -> Outcome<MeshData> {
    let p = |index: usize, default: f32| param(params, index, default);
    let (mesh, needed) = match kind {
        W3D_PRIMITIVE_TRIANGLE => (primitives::triangle(), 0),
        W3D_PRIMITIVE_QUAD => (
            primitives::quad(Vec2::new(
                size(p(0, 1.0), "width")?,
                size(p(1, 1.0), "height")?,
            )),
            2,
        ),
        W3D_PRIMITIVE_PLANE => (
            primitives::plane(
                Vec2::new(size(p(0, 1.0), "width")?, size(p(1, 1.0), "depth")?),
                count(p(2, 1.0), 1, "subdivisions")?,
            ),
            3,
        ),
        W3D_PRIMITIVE_CUBOID => (
            primitives::cuboid(Vec3::new(
                size(p(0, 1.0), "width")?,
                size(p(1, 1.0), "height")?,
                size(p(2, 1.0), "depth")?,
            )),
            3,
        ),
        W3D_PRIMITIVE_SPHERE => (
            primitives::uv_sphere(
                size(p(0, 0.5), "radius")?,
                count(p(1, 32.0), 3, "segments")?,
                count(p(2, 16.0), 2, "rings")?,
            ),
            3,
        ),
        W3D_PRIMITIVE_CYLINDER => (
            primitives::cylinder(
                size(p(0, 0.5), "radius")?,
                size(p(1, 1.0), "height")?,
                count(p(2, 32.0), 3, "segments")?,
            ),
            3,
        ),
        W3D_PRIMITIVE_TORUS => (
            primitives::torus(
                size(p(0, 0.5), "major radius")?,
                size(p(1, 0.2), "minor radius")?,
                count(p(2, 32.0), 3, "major segments")?,
                count(p(3, 16.0), 3, "minor segments")?,
            ),
            4,
        ),
        other => return Err(invalid(format!("{other} is not a W3DPrimitive"))),
    };
    if params.len() > needed {
        return Err(invalid(format!(
            "{} parameters; this primitive takes at most {needed}",
            params.len()
        )));
    }
    Ok(mesh)
}

/// Creates a procedural mesh in the standard layout; missing parameters take defaults.
///
/// # Safety
///
/// `params` is null or holds `param_count` floats; `out_mesh` is null or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn w3d_mesh_create_primitive(
    engine: W3DEngine,
    kind: u32,
    params: *const f32,
    param_count: u32,
    out_mesh: *mut W3DMesh,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        out_ptr(out_mesh, "out_mesh")?;
        if param_count > 4 {
            return Err(invalid(format!("{param_count} parameters (at most 4)")));
        }
        // SAFETY: null or `param_count` floats by the caller's contract.
        let params = unsafe { values(params, param_count as usize, "params") }?;
        let mesh = primitive(kind, &params)?;
        ui_thread()?;
        // SAFETY: checked non-null; writable by the caller's contract.
        unsafe { create_mesh(engine, mesh, MeshUsage::Static, out_mesh) }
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
        // SAFETY: null or `len` bytes by the caller's contract.
        let data = unsafe { self::bytes(bytes, len, "bytes") }?;
        ui_thread()?;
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

/// Creates a texture from an RGBA8 image.
///
/// # Safety
///
/// `desc` is null or a `W3DTextureDesc` whose `pixels` holds `width * height * 4` bytes;
/// `out_texture` is null or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn w3d_texture_create(
    engine: W3DEngine,
    desc: *const W3DTextureDesc,
    out_texture: *mut W3DTexture,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        out_ptr(out_texture, "out_texture")?;
        // SAFETY: null or a W3DTextureDesc by the caller's contract.
        let desc = unsafe { value(desc, "desc") }?;
        let filter = match desc.filter {
            W3D_FILTER_LINEAR => FilterMode::Linear,
            W3D_FILTER_NEAREST => FilterMode::Nearest,
            other => return Err(invalid(format!("{other} is not a W3DFilter"))),
        };
        let address = match desc.address_mode {
            W3D_ADDRESS_MODE_REPEAT => AddressMode::Repeat,
            W3D_ADDRESS_MODE_CLAMP_TO_EDGE => AddressMode::ClampToEdge,
            W3D_ADDRESS_MODE_MIRROR_REPEAT => AddressMode::MirrorRepeat,
            other => return Err(invalid(format!("{other} is not a W3DAddressMode"))),
        };
        let (width, height) = (desc.width, desc.height);
        if width == 0 || height == 0 || width > MAX_TEXTURE_SIZE || height > MAX_TEXTURE_SIZE {
            return Err(fail(
                W3D_STATUS_INVALID_DATA,
                format!("{width}x{height}: 1..={MAX_TEXTURE_SIZE} pixels per side"),
            ));
        }
        let len = width as usize * height as usize * 4;
        // SAFETY: null or `len` bytes by the caller's contract.
        let pixels = unsafe { bytes(desc.pixels.cast(), len, "pixels") }?;
        let format = if flag(desc.srgb) {
            PixelFormat::Rgba8UnormSrgb
        } else {
            PixelFormat::Rgba8Unorm
        };
        let image = ImageData::new(width, height, format, pixels)
            .map_err(|error| fail(W3D_STATUS_INVALID_DATA, error.to_string()))?;
        let options = TextureOptions {
            mipmaps: flag(desc.mipmaps),
            sampler: SamplerDesc {
                mag_filter: filter,
                min_filter: filter,
                mipmap_filter: filter,
                address_u: address,
                address_v: address,
                ..SamplerDesc::default()
            },
        };
        ui_thread()?;
        let id = with_engine(engine, |engine| {
            let id = engine.client.create_texture(image, options)?;
            engine.changed();
            Ok(id)
        })?;
        // SAFETY: checked non-null; writable by the caller's contract.
        unsafe { write(out_texture, id.get()) };
        Ok(())
    })
}

/// Removes a texture.
#[no_mangle]
pub extern "C" fn w3d_texture_destroy(engine: W3DEngine, texture: W3DTexture) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(texture, "texture")?;
        ui_thread()?;
        with_engine(engine, |engine| {
            engine
                .client
                .destroy_texture(TextureId::from_raw(texture))?;
            engine.changed();
            Ok(())
        })
    })
}

/// Creates an application storage buffer of `len` bytes: a non-zero multiple of 4.
///
/// # Safety
///
/// `bytes` is null or valid for `len` bytes; `out_buffer` is null or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn w3d_buffer_create(
    engine: W3DEngine,
    bytes: *const c_void,
    len: usize,
    out_buffer: *mut W3DBuffer,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        out_ptr(out_buffer, "out_buffer")?;
        non_null(bytes, "bytes")?;
        if len == 0 || len > MAX_BUFFER_SIZE || !len.is_multiple_of(4) {
            return Err(invalid(format!(
                "a buffer of {len} bytes: a non-zero multiple of 4, at most {MAX_BUFFER_SIZE}"
            )));
        }
        // SAFETY: non-null, `len` bytes by the caller's contract.
        let data = unsafe { self::bytes(bytes, len, "bytes") }?;
        ui_thread()?;
        let id = with_engine(engine, |engine| {
            let id = engine.client.create_buffer(data)?;
            engine.changed();
            Ok(id)
        })?;
        // SAFETY: checked non-null; writable by the caller's contract.
        unsafe { write(out_buffer, id.get()) };
        Ok(())
    })
}

/// Overwrites part of a buffer; `offset` and `len` are multiples of 4.
///
/// # Safety
///
/// `bytes` is null or valid for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn w3d_buffer_update(
    engine: W3DEngine,
    buffer: W3DBuffer,
    offset: usize,
    bytes: *const c_void,
    len: usize,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(buffer, "buffer")?;
        if len > MAX_BUFFER_SIZE {
            return Err(invalid(format!("{len} bytes (at most {MAX_BUFFER_SIZE})")));
        }
        // SAFETY: null or `len` bytes by the caller's contract.
        let data = unsafe { self::bytes(bytes, len, "bytes") }?;
        ui_thread()?;
        with_engine(engine, |engine| {
            engine
                .client
                .update_buffer(BufferId::from_raw(buffer), offset as u64, data)?;
            engine.changed();
            Ok(())
        })
    })
}

/// Removes a buffer.
#[no_mangle]
pub extern "C" fn w3d_buffer_destroy(engine: W3DEngine, buffer: W3DBuffer) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(buffer, "buffer")?;
        ui_thread()?;
        with_engine(engine, |engine| {
            engine.client.destroy_buffer(BufferId::from_raw(buffer))?;
            engine.changed();
            Ok(())
        })
    })
}

/// A uniform block of at most [`MAX_PARAMS`] bytes, copied.
///
/// # Safety
///
/// `params` is null or valid for `len` bytes.
unsafe fn params(params: *const c_void, len: usize) -> Outcome<Vec<u8>> {
    if len > MAX_PARAMS {
        return Err(fail(
            W3D_STATUS_INVALID_DATA,
            format!("a parameter block of {len} bytes (at most {MAX_PARAMS})"),
        ));
    }
    // SAFETY: forwarded.
    unsafe { bytes(params, len, "params") }
}

/// A material from its C description.
///
/// # Safety
///
/// `desc.params` is null or valid for `desc.params_len` bytes.
unsafe fn material_from_desc(desc: &W3DMaterialDesc) -> Outcome<MaterialSpec> {
    let blend = match desc.blend {
        W3D_BLEND_MODE_OPAQUE => BlendMode::Opaque,
        W3D_BLEND_MODE_ALPHA => BlendMode::AlphaBlend,
        W3D_BLEND_MODE_PREMULTIPLIED => BlendMode::Premultiplied,
        W3D_BLEND_MODE_ADDITIVE => BlendMode::Additive,
        other => return Err(invalid(format!("{other} is not a W3DBlendMode"))),
    };
    let cull = match desc.cull {
        W3D_CULL_MODE_BACK => CullMode::Back,
        W3D_CULL_MODE_NONE => CullMode::None,
        W3D_CULL_MODE_FRONT => CullMode::Front,
        other => return Err(invalid(format!("{other} is not a W3DCullMode"))),
    };
    if desc.buffer_count > 4 {
        return Err(invalid(format!(
            "buffer_count {} (at most 4)",
            desc.buffer_count
        )));
    }
    let color = desc.base_color;
    let mut spec = match desc.kind {
        W3D_MATERIAL_KIND_UNLIT | W3D_MATERIAL_KIND_LIT => {
            if !color.iter().all(|value| value.is_finite()) {
                return Err(invalid("base_color is not finite"));
            }
            if desc.kind == W3D_MATERIAL_KIND_LIT {
                MaterialSpec::lit(rgba(color))
            } else {
                MaterialSpec::unlit(rgba(color))
            }
        }
        W3D_MATERIAL_KIND_CUSTOM => {
            nonzero(desc.shader, "shader")?;
            let mut spec = MaterialSpec::custom(ShaderId::from_raw(desc.shader));
            // SAFETY: by the caller's contract.
            spec.params = unsafe { params(desc.params, desc.params_len) }?;
            spec
        }
        other => return Err(invalid(format!("{other} is not a W3DMaterialKind"))),
    };
    spec.render_state = RenderState {
        cull,
        blend,
        depth_test: !flag(desc.disable_depth_test),
        depth_write: !flag(desc.disable_depth_write),
        ..RenderState::default()
    };
    for (slot, texture) in desc.textures.iter().enumerate() {
        spec.textures[slot] = (*texture != 0).then(|| TextureId::from_raw(*texture));
    }
    for buffer in &desc.buffers[..desc.buffer_count as usize] {
        nonzero(*buffer, "buffer")?;
        spec.buffers.push(BufferId::from_raw(*buffer));
    }
    Ok(spec)
}

/// Creates a material.
///
/// # Safety
///
/// `desc` is null or a `W3DMaterialDesc` whose `params` is valid for `params_len` bytes;
/// `out_material` is null or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn w3d_material_create(
    engine: W3DEngine,
    desc: *const W3DMaterialDesc,
    out_material: *mut W3DMaterial,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        out_ptr(out_material, "out_material")?;
        // SAFETY: null or a W3DMaterialDesc by the caller's contract.
        let desc = unsafe { value(desc, "desc") }?;
        // SAFETY: its `params` is valid by the caller's contract.
        let spec = unsafe { material_from_desc(&desc) }?;
        ui_thread()?;
        let id = with_engine(engine, |engine| {
            let id = engine.client.create_material(spec)?;
            engine.changed();
            Ok(id)
        })?;
        // SAFETY: checked non-null; writable by the caller's contract.
        unsafe { write(out_material, id.get()) };
        Ok(())
    })
}

/// Built-in materials: replaces the base colour (linear RGBA).
///
/// # Safety
///
/// `rgba` is null or holds 4 floats.
#[no_mangle]
pub unsafe extern "C" fn w3d_material_set_color(
    engine: W3DEngine,
    material: W3DMaterial,
    rgba: *const f32,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(material, "material")?;
        // SAFETY: null or 4 floats by the caller's contract.
        let color = self::rgba(unsafe { floats::<4>(rgba, "rgba") }?);
        ui_thread()?;
        with_engine(engine, |engine| {
            engine
                .client
                .set_material_color(MaterialId::from_raw(material), color)?;
            engine.changed();
            Ok(())
        })
    })
}

/// Custom materials: replaces the uniform block.
///
/// # Safety
///
/// `params` is null or valid for `params_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn w3d_material_set_params(
    engine: W3DEngine,
    material: W3DMaterial,
    params: *const c_void,
    params_len: usize,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(material, "material")?;
        // SAFETY: null or `params_len` bytes by the caller's contract.
        let block = unsafe { self::params(params, params_len) }?;
        ui_thread()?;
        with_engine(engine, |engine| {
            engine
                .client
                .set_material_params(MaterialId::from_raw(material), block)?;
            engine.changed();
            Ok(())
        })
    })
}

/// Removes a material.
#[no_mangle]
pub extern "C" fn w3d_material_destroy(engine: W3DEngine, material: W3DMaterial) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(material, "material")?;
        ui_thread()?;
        with_engine(engine, |engine| {
            engine
                .client
                .destroy_material(MaterialId::from_raw(material))?;
            engine.changed();
            Ok(())
        })
    })
}

/// A column-major matrix of 16 floats.
///
/// # Safety
///
/// `ptr` is null or holds 16 floats.
unsafe fn matrix(ptr: *const f32, what: &str) -> Outcome<Mat4> {
    // SAFETY: forwarded.
    Ok(Mat4::from_cols_array(&unsafe { floats::<16>(ptr, what) }?))
}

/// Creates a node that draws `mesh` with `material`; `transform` null means identity.
///
/// # Safety
///
/// `transform` is null or holds 16 floats; `out_node` is null or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn w3d_node_create(
    engine: W3DEngine,
    mesh: W3DMesh,
    material: W3DMaterial,
    transform: *const f32,
    out_node: *mut W3DNode,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(mesh, "mesh")?;
        nonzero(material, "material")?;
        out_ptr(out_node, "out_node")?;
        let transform = if transform.is_null() {
            Mat4::IDENTITY
        } else {
            // SAFETY: 16 floats by the caller's contract.
            unsafe { matrix(transform, "transform") }?
        };
        ui_thread()?;
        let id = with_engine(engine, |engine| {
            let id = engine.client.create_node(
                MeshId::from_raw(mesh),
                MaterialId::from_raw(material),
                transform,
            )?;
            engine.changed();
            Ok(id)
        })?;
        // SAFETY: checked non-null; writable by the caller's contract.
        unsafe { write(out_node, id.get()) };
        Ok(())
    })
}

/// Runs a node change.
fn node_change(
    engine: W3DEngine,
    node: W3DNode,
    change: impl FnOnce(&mut engine_ios::SceneClient, NodeId) -> Result<(), engine_ios::ClientError>,
) -> Outcome {
    ui_thread()?;
    with_engine(engine, |engine| {
        change(&mut engine.client, NodeId::from_raw(node))?;
        engine.changed();
        Ok(())
    })
}

/// Moves a node.
///
/// # Safety
///
/// `transform` is null or holds 16 floats.
#[no_mangle]
pub unsafe extern "C" fn w3d_node_set_transform(
    engine: W3DEngine,
    node: W3DNode,
    transform: *const f32,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(node, "node")?;
        // SAFETY: null or 16 floats by the caller's contract.
        let transform = unsafe { matrix(transform, "transform") }?;
        node_change(engine, node, |client, node| {
            client.set_node_transform(node, transform)
        })
    })
}

/// Tints a node (linear RGBA).
///
/// # Safety
///
/// `rgba` is null or holds 4 floats.
#[no_mangle]
pub unsafe extern "C" fn w3d_node_set_tint(
    engine: W3DEngine,
    node: W3DNode,
    rgba: *const f32,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(node, "node")?;
        // SAFETY: null or 4 floats by the caller's contract.
        let tint = self::rgba(unsafe { floats::<4>(rgba, "rgba") }?);
        node_change(engine, node, |client, node| {
            client.set_node_tint(node, tint)
        })
    })
}

/// Shows or hides a node. `visible` is a C `bool` (any non-zero byte is true).
#[no_mangle]
pub extern "C" fn w3d_node_set_visible(engine: W3DEngine, node: W3DNode, visible: u8) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(node, "node")?;
        node_change(engine, node, |client, node| {
            client.set_node_visible(node, flag(visible))
        })
    })
}

/// Changes a node's material.
#[no_mangle]
pub extern "C" fn w3d_node_set_material(
    engine: W3DEngine,
    node: W3DNode,
    material: W3DMaterial,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(node, "node")?;
        nonzero(material, "material")?;
        node_change(engine, node, |client, node| {
            client.set_node_material(node, MaterialId::from_raw(material))
        })
    })
}

/// Draws the node once per instance; `count` 0 makes it a single, non-instanced draw again.
///
/// # Safety
///
/// `instances` is null or holds `count` instances.
#[no_mangle]
pub unsafe extern "C" fn w3d_node_set_instances(
    engine: W3DEngine,
    node: W3DNode,
    instances: *const W3DInstance,
    count: u32,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(node, "node")?;
        if count > MAX_INSTANCES {
            return Err(invalid(format!(
                "{count} instances (at most {MAX_INSTANCES})"
            )));
        }
        let instances = if count == 0 {
            None
        } else {
            // SAFETY: null or `count` instances by the caller's contract.
            let raw = unsafe { values(instances, count as usize, "instances") }?;
            Some(
                raw.iter()
                    .map(|instance| InstanceTransform {
                        transform: Mat4::from_cols_array(&instance.transform),
                        tint: rgba(instance.tint),
                    })
                    .collect(),
            )
        };
        node_change(engine, node, |client, node| {
            client.set_node_instances(node, instances)
        })
    })
}

/// Removes a node.
#[no_mangle]
pub extern "C" fn w3d_node_destroy(engine: W3DEngine, node: W3DNode) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(node, "node")?;
        node_change(engine, node, |client, node| client.destroy_node(node))
    })
}
