//! Materials: reading a `W3DMaterialDesc` and a uniform block, and the functions that create,
//! change and remove materials.
use std::ffi::c_void;

use engine_ios::{BufferId, MaterialId, MaterialSpec, ShaderId, TextureId};
use engine_render::{BlendMode, CullMode, RenderState};

use super::{MAX_PARAMS, engine_handle, nonzero, rgba};
use crate::guard::{Outcome, fail, guard, invalid, ui_thread};
use crate::read::{bytes, flag, floats, out_ptr, value, write};
use crate::registry::with_engine;
use crate::types::*;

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
        W3D_BLEND_MODE_PROGRAMMABLE => BlendMode::Programmable,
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
#[unsafe(no_mangle)]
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
        // Answer a wrong thread or engine before copying the payload.
        ui_thread()?;
        with_engine(engine, |_| Ok(()))?;
        // SAFETY: its `params` is valid by the caller's contract.
        let spec = unsafe { material_from_desc(&desc) }?;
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
#[unsafe(no_mangle)]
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
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_material_set_params(
    engine: W3DEngine,
    material: W3DMaterial,
    params: *const c_void,
    params_len: usize,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(material, "material")?;
        // Answer a wrong thread or engine before copying the payload.
        ui_thread()?;
        with_engine(engine, |_| Ok(()))?;
        // SAFETY: null or `params_len` bytes by the caller's contract.
        let block = unsafe { self::params(params, params_len) }?;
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
#[unsafe(no_mangle)]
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
