//! Procedural meshes: the parameters of each `W3DPrimitive`, checked, and
//! `w3d_mesh_create_primitive`.
use engine_core::glam::{Vec2, Vec3};
use engine_core::{MeshData, primitives};
use engine_render::MeshUsage;

use super::engine_handle;
use super::mesh::create_mesh;
use crate::guard::{Outcome, guard, invalid, ui_thread};
use crate::read::{out_ptr, values};
use crate::registry::with_engine;
use crate::types::*;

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
#[unsafe(no_mangle)]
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
        // Answer a wrong thread or engine before copying the payload.
        ui_thread()?;
        with_engine(engine, |_| Ok(()))?;
        // SAFETY: null or `param_count` floats by the caller's contract.
        let params = unsafe { values(params, param_count as usize, "params") }?;
        let mesh = primitive(kind, &params)?;
        // SAFETY: checked non-null; writable by the caller's contract.
        unsafe { create_mesh(engine, mesh, MeshUsage::Static, out_mesh) }
    })
}
