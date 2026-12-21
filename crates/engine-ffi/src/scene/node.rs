//! Nodes: creating them, changing their transform, tint, visibility, material and instances,
//! and removing them.
use engine_core::glam::Mat4;
use engine_ios::{LodLevelSpec, LodSpec, MaterialId, MeshId, NodeId};
use std::ffi::c_void;

use engine_render::shader::MAX_IMMEDIATE_SIZE;
use engine_render::{ImmediateData, InstanceTransform};

use super::{MAX_INSTANCES, MAX_LOD_LEVELS, engine_handle, nonzero, rgba};
use crate::guard::{Outcome, guard, invalid, ui_thread};
use crate::read::{bytes, flag, floats, non_null, out_ptr, values, write};
use crate::registry::with_engine;
use crate::types::*;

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
#[unsafe(no_mangle)]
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
#[unsafe(no_mangle)]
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
#[unsafe(no_mangle)]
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
#[unsafe(no_mangle)]
pub extern "C" fn w3d_node_set_visible(engine: W3DEngine, node: W3DNode, visible: u8) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(node, "node")?;
        node_change(engine, node, |client, node| {
            client.set_node_visible(node, flag(visible))
        })
    })
}

/// Controls per-node shadow casting. `casts` must be 0 or 1.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_node_set_casts_shadows(
    engine: W3DEngine,
    node: W3DNode,
    casts: u8,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(node, "node")?;
        let casts = crate::mobile::strict_bool(u32::from(casts), "casts")?;
        node_change(engine, node, |client, node| {
            client.set_node_casts_shadows(node, casts)
        })
    })
}

/// Changes a node's material.
#[unsafe(no_mangle)]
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
#[unsafe(no_mangle)]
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
        let count = count as usize;
        if count != 0 {
            non_null(instances, "instances")?;
        }
        ui_thread()?;
        with_engine(engine, |engine| {
            let node = NodeId::from_raw(node);
            let instances = if count == 0 {
                None
            } else {
                engine.client.check_set_node_instances(node, count)?;
                // SAFETY: non-null, `count` instances by the caller's contract.
                let raw = unsafe { values(instances, count, "instances") }?;
                Some(
                    raw.iter()
                        .map(|instance| InstanceTransform {
                            transform: Mat4::from_cols_array(&instance.transform),
                            tint: rgba(instance.tint),
                        })
                        .collect(),
                )
            };
            engine.client.set_node_instances(node, instances)?;
            engine.changed();
            Ok(())
        })
    })
}

/// Sets the node's coarser levels of detail, by strictly increasing distance, the distance from
/// which it is hidden (0: never) and the hysteresis fraction, 0 to 0.5 (0.05 is the renderer's
/// default). `level_count` 0 with `cull_distance` 0 clears them.
///
/// # Safety
///
/// `levels` is null or holds `level_count` levels.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_node_set_lod(
    engine: W3DEngine,
    node: W3DNode,
    levels: *const W3DLodLevel,
    level_count: u32,
    cull_distance: f32,
    hysteresis: f32,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(node, "node")?;
        if !(0.0..=0.5).contains(&hysteresis) {
            return Err(invalid(format!("a hysteresis of {hysteresis} (0 to 0.5)")));
        }
        if level_count > MAX_LOD_LEVELS {
            return Err(invalid(format!(
                "{level_count} levels of detail (at most {MAX_LOD_LEVELS})"
            )));
        }
        // Answer a wrong thread or engine before copying the payload.
        ui_thread()?;
        with_engine(engine, |_| Ok(()))?;
        let levels = if level_count == 0 {
            Vec::new()
        } else {
            // SAFETY: null or `level_count` levels by the caller's contract.
            unsafe { values(levels, level_count as usize, "levels") }?
        };
        let lod = if levels.is_empty() && cull_distance == 0.0 {
            None
        } else {
            let levels = levels
                .iter()
                .map(|level| LodLevelSpec::new(MeshId::from_raw(level.mesh), level.distance))
                .collect();
            let lod = LodSpec::new(levels).with_hysteresis(hysteresis);
            Some(if cull_distance == 0.0 {
                lod
            } else {
                lod.with_cull_distance(cull_distance)
            })
        };
        node_change(engine, node, |client, node| client.set_node_lod(node, lod))
    })
}

/// Sets the bytes the node's shader reads from its `var<immediate>` block when the node is
/// drawn; `len` 0 (with any `bytes`) clears them, so the block reads as zeros.
///
/// # Safety
///
/// `bytes` is null or holds `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_node_set_immediates(
    engine: W3DEngine,
    node: W3DNode,
    bytes: *const c_void,
    len: usize,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(node, "node")?;
        if len > MAX_IMMEDIATE_SIZE as usize {
            return Err(invalid(format!(
                "{len} bytes of immediate data (at most {MAX_IMMEDIATE_SIZE})"
            )));
        }
        if len != 0 {
            non_null(bytes, "bytes")?;
        }
        ui_thread()?;
        with_engine(engine, |engine| {
            let node = NodeId::from_raw(node);
            let immediates = if len == 0 {
                None
            } else {
                engine.client.check_set_node_immediates(node, len)?;
                // SAFETY: non-null, `len` bytes by the caller's contract.
                let data = unsafe { self::bytes(bytes, len, "bytes") }?;
                Some(ImmediateData::new(data).map_err(|error| invalid(error.to_string()))?)
            };
            engine.client.set_node_immediates(node, immediates)?;
            engine.changed();
            Ok(())
        })
    })
}

/// Removes a node.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_node_destroy(engine: W3DEngine, node: W3DNode) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(node, "node")?;
        node_change(engine, node, |client, node| client.destroy_node(node))
    })
}
