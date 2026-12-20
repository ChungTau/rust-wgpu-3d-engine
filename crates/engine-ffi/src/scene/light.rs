//! Local (point and spot) lights: creating, updating and removing them.
use engine_core::glam::Vec3;
use engine_core::{Color, LocalLight, SpotCone};
use engine_ios::LightId;

use super::{engine_handle, nonzero};
use crate::guard::{Outcome, guard, invalid, ui_thread};
use crate::read::{out_ptr, value, write};
use crate::registry::with_engine;
use crate::types::*;

/// The light that `desc` describes. Its values are checked by the client; the kind here.
fn local_light(desc: &W3DLightDesc) -> Outcome<LocalLight> {
    let [r, g, b] = desc.color;
    let spot = match desc.kind {
        W3D_LIGHT_KIND_POINT => None,
        W3D_LIGHT_KIND_SPOT => Some(SpotCone {
            direction: Vec3::from(desc.direction),
            inner_angle: desc.inner_angle,
            outer_angle: desc.outer_angle,
        }),
        kind => return Err(invalid(format!("light kind {kind}"))),
    };
    Ok(LocalLight {
        position: Vec3::from(desc.position),
        color: Color::rgb(r, g, b),
        intensity: desc.intensity,
        range: desc.range,
        spot,
        shadows: false,
    })
}

/// Adds a local light.
///
/// # Safety
///
/// `desc` is null or valid for a read of a `W3DLightDesc`; `out_light` is null or valid for a
/// write of a `W3DLight`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_light_create(
    engine: W3DEngine,
    desc: *const W3DLightDesc,
    out_light: *mut W3DLight,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        out_ptr(out_light, "out_light")?;
        // SAFETY: null or one description by the caller's contract.
        let light = local_light(&unsafe { value(desc, "desc") }?)?;
        ui_thread()?;
        let id = with_engine(engine, |engine| {
            let id = engine.client.create_light(light)?;
            engine.changed();
            Ok(id)
        })?;
        // SAFETY: checked non-null; writable by the caller's contract.
        unsafe { write(out_light, id.get()) };
        Ok(())
    })
}

/// Replaces a local light.
///
/// # Safety
///
/// `desc` is null or valid for a read of a `W3DLightDesc`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_light_update(
    engine: W3DEngine,
    light: W3DLight,
    desc: *const W3DLightDesc,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(light, "light")?;
        // SAFETY: null or one description by the caller's contract.
        let value = local_light(&unsafe { value(desc, "desc") }?)?;
        ui_thread()?;
        with_engine(engine, |engine| {
            engine.client.set_light(LightId::from_raw(light), value)?;
            engine.changed();
            Ok(())
        })
    })
}

/// Removes a local light.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_light_destroy(engine: W3DEngine, light: W3DLight) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        nonzero(light, "light")?;
        ui_thread()?;
        with_engine(engine, |engine| {
            engine.client.destroy_light(LightId::from_raw(light))?;
            engine.changed();
            Ok(())
        })
    })
}
