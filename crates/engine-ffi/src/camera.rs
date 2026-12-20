//! Camera, orbit controller, lights and background. UI thread.
//!
//! The camera and the orbit controller live on the UI thread: each call computes the new camera
//! with `engine-core` and sends it; nothing is read back from the render thread.
use engine_core::glam::{Vec2, Vec3};
use engine_core::{AmbientLight, BoundingSphere, Color, DirectionalLight, Projection};
use engine_render::AmbientOcclusion;

use crate::guard::{Outcome, bad_handle, guard, invalid, ui_thread};
use crate::read::{floats, out_ptr, write};
use crate::registry::{Engine, with_engine};
use crate::types::*;

fn engine_handle(engine: W3DEngine) -> Outcome {
    if engine == 0 {
        Err(bad_handle("engine"))
    } else {
        Ok(())
    }
}

fn finite(values: &[f32], what: &str) -> Outcome {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(invalid(format!("{what} is not finite")))
    }
}

/// Runs a camera change on the UI thread.
fn change(engine: W3DEngine, body: impl FnOnce(&mut Engine) -> Outcome) -> Outcome {
    ui_thread()?;
    with_engine(engine, body)
}

/// Perspective projection; `fov_y` is the vertical field of view in radians.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_camera_set_perspective(
    engine: W3DEngine,
    fov_y: f32,
    near_plane: f32,
    far_plane: f32,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        finite(&[fov_y, near_plane, far_plane], "the projection")?;
        change(engine, |engine| {
            let mut camera = engine.camera;
            camera.projection = Projection::Perspective {
                fov_y,
                near: near_plane,
                far: far_plane,
            };
            engine.send_camera(camera)
        })
    })
}

/// Orthographic projection; `height` is the visible vertical extent in world units.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_camera_set_orthographic(
    engine: W3DEngine,
    height: f32,
    near_plane: f32,
    far_plane: f32,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        finite(&[height, near_plane, far_plane], "the projection")?;
        change(engine, |engine| {
            let mut camera = engine.camera;
            camera.projection = Projection::Orthographic {
                height,
                near: near_plane,
                far: far_plane,
            };
            engine.send_camera(camera)
        })
    })
}

/// Places the camera directly; the orbit controller is unchanged.
///
/// # Safety
///
/// Each pointer is null or holds 3 floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_camera_look_at(
    engine: W3DEngine,
    eye: *const f32,
    target: *const f32,
    up: *const f32,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        // SAFETY: null or 3 floats each by the caller's contract.
        let (eye, target, up) = unsafe {
            (
                Vec3::from(floats::<3>(eye, "eye")?),
                Vec3::from(floats::<3>(target, "target")?),
                Vec3::from(floats::<3>(up, "up")?),
            )
        };
        if eye == target || up == Vec3::ZERO {
            return Err(invalid("eye equals target, or up is zero"));
        }
        change(engine, |engine| {
            let mut camera = engine.camera;
            camera.look_at(eye, target, up);
            engine.send_camera(camera)
        })
    })
}

/// Sets the orbit controller and applies it to the camera.
///
/// # Safety
///
/// `target` is null or holds 3 floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_orbit_set(
    engine: W3DEngine,
    target: *const f32,
    distance: f32,
    yaw: f32,
    pitch: f32,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        // SAFETY: null or 3 floats by the caller's contract.
        let target = Vec3::from(unsafe { floats::<3>(target, "target") }?);
        finite(&[distance, yaw, pitch], "the orbit")?;
        if distance <= 0.0 {
            return Err(invalid(format!("distance {distance}: above 0")));
        }
        change(engine, |engine| {
            let mut orbit = engine.orbit;
            orbit.target = target;
            orbit.distance = distance;
            orbit.yaw = yaw;
            orbit.pitch = pitch;
            orbit.clamp();
            engine.send_orbit(orbit, engine.camera)
        })
    })
}

/// Limits of the orbit controller, applied at once.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_orbit_set_limits(
    engine: W3DEngine,
    min_distance: f32,
    max_distance: f32,
    min_pitch: f32,
    max_pitch: f32,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        finite(
            &[min_distance, max_distance, min_pitch, max_pitch],
            "the limits",
        )?;
        if min_distance <= 0.0 || min_distance > max_distance || min_pitch > max_pitch {
            return Err(invalid(
                "0 < min_distance <= max_distance and min_pitch <= max_pitch",
            ));
        }
        change(engine, |engine| {
            let mut orbit = engine.orbit;
            orbit.min_distance = min_distance;
            orbit.max_distance = max_distance;
            orbit.min_pitch = min_pitch;
            orbit.max_pitch = max_pitch;
            orbit.clamp();
            engine.send_orbit(orbit, engine.camera)
        })
    })
}

/// Rotates around the target and applies the result to the camera.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_orbit_rotate(
    engine: W3DEngine,
    delta_yaw: f32,
    delta_pitch: f32,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        finite(&[delta_yaw, delta_pitch], "the rotation")?;
        change(engine, |engine| {
            let mut orbit = engine.orbit;
            orbit.orbit(delta_yaw, delta_pitch);
            engine.send_orbit(orbit, engine.camera)
        })
    })
}

/// Moves the target so that it follows a drag of the given pixels, with the view size of the
/// last tick that had one (`W3D_STATUS_REFUSED`, changing nothing, before a tick saw a sized
/// view: a drag in pixels means nothing without one).
#[unsafe(no_mangle)]
pub extern "C" fn w3d_orbit_pan(engine: W3DEngine, delta_x_px: f32, delta_y_px: f32) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        finite(&[delta_x_px, delta_y_px], "the drag")?;
        change(engine, |engine| {
            let viewport = engine.viewport()?;
            let mut orbit = engine.orbit;
            orbit.pan(
                Vec2::new(delta_x_px, delta_y_px),
                &viewport,
                &engine.camera.projection,
            );
            engine.send_orbit(orbit, engine.camera)
        })
    })
}

/// Zooms by a factor; above 1 moves closer.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_orbit_zoom(engine: W3DEngine, factor: f32) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        if !factor.is_finite() || factor <= 0.0 {
            return Err(invalid(format!("factor {factor}: finite and above 0")));
        }
        change(engine, |engine| {
            let mut orbit = engine.orbit;
            let mut camera = engine.camera;
            orbit.zoom_camera(&mut camera, factor);
            engine.send_orbit(orbit, camera)
        })
    })
}

/// Frames a sphere so that it fills the view, once: with the aspect ratio of this engine's last
/// tick that had a view size, or 1 (a square view) before any. Never refused for want of a size;
/// the drawn projection's aspect ratio follows the drawable's size every frame regardless.
///
/// # Safety
///
/// `center` is null or holds 3 floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_orbit_frame_sphere(
    engine: W3DEngine,
    center: *const f32,
    radius: f32,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        // SAFETY: null or 3 floats by the caller's contract.
        let center = Vec3::from(unsafe { floats::<3>(center, "center") }?);
        if !radius.is_finite() || radius <= 0.0 {
            return Err(invalid(format!("radius {radius}: finite and above 0")));
        }
        change(engine, |engine| {
            let mut orbit = engine.orbit;
            let mut camera = engine.camera;
            let sphere = BoundingSphere { center, radius };
            orbit.frame_sphere(&sphere, &mut camera.projection, engine.aspect());
            engine.send_orbit(orbit, camera)
        })
    })
}

/// The world-space ray through a pixel of the view (as of the last tick's size): its origin and
/// unit direction. `W3D_STATUS_REFUSED`, writing nothing, before a tick saw a sized view.
///
/// # Safety
///
/// `out_origin` and `out_direction` are null or valid for writes of 3 floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_camera_screen_ray(
    engine: W3DEngine,
    x_px: f32,
    y_px: f32,
    out_origin: *mut f32,
    out_direction: *mut f32,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        out_ptr(out_origin, "out_origin")?;
        out_ptr(out_direction, "out_direction")?;
        finite(&[x_px, y_px], "the pixel")?;
        ui_thread()?;
        let ray = with_engine(engine, |engine| {
            let viewport = engine.viewport()?;
            Ok(engine
                .camera
                .screen_to_ray(Vec2::new(x_px, y_px), &viewport))
        })?;
        // SAFETY: checked non-null; 3 writable floats each by the caller's contract.
        unsafe {
            write(out_origin.cast::<[f32; 3]>(), ray.origin.to_array());
            write(out_direction.cast::<[f32; 3]>(), ray.direction.to_array());
        }
        Ok(())
    })
}

/// The directional light: `direction` is where the light travels, `color` linear RGB.
///
/// # Safety
///
/// `direction` and `color` are null or hold 3 floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_light_set_directional(
    engine: W3DEngine,
    direction: *const f32,
    color: *const f32,
    intensity: f32,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        // SAFETY: null or 3 floats each by the caller's contract.
        let (direction, [r, g, b]) = unsafe {
            (
                Vec3::from(floats::<3>(direction, "direction")?),
                floats::<3>(color, "color")?,
            )
        };
        if direction == Vec3::ZERO {
            return Err(invalid("the direction is zero"));
        }
        let light = DirectionalLight::new(direction, Color::rgb(r, g, b), intensity);
        change(engine, |engine| {
            engine.client.set_directional_light(light)?;
            engine.changed();
            Ok(())
        })
    })
}

/// The ambient light: `color` linear RGB.
///
/// # Safety
///
/// `color` is null or holds 3 floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_light_set_ambient(
    engine: W3DEngine,
    color: *const f32,
    intensity: f32,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        // SAFETY: null or 3 floats by the caller's contract.
        let [r, g, b] = unsafe { floats::<3>(color, "color") }?;
        let light = AmbientLight {
            color: Color::rgb(r, g, b),
            intensity,
        };
        change(engine, |engine| {
            engine.client.set_ambient_light(light)?;
            engine.changed();
            Ok(())
        })
    })
}

/// Screen-space ambient occlusion: `intensity` 0 turns it off (the default); otherwise
/// `radius` > 0, `intensity` up to 4 and `bias` >= 0, all finite.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_scene_set_ambient_occlusion(
    engine: W3DEngine,
    radius: f32,
    intensity: f32,
    bias: f32,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        let occlusion = (intensity != 0.0).then_some(AmbientOcclusion {
            radius,
            intensity,
            bias,
        });
        change(engine, |engine| {
            engine.client.set_ambient_occlusion(occlusion)?;
            engine.changed();
            Ok(())
        })
    })
}

/// The scene's level-of-detail bias: the camera's distance to each node is divided by it before
/// its level is chosen (above 1 keeps finer levels farther away). Positive and finite; 1 by
/// default.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_scene_set_lod_bias(engine: W3DEngine, bias: f32) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        change(engine, |engine| {
            engine.client.set_lod_bias(bias)?;
            engine.changed();
            Ok(())
        })
    })
}

/// The clear colour (linear RGBA).
///
/// # Safety
///
/// `rgba` is null or holds 4 floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_scene_set_clear_color(
    engine: W3DEngine,
    rgba: *const f32,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        // SAFETY: null or 4 floats by the caller's contract.
        let [r, g, b, a] = unsafe { floats::<4>(rgba, "rgba") }?;
        change(engine, |engine| {
            engine.client.set_clear_color(Color::new(r, g, b, a))?;
            engine.changed();
            Ok(())
        })
    })
}
