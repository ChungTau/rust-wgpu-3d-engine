//! Engines and their surfaces. UI thread.
use std::ffi::c_char;

use engine_core::{Camera, OrbitController};
use engine_ios::{FrameTimes, ScenePainterConfig, SceneStats};
use engine_render::{
    EffectiveFeatures, FeatureStatus, RenderFeatures, RenderSettings, ResourceRetention,
};

use crate::guard::{Outcome, bad_handle, copy_string, fail, guard, invalid, ui_thread};
use crate::read::{flag, out_ptr, value, write};
use crate::registry::{Engine, new_engine_handle, with_engine, with_registry};
use crate::types::*;

/// The settings of an engine from its C configuration.
fn painter_config(config: &W3DEngineConfig) -> Outcome<ScenePainterConfig> {
    let sample_count = match config.sample_count {
        0 => 4,
        count @ (1 | 2 | 4 | 8) => count,
        other => return Err(invalid(format!("sample_count {other}: 0, 1, 2, 4 or 8"))),
    };
    let render = RenderSettings {
        sample_count,
        depth_format: if flag(config.no_depth) {
            None
        } else {
            RenderSettings::default().depth_format
        },
        // Frustum culling stays on: it only skips nodes drawn with a built-in
        // shader whose bounds are outside the view, which changes no pixel.
        ..RenderSettings::default()
    };
    let retention = if flag(config.release_cpu_copies) {
        ResourceRetention::ReleaseAfterUpload
    } else {
        ResourceRetention::KeepCpuCopies
    };
    Ok(ScenePainterConfig { render, retention })
}

/// Decodes the optional per-frame payload target without narrowing at the largest setting.
#[cfg(any(target_vendor = "apple", test))]
fn upload_budget_bytes(units: u8) -> Option<u64> {
    (units != 0).then_some(u64::from(units) * (16 << 20))
}

#[cfg(test)]
#[test]
fn upload_budget_uses_16_mib_units_and_defaults_to_off() {
    assert_eq!(
        upload_budget_bytes(W3DEngineConfig::default().upload_budget_16mib),
        None
    );
    assert_eq!(upload_budget_bytes(1), Some(16 << 20));
    assert_eq!(upload_budget_bytes(2), Some(32 << 20));
    assert_eq!(upload_budget_bytes(u8::MAX), Some(4080 << 20));
}

/// Creates an engine with an empty scene, the default camera placed by the default orbit.
/// `config` may be null.
///
/// # Safety
///
/// `config` is null or points to a `W3DEngineConfig`; `out_engine` is null or valid for a write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_engine_create(
    config: *const W3DEngineConfig,
    out_engine: *mut W3DEngine,
) -> W3DStatus {
    guard(|| {
        out_ptr(out_engine, "out_engine")?;
        let config = if config.is_null() {
            W3DEngineConfig::default()
        } else {
            // SAFETY: non-null, a W3DEngineConfig by the caller's contract.
            unsafe { value(config, "config") }?
        };
        let painter_config = painter_config(&config)?;
        let render = painter_config.render;
        ui_thread()?;
        #[cfg(target_vendor = "apple")]
        let (client, painter) = {
            let (mut painter, client) = engine_ios::ScenePainter::new(painter_config);
            painter.set_upload_budget(upload_budget_bytes(config.upload_budget_16mib));
            (client, engine_ios::register_painter(Box::new(painter)))
        };
        #[cfg(not(target_vendor = "apple"))]
        let (inbox, client) = engine_ios::scene_channel(painter_config.retention);
        let orbit = OrbitController::default();
        let mut camera = Camera::default();
        orbit.apply(&mut camera);
        let mut engine = Engine {
            client,
            #[cfg(target_vendor = "apple")]
            painter,
            #[cfg(not(target_vendor = "apple"))]
            inbox,
            camera,
            orbit,
            view: None,
            render,
            retention: painter_config.retention,
        };
        engine.send_camera(camera)?;
        let handle = new_engine_handle();
        with_registry(|registry| {
            registry.engines.insert(handle, engine);
            Ok(())
        })?;
        // SAFETY: checked non-null; writable by the caller's contract.
        unsafe { write(out_engine, handle) };
        Ok(())
    })
}

/// Destroys an engine and everything it owns. `W3D_STATUS_REFUSED` while a surface it opened is
/// not retired.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_engine_destroy(engine: W3DEngine) -> W3DStatus {
    guard(|| {
        if engine == 0 {
            return Err(bad_handle("engine"));
        }
        ui_thread()?;
        let removed = with_registry(|registry| {
            if !registry.engines.contains_key(&engine) {
                return Err(bad_handle("engine"));
            }
            #[cfg(target_vendor = "apple")]
            {
                let owns_surface = registry.surfaces.values().any(|owner| *owner == engine);
                if owns_surface
                    && engine_ios::current_surface()
                        .is_none_or(|current| registry.surfaces.get(&current) == Some(&engine))
                {
                    return Err(fail(
                        W3D_STATUS_REFUSED,
                        "a surface of this engine is not retired: detach it and destroy it first",
                    ));
                }
            }
            // Surfaces the host retired by itself go with the engine.
            registry.surfaces.retain(|_, owner| *owner != engine);
            registry
                .engines
                .remove(&engine)
                .ok_or_else(|| bad_handle("engine"))
        })?;
        // Outside the registry's borrow: before the render thread has started, unregistering
        // drops the painter here, and with it any native hooks, whose `release` may call back
        // into the library.
        #[cfg(target_vendor = "apple")]
        engine_ios::unregister_painter(removed.painter);
        drop(removed);
        Ok(())
    })
}

/// Whether nothing needs a tick: on demand, this engine's surface running, nothing halted, an
/// epoch open, and every change drawn.
#[cfg(target_vendor = "apple")]
fn idle(
    mode: engine_ios::RenderMode,
    ours: bool,
    ticked: &engine_ios::Ticked,
    engine: &Engine,
) -> bool {
    mode == engine_ios::RenderMode::OnDemand
        && ours
        && ticked.state == engine_ios::State::Running
        && ticked.halt == engine_ios::Halt::None
        && ticked.refusal == Some(engine_ios::Refusal::Open)
        && engine.client.is_idle()
}

/// A `W3DRefusal`.
#[cfg(target_vendor = "apple")]
fn refusal_code(refusal: Option<engine_ios::Refusal>) -> u32 {
    use engine_ios::Refusal;
    match refusal {
        None => W3D_REFUSAL_NONE,
        Some(Refusal::Open) => W3D_REFUSAL_ALREADY_OPEN,
        Some(Refusal::Halted) => W3D_REFUSAL_HALTED,
        Some(Refusal::Detaching) => W3D_REFUSAL_DETACHING,
        Some(Refusal::NotClosedOut) => W3D_REFUSAL_NOT_CLOSED_OUT,
        Some(Refusal::Unsettled) => W3D_REFUSAL_UNSETTLED,
        Some(Refusal::NoView) => W3D_REFUSAL_NO_VIEW,
        Some(Refusal::SurfaceRetry) => W3D_REFUSAL_SURFACE_RETRY,
    }
}

/// Drives the engine once per display refresh. `layer` is the hosting view's `CAMetalLayer`, or
/// null. `W3D_STATUS_UNSUPPORTED` on platforms without `CAMetalLayer`.
///
/// One live surface per process: a tick that does not own it (another engine, or another or a
/// null layer) changes nothing of it and is refused with `W3D_REFUSAL_ALREADY_OPEN` (see the
/// header for the details).
///
/// # Safety
///
/// `layer` is null or a live object for the duration of the call (used only if it is a
/// `CAMetalLayer`); `view` is null or points to a `W3DViewState`; `out_tick` is null or valid
/// for a write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_engine_tick(
    engine: W3DEngine,
    layer: *mut std::ffi::c_void,
    view: *const W3DViewState,
    out_tick: *mut W3DTick,
) -> W3DStatus {
    // SAFETY: forwarded from the entry point's contract.
    guard(|| unsafe { checked_tick(engine, layer, view, None, out_tick) })
}

/// Drives the same owner path with an optional host-clock cadence request.
///
/// # Safety
///
/// The legacy tick pointers obey the contract of `w3d_engine_tick`. The
/// cadence input obeys the versioned input contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_engine_tick_timed(
    engine: W3DEngine,
    layer: *mut std::ffi::c_void,
    view: *const W3DViewState,
    cadence: *const W3DCadenceTick,
    out_tick: *mut W3DTick,
) -> W3DStatus {
    // SAFETY: forwarded from the entry point's contract.
    guard(|| unsafe { checked_tick(engine, layer, view, Some(cadence), out_tick) })
}

/// Both entry points use the same pointer, view, thread and ownership checks.
unsafe fn checked_tick(
    engine: W3DEngine,
    layer: *mut std::ffi::c_void,
    view: *const W3DViewState,
    cadence: Option<*const W3DCadenceTick>,
    out_tick: *mut W3DTick,
) -> Outcome {
    if engine == 0 {
        return Err(bad_handle("engine"));
    }
    out_ptr(out_tick, "out_tick")?;
    // SAFETY: null or a W3DViewState by the caller's contract.
    let view = unsafe { value(view, "view") }?;
    if !view.scale.is_finite() || view.scale <= 0.0 {
        return Err(invalid(format!(
            "view scale {}: finite and above 0",
            view.scale
        )));
    }
    ui_thread()?;
    let cadence = cadence
        .map(|input| {
            // SAFETY: forwarded; the new typed input is size/version checked.
            let request = unsafe { crate::read::mobile_value(input, "cadence") }?;
            crate::mobile::cadence_from_c(request)
        })
        .transpose()?;
    #[cfg(target_vendor = "apple")]
    {
        // SAFETY: forwarded.
        let tick = unsafe { tick(engine, layer, &view, cadence) }?;
        // SAFETY: checked non-null; writable by the caller's contract.
        unsafe { write(out_tick, tick) };
        Ok(())
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let _ = (layer, cadence);
        with_engine(engine, |_| Ok(()))?;
        Err(fail(
            W3D_STATUS_UNSUPPORTED,
            "there is no host on this platform (it needs CAMetalLayer)",
        ))
    }
}

/// The tick itself.
///
/// # Safety
///
/// As [`w3d_engine_tick`].
#[cfg(target_vendor = "apple")]
unsafe fn tick(
    engine: W3DEngine,
    layer: *mut std::ffi::c_void,
    view: &W3DViewState,
    cadence: Option<engine_ios::CadenceTick>,
) -> Outcome<W3DTick> {
    let (painter, mode, configure) = with_registry(|registry| {
        let painter = registry
            .engines
            .get(&engine)
            .ok_or_else(|| bad_handle("engine"))?
            .painter;
        let configure = !registry.configured;
        registry.configured = true;
        Ok((painter, registry.render_mode, configure))
    })?;
    if configure {
        // The defaults, with the render mode chosen so far. False if the host was configured
        // already by other code of the process: that configuration stays.
        engine_ios::configure(engine_ios::HostConfig {
            render_mode: mode,
            ..engine_ios::HostConfig::default()
        });
    }
    let before = engine_ios::status().handle;
    let host_view = engine_ios::View {
        in_window: flag(view.in_window),
        hidden: flag(view.hidden),
        size: (view.width_px, view.height_px),
    };
    // Outside the registry's borrow: releasing a layer may call back into the library.
    // SAFETY: `layer` is null or live across the call by the caller's contract.
    let (ticked, timed_mode) = unsafe {
        match cadence {
            Some(cadence) => {
                engine_ios::tick_timed_with_mode(layer, host_view, view.scale, painter, cadence)
            }
            None => (
                engine_ios::tick(layer, host_view, view.scale, painter, engine_ios::now()),
                None,
            ),
        }
    };
    with_registry(|registry| {
        let opened = ticked.handle != 0 && ticked.handle != before;
        if opened {
            registry.surfaces.insert(ticked.handle, engine);
        }
        let ours = ticked.handle != 0 && registry.surfaces.get(&ticked.handle) == Some(&engine);
        // A timed tick can filter idle only once the host applies its owner mode. A foreign
        // layer can share the engine handle, but cannot apply or use the owner's cadence here.
        let mode = if cadence.is_some() {
            timed_mode
        } else {
            Some(registry.render_mode)
        };
        let entry = registry
            .engines
            .get_mut(&engine)
            .ok_or_else(|| bad_handle("engine"))?;
        if view.width_px > 0 && view.height_px > 0 {
            entry.view = Some((view.width_px, view.height_px));
        }
        let surface = if ours { ticked.handle } else { 0 };
        Ok(W3DTick {
            opened: if opened { ticked.handle } else { 0 },
            surface,
            state: crate::host::state_code(surface, ticked.state),
            halt: crate::host::halt_code(ticked.halt),
            refusal: refusal_code(ticked.refusal),
            wants_tick: ticked.wants_tick
                && !mode.is_some_and(|mode| idle(mode, ours, &ticked, entry)),
            reserved: [0; 3],
        })
    })
}

/// Asks for one more frame.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_engine_request_frame(engine: W3DEngine) -> W3DStatus {
    guard(|| {
        if engine == 0 {
            return Err(bad_handle("engine"));
        }
        ui_thread()?;
        with_engine(engine, |engine| {
            engine.client.request_frame();
            engine.changed();
            Ok(())
        })
    })
}

/// Starts detaching a surface: closes GPU submission first, then lets the render thread drop
/// it once its work completed. Returns at once. `W3D_STATUS_INVALID_HANDLE` for a handle this
/// library does not know.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_surface_detach(surface: W3DSurface) -> W3DStatus {
    guard(|| {
        if surface == 0 {
            return Err(bad_handle("surface"));
        }
        ui_thread()?;
        #[cfg(target_vendor = "apple")]
        {
            // First: it closes admission if `surface` is the current one, and ignores anything
            // else.
            engine_ios::detach(surface);
            with_registry(|registry| {
                if registry.surfaces.contains_key(&surface) {
                    Ok(())
                } else {
                    Err(bad_handle("surface"))
                }
            })
        }
        #[cfg(not(target_vendor = "apple"))]
        Err(fail(
            W3D_STATUS_UNSUPPORTED,
            "there are no surfaces on this platform",
        ))
    })
}

/// Retires a detached surface and releases its layer. `out_result` receives a
/// `W3DDestroyResult` whenever the call returns `W3D_STATUS_OK`.
///
/// # Safety
///
/// `out_result` is null or valid for a write of 4 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_surface_destroy(
    surface: W3DSurface,
    out_result: *mut u32,
) -> W3DStatus {
    guard(|| {
        out_ptr(out_result, "out_result")?;
        if surface == 0 {
            return Err(bad_handle("surface"));
        }
        ui_thread()?;
        #[cfg(target_vendor = "apple")]
        {
            let known = with_registry(|registry| Ok(registry.surfaces.contains_key(&surface)))?;
            if !known {
                return Err(bad_handle("surface"));
            }
            let result = match engine_ios::current_surface() {
                // An unavailable UI borrow cannot prove the generation's layer was released.
                None => W3D_DESTROY_REFUSED,
                // The host retired it by itself (after a loss); its layer was released.
                Some(current) if current != surface => W3D_DESTROY_RETIRED,
                // Outside the registry's borrow: releasing a layer may call back.
                Some(_) => match engine_ios::destroy(surface) {
                    engine_ios::Destroyed::Refused => W3D_DESTROY_REFUSED,
                    engine_ios::Destroyed::Retired => W3D_DESTROY_RETIRED,
                    engine_ios::Destroyed::RetiredWithError => W3D_DESTROY_RETIRED_WITH_ERROR,
                },
            };
            if result != W3D_DESTROY_REFUSED {
                with_registry(|registry| {
                    registry.surfaces.remove(&surface);
                    Ok(())
                })?;
            }
            // SAFETY: checked non-null; writable by the caller's contract.
            unsafe { write(out_result, result) };
            Ok(())
        }
        #[cfg(not(target_vendor = "apple"))]
        Err(fail(
            W3D_STATUS_UNSUPPORTED,
            "there are no surfaces on this platform",
        ))
    })
}

/// Reads the engine's counters.
///
/// # Safety
///
/// `out` is null or valid for a write of a `W3DEngineStats`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_engine_stats(
    engine: W3DEngine,
    out: *mut W3DEngineStats,
) -> W3DStatus {
    guard(|| {
        if engine == 0 {
            return Err(bad_handle("engine"));
        }
        out_ptr(out, "out")?;
        ui_thread()?;
        let stats = with_engine(engine, |engine| Ok(engine.client.stats()))?;
        let c = W3DEngineStats {
            frames_encoded: stats.frames_encoded,
            frames_dropped: stats.frames_dropped,
            commands_applied: stats.commands_applied,
            errors_queued: stats.errors_queued,
            upload_bytes_total: stats.upload_bytes_total,
            draw_calls: stats.draw_calls,
            instances: stats.instances,
            triangles: u32::try_from(stats.triangles).unwrap_or(u32::MAX),
            nodes_drawn: stats.nodes_drawn,
            sample_count: stats.sample_count,
            reserved: 0,
        };
        // SAFETY: checked non-null; writable by the caller's contract.
        unsafe { write(out, c) };
        Ok(())
    })
}

/// Every `W3DRenderFeature` bit.
const RENDER_FEATURES: u32 = W3D_RENDER_FEATURE_DEPTH_PREPASS
    | W3D_RENDER_FEATURE_OCCLUSION_CULLING
    | W3D_RENDER_FEATURE_TILED_LIGHTING
    | W3D_RENDER_FEATURE_ORDER_INDEPENDENT_TRANSPARENCY;

/// Turns the optional passes of the engine's renderer on and off: `features` is a mask of
/// `W3DRenderFeature` values, 0 for none (the default). From the next frame on. A known feature
/// that the build or the device cannot run is accepted and ignored, not refused: order-independent
/// transparency without `W3D_CAPABILITY_ORDER_INDEPENDENT_TRANSPARENCY`
/// (`w3d_library_capabilities`), or on a GPU other than an Apple GPU. Its counter in
/// `W3DRenderStats` stays 0; [`w3d_engine_effective_render_features`] tells which features a
/// frame ran, and why the others did not run.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_engine_set_render_features(engine: W3DEngine, features: u32) -> W3DStatus {
    guard(|| {
        if engine == 0 {
            return Err(bad_handle("engine"));
        }
        if features & !RENDER_FEATURES != 0 {
            return Err(invalid(format!(
                "render features {features:#x}: unknown bits {:#x}",
                features & !RENDER_FEATURES
            )));
        }
        ui_thread()?;
        with_engine(engine, |engine| {
            let on = |bit: u32| features & bit != 0;
            let render = RenderSettings {
                depth_prepass: on(W3D_RENDER_FEATURE_DEPTH_PREPASS),
                occlusion_culling: on(W3D_RENDER_FEATURE_OCCLUSION_CULLING),
                tiled_lighting: on(W3D_RENDER_FEATURE_TILED_LIGHTING),
                order_independent_transparency: on(
                    W3D_RENDER_FEATURE_ORDER_INDEPENDENT_TRANSPARENCY,
                ),
                ..engine.render
            };
            engine.client.set_render_settings(render)?;
            engine.render = render;
            engine.changed();
            Ok(())
        })
    })
}

/// Reads the engine's optional pass counters and upload telemetry, and the host's frame
/// timings if this engine owns the current surface. The timing fields are zero otherwise.
///
/// # Safety
///
/// `out` is null or valid for a write of a `W3DRenderStats`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_engine_render_stats(
    engine: W3DEngine,
    out: *mut W3DRenderStats,
) -> W3DStatus {
    guard(|| {
        if engine == 0 {
            return Err(bad_handle("engine"));
        }
        out_ptr(out, "out")?;
        ui_thread()?;
        let c = with_registry(|registry| {
            let entry = registry
                .engines
                .get(&engine)
                .ok_or_else(|| bad_handle("engine"))?;
            #[cfg(target_vendor = "apple")]
            let times = {
                let host = engine_ios::status();
                if registry.surfaces.get(&host.handle) == Some(&engine) {
                    host.frame_times
                } else {
                    FrameTimes::default()
                }
            };
            #[cfg(not(target_vendor = "apple"))]
            let times = FrameTimes::default();
            Ok(render_stats(entry.client.stats(), times))
        })?;
        // SAFETY: checked non-null; writable by the caller's contract.
        unsafe { write(out, c) };
        Ok(())
    })
}

/// Converts bytes to whole KiB, saturating at the upper end of an ABI counter.
fn whole_kib(bytes: u64) -> u32 {
    u32::try_from(bytes / 1024).unwrap_or(u32::MAX)
}

pub(crate) fn render_stats(stats: SceneStats, times: FrameTimes) -> W3DRenderStats {
    W3DRenderStats {
        prepass_draw_calls: stats.prepass_draw_calls,
        ambient_occlusion_passes: stats.ambient_occlusion_passes,
        nodes_lod_reduced: stats.nodes_lod_reduced,
        nodes_lod_culled: stats.nodes_lod_culled,
        occlusion_culled_draws: stats.occlusion_culled_draws,
        occlusion_tested_instances: stats.occlusion_tested_instances,
        local_lights: stats.local_lights,
        light_tiles: stats.light_tiles,
        transparency_draw_calls: stats.transparency_draw_calls,
        frame_cpu_p50_us: times.cpu_p50_us,
        frame_cpu_p95_us: times.cpu_p95_us,
        frame_gpu_p50_us: times.gpu_p50_us,
        frame_gpu_p95_us: times.gpu_p95_us,
        upload_peak_kib: whole_kib(stats.upload_bytes_peak_frame),
        deferred_kib: whole_kib(stats.deferred_bytes),
        deferred_peak_kib: whole_kib(stats.deferred_bytes_peak),
    }
}

/// The `W3DFeatureStatus` of `status`. The values are the same; a status a later
/// `engine-render` adds passes through as its own value.
fn status_code(status: FeatureStatus) -> u32 {
    status as u32
}

/// The report of [`w3d_engine_effective_render_features`]: `render` is what the UI thread last
/// sent, `published` what the render thread published last, `frames_encoded` the engine's frame
/// counter read after it, and `capabilities` the build's (`w3d_library_capabilities`).
pub(crate) fn feature_report(
    render: &RenderSettings,
    published: Option<EffectiveFeatures>,
    frames_encoded: u64,
    capabilities: u32,
) -> W3DRenderFeatureReport {
    let requested = RenderFeatures::of(render);
    let mut report = W3DRenderFeatureReport {
        requested: requested.bits(),
        requested_sample_count: render.sample_count,
        ..W3DRenderFeatureReport::default()
    };
    let bits = [
        RenderFeatures::DEPTH_PREPASS,
        RenderFeatures::OCCLUSION_CULLING,
        RenderFeatures::TILED_LIGHTING,
        RenderFeatures::ORDER_INDEPENDENT_TRANSPARENCY,
    ];
    match published {
        Some(frame) => {
            report.frame = frames_encoded;
            report.resolved = frame.requested().bits();
            report.effective = frame.effective().bits();
            report.pending = u32::from(
                frame.requested() != requested
                    || frame.requested_sample_count != render.sample_count,
            );
            for (slot, feature) in report.status.iter_mut().zip(bits) {
                *slot = status_code(frame.status(feature));
            }
            report.sample_count = frame.sample_count;
            report.ambient_occlusion = status_code(frame.ambient_occlusion);
            report.bloom = status_code(frame.bloom);
            report.tone_mapping = status_code(frame.tone_mapping);
        }
        None => {
            // No frame of these settings yet: only what needs no device is known, as the
            // renderer would decide it.
            report.pending = 1;
            let depth = render.depth_format.is_some();
            let oit_in_build = capabilities & W3D_CAPABILITY_ORDER_INDEPENDENT_TRANSPARENCY != 0;
            for (slot, feature) in report.status.iter_mut().zip(bits) {
                *slot = if !requested.contains(feature) {
                    W3D_FEATURE_STATUS_OFF
                } else if feature == RenderFeatures::ORDER_INDEPENDENT_TRANSPARENCY {
                    if oit_in_build {
                        W3D_FEATURE_STATUS_OFF
                    } else {
                        W3D_FEATURE_STATUS_UNSUPPORTED_BUILD
                    }
                } else if !depth {
                    W3D_FEATURE_STATUS_NO_DEPTH_BUFFER
                } else {
                    W3D_FEATURE_STATUS_OFF
                };
            }
        }
    }
    report
}

/// Reads which optional features the engine's most recent frame ran, and why a requested one did
/// not run. `pending` is 1 until a frame with the latest request was encoded.
///
/// # Safety
///
/// `out` is null or valid for a write of a `W3DRenderFeatureReport`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_engine_effective_render_features(
    engine: W3DEngine,
    out: *mut W3DRenderFeatureReport,
) -> W3DStatus {
    guard(|| {
        if engine == 0 {
            return Err(bad_handle("engine"));
        }
        out_ptr(out, "out")?;
        ui_thread()?;
        let report = with_engine(engine, |engine| {
            // The report first: the counter read after it is at least the reported frame's.
            let published = engine.client.effective_features();
            let frames_encoded = engine.client.stats().frames_encoded;
            Ok(feature_report(
                &engine.render,
                published,
                frames_encoded,
                crate::library::capabilities(),
            ))
        })?;
        // SAFETY: checked non-null; writable by the caller's contract.
        unsafe { write(out, report) };
        Ok(())
    })
}

/// Removes the oldest queued render-thread error of the engine and copies it into `buf`;
/// `*out_len` receives its full length, or 0 if none was queued.
///
/// # Safety
///
/// `buf` is null or valid for writes of `cap` bytes; `out_len` is null or valid for a write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_engine_poll_error(
    engine: W3DEngine,
    buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> W3DStatus {
    guard(|| {
        if engine == 0 {
            return Err(bad_handle("engine"));
        }
        out_ptr(out_len, "out_len")?;
        if buf.is_null() && cap > 0 {
            return Err(invalid("`buf` is null but `cap` is not 0"));
        }
        ui_thread()?;
        let error = with_engine(engine, |engine| Ok(engine.client.poll_error()))?;
        let len = match error {
            // SAFETY: `buf` is writable for `cap` bytes by the caller's contract.
            Some(message) => unsafe { copy_string(&message, buf, cap) },
            None => {
                if cap > 0 {
                    // SAFETY: as above, and `cap > 0`.
                    unsafe { buf.write(0) };
                }
                0
            }
        };
        // SAFETY: checked non-null; writable by the caller's contract.
        unsafe { write(out_len, len) };
        Ok(())
    })
}
