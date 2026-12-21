//! Host: the process-wide lifecycle. UI thread, except [`w3d_host_now_ns`].
//!
//! On platforms without `CAMetalLayer` there is no host: these functions check their arguments
//! and the thread, then return `W3D_STATUS_UNSUPPORTED`.
use engine_ios::{CloseReason, Diagnostics, Halt, MissingReason, Phase, RenderMode, State};
use engine_render::shader::MAX_IMMEDIATE_SIZE;

#[cfg(target_vendor = "apple")]
use crate::guard::fail;
use crate::guard::{Outcome, guard, invalid, ui_thread};
#[cfg(target_vendor = "apple")]
use crate::read::write;
use crate::read::{out_ptr, value};
#[cfg(target_vendor = "apple")]
use crate::registry::with_registry;
use crate::types::*;

/// The code of a [`MissingReason`] in `W3DDiagnostics::missing_reason`: 1 unseen, 2 forwarded,
/// 3 handler after let-go, 4 handler, 5 presents, 6 uncommitted (0 is "none").
pub fn missing_reason_code(reason: MissingReason) -> u32 {
    match reason {
        MissingReason::Unseen => 1,
        MissingReason::Forwarded => 2,
        MissingReason::HandlerAfterLetGo => 3,
        MissingReason::Handler => 4,
        MissingReason::Presents => 5,
        MissingReason::Uncommitted => 6,
    }
}

/// A `W3DHalt`.
pub(crate) fn halt_code(halt: Halt) -> u32 {
    match halt {
        Halt::None => W3D_HALT_NONE,
        Halt::Quarantined => W3D_HALT_QUARANTINED,
        Halt::Retained => W3D_HALT_RETAINED,
        Halt::Failed => W3D_HALT_FAILED,
        Halt::Poisoned => W3D_HALT_POISONED,
    }
}

/// A `W3DSurfaceState` of a surface (`W3D_SURFACE_STATE_NONE` without one).
#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
pub(crate) fn state_code(surface: u64, state: State) -> u32 {
    if surface == 0 {
        return W3D_SURFACE_STATE_NONE;
    }
    match state {
        State::Opening => W3D_SURFACE_STATE_OPENING,
        State::Running => W3D_SURFACE_STATE_RUNNING,
        State::ResizePending => W3D_SURFACE_STATE_RESIZE_PENDING,
        State::SurfaceLost => W3D_SURFACE_STATE_SURFACE_LOST,
        State::DeviceLost => W3D_SURFACE_STATE_DEVICE_LOST,
        State::Detaching => W3D_SURFACE_STATE_DETACHING,
        State::Dropped => W3D_SURFACE_STATE_DROPPED,
        State::DroppedWithError => W3D_SURFACE_STATE_DROPPED_WITH_ERROR,
        State::Retained => W3D_SURFACE_STATE_RETAINED,
    }
}

/// The C view of the host's diagnostics.
pub fn diagnostics_to_c(d: &Diagnostics) -> W3DDiagnostics {
    let l = &d.ledger;
    let saturate = |value: u64| u32::try_from(value).unwrap_or(u32::MAX);
    let mut out = W3DDiagnostics {
        devices: l.devices,
        buffers_created: l.created,
        buffers_committed: l.committed,
        buffers_scheduled: l.scheduled,
        buffers_completed: l.completed,
        buffers_errored: l.errored,
        commits_after_close: l.commits_after_close,
        commits_outside_sections: l.commits_outside_sections,
        created_after_close: l.created_after_close,
        frames_dropped: l.frames_dropped,
        unseen: l.unseen,
        forwarded: l.forwarded,
        handlers_after_let_go: l.handlers_after_let_go,
        handler_failures: l.handler_failures,
        admissions_refused: d.admissions_refused,
        device_losses: u64::from(d.device_losses),
        surfaces_dropped: d.generations_dropped,
        surfaces_dropped_with_error: d.generations_dropped_with_error,
        surfaces_retained: d.generations_retained,
        epochs_closed_out: d.epochs_closed_out,
        acknowledged_epoch: d.acknowledged,
        closed_out_epoch: d.closed_out,
        halt: halt_code(d.halt),
        records_listed: saturate(l.listed),
        missing_reason: l.missing.map_or(0, missing_reason_code),
        frames_in_flight: saturate(d.frames_in_flight),
        ..W3DDiagnostics::default()
    };
    if let Some(e) = &d.last_closed {
        let ns = |at: Option<engine_ios::Nanos>| at.map_or(0, |at| at.get());
        out.last_epoch = e.epoch;
        out.last_closed_at_ns = e.closed_at.get();
        out.last_background_at_ns = ns(e.background_at);
        out.last_acknowledged_at_ns = e.acknowledged_at.get();
        out.last_closed_out_at_ns = ns(e.closed_out_at);
        out.last_in_flight_at_close = e.in_flight_at_close;
        out.last_committed = e.committed;
        out.last_committed_after_close = e.committed_after_close;
        out.last_scheduled = e.scheduled;
        out.last_finished = e.finished;
        out.last_errored = e.errored;
        out.last_commit_ns = e.last_commit.get();
        out.last_scheduled_ns = e.last_scheduled.get();
        out.last_finished_ns = e.last_finished.get();
        out.last_all_finished_at_ns = ns(e.all_finished_at);
        out.last_close_reason = match e.reason {
            CloseReason::Resign => 1,
            CloseReason::Background => 2,
            CloseReason::Detach => 3,
        };
        out.last_scheduled_after_background = e.scheduled_after_background();
        out.last_finished_after_background = e.finished_after_background();
    }
    out
}

/// A `W3DRenderMode`.
pub(crate) fn render_mode(mode: u32) -> Outcome<RenderMode> {
    match mode {
        W3D_RENDER_MODE_CONTINUOUS => Ok(RenderMode::Continuous),
        W3D_RENDER_MODE_ON_DEMAND => Ok(RenderMode::OnDemand),
        other => Err(invalid(format!("{other} is not a W3DRenderMode"))),
    }
}

#[cfg(not(target_vendor = "apple"))]
pub(crate) fn no_host() -> Outcome {
    Err(crate::guard::fail(
        W3D_STATUS_UNSUPPORTED,
        "there is no host on this platform (it needs CAMetalLayer)",
    ))
}

/// Configures the host, once, before the first tick (which configures the defaults otherwise).
/// `config` may be null for the defaults. `W3D_STATUS_REFUSED` if the host is configured
/// already. Phase reports may come before configuration. The first activation skips the
/// settle interval. After the app leaves the active phase, later activations wait the
/// configured interval from the most recent activation.
/// The first successful configuration starts Metal's shader compiler on a utility thread
/// unless `W3D_PREWARM=0` is set in the environment.
///
/// # Safety
///
/// `config` is null or points to a `W3DHostConfig`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_host_configure(config: *const W3DHostConfig) -> W3DStatus {
    guard(|| {
        let config = if config.is_null() {
            W3DHostConfig::default()
        } else {
            // SAFETY: non-null, a W3DHostConfig by the caller's contract.
            unsafe { value(config, "config") }?
        };
        let mode = match config.render_mode {
            0 => RenderMode::Continuous,
            mode => render_mode(mode)?,
        };
        let settle_ns = match config.settle_ns {
            0 => engine_ios::gate::DEFAULT_SETTLE_NS,
            ns => ns,
        };
        let immediate_size = config.immediate_size;
        if !immediate_size.is_multiple_of(4) || immediate_size > MAX_IMMEDIATE_SIZE {
            return Err(invalid(format!(
                "immediate_size {immediate_size} (a multiple of 4, at most {MAX_IMMEDIATE_SIZE})"
            )));
        }
        ui_thread()?;
        #[cfg(target_vendor = "apple")]
        {
            with_registry(|registry| {
                let host = engine_ios::HostConfig {
                    settle_ns,
                    render_mode: mode,
                    finish_timeout_ns: None,
                    immediate_size,
                };
                if registry.configured || !engine_ios::configure(host) {
                    registry.configured = true;
                    return Err(fail(W3D_STATUS_REFUSED, "the host is configured already"));
                }
                registry.configured = true;
                registry.render_mode = mode;
                Ok(())
            })
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = (mode, settle_ns, immediate_size);
            no_host()
        }
    })
}

/// Closes GPU submission: the first statement of the will-resign-active and
/// did-enter-background handlers. On the UI thread it closes even for an out-of-range reason
/// (as a resign), and then reports `W3D_STATUS_INVALID_ARGUMENT`.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_host_close(reason: u32) -> W3DStatus {
    guard(|| {
        ui_thread()?;
        let known = match reason {
            W3D_CLOSE_REASON_RESIGN => Some(CloseReason::Resign),
            W3D_CLOSE_REASON_BACKGROUND => Some(CloseReason::Background),
            _ => None,
        };
        #[cfg(target_vendor = "apple")]
        engine_ios::close(known.unwrap_or(CloseReason::Resign));
        match known {
            None => Err(invalid(format!(
                "{reason} is not a W3DCloseReason (closed as a resign)"
            ))),
            #[cfg(target_vendor = "apple")]
            Some(_) => Ok(()),
            #[cfg(not(target_vendor = "apple"))]
            Some(_) => no_host(),
        }
    })
}

/// Reports the application phase.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_host_app_phase(phase: u32) -> W3DStatus {
    guard(|| {
        let phase = match phase {
            W3D_APP_PHASE_INACTIVE => Phase::Inactive,
            W3D_APP_PHASE_BACKGROUND => Phase::Background,
            W3D_APP_PHASE_ACTIVE => Phase::Active,
            other => return Err(invalid(format!("{other} is not a W3DAppPhase"))),
        };
        ui_thread()?;
        #[cfg(target_vendor = "apple")]
        {
            engine_ios::app_phase(phase);
            Ok(())
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = phase;
            no_host()
        }
    })
}

/// Reports a memory warning: rebuildable caches are dropped on the render thread.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_host_memory_warning() -> W3DStatus {
    guard(|| {
        ui_thread()?;
        #[cfg(target_vendor = "apple")]
        {
            engine_ios::memory_warning();
            Ok(())
        }
        #[cfg(not(target_vendor = "apple"))]
        no_host()
    })
}

/// Chooses continuous or on-demand rendering.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_host_set_render_mode(mode: u32) -> W3DStatus {
    guard(|| {
        let mode = render_mode(mode)?;
        ui_thread()?;
        #[cfg(target_vendor = "apple")]
        {
            with_registry(|registry| {
                registry.render_mode = mode;
                Ok(())
            })?;
            engine_ios::set_render_mode(mode);
            Ok(())
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = mode;
            no_host()
        }
    })
}

/// The C view of the host status.
#[cfg(any(target_vendor = "apple", test))]
pub(crate) fn host_status_to_c(status: engine_ios::Status) -> W3DHostStatus {
    let startup_ms = |elapsed: Option<engine_ios::Nanos>| {
        elapsed.map_or(0, |ns| {
            (ns.get() / 1_000_000).clamp(1, u64::from(u16::MAX)) as u16
        })
    };
    W3DHostStatus {
        surface: status.handle,
        presented: status.surface_presented,
        last_present_ns: status.last_present.map_or(0, |at| at.get()),
        state: state_code(status.handle, status.state),
        halt: halt_code(status.halt),
        live: status.admitted,
        drawable_unavailable: status.drawable_unavailable,
        startup_opened_ms: startup_ms(status.startup.opened),
        startup_device_ms: startup_ms(status.startup.device),
        startup_presented_ms: startup_ms(status.startup.presented),
    }
}

/// Reads the host's status, including the startup milestones.
///
/// # Safety
///
/// `out` is null or valid for a write of a `W3DHostStatus`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_host_status(out: *mut W3DHostStatus) -> W3DStatus {
    guard(|| {
        out_ptr(out, "out")?;
        ui_thread()?;
        #[cfg(target_vendor = "apple")]
        {
            let c = host_status_to_c(engine_ios::status());
            // SAFETY: checked non-null; writable by the caller's contract.
            unsafe { write(out, c) };
            Ok(())
        }
        #[cfg(not(target_vendor = "apple"))]
        no_host()
    })
}

/// Reads the lifecycle counters; `W3D_STATUS_REFUSED` before the render thread published any.
///
/// # Safety
///
/// `out` is null or valid for a write of a `W3DDiagnostics`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_host_diagnostics(out: *mut W3DDiagnostics) -> W3DStatus {
    guard(|| {
        out_ptr(out, "out")?;
        ui_thread()?;
        #[cfg(target_vendor = "apple")]
        {
            let diagnostics = engine_ios::diagnostics()
                .ok_or_else(|| fail(W3D_STATUS_REFUSED, "no diagnostics were published yet"))?;
            // SAFETY: checked non-null; writable by the caller's contract.
            unsafe { write(out, diagnostics_to_c(&diagnostics)) };
            Ok(())
        }
        #[cfg(not(target_vendor = "apple"))]
        no_host()
    })
}

/// The host clock in nanoseconds: monotonic, the time base of every `*_ns` field. Any thread.
/// It has no status: it runs inside a fallback guard and would answer 0 rather than unwind.
#[unsafe(no_mangle)]
pub extern "C" fn w3d_host_now_ns() -> u64 {
    crate::library::or_fallback(0, || {
        #[cfg(target_vendor = "apple")]
        {
            engine_ios::now().get()
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            use engine_ios::Clock;
            engine_ios::MonotonicClock.now().get()
        }
    })
}
