//! Conversions that need no thread and no host.
use std::ffi::c_char;

use engine_ios::{CloseReason, Diagnostics, EpochDiagnostics, Halt, MissingReason, Nanos};

use super::*;

#[test]
fn strings_are_truncated_at_a_code_point_boundary_and_terminated() {
    let mut buf = [0x7f as c_char; 6];
    // SAFETY: a writable buffer of its length.
    let len = unsafe { crate::guard::copy_string("ab\u{e9}cd", buf.as_mut_ptr(), 4) };
    assert_eq!(len, 6);
    // "ab" then the two bytes of e-acute do not fit in 3: cut before them.
    assert_eq!(&buf[..4], &[b'a' as c_char, b'b' as c_char, 0, 0x7f]);
    // SAFETY: as above.
    assert_eq!(
        unsafe { crate::guard::copy_string("xyz", std::ptr::null_mut(), 0) },
        3
    );
}

#[test]
fn diagnostics_map_field_for_field() {
    let epoch = EpochDiagnostics {
        epoch: 7,
        generation: Some(3),
        reason: CloseReason::Detach,
        closed_at: Nanos(100),
        background_at: Some(Nanos(150)),
        acknowledged_at: Nanos(110),
        closed_out_at: Some(Nanos(300)),
        in_flight_at_close: 2,
        committed: 9,
        committed_after_close: 0,
        scheduled: 8,
        finished: 9,
        errored: 1,
        last_commit: Nanos(90),
        last_scheduled: Nanos(160),
        last_finished: Nanos(140),
        all_finished_at: Some(Nanos(290)),
    };
    let mut d = Diagnostics {
        halt: Halt::Quarantined,
        acknowledged: 7,
        closed_out: 6,
        epochs_closed_out: 6,
        frames_in_flight: u64::MAX,
        admissions_refused: 4,
        device_losses: 1,
        generations_dropped: 2,
        generations_dropped_with_error: 1,
        generations_retained: 0,
        retained_reason: None,
        last_closed: Some(epoch),
        ledger: engine_ios::LedgerDiagnostics::default(),
    };
    d.ledger.created = 40;
    d.ledger.missing = Some(MissingReason::Presents);
    d.ledger.listed = 12;
    let c = diagnostics_to_c(&d);
    assert_eq!(c.halt, W3D_HALT_QUARANTINED);
    assert_eq!(c.buffers_created, 40);
    assert_eq!(c.device_losses, 1);
    assert_eq!(c.frames_in_flight, u32::MAX, "saturated");
    assert_eq!(c.records_listed, 12);
    assert_eq!(c.missing_reason, 5);
    assert_eq!(c.last_epoch, 7);
    assert_eq!(c.last_close_reason, 3, "a detach");
    assert_eq!(
        (
            c.last_closed_at_ns,
            c.last_background_at_ns,
            c.last_closed_out_at_ns
        ),
        (100, 150, 300)
    );
    assert_eq!(c.last_all_finished_at_ns, 290);
    assert!(c.last_scheduled_after_background);
    assert!(!c.last_finished_after_background);
    d.last_closed = None;
    let none = diagnostics_to_c(&d);
    assert_eq!((none.last_epoch, none.last_close_reason), (0, 0));
    for (reason, code) in [
        (MissingReason::Unseen, 1),
        (MissingReason::Forwarded, 2),
        (MissingReason::HandlerAfterLetGo, 3),
        (MissingReason::Handler, 4),
        (MissingReason::Presents, 5),
        (MissingReason::Uncommitted, 6),
    ] {
        assert_eq!(missing_reason_code(reason), code);
    }
}

#[test]
fn capabilities_follow_the_build() {
    let capabilities = w3d_library_capabilities();
    let all = W3D_CAPABILITY_NATIVE_METAL
        | W3D_CAPABILITY_MSL_FRAGMENT
        | W3D_CAPABILITY_ORDER_INDEPENDENT_TRANSPARENCY;
    assert_eq!(capabilities & !all, 0, "only known bits: {capabilities:#x}");
    let native = cfg!(all(target_vendor = "apple", feature = "experimental-metal"));
    let gpu_only = native && !cfg!(target_abi = "sim");
    assert_eq!(capabilities & W3D_CAPABILITY_NATIVE_METAL != 0, native);
    assert_eq!(capabilities & W3D_CAPABILITY_MSL_FRAGMENT != 0, gpu_only);
    assert_eq!(
        capabilities & W3D_CAPABILITY_ORDER_INDEPENDENT_TRANSPARENCY != 0,
        gpu_only
    );
    // A constant of the build: the same on every call and on every thread, and independent of
    // the ABI revision.
    assert_eq!(w3d_library_capabilities(), capabilities);
    let elsewhere = std::thread::spawn(|| w3d_library_capabilities()).join();
    assert_eq!(elsewhere.ok(), Some(capabilities));
    assert_eq!(w3d_abi_version(), 1);
}

/// A report as the render thread publishes it: the seven statuses in field order (depth prepass,
/// occlusion culling, tiled lighting, order-independent transparency, ambient occlusion, bloom,
/// tone mapping) and the sample counts in use and requested.
fn published(statuses: [u64; 7], samples: u64, requested: u64) -> engine_render::EffectiveFeatures {
    let bits = statuses
        .iter()
        .enumerate()
        .fold(1 << 63, |bits, (i, status)| bits | (status << (4 * i)));
    engine_render::EffectiveFeatures::unpack(bits | (samples << 28) | (requested << 36))
        .expect("a report")
}

#[test]
fn the_feature_report_before_a_frame_says_only_what_needs_no_device() {
    use crate::engine::feature_report;
    use engine_render::RenderSettings;
    let defaults = RenderSettings::default();
    let report = feature_report(&defaults, None, 0, 0);
    assert_eq!(
        report,
        W3DRenderFeatureReport {
            pending: 1,
            requested_sample_count: 4,
            ..W3DRenderFeatureReport::default()
        }
    );

    // Everything requested: only the build decides order-independent transparency.
    let all = RenderSettings {
        depth_prepass: true,
        occlusion_culling: true,
        tiled_lighting: true,
        order_independent_transparency: true,
        ..defaults
    };
    let lacking = feature_report(&all, None, 7, 0);
    assert_eq!(
        (lacking.requested, lacking.pending, lacking.frame),
        (15, 1, 0)
    );
    assert_eq!(
        (lacking.resolved, lacking.effective, lacking.sample_count),
        (0, 0, 0)
    );
    assert_eq!(
        lacking.status,
        [0, 0, 0, W3D_FEATURE_STATUS_UNSUPPORTED_BUILD, 0, 0, 0, 0]
    );
    let having = feature_report(&all, None, 7, W3D_CAPABILITY_ORDER_INDEPENDENT_TRANSPARENCY);
    assert_eq!(having.status, [0; 8], "the device decides the rest");

    // Without a depth buffer the prepass and what reads its depth cannot run, on any device.
    let no_depth = RenderSettings {
        depth_format: None,
        ..all
    };
    let report = feature_report(
        &no_depth,
        None,
        0,
        W3D_CAPABILITY_ORDER_INDEPENDENT_TRANSPARENCY,
    );
    let none = W3D_FEATURE_STATUS_NO_DEPTH_BUFFER;
    assert_eq!(report.status, [none, none, none, 0, 0, 0, 0, 0]);
    assert_eq!(report.reserved, [0; 7]);
}

#[test]
fn the_feature_report_of_a_frame_is_pending_until_it_has_the_latest_request() {
    use crate::engine::feature_report;
    use engine_render::RenderSettings;
    let settings = RenderSettings {
        occlusion_culling: true,
        order_independent_transparency: true,
        ..RenderSettings::default()
    };
    // Occlusion culling on (implying the prepass), OIT unsupported by the device, ambient
    // occlusion on, 2 samples of the 4 requested.
    let frame = published([2, 1, 0, 4, 1, 0, 0], 2, 4);
    let report = feature_report(&settings, Some(frame), 12, 0);
    assert_eq!(
        report,
        W3DRenderFeatureReport {
            frame: 12,
            requested: W3D_RENDER_FEATURE_OCCLUSION_CULLING
                | W3D_RENDER_FEATURE_ORDER_INDEPENDENT_TRANSPARENCY,
            resolved: W3D_RENDER_FEATURE_OCCLUSION_CULLING
                | W3D_RENDER_FEATURE_ORDER_INDEPENDENT_TRANSPARENCY,
            effective: W3D_RENDER_FEATURE_DEPTH_PREPASS | W3D_RENDER_FEATURE_OCCLUSION_CULLING,
            pending: 0,
            status: [
                W3D_FEATURE_STATUS_IMPLIED,
                W3D_FEATURE_STATUS_ON,
                W3D_FEATURE_STATUS_OFF,
                W3D_FEATURE_STATUS_UNSUPPORTED_DEVICE,
                0,
                0,
                0,
                0,
            ],
            requested_sample_count: 4,
            sample_count: 2,
            ambient_occlusion: W3D_FEATURE_STATUS_ON,
            bloom: W3D_FEATURE_STATUS_OFF,
            tone_mapping: W3D_FEATURE_STATUS_OFF,
            reserved: [0; 7],
        }
    );

    // Sent, not applied yet: the previous frame's report, pending.
    let newer = RenderSettings {
        tiled_lighting: true,
        ..settings
    };
    let stale = feature_report(&newer, Some(frame), 12, 0);
    assert_eq!(stale.pending, 1);
    assert_eq!(
        stale.requested,
        report.requested | W3D_RENDER_FEATURE_TILED_LIGHTING
    );
    assert_eq!(stale.resolved, report.resolved);
    assert_eq!(stale.status, report.status);
    // Another sample count is another request too.
    let samples = RenderSettings {
        sample_count: 8,
        ..settings
    };
    assert_eq!(feature_report(&samples, Some(frame), 12, 0).pending, 1);
}

#[test]
fn the_getters_without_a_status_answer_without_a_host() {
    let mut buf = [0x7f as c_char; 64];
    // SAFETY: a writable buffer of its length.
    let len = unsafe { w3d_version_string(buf.as_mut_ptr(), buf.len()) };
    assert_eq!(len, env!("CARGO_PKG_VERSION").len());
    // SAFETY: null with a zero capacity.
    let prelude = unsafe { w3d_shader_prelude(std::ptr::null_mut(), 0) };
    assert!(prelude > 0);
    assert!(w3d_host_now_ns() > 0);
}

#[test]
fn a_panic_in_a_getter_answers_its_fallback() {
    assert_eq!(crate::library::or_fallback(7, || 1), 1);
    assert_eq!(
        crate::library::or_fallback(7, || -> u32 { panic!("inside a getter") }),
        7
    );
    let null: *mut std::ffi::c_void = std::ptr::null_mut();
    assert!(
        crate::library::or_fallback(null, || -> *mut std::ffi::c_void {
            panic!("inside an accessor")
        })
        .is_null()
    );
}

#[test]
fn every_constant_is_listed_once() {
    let mut names: Vec<_> = ALL_CONSTANTS.iter().map(|(name, _)| *name).collect();
    names.sort_unstable();
    let count = names.len();
    names.dedup();
    assert_eq!(names.len(), count);
    assert_eq!(ALL_LAYOUTS.len(), 31);
}

/// The functions of a source file: `(name, is extern "C", body)`, the body running from the
/// signature to the next function.
fn functions(source: &str) -> Vec<(String, bool, String)> {
    let mut starts = Vec::new();
    for (at, _) in source.match_indices("fn ") {
        let before = source[..at].chars().next_back();
        if before.is_some_and(|c| c.is_alphanumeric() || c == '_') {
            continue;
        }
        let name: String = source[at + 3..]
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        if name.is_empty() {
            continue;
        }
        let line_start = source[..at].rfind('\n').map_or(0, |i| i + 1);
        let is_extern = source[line_start..at].contains("extern \"C\"");
        starts.push((at, name, is_extern));
    }
    let mut out = Vec::new();
    for (i, (at, name, is_extern)) in starts.iter().enumerate() {
        let end = starts.get(i + 1).map_or(source.len(), |next| next.0);
        out.push((name.clone(), *is_extern, source[*at..end].to_owned()));
    }
    out
}

/// The byte offset of the first call of `name(` in `body` (not part of a longer name, not the
/// definition itself).
fn first_call(body: &str, name: &str) -> Option<usize> {
    let pattern = format!("{name}(");
    body.match_indices(&pattern).map(|(at, _)| at).find(|&at| {
        let before = body[..at].chars().next_back();
        let part_of_name = before.is_some_and(|c| c.is_alphanumeric() || c == '_');
        !part_of_name && !body[..at].ends_with("fn ")
    })
}

#[test]
fn payloads_are_copied_only_after_the_thread_check() {
    let mut checked = 0;
    let mut late = Vec::new();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files: Vec<_> = ["scene", "mobile"]
        .into_iter()
        .flat_map(|folder| std::fs::read_dir(root.join(folder)).expect("ABI source directory"))
        .map(|entry| entry.expect("entry").path())
        .filter(|path| path.extension().is_some_and(|e| e == "rs"))
        .collect();
    files.sort();
    for path in files {
        let source = std::fs::read_to_string(&path).expect("source");
        let functions = functions(&source);
        // Helpers that copy a payload, directly or through another such helper.
        let mut copiers = vec![
            "bytes".to_owned(),
            "values".to_owned(),
            "mobile_value".to_owned(),
        ];
        loop {
            let before = copiers.len();
            for (name, is_extern, body) in &functions {
                if !is_extern
                    && !copiers.contains(name)
                    && copiers.iter().any(|c| first_call(body, c).is_some())
                {
                    copiers.push(name.clone());
                }
            }
            if copiers.len() == before {
                break;
            }
        }
        for (name, is_extern, body) in &functions {
            if !is_extern {
                continue;
            }
            let Some(copy) = copiers.iter().filter_map(|c| first_call(body, c)).min() else {
                continue;
            };
            checked += 1;
            let thread = body.find("ui_thread()?");
            if thread.is_none_or(|thread| thread > copy) {
                let file = path.file_name().unwrap_or_default().to_string_lossy();
                late.push(format!("{file}: {name}"));
            }
        }
    }
    assert!(
        checked >= 10,
        "only {checked} functions copy payloads: the scan is broken"
    );
    assert!(late.is_empty(), "copy before the thread check in {late:#?}");
}

#[test]
fn the_shared_tick_checks_the_thread_before_copying_the_cadence_payload() {
    let source = functions(include_str!("engine.rs"));
    let (_, is_extern, body) = source
        .iter()
        .find(|(name, _, _)| name == "checked_tick")
        .unwrap();
    assert!(!is_extern);
    assert!(first_call(body, "ui_thread").unwrap() < first_call(body, "mobile_value").unwrap());
}
