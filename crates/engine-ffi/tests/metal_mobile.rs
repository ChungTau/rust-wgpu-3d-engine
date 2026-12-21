//! Real Mac Metal coverage of the additive mobile ABI and its owner checks.
#![cfg(target_vendor = "apple")]

use std::ffi::{c_char, c_void};
use std::ptr::{null, null_mut};
use std::time::{Duration, Instant};

use engine_ffi::*;
use objc2_quartz_core::CAMetalLayer;

#[track_caller]
fn ok(status: W3DStatus) {
    if status != W3D_STATUS_OK {
        let mut buffer = [0 as c_char; 512];
        // SAFETY: writable output with the declared capacity.
        let count = unsafe { w3d_last_error_message(buffer.as_mut_ptr(), buffer.len()) };
        let message: Vec<_> = buffer[..count.min(buffer.len() - 1)]
            .iter()
            .map(|c| *c as u8)
            .collect();
        panic!("status {status}: {}", String::from_utf8_lossy(&message));
    }
}

fn layer_ptr(layer: &CAMetalLayer) -> *mut c_void {
    (layer as *const CAMetalLayer).cast_mut().cast()
}

fn engine() -> W3DEngine {
    let mut value = 0;
    // SAFETY: default configuration and a writable output.
    ok(unsafe { w3d_engine_create(null(), &mut value) });
    value
}

fn requested_profile() -> W3DRendererProfile {
    W3DRendererProfile {
        size: size_of::<W3DRendererProfile>() as u32,
        version: W3D_MOBILE_STRUCT_VERSION,
        sample_count: 1,
        depth_format: W3D_PROFILE_DEPTH_DEPTH32_FLOAT,
        render_flags: W3D_PROFILE_FRUSTUM_CULLING | W3D_RENDER_FEATURE_DEPTH_PREPASS,
        shadow_map_size: 512,
        shadow_cascades: 1,
        shadow_distance: 20.0,
        shadow_split_lambda: 0.75,
        shadow_cascade_blend: 0.1,
        shadow_depth_bias: 1.0,
        shadow_normal_bias: 1.5,
        ..W3DRendererProfile::default()
    }
}

fn profile_report(engine: W3DEngine) -> W3DRenderDiagnostics {
    let mut report = W3DRenderDiagnostics {
        size: size_of::<W3DRenderDiagnostics>() as u32,
        version: W3D_MOBILE_STRUCT_VERSION,
        ..W3DRenderDiagnostics::default()
    };
    // SAFETY: initialized output header and writable storage.
    ok(unsafe { w3d_engine_render_diagnostics(engine, &mut report) });
    report
}

fn post_header() -> W3DPostDiagnostics {
    W3DPostDiagnostics {
        size: size_of::<W3DPostDiagnostics>() as u32,
        version: W3D_MOBILE_STRUCT_VERSION,
        ..W3DPostDiagnostics::default()
    }
}

fn post_report(engine: W3DEngine) -> W3DPostDiagnostics {
    let mut report = post_header();
    // SAFETY: initialized output header and writable storage.
    ok(unsafe { w3d_engine_post_diagnostics(engine, &mut report) });
    report
}

fn requested_post() -> W3DPostSettings {
    W3DPostSettings {
        size: size_of::<W3DPostSettings>() as u32,
        version: W3D_MOBILE_STRUCT_VERSION,
        flags: W3D_POST_SETTINGS_BLOOM,
        ssao_resolution: W3D_POST_SSAO_HALF,
        bloom_max_levels: 2,
        exposure: 0.5,
        bloom_intensity: 0.8,
        bloom_threshold: 1.0,
        bloom_knee: 0.5,
        bloom_radius: 1.0,
        reserved: 0,
    }
}

fn reject_invalid_post_inputs(owner: W3DEngine, profile: W3DRendererProfile) {
    let post = requested_post();
    let invalid = [
        W3DPostSettings { size: 4, ..post },
        W3DPostSettings { version: 0, ..post },
        W3DPostSettings {
            flags: u32::MAX,
            ..post
        },
        W3DPostSettings {
            reserved: 1,
            ..post
        },
        W3DPostSettings {
            ssao_resolution: 2,
            ..post
        },
        W3DPostSettings {
            bloom_max_levels: 0,
            ..post
        },
        W3DPostSettings {
            bloom_max_levels: 8,
            ..post
        },
        W3DPostSettings { flags: 0, ..post },
        W3DPostSettings {
            exposure: -1.0,
            ..post
        },
        W3DPostSettings {
            exposure: f32::NAN,
            ..post
        },
        W3DPostSettings {
            exposure: f32::INFINITY,
            ..post
        },
        W3DPostSettings {
            bloom_intensity: -1.0,
            ..post
        },
        W3DPostSettings {
            bloom_threshold: f32::INFINITY,
            ..post
        },
        W3DPostSettings {
            bloom_knee: f32::NAN,
            ..post
        },
        W3DPostSettings {
            bloom_radius: 0.24,
            ..post
        },
        W3DPostSettings {
            bloom_radius: 4.01,
            ..post
        },
    ];
    let mut revision = 123;
    for bad in invalid {
        // SAFETY: full input and output storage, including invalid values to be checked.
        assert_eq!(
            unsafe {
                w3d_engine_set_renderer_profile_with_post(owner, &profile, &bad, &mut revision)
            },
            W3D_STATUS_INVALID_ARGUMENT,
            "{bad:?}",
        );
    }
    let mut unaligned = [0u64; 128];
    let ptr = unaligned.as_mut_ptr().cast::<u8>().wrapping_add(1);
    let bad_profile = W3DRendererProfile { size: 4, ..profile };
    // SAFETY: null/invalid versioned pointers are rejected before accessing payloads. The
    // unaligned pointers have live backing storage and test checks before accesses.
    unsafe {
        for (profile_ptr, post_ptr) in [
            (&bad_profile as *const _, &post as *const _),
            (null(), &post),
            (&profile, null()),
            (&profile, ptr.cast()),
        ] {
            assert_eq!(
                w3d_engine_set_renderer_profile_with_post(
                    owner,
                    profile_ptr,
                    post_ptr,
                    &mut revision
                ),
                W3D_STATUS_INVALID_ARGUMENT,
            );
        }
        assert_eq!(
            w3d_engine_set_renderer_profile_with_post(owner, &profile, &post, null_mut()),
            W3D_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(
            w3d_engine_set_renderer_profile_with_post(owner, &profile, &post, ptr.cast()),
            W3D_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(
            w3d_engine_set_renderer_profile_with_post(u64::MAX, &profile, &post, &mut revision),
            W3D_STATUS_INVALID_HANDLE
        );
        assert_eq!(
            w3d_engine_post_diagnostics(owner, null_mut()),
            W3D_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(
            w3d_engine_post_diagnostics(owner, ptr.cast()),
            W3D_STATUS_INVALID_ARGUMENT
        );
        let mut bad = W3DPostDiagnostics {
            flags: u32::MAX,
            ..post_header()
        };
        assert_eq!(
            w3d_engine_post_diagnostics(u64::MAX, &mut bad),
            W3D_STATUS_INVALID_HANDLE
        );
        assert_eq!(bad.flags, u32::MAX);
        bad.version += 1;
        assert_eq!(
            w3d_engine_post_diagnostics(owner, &mut bad),
            W3D_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(bad.flags, u32::MAX);
        bad.size = 4;
        assert_eq!(
            w3d_engine_post_diagnostics(owner, &mut bad),
            W3D_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(bad.flags, u32::MAX);
    }
    assert!(unaligned.iter().all(|word| *word == 0));
    assert_eq!(revision, 123);
    assert_eq!(post_report(owner).profile.flags, 0);
}

fn pacing() -> W3DCadenceStatus {
    let mut report = W3DCadenceStatus {
        size: size_of::<W3DCadenceStatus>() as u32,
        version: W3D_MOBILE_STRUCT_VERSION,
        ..W3DCadenceStatus::default()
    };
    // SAFETY: initialized output header and writable storage.
    ok(unsafe { w3d_host_cadence_status(&mut report) });
    report
}

fn timed(engine: W3DEngine, layer: &CAMetalLayer, view: &W3DViewState) -> W3DTick {
    timed_profile(engine, layer, view, W3D_CADENCE_PROFILE_BALANCED_60)
}

fn timed_profile(
    engine: W3DEngine,
    layer: &CAMetalLayer,
    view: &W3DViewState,
    profile: u32,
) -> W3DTick {
    let period = if profile == W3D_CADENCE_PROFILE_SAVER_30 {
        33_333_333
    } else {
        16_666_667
    };
    let cadence = W3DCadenceTick {
        size: size_of::<W3DCadenceTick>() as u32,
        version: W3D_MOBILE_STRUCT_VERSION,
        profile,
        adaptation: W3D_CADENCE_ADAPTATION_FIXED,
        low_power: 1,
        thermal: W3D_CADENCE_THERMAL_SERIOUS,
        host_sample_ns: w3d_host_now_ns(),
        timestamp_offset_ns: 0,
        target_offset_ns: period as i64,
        period_ns: period,
        reserved: 0,
    };
    let mut out = W3DTick::default();
    // SAFETY: layer alive for the call and valid UI-thread inputs and output.
    ok(unsafe { w3d_engine_tick_timed(engine, layer_ptr(layer), view, &cadence, &mut out) });
    out
}

fn legacy_features(owner: W3DEngine) -> W3DRenderFeatureReport {
    let mut report = W3DRenderFeatureReport::default();
    // SAFETY: writable output on the UI thread.
    ok(unsafe { w3d_engine_effective_render_features(owner, &mut report) });
    report
}

fn presented() -> u64 {
    let mut status = W3DHostStatus::default();
    // SAFETY: writable output on the UI thread.
    ok(unsafe { w3d_host_status(&mut status) });
    status.presented
}

fn check_timed_idle_and_wakes(owner: W3DEngine, layer: &CAMetalLayer, view: &W3DViewState) {
    let other_layer = CAMetalLayer::new();
    let wait_for_idle = || {
        let start = Instant::now();
        loop {
            let tick = timed_profile(owner, layer, view, W3D_CADENCE_PROFILE_ON_DEMAND);
            assert_ne!(tick.surface, 0);
            if !tick.wants_tick {
                assert_eq!(tick.refusal, W3D_REFUSAL_ALREADY_OPEN);
                assert_eq!(pacing().effective_profile, W3D_CADENCE_PROFILE_ON_DEMAND);
                break;
            }
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "timed OnDemand never became idle: {tick:?}"
            );
            std::thread::sleep(Duration::from_millis(4));
        }
    };
    // The previous test phase uses the process's legacy on-demand mode.
    wait_for_idle();
    for profile in [
        W3D_CADENCE_PROFILE_BALANCED_60,
        W3D_CADENCE_PROFILE_SAVER_30,
    ] {
        assert!(timed_profile(owner, layer, view, profile).wants_tick);
        assert_eq!(pacing().effective_profile, profile);
    }

    // The live timed owner takes precedence over a legacy continuous mode.
    ok(w3d_host_set_render_mode(W3D_RENDER_MODE_CONTINUOUS));
    wait_for_idle();
    let idle = pacing();
    let refused = timed_profile(owner, &other_layer, view, W3D_CADENCE_PROFILE_SAVER_30);
    assert_eq!(refused.refusal, W3D_REFUSAL_ALREADY_OPEN);
    assert!(refused.wants_tick);
    assert_eq!(pacing().effective_profile, W3D_CADENCE_PROFILE_ON_DEMAND);
    assert_eq!(pacing().timed_ticks, idle.timed_ticks);

    let check_wake = |change: fn(W3DEngine) -> W3DStatus| {
        let before = presented();
        ok(change(owner));
        let start = Instant::now();
        while presented() == before {
            // This is a host wake. A display link would still be paused.
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "a timed-idle change never presented"
            );
            std::thread::sleep(Duration::from_millis(4));
        }
        wait_for_idle();
        assert_eq!(pacing().cadence_requests, idle.cadence_requests);
    };
    check_wake(|owner| w3d_engine_request_frame(owner));
    check_wake(|owner| {
        let color = [0.13f32, 0.3, 0.8, 1.0];
        // SAFETY: the linear RGBA array lives across this synchronous call.
        unsafe { w3d_scene_set_clear_color(owner, color.as_ptr()) }
    });

    let mut legacy = W3DTick::default();
    // SAFETY: live layer and valid tick structures.
    ok(unsafe { w3d_engine_tick(owner, layer_ptr(layer), view, &mut legacy) });
    assert!(legacy.wants_tick);
    assert_eq!(pacing().flags & W3D_CADENCE_REPORT_EFFECTIVE, 0);
    ok(w3d_host_set_render_mode(W3D_RENDER_MODE_ON_DEMAND));
}

#[test]
fn timed_owner_and_typed_profile_draw_with_a_real_metal_host() {
    assert_eq!(w3d_abi_version(), 1);
    let config = W3DHostConfig {
        settle_ns: 50_000_000,
        render_mode: W3D_RENDER_MODE_ON_DEMAND,
        immediate_size: 0,
    };
    // SAFETY: valid configuration.
    ok(unsafe { w3d_host_configure(&config) });
    ok(w3d_host_app_phase(W3D_APP_PHASE_ACTIVE));
    let owner = engine();
    let foreign = engine();
    let layer = CAMetalLayer::new();
    let foreign_layer = CAMetalLayer::new();
    let small = W3DViewState {
        width_px: 96,
        height_px: 72,
        scale: 1.0,
        in_window: 1,
        hidden: 0,
        reserved: [0; 2],
    };

    let profile = W3DRendererProfile {
        forward_lighting: W3D_PROFILE_LIGHTING_VIEW_CPU,
        ..requested_profile()
    };
    reject_invalid_post_inputs(owner, profile);
    let mut untouched_revision = 123;
    let malformed = W3DRendererProfile { size: 4, ..profile };
    // SAFETY: live input with a deliberately invalid size and initialized output.
    assert_eq!(
        unsafe { w3d_engine_set_renderer_profile(owner, &malformed, &mut untouched_revision) },
        W3D_STATUS_INVALID_ARGUMENT,
    );
    assert_eq!(untouched_revision, 123);
    assert_eq!(profile_report(owner).flags, 0);
    let mut wrong_output = W3DRenderDiagnostics {
        size: size_of::<W3DRenderDiagnostics>() as u32,
        version: W3D_MOBILE_STRUCT_VERSION + 1,
        flags: u32::MAX,
        ..W3DRenderDiagnostics::default()
    };
    // SAFETY: full output allocation with a deliberately unknown version.
    assert_eq!(
        unsafe { w3d_engine_render_diagnostics(owner, &mut wrong_output) },
        W3D_STATUS_INVALID_ARGUMENT,
    );
    assert_eq!(wrong_output.flags, u32::MAX);
    let mut revision = 0;
    // SAFETY: initialized input header and writable output.
    ok(unsafe { w3d_engine_set_renderer_profile(owner, &profile, &mut revision) });
    assert_ne!(revision, 0);
    assert_ne!(profile_report(owner).flags & W3D_PROFILE_REPORT_PENDING, 0);

    let pbr = W3DPbrMaterialDesc {
        size: size_of::<W3DPbrMaterialDesc>() as u32,
        version: W3D_MOBILE_STRUCT_VERSION,
        base_color: [0.75, 0.35, 0.2, 1.0],
        metallic: 0.4,
        roughness: 0.7,
        normal_scale: 1.0,
        occlusion_strength: 1.0,
        ..W3DPbrMaterialDesc::default()
    };
    let pixels: [u8; 16] = [
        255, 255, 255, 255, 255, 255, 255, 0, 255, 255, 255, 0, 255, 255, 255, 255,
    ];
    let tex = W3DTextureDesc {
        pixels: pixels.as_ptr(),
        width: 2,
        height: 2,
        srgb: 1,
        mipmaps: 0,
        reserved: [0; 2],
        filter: W3D_FILTER_NEAREST,
        address_mode: W3D_ADDRESS_MODE_CLAMP_TO_EDGE,
    };
    let mut texture = 0;
    // SAFETY: pixel array and texture descriptor are live and initialized.
    ok(unsafe { w3d_texture_create(owner, &tex, &mut texture) });
    let mask = W3DMaskMaterialDesc {
        size: size_of::<W3DMaskMaterialDesc>() as u32,
        version: W3D_MOBILE_STRUCT_VERSION,
        base_color: [0.3, 0.7, 0.5, 1.0],
        alpha_cutoff: 0.5,
        texture,
        ..W3DMaskMaterialDesc::default()
    };
    let mut untouched_material = 345;
    let forged = W3DMaskMaterialDesc { texture: 1, ..mask };
    // SAFETY: live descriptor and output; the ID in the descriptor is forged.
    assert_eq!(
        unsafe { w3d_material_create_mask(owner, &forged, &mut untouched_material) },
        W3D_STATUS_INVALID_HANDLE,
    );
    let nonfinite = W3DPbrMaterialDesc {
        roughness: f32::NAN,
        ..pbr
    };
    // SAFETY: live descriptor and output.
    assert_eq!(
        unsafe { w3d_material_create_pbr(owner, &nonfinite, &mut untouched_material) },
        W3D_STATUS_INVALID_ARGUMENT,
    );
    assert_eq!(untouched_material, 345);
    let (mut pbr_id, mut mask_id, mut mesh, mut node, mut second) = (0, 0, 0, 0, 0);
    let translation = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.8, 0.0, 0.0, 1.0,
    ];
    // SAFETY: descriptions, transforms, vectors and outputs are live and initialized.
    unsafe {
        ok(w3d_material_create_pbr(owner, &pbr, &mut pbr_id));
        ok(w3d_material_create_mask(owner, &mask, &mut mask_id));
        ok(w3d_mesh_create_primitive(
            owner,
            W3D_PRIMITIVE_CUBOID,
            null(),
            0,
            &mut mesh,
        ));
        ok(w3d_node_create(owner, mesh, pbr_id, null(), &mut node));
        ok(w3d_node_create(
            owner,
            mesh,
            mask_id,
            translation.as_ptr(),
            &mut second,
        ));
        ok(w3d_light_set_directional(
            owner,
            [1.0, -2.0, -1.0].as_ptr(),
            [1.0; 3].as_ptr(),
            2.0,
        ));
    }
    ok(w3d_node_set_casts_shadows(owner, node, 0));
    ok(w3d_node_set_casts_shadows(owner, second, 1));
    assert_eq!(
        w3d_node_set_casts_shadows(owner, second, 2),
        W3D_STATUS_INVALID_ARGUMENT
    );
    assert_eq!(
        w3d_node_set_casts_shadows(foreign, second, 1),
        W3D_STATUS_INVALID_HANDLE
    );

    // Attach with the original ABI, then drive the same owner with timed calls.
    let mut legacy = W3DTick::default();
    // SAFETY: live layer and valid tick input/output.
    ok(unsafe { w3d_engine_tick(owner, layer_ptr(&layer), &small, &mut legacy) });
    let started = Instant::now();
    let (surface, admitted) = loop {
        let tick = timed(owner, &layer, &small);
        let report = profile_report(owner);
        if tick.surface != 0 && report.flags & W3D_PROFILE_REPORT_FRAME != 0 {
            break (tick.surface, report);
        }
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "{tick:?} {report:?}"
        );
        std::thread::sleep(Duration::from_millis(8));
    };
    assert_eq!(
        (admitted.requested_revision, admitted.applied_revision),
        (revision, revision)
    );
    assert_eq!(admitted.frame_stage, W3D_PROFILE_FRAME_ADMITTED);
    assert_eq!(
        (admitted.width, admitted.height, admitted.sample_count),
        (96, 72, 1)
    );
    assert_eq!(admitted.flags & W3D_PROFILE_REPORT_PRESENTATION, 0);
    assert_eq!(admitted.actual_presentation_ns, 0);
    assert_eq!(admitted.shadows[0].state, W3D_PROFILE_SHADOW_RECORDED);
    assert_eq!(admitted.shadows[0].recorded_size, 512);
    assert_eq!(admitted.shadows[0].casters, 1);
    let effective = legacy_features(owner);
    assert_eq!(effective.pending, 0);
    assert_eq!(effective.requested, W3D_RENDER_FEATURE_DEPTH_PREPASS);
    assert_eq!(effective.resolved, effective.requested);
    assert_eq!(
        effective.effective & W3D_RENDER_FEATURE_TILED_LIGHTING,
        W3D_RENDER_FEATURE_TILED_LIGHTING
    );
    assert_eq!(effective.status[2], W3D_FEATURE_STATUS_IMPLIED);

    let mut caps = W3DRendererCapabilities {
        size: size_of::<W3DRendererCapabilities>() as u32,
        version: W3D_MOBILE_STRUCT_VERSION,
        ..W3DRendererCapabilities::default()
    };
    // SAFETY: initialized output header and writable storage.
    ok(unsafe { w3d_engine_renderer_capabilities(owner, &mut caps) });
    assert_eq!(caps.available, 1);
    assert_eq!(caps.device_flags & W3D_PROFILE_DEVICE_GPU_RETIREMENT, 0);

    let paced = pacing();
    assert_eq!(paced.surface, surface);
    assert_ne!(paced.flags & W3D_CADENCE_REPORT_EFFECTIVE, 0);
    assert_eq!(paced.effective_profile, W3D_CADENCE_PROFILE_BALANCED_60);
    assert_eq!(paced.target_fps, 60);
    assert_eq!(paced.low_power, 1);
    assert_eq!(paced.thermal, W3D_CADENCE_THERMAL_SERIOUS);
    assert!(paced.timed_ticks > 0 && paced.admitted > 0);
    assert_eq!(paced.flags & W3D_CADENCE_REPORT_PRESENTATION, 0);
    let denied = timed(foreign, &foreign_layer, &small);
    assert_eq!(denied.refusal, W3D_REFUSAL_ALREADY_OPEN);
    assert_eq!(pacing().timed_ticks, paced.timed_ticks);
    assert_eq!(pacing().surface, surface);

    let strict = W3DRendererProfile {
        budget_flags: W3D_PROFILE_BUDGET_RENDERER_GPU,
        renderer_gpu_bytes: 1,
        ..profile
    };
    let mut refused_revision = 0;
    // SAFETY: initialized input header and writable output.
    ok(unsafe { w3d_engine_set_renderer_profile(owner, &strict, &mut refused_revision) });
    let started = Instant::now();
    let rejected = loop {
        timed(owner, &layer, &small);
        let report = profile_report(owner);
        if report.refusal != W3D_PROFILE_REFUSAL_NONE {
            break report;
        }
        assert!(started.elapsed() < Duration::from_secs(10), "{report:?}");
        std::thread::sleep(Duration::from_millis(8));
    };
    assert_eq!(rejected.requested_revision, refused_revision);
    assert_eq!(rejected.applied_revision, revision);
    assert_eq!(rejected.refusal, W3D_PROFILE_REFUSAL_GPU_RETIREMENT);
    assert_eq!(rejected.flags & W3D_PROFILE_REPORT_FRAME, 0);

    let profile_with_tone = W3DRendererProfile {
        tone_mapping: W3D_PROFILE_TONE_CLAMP,
        ..profile
    };
    let post = requested_post();
    let mut post_revision = 0;
    // SAFETY: the checked profile/post inputs and writable output are alive.
    ok(unsafe {
        w3d_engine_set_renderer_profile_with_post(
            owner,
            &profile_with_tone,
            &post,
            &mut post_revision,
        )
    });
    ok(w3d_scene_set_ambient_occlusion(owner, 0.5, 1.0, 0.02));
    let pending = post_report(owner);
    assert_eq!(pending.flags, W3D_POST_REPORT_REQUESTED);
    assert_eq!(pending.requested_post, post);
    assert_eq!(pending.profile.requested_revision, post_revision);
    assert_eq!(pending.profile.flags & W3D_PROFILE_REPORT_FRAME, 0);
    let await_post_frame = |revision| {
        let started = Instant::now();
        loop {
            timed(owner, &layer, &small);
            let report = post_report(owner);
            if report.profile.flags & W3D_PROFILE_REPORT_FRAME != 0
                && report.profile.applied_revision == revision
            {
                break report;
            }
            assert!(started.elapsed() < Duration::from_secs(10), "{report:?}");
            std::thread::sleep(Duration::from_millis(8));
        }
    };
    let encoded = await_post_frame(post_revision);
    assert_eq!(encoded.profile.frame_stage, W3D_PROFILE_FRAME_ADMITTED);
    assert_eq!(encoded.profile.tone_mapping, W3D_FEATURE_STATUS_ON);
    assert_eq!(encoded.configured_exposure, 0.5);
    assert_eq!(
        encoded.flags,
        W3D_POST_REPORT_REQUESTED | W3D_POST_REPORT_AO | W3D_POST_REPORT_BLOOM
    );
    assert_eq!(
        (encoded.ao_resolution, encoded.ao_raw_extent),
        (W3D_POST_SSAO_HALF, [48, 36])
    );
    assert_eq!(encoded.ao_depth_extent, [96, 72]);
    assert_eq!(encoded.ao_output_extent, [96, 72]);
    assert_eq!(encoded.bloom_levels, 2);
    assert_eq!(encoded.bloom_base_extent, [48, 36]);
    assert_eq!(encoded.profile.flags & W3D_PROFILE_REPORT_PRESENTATION, 0);

    ok(w3d_engine_set_render_features(owner, 0));
    let legacy_override = await_post_frame(post_revision);
    assert_eq!(legacy_override.configured_exposure, 0.5);
    assert_eq!(legacy_override.requested_post, post);
    assert_eq!(legacy_override.bloom_levels, 2);
    assert_eq!(
        legacy_override.profile.configured_render_flags,
        W3D_PROFILE_FRUSTUM_CULLING
    );

    ok(w3d_scene_set_ambient_occlusion(owner, 0.5, 0.0, 0.02));
    let invalidated = post_report(owner);
    assert_eq!(invalidated.profile.requested_revision, post_revision);
    assert_eq!(invalidated.flags, W3D_POST_REPORT_REQUESTED);
    assert_eq!(invalidated.ao_raw_extent, [0, 0]);
    assert_eq!(
        await_post_frame(post_revision).flags,
        W3D_POST_REPORT_REQUESTED | W3D_POST_REPORT_BLOOM
    );

    let mut reset = 0;
    // SAFETY: legacy input header and writable output.
    ok(unsafe { w3d_engine_set_renderer_profile(owner, &profile, &mut reset) });
    let ordinary = await_post_frame(reset);
    assert_eq!(ordinary.flags, 0);
    assert_eq!(ordinary.configured_exposure, 1.0);
    assert_eq!(ordinary.profile.tone_mapping, W3D_FEATURE_STATUS_OFF);

    ok(w3d_engine_set_render_features(
        owner,
        W3D_RENDER_FEATURE_TILED_LIGHTING,
    ));
    let _ = await_post_frame(reset);
    let updated = legacy_features(owner);
    assert_eq!(updated.pending, 0);
    assert_eq!(updated.requested, W3D_RENDER_FEATURE_TILED_LIGHTING);
    assert_eq!(updated.resolved, updated.requested);
    assert_eq!(updated.status[2], W3D_FEATURE_STATUS_ON);

    check_timed_idle_and_wakes(owner, &layer, &small);

    ok(w3d_surface_detach(surface));
    let started = Instant::now();
    loop {
        let mut destroyed = W3D_DESTROY_REFUSED;
        let mut tick = W3DTick::default();
        // SAFETY: null layer, valid view and outputs.
        unsafe {
            ok(w3d_engine_tick(owner, null_mut(), &small, &mut tick));
            ok(w3d_surface_destroy(surface, &mut destroyed));
        }
        if destroyed == W3D_DESTROY_RETIRED {
            break;
        }
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "surface never retired"
        );
        std::thread::sleep(Duration::from_millis(8));
    }
    ok(w3d_engine_destroy(owner));
    let mut stale_report = post_header();
    // SAFETY: initialized header and writable storage, using the retired engine ID.
    assert_eq!(
        unsafe { w3d_engine_post_diagnostics(owner, &mut stale_report) },
        W3D_STATUS_INVALID_HANDLE
    );
    assert_eq!(stale_report, post_header());
    ok(w3d_engine_destroy(foreign));
}
