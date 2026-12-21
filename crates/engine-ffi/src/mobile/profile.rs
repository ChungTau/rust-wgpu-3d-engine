//! Renderer requests, device facts and revision-matched Apple scene diagnostics.

use engine_render::wgpu::{Features, TextureFormat};
use engine_render::{
    Bloom, BudgetLimit, ForwardLightingFallback, ForwardLightingMode, ForwardLightingReport,
    LightingSettings, PostProcessQuality, ProfileError, ProfileFrameStage, ProfilePostSettings,
    RenderDiagnostics, RenderFeatures, RenderPolicy, RenderSettings, RendererCapabilities,
    RendererProfile, ResourceBudget, ShadowDrawReport, ShadowDrawState, ShadowSettings,
    SsaoResolution, StreamingSettings, ToneMapping,
};

use super::flags;
use crate::guard::{Outcome, guard, invalid, ui_thread};
use crate::read::{mobile_header, mobile_value, out_ptr, write};
use crate::registry::with_engine;
use crate::scene::engine_handle;
use crate::types::*;

const RENDER_FLAGS: u32 = W3D_RENDER_FEATURE_DEPTH_PREPASS
    | W3D_RENDER_FEATURE_OCCLUSION_CULLING
    | W3D_RENDER_FEATURE_TILED_LIGHTING
    | W3D_RENDER_FEATURE_ORDER_INDEPENDENT_TRANSPARENCY
    | W3D_PROFILE_FRUSTUM_CULLING;

const BUDGET_FLAGS: u32 = W3D_PROFILE_BUDGET_SCENE_CPU
    | W3D_PROFILE_BUDGET_ORDINARY_UPLOAD
    | W3D_PROFILE_BUDGET_STREAM_UPLOAD
    | W3D_PROFILE_BUDGET_RENDERER_GPU
    | W3D_PROFILE_BUDGET_MATERIAL_PIPELINES
    | W3D_PROFILE_BUDGET_IDLE_UPLOAD
    | W3D_PROFILE_BUDGET_PRESSURE_STREAM;

const STREAMING_FLAGS: u32 = W3D_PROFILE_STREAM_UPLOAD_BUDGET | W3D_PROFILE_STREAM_DEFERRED_LIMIT;

fn optional_limit(flags: u32, bit: u32, value: u64, what: &str) -> Outcome<Option<u64>> {
    if flags & bit != 0 {
        Ok(Some(value))
    } else if value == 0 {
        Ok(None)
    } else {
        Err(invalid(format!("`{what}` requires its presence bit")))
    }
}

fn depth_from_c(code: u32) -> Outcome<Option<TextureFormat>> {
    Ok(match code {
        W3D_PROFILE_DEPTH_NONE => None,
        W3D_PROFILE_DEPTH_DEPTH32_FLOAT => Some(TextureFormat::Depth32Float),
        W3D_PROFILE_DEPTH_DEPTH24_PLUS => Some(TextureFormat::Depth24Plus),
        W3D_PROFILE_DEPTH_DEPTH24_PLUS_STENCIL8 => Some(TextureFormat::Depth24PlusStencil8),
        W3D_PROFILE_DEPTH_DEPTH32_FLOAT_STENCIL8 => Some(TextureFormat::Depth32FloatStencil8),
        W3D_PROFILE_DEPTH_DEPTH16_UNORM => Some(TextureFormat::Depth16Unorm),
        _ => return Err(invalid("unknown profile depth format")),
    })
}

fn depth_code(format: Option<TextureFormat>) -> u32 {
    match format {
        None => W3D_PROFILE_DEPTH_NONE,
        Some(TextureFormat::Depth32Float) => W3D_PROFILE_DEPTH_DEPTH32_FLOAT,
        Some(TextureFormat::Depth24Plus) => W3D_PROFILE_DEPTH_DEPTH24_PLUS,
        Some(TextureFormat::Depth24PlusStencil8) => W3D_PROFILE_DEPTH_DEPTH24_PLUS_STENCIL8,
        Some(TextureFormat::Depth32FloatStencil8) => W3D_PROFILE_DEPTH_DEPTH32_FLOAT_STENCIL8,
        Some(TextureFormat::Depth16Unorm) => W3D_PROFILE_DEPTH_DEPTH16_UNORM,
        _ => W3D_MOBILE_UNKNOWN,
    }
}

fn tone_from_c(code: u32) -> Outcome<ToneMapping> {
    match code {
        W3D_PROFILE_TONE_NONE => Ok(ToneMapping::None),
        W3D_PROFILE_TONE_CLAMP => Ok(ToneMapping::Clamp),
        W3D_PROFILE_TONE_REINHARD => Ok(ToneMapping::Reinhard),
        W3D_PROFILE_TONE_ACES => Ok(ToneMapping::Aces),
        W3D_PROFILE_TONE_NEUTRAL => Ok(ToneMapping::Neutral),
        _ => Err(invalid("unknown profile tone mapping")),
    }
}

fn tone_code(tone: ToneMapping) -> u32 {
    match tone {
        ToneMapping::None => W3D_PROFILE_TONE_NONE,
        ToneMapping::Clamp => W3D_PROFILE_TONE_CLAMP,
        ToneMapping::Reinhard => W3D_PROFILE_TONE_REINHARD,
        ToneMapping::Aces => W3D_PROFILE_TONE_ACES,
        ToneMapping::Neutral => W3D_PROFILE_TONE_NEUTRAL,
    }
}

fn lighting_from_c(code: u32) -> Outcome<ForwardLightingMode> {
    match code {
        W3D_PROFILE_LIGHTING_WORLD_GRID => Ok(ForwardLightingMode::WorldGrid),
        W3D_PROFILE_LIGHTING_VIEW_CPU => Ok(ForwardLightingMode::ViewCpu),
        W3D_PROFILE_LIGHTING_VIEW_GPU => Ok(ForwardLightingMode::ViewGpu),
        W3D_PROFILE_LIGHTING_EXHAUSTIVE => Ok(ForwardLightingMode::Exhaustive),
        _ => Err(invalid("unknown forward lighting mode")),
    }
}

fn lighting_code(mode: ForwardLightingMode) -> u32 {
    match mode {
        ForwardLightingMode::WorldGrid => W3D_PROFILE_LIGHTING_WORLD_GRID,
        ForwardLightingMode::ViewCpu => W3D_PROFILE_LIGHTING_VIEW_CPU,
        ForwardLightingMode::ViewGpu => W3D_PROFILE_LIGHTING_VIEW_GPU,
        ForwardLightingMode::Exhaustive => W3D_PROFILE_LIGHTING_EXHAUSTIVE,
        _ => W3D_MOBILE_UNKNOWN,
    }
}

fn profile_from_c(input: W3DRendererProfile) -> Outcome<RendererProfile> {
    if input.reserved != 0 {
        return Err(invalid("profile reserved field must be zero"));
    }
    flags(input.render_flags, RENDER_FLAGS, "render_flags")?;
    flags(input.budget_flags, BUDGET_FLAGS, "budget_flags")?;
    flags(input.streaming_flags, STREAMING_FLAGS, "streaming_flags")?;
    if !matches!(input.sample_count, 1 | 2 | 4 | 8 | 16) {
        return Err(invalid("sample_count must be 1, 2, 4, 8 or 16"));
    }
    if [input.shadow_map_size, input.local_shadow_map_size]
        .into_iter()
        .any(|size| size != 0 && !(16..=8192).contains(&size))
    {
        return Err(invalid("shadow map size must be 0 or in 16..=8192"));
    }

    let render = |bit| input.render_flags & bit != 0;
    let budget = |bit, bytes, name| optional_limit(input.budget_flags, bit, bytes, name);
    let stream = |bit, bytes, name| optional_limit(input.streaming_flags, bit, bytes, name);
    let profile = RendererProfile {
        policy: RenderPolicy {
            settings: RenderSettings {
                sample_count: input.sample_count,
                depth_format: depth_from_c(input.depth_format)?,
                frustum_culling: render(W3D_PROFILE_FRUSTUM_CULLING),
                tone_mapping: tone_from_c(input.tone_mapping)?,
                shadow_map_size: input.shadow_map_size,
                local_shadow_map_size: input.local_shadow_map_size,
                depth_prepass: render(W3D_RENDER_FEATURE_DEPTH_PREPASS),
                occlusion_culling: render(W3D_RENDER_FEATURE_OCCLUSION_CULLING),
                tiled_lighting: render(W3D_RENDER_FEATURE_TILED_LIGHTING),
                order_independent_transparency: render(
                    W3D_RENDER_FEATURE_ORDER_INDEPENDENT_TRANSPARENCY,
                ),
            },
            lighting: LightingSettings {
                forward: lighting_from_c(input.forward_lighting)?,
            },
            shadows: ShadowSettings {
                distance: input.shadow_distance,
                cascades: input.shadow_cascades,
                split_lambda: input.shadow_split_lambda,
                cascade_blend: input.shadow_cascade_blend,
                depth_bias: input.shadow_depth_bias,
                normal_bias: input.shadow_normal_bias,
            },
        },
        budget: ResourceBudget {
            scene_cpu_bytes: budget(
                W3D_PROFILE_BUDGET_SCENE_CPU,
                input.scene_cpu_bytes,
                "scene_cpu_bytes",
            )?,
            ordinary_upload_bytes_per_frame: budget(
                W3D_PROFILE_BUDGET_ORDINARY_UPLOAD,
                input.ordinary_upload_bytes_per_frame,
                "ordinary_upload_bytes_per_frame",
            )?,
            stream_upload_bytes_per_frame: budget(
                W3D_PROFILE_BUDGET_STREAM_UPLOAD,
                input.stream_upload_bytes_per_frame,
                "stream_upload_bytes_per_frame",
            )?,
            renderer_gpu_bytes: budget(
                W3D_PROFILE_BUDGET_RENDERER_GPU,
                input.renderer_gpu_bytes,
                "renderer_gpu_bytes",
            )?,
            material_pipelines: budget(
                W3D_PROFILE_BUDGET_MATERIAL_PIPELINES,
                input.material_pipelines,
                "material_pipelines",
            )?
            .map(usize::try_from)
            .transpose()
            .map_err(|_| invalid("material_pipelines exceeds host range"))?,
            idle_upload_bytes: budget(
                W3D_PROFILE_BUDGET_IDLE_UPLOAD,
                input.idle_upload_bytes,
                "idle_upload_bytes",
            )?,
            pressure_stream_gpu_bytes: budget(
                W3D_PROFILE_BUDGET_PRESSURE_STREAM,
                input.pressure_stream_gpu_bytes,
                "pressure_stream_gpu_bytes",
            )?,
        },
        post: None,
        streaming: StreamingSettings {
            upload_budget: stream(
                W3D_PROFILE_STREAM_UPLOAD_BUDGET,
                input.upload_budget,
                "upload_budget",
            )?,
            deferred_limit: stream(
                W3D_PROFILE_STREAM_DEFERRED_LIMIT,
                input.deferred_limit,
                "deferred_limit",
            )?,
        },
    };
    profile
        .validate()
        .map_err(|error| invalid(error.to_string()))?;
    Ok(profile)
}

fn render_flags(render: &RenderSettings) -> u32 {
    RenderFeatures::of(render).bits()
        | if render.frustum_culling {
            W3D_PROFILE_FRUSTUM_CULLING
        } else {
            0
        }
}

fn profile_to_c(profile: RendererProfile) -> W3DRendererProfile {
    let policy = profile.policy;
    let settings = policy.settings;
    let shadows = policy.shadows;
    let mut budget_flags = 0;
    let mut streaming_flags = 0;
    let mut budget = |bit, value: Option<u64>| {
        if value.is_some() {
            budget_flags |= bit;
        }
        value.unwrap_or_default()
    };
    let mut streaming = |bit, value: Option<u64>| {
        if value.is_some() {
            streaming_flags |= bit;
        }
        value.unwrap_or_default()
    };
    W3DRendererProfile {
        size: size_of::<W3DRendererProfile>() as u32,
        version: W3D_MOBILE_STRUCT_VERSION,
        sample_count: settings.sample_count,
        depth_format: depth_code(settings.depth_format),
        render_flags: render_flags(&settings),
        tone_mapping: tone_code(settings.tone_mapping),
        forward_lighting: lighting_code(policy.lighting.forward),
        shadow_map_size: settings.shadow_map_size,
        local_shadow_map_size: settings.local_shadow_map_size,
        shadow_cascades: shadows.cascades,
        shadow_distance: shadows.distance,
        shadow_split_lambda: shadows.split_lambda,
        shadow_cascade_blend: shadows.cascade_blend,
        shadow_depth_bias: shadows.depth_bias,
        shadow_normal_bias: shadows.normal_bias,
        scene_cpu_bytes: budget(W3D_PROFILE_BUDGET_SCENE_CPU, profile.budget.scene_cpu_bytes),
        ordinary_upload_bytes_per_frame: budget(
            W3D_PROFILE_BUDGET_ORDINARY_UPLOAD,
            profile.budget.ordinary_upload_bytes_per_frame,
        ),
        stream_upload_bytes_per_frame: budget(
            W3D_PROFILE_BUDGET_STREAM_UPLOAD,
            profile.budget.stream_upload_bytes_per_frame,
        ),
        renderer_gpu_bytes: budget(
            W3D_PROFILE_BUDGET_RENDERER_GPU,
            profile.budget.renderer_gpu_bytes,
        ),
        material_pipelines: budget(
            W3D_PROFILE_BUDGET_MATERIAL_PIPELINES,
            profile.budget.material_pipelines.map(|value| value as u64),
        ),
        idle_upload_bytes: budget(
            W3D_PROFILE_BUDGET_IDLE_UPLOAD,
            profile.budget.idle_upload_bytes,
        ),
        pressure_stream_gpu_bytes: budget(
            W3D_PROFILE_BUDGET_PRESSURE_STREAM,
            profile.budget.pressure_stream_gpu_bytes,
        ),
        upload_budget: streaming(
            W3D_PROFILE_STREAM_UPLOAD_BUDGET,
            profile.streaming.upload_budget,
        ),
        deferred_limit: streaming(
            W3D_PROFILE_STREAM_DEFERRED_LIMIT,
            profile.streaming.deferred_limit,
        ),
        budget_flags,
        streaming_flags,
        reserved: 0,
    }
}

fn caps_to_c(caps: Option<RendererCapabilities>) -> W3DRendererCapabilities {
    let mut output = W3DRendererCapabilities {
        size: size_of::<W3DRendererCapabilities>() as u32,
        version: W3D_MOBILE_STRUCT_VERSION,
        ..W3DRendererCapabilities::default()
    };
    if let Some(caps) = caps {
        output.available = 1;
        output.max_texture_dimension_2d = caps.max_texture_dimension_2d;
        output.max_storage_buffer_binding_size = caps.max_storage_buffer_binding_size;
        if caps.device_features.contains(Features::TIMESTAMP_QUERY) {
            output.device_flags |= W3D_PROFILE_DEVICE_TIMESTAMPS;
        }
        if caps.device_features.contains(Features::PASSTHROUGH_SHADERS) {
            output.device_flags |= W3D_PROFILE_DEVICE_PASSTHROUGH_SHADERS;
        }
        if caps.ordinary_gpu_retirement {
            output.device_flags |= W3D_PROFILE_DEVICE_GPU_RETIREMENT;
        }
    }
    output
}

fn refusal_code(refusal: Option<ProfileError>) -> u32 {
    match refusal {
        None => W3D_PROFILE_REFUSAL_NONE,
        Some(ProfileError::InvalidRenderSettings | ProfileError::InvalidPostSettings) => {
            W3D_PROFILE_REFUSAL_SETTINGS
        }
        Some(ProfileError::InvalidShadows) => W3D_PROFILE_REFUSAL_SHADOWS,
        Some(ProfileError::UnprovenGpuRetirement) => W3D_PROFILE_REFUSAL_GPU_RETIREMENT,
        Some(ProfileError::DeferredLimitUnavailable) => W3D_PROFILE_REFUSAL_DEFERRED_LIMIT,
        Some(ProfileError::ZeroUploadAllowance) => W3D_PROFILE_REFUSAL_UPLOAD_ALLOWANCE,
        Some(ProfileError::RevisionExhausted) => W3D_PROFILE_REFUSAL_REVISION_EXHAUSTED,
        _ => W3D_MOBILE_UNKNOWN,
    }
}

fn budget_code(limit: BudgetLimit) -> u32 {
    match limit {
        BudgetLimit::SceneCpu => W3D_PROFILE_LIMIT_SCENE_CPU,
        BudgetLimit::OrdinaryUpload => W3D_PROFILE_LIMIT_ORDINARY_UPLOAD,
        BudgetLimit::RendererGpu => W3D_PROFILE_LIMIT_RENDERER_GPU,
        BudgetLimit::MaterialPipelines => W3D_PROFILE_LIMIT_MATERIAL_PIPELINES,
        BudgetLimit::Unsupported => W3D_PROFILE_LIMIT_UNSUPPORTED,
        _ => W3D_MOBILE_UNKNOWN,
    }
}

fn shadow_to_c(shadow: ShadowDrawReport) -> W3DProfileShadowReport {
    W3DProfileShadowReport {
        requested_size: shadow.requested_size,
        recorded_size: shadow.recorded_size.unwrap_or_default(),
        casters: shadow.drawn_casters,
        draw_calls: shadow.draw_calls,
        state: match shadow.state {
            ShadowDrawState::Disabled => W3D_PROFILE_SHADOW_DISABLED,
            ShadowDrawState::Recorded => W3D_PROFILE_SHADOW_RECORDED,
            ShadowDrawState::NoDrawEvidence => W3D_PROFILE_SHADOW_NO_DRAW_EVIDENCE,
        },
        reserved: 0,
    }
}

fn lighting_to_c(lighting: ForwardLightingReport) -> W3DProfileLightingReport {
    use ForwardLightingFallback as Fallback;
    W3DProfileLightingReport {
        requested: lighting_code(lighting.requested),
        effective: lighting_code(lighting.effective),
        fallback: match lighting.fallback {
            None => W3D_PROFILE_LIGHTING_FALLBACK_NONE,
            Some(Fallback::SharedShaderInterface) => W3D_PROFILE_LIGHTING_FALLBACK_SHARED_INTERFACE,
            Some(Fallback::UnsupportedProjection) => W3D_PROFILE_LIGHTING_FALLBACK_PROJECTION,
            Some(Fallback::GridLimit) => W3D_PROFILE_LIGHTING_FALLBACK_GRID_LIMIT,
            Some(Fallback::ComputeUnsupported) => W3D_PROFILE_LIGHTING_FALLBACK_COMPUTE_SUPPORT,
            Some(Fallback::ComputeCreation) => W3D_PROFILE_LIGHTING_FALLBACK_COMPUTE_CREATION,
            Some(Fallback::MaskCreation) => W3D_PROFILE_LIGHTING_FALLBACK_MASK_CREATION,
            Some(Fallback::NoLocalLights) => W3D_PROFILE_LIGHTING_FALLBACK_NO_LOCAL_LIGHTS,
            Some(Fallback::WorldGridInapplicable) => W3D_PROFILE_LIGHTING_FALLBACK_WORLD_GRID,
            _ => W3D_MOBILE_UNKNOWN,
        },
        input_lights: lighting.input_lights,
        selected_lights: lighting.selected_lights,
        excluded_by_cap: lighting.excluded_by_cap,
        frustum_culled: lighting.frustum_culled,
        view_cells: lighting.view_cells,
        view_memberships: lighting.view_memberships,
        view_dispatches: lighting.view_dispatches,
        view_bounds_rebuilt: u32::from(lighting.view_bounds_rebuilt),
        view_mask_bytes: lighting.view_mask_bytes,
        view_upload_bytes: lighting.view_upload_bytes,
        reserved: 0,
    }
}

fn report_to_c(report: Option<RenderDiagnostics>) -> W3DRenderDiagnostics {
    let mut output = W3DRenderDiagnostics {
        size: size_of::<W3DRenderDiagnostics>() as u32,
        version: W3D_MOBILE_STRUCT_VERSION,
        ..W3DRenderDiagnostics::default()
    };
    let Some(report) = report else {
        return output;
    };
    output.flags = W3D_PROFILE_REPORT_AVAILABLE;
    if report.is_pending() {
        output.flags |= W3D_PROFILE_REPORT_PENDING;
    }
    output.requested_revision = report.requested_revision;
    output.applied_revision = report.applied_revision.unwrap_or_default();
    output.requested = profile_to_c(report.requested);
    output.refusal = refusal_code(report.refusal);
    if let Some(violation) = report.budget_violation {
        output.flags |= W3D_PROFILE_REPORT_BUDGET_VIOLATION;
        output.budget_limit = budget_code(violation.limit);
        if let Some(cap) = violation.cap {
            output.flags |= W3D_PROFILE_REPORT_BUDGET_CAP;
            output.budget_cap = cap;
        }
        if let Some(required) = violation.required {
            output.flags |= W3D_PROFILE_REPORT_BUDGET_REQUIRED;
            output.budget_required = required;
        }
    }
    if let Some(frame) = report.frame {
        output.flags |= W3D_PROFILE_REPORT_FRAME;
        output.frame_stage = match frame.stage {
            ProfileFrameStage::Encoded => W3D_PROFILE_FRAME_ENCODED,
            ProfileFrameStage::Admitted => W3D_PROFILE_FRAME_ADMITTED,
            ProfileFrameStage::Submitted => W3D_PROFILE_FRAME_SUBMITTED,
            _ => W3D_MOBILE_UNKNOWN,
        };
        [output.width, output.height] = frame.extent;
        output.scene_revision = frame.scene_revision;
        output.device_generation = frame.device_generation;
        output.sample_count = frame.sample_count;
        output.configured_sample_count = frame.configured.sample_count;
        output.configured_depth_format = depth_code(frame.configured.depth_format);
        output.configured_render_flags = render_flags(&frame.configured);
        output.configured_tone_mapping = tone_code(frame.configured.tone_mapping);
        output.shadows = frame.shadows.map(shadow_to_c);
        if frame.streaming_attached {
            output.flags |= W3D_PROFILE_REPORT_STREAM_ATTACHED;
        }
        if let Some(timestamp) = frame.actual_presentation_ns {
            output.flags |= W3D_PROFILE_REPORT_PRESENTATION;
            output.actual_presentation_ns = timestamp;
        }
        if let Some(features) = frame.features {
            output.flags |= W3D_PROFILE_REPORT_FEATURES;
            output.resolved_features = features.requested().bits();
            output.effective_features = features.effective().bits();
            output.feature_status = [
                RenderFeatures::DEPTH_PREPASS,
                RenderFeatures::OCCLUSION_CULLING,
                RenderFeatures::TILED_LIGHTING,
                RenderFeatures::ORDER_INDEPENDENT_TRANSPARENCY,
            ]
            .map(|feature| features.status(feature) as u32);
            output.ambient_occlusion = features.ambient_occlusion as u32;
            output.bloom = features.bloom as u32;
            output.tone_mapping = features.tone_mapping as u32;
        }
        if let Some(lighting) = frame.lighting {
            output.flags |= W3D_PROFILE_REPORT_LIGHTING;
            output.lighting = lighting_to_c(lighting);
        }
    }
    output
}

fn queue_profile(engine: W3DEngine, decoded: RendererProfile) -> Outcome<u64> {
    with_engine(engine, |engine| {
        let revision = engine.client.set_renderer_profile(decoded)?;
        // Keep legacy setters based on the last request this painter can install.
        // A host-refused profile still gets its async revision.
        if decoded.validate_apple(engine.retention).is_ok() {
            engine.render = decoded.policy.settings;
        }
        engine.changed();
        Ok(revision)
    })
}

fn post_from_c(input: W3DPostSettings) -> Outcome<ProfilePostSettings> {
    flags(input.flags, W3D_POST_SETTINGS_BLOOM, "post flags")?;
    if input.reserved != 0 {
        return Err(invalid("post reserved field must be zero"));
    }
    let ambient_occlusion = match input.ssao_resolution {
        W3D_POST_SSAO_FULL => SsaoResolution::Full,
        W3D_POST_SSAO_HALF => SsaoResolution::Half,
        _ => return Err(invalid("invalid SSAO resolution")),
    };
    let bloom = if input.flags & W3D_POST_SETTINGS_BLOOM != 0 {
        Some(Bloom {
            intensity: input.bloom_intensity,
            threshold: input.bloom_threshold,
            knee: input.bloom_knee,
            radius: input.bloom_radius,
        })
    } else {
        if [
            input.bloom_intensity,
            input.bloom_threshold,
            input.bloom_knee,
            input.bloom_radius,
        ]
        .into_iter()
        .any(|value| value != 0.0)
        {
            return Err(invalid("absent bloom fields must be zero"));
        }
        None
    };
    let post = ProfilePostSettings {
        quality: PostProcessQuality {
            ambient_occlusion,
            bloom_max_levels: input.bloom_max_levels,
        },
        bloom,
        exposure: input.exposure,
    };
    Ok(post)
}

fn ssao_code(value: SsaoResolution) -> u32 {
    match value {
        SsaoResolution::Full => W3D_POST_SSAO_FULL,
        SsaoResolution::Half => W3D_POST_SSAO_HALF,
    }
}

fn post_settings_to_c(post: ProfilePostSettings) -> W3DPostSettings {
    let mut output = W3DPostSettings {
        size: size_of::<W3DPostSettings>() as u32,
        version: W3D_MOBILE_STRUCT_VERSION,
        ssao_resolution: ssao_code(post.quality.ambient_occlusion),
        bloom_max_levels: post.quality.bloom_max_levels,
        exposure: post.exposure,
        ..W3DPostSettings::default()
    };
    if let Some(bloom) = post.bloom {
        output.flags = W3D_POST_SETTINGS_BLOOM;
        output.bloom_intensity = bloom.intensity;
        output.bloom_threshold = bloom.threshold;
        output.bloom_knee = bloom.knee;
        output.bloom_radius = bloom.radius;
    }
    output
}

fn post_report_to_c(report: Option<RenderDiagnostics>) -> W3DPostDiagnostics {
    let mut output = W3DPostDiagnostics {
        size: size_of::<W3DPostDiagnostics>() as u32,
        version: W3D_MOBILE_STRUCT_VERSION,
        profile: report_to_c(report),
        ..W3DPostDiagnostics::default()
    };
    if let Some(report) = report {
        if let Some(post) = report.requested.post {
            output.flags |= W3D_POST_REPORT_REQUESTED;
            output.requested_post = post_settings_to_c(post);
        }
        if let Some(frame) = report.frame {
            output.configured_exposure = frame.configured_exposure;
            if let Some(work) = frame.post_work.ambient_occlusion {
                output.flags |= W3D_POST_REPORT_AO;
                output.ao_resolution = ssao_code(work.resolution);
                output.ao_depth_extent = work.depth_extent;
                output.ao_raw_extent = work.raw_extent;
                output.ao_output_extent = work.output_extent;
            }
            if let Some(work) = frame.post_work.bloom {
                output.flags |= W3D_POST_REPORT_BLOOM;
                output.bloom_base_extent = work.base_extent;
                output.bloom_levels = work.levels;
            }
        }
    }
    output
}

/// Queues a validated profile and returns the revision assigned by the scene client.
///
/// # Safety
///
/// `profile` meets the versioned input contract and `out_revision` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_engine_set_renderer_profile(
    engine: W3DEngine,
    profile: *const W3DRendererProfile,
    out_revision: *mut u64,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        out_ptr(out_revision, "out_revision")?;
        ui_thread()?;
        // SAFETY: the input header is checked before decoding any more fields.
        let decoded = profile_from_c(unsafe { mobile_value(profile, "profile") }?)?;
        let revision = queue_profile(engine, decoded)?;
        // SAFETY: non-null, writable by contract.
        unsafe { write(out_revision, revision) };
        Ok(())
    })
}

/// Queues one profile with explicit post settings and returns its revision.
///
/// # Safety
///
/// Both inputs meet their versioned pointer contracts. The output is naturally aligned
/// and writable for one u64, or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_engine_set_renderer_profile_with_post(
    engine: W3DEngine,
    profile: *const W3DRendererProfile,
    post: *const W3DPostSettings,
    out_revision: *mut u64,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        out_ptr(out_revision, "out_revision")?;
        if !out_revision.is_aligned() {
            return Err(invalid("`out_revision` is not naturally aligned"));
        }
        ui_thread()?;
        // SAFETY: the versioned helpers validate both headers before reading their payloads.
        let mut decoded = profile_from_c(unsafe { mobile_value(profile, "profile") }?)?;
        let post = post_from_c(unsafe { mobile_value(post, "post") }?)?;
        decoded.post = Some(post);
        // The client checks the full decoded profile and queue capacity before assigning a revision.
        let revision = queue_profile(engine, decoded)?;
        // SAFETY: validated output pointer and writable by contract.
        unsafe { write(out_revision, revision) };
        Ok(())
    })
}

/// Reads one versioned post-processing snapshot, including the matching renderer profile.
///
/// # Safety
///
/// `out` meets the versioned output contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_engine_post_diagnostics(
    engine: W3DEngine,
    out: *mut W3DPostDiagnostics,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        // SAFETY: only the initialized header is read.
        unsafe { mobile_header(out, "out")? };
        ui_thread()?;
        let report = with_engine(engine, |engine| Ok(engine.client.render_diagnostics()))?;
        // SAFETY: size checked and writable by contract.
        unsafe { write(out, post_report_to_c(report)) };
        Ok(())
    })
}

/// Reads available device facts from the scene client.
///
/// # Safety
///
/// `out_caps` meets the versioned output contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_engine_renderer_capabilities(
    engine: W3DEngine,
    out_caps: *mut W3DRendererCapabilities,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        // SAFETY: only the initialized header is read.
        unsafe { mobile_header(out_caps, "out_caps")? };
        ui_thread()?;
        let caps = with_engine(engine, |engine| Ok(engine.client.renderer_capabilities()))?;
        // SAFETY: size checked and writable by contract.
        unsafe { write(out_caps, caps_to_c(caps)) };
        Ok(())
    })
}

/// Reads the latest request and its revision-matched, positively observed frame.
///
/// # Safety
///
/// `out_report` meets the versioned output contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_engine_render_diagnostics(
    engine: W3DEngine,
    out_report: *mut W3DRenderDiagnostics,
) -> W3DStatus {
    guard(|| {
        engine_handle(engine)?;
        // SAFETY: only the initialized header is read.
        unsafe { mobile_header(out_report, "out_report")? };
        ui_thread()?;
        let report = with_engine(engine, |engine| Ok(engine.client.render_diagnostics()))?;
        // SAFETY: size checked and writable by contract.
        unsafe { write(out_report, report_to_c(report)) };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_round_trips_every_accepted_field_and_zero_caps() {
        let mut original = RendererProfile::default();
        original.policy.settings.depth_format = Some(TextureFormat::Depth24PlusStencil8);
        original.policy.settings.shadow_map_size = 512;
        original.policy.settings.local_shadow_map_size = 128;
        original.policy.settings.tone_mapping = ToneMapping::Neutral;
        original.policy.settings.tiled_lighting = true;
        original.policy.settings.occlusion_culling = true;
        original.policy.lighting.forward = ForwardLightingMode::ViewCpu;
        original.policy.shadows.cascades = 2;
        original.budget.scene_cpu_bytes = Some(96 << 20);
        original.budget.ordinary_upload_bytes_per_frame = Some(0);
        original.budget.stream_upload_bytes_per_frame = Some(1 << 20);
        original.budget.renderer_gpu_bytes = Some(0);
        original.budget.material_pipelines = Some(42);
        original.budget.idle_upload_bytes = Some(0);
        original.budget.pressure_stream_gpu_bytes = Some(1 << 20);
        original.streaming.upload_budget = Some(1 << 20);
        original.streaming.deferred_limit = Some(0);
        let encoded = profile_to_c(original);
        assert_eq!(encoded.budget_flags, BUDGET_FLAGS);
        assert_eq!(encoded.streaming_flags, STREAMING_FLAGS);
        assert_eq!(profile_from_c(encoded).unwrap(), original);
    }

    #[test]
    fn malformed_profiles_fail_before_enqueue() {
        let valid = profile_to_c(RendererProfile::default());
        for invalid_value in [
            W3DRendererProfile {
                reserved: 1,
                ..valid
            },
            W3DRendererProfile {
                shadow_split_lambda: f32::NAN,
                ..valid
            },
            W3DRendererProfile {
                shadow_distance: 0.0,
                ..valid
            },
            W3DRendererProfile {
                sample_count: 3,
                ..valid
            },
            W3DRendererProfile {
                depth_format: W3D_MOBILE_UNKNOWN,
                ..valid
            },
            W3DRendererProfile {
                render_flags: 1 << 31,
                ..valid
            },
            W3DRendererProfile {
                budget_flags: 1 << 30,
                ..valid
            },
            W3DRendererProfile {
                streaming_flags: 1 << 20,
                ..valid
            },
            W3DRendererProfile {
                scene_cpu_bytes: 42,
                ..valid
            },
            W3DRendererProfile {
                streaming_flags: W3D_PROFILE_STREAM_UPLOAD_BUDGET,
                ..valid
            },
            W3DRendererProfile {
                shadow_map_size: 8193,
                ..valid
            },
        ] {
            assert_eq!(
                profile_from_c(invalid_value).unwrap_err().status,
                W3D_STATUS_INVALID_ARGUMENT
            );
        }
    }

    #[test]
    fn short_or_misaligned_input_is_rejected_before_reading_the_structure() {
        #[repr(C, align(8))]
        struct SizeOnly(u32);
        let short = SizeOnly(size_of::<u32>() as u32);
        let pointer = (&raw const short).cast::<W3DRendererProfile>();
        // SAFETY: only the readable first field may be read when it declares a short size.
        assert_eq!(
            unsafe { mobile_value(pointer, "profile") }
                .unwrap_err()
                .status,
            W3D_STATUS_INVALID_ARGUMENT
        );

        let valid = profile_to_c(RendererProfile::default());
        let mut wrong_version = valid;
        wrong_version.version = W3D_MOBILE_STRUCT_VERSION + 1;
        // SAFETY: full initialized input with a deliberately unknown version.
        assert_eq!(
            unsafe { mobile_value(&wrong_version, "profile") }
                .unwrap_err()
                .status,
            W3D_STATUS_INVALID_ARGUMENT
        );
        let misaligned = (&raw const valid)
            .cast::<u8>()
            .wrapping_add(1)
            .cast::<W3DRendererProfile>();
        // SAFETY: the misalignment must be checked before any reads.
        assert_eq!(
            unsafe { mobile_value(misaligned, "profile") }
                .unwrap_err()
                .status,
            W3D_STATUS_INVALID_ARGUMENT
        );
    }

    #[test]
    fn pending_and_refused_requests_do_not_report_a_frame_or_display() {
        let pending = RenderDiagnostics::pending(38, RendererProfile::default());
        let c = report_to_c(Some(pending));
        assert_eq!(c.requested_revision, 38);
        assert_eq!(
            c.flags,
            W3D_PROFILE_REPORT_AVAILABLE | W3D_PROFILE_REPORT_PENDING
        );
        assert_eq!(c.frame_stage, W3D_PROFILE_FRAME_NONE);
        assert_eq!(c.actual_presentation_ns, 0);
        let c = report_to_c(Some(RenderDiagnostics {
            applied_revision: Some(37),
            refusal: Some(ProfileError::UnprovenGpuRetirement),
            ..pending
        }));
        assert_eq!(c.flags, W3D_PROFILE_REPORT_AVAILABLE);
        assert_eq!(c.applied_revision, 37);
        assert_eq!(c.refusal, W3D_PROFILE_REFUSAL_GPU_RETIREMENT);
    }
}
