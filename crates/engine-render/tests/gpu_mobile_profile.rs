//! End-to-end typed renderer profiles on a headless engine.

mod common;

use std::time::Duration;

use engine_render::{
    BudgetLimit, FeatureStatus, FrameOutcome, NoHooks, ProfileError, ProfileFrameStage,
    RenderFeatures, RendererProfile, ResourceBudget,
};

#[test]
fn profile_tracks_requested_settings_and_positive_submissions() {
    let Some(mut engine) = common::engine(24, 16) else {
        return;
    };
    assert!(engine.render_diagnostics().is_none());
    let mut profile = RendererProfile::default();
    profile.policy.settings.sample_count = 3;
    profile.policy.settings.depth_format = None;
    profile.policy.settings.depth_prepass = true;
    let revision = engine.set_renderer_profile(profile).unwrap();
    let pending = engine.render_diagnostics().unwrap();
    assert_eq!(pending.requested, profile);
    assert_eq!(pending.applied_revision, Some(revision));
    assert!(pending.is_pending());

    assert!(matches!(
        engine.render_frame(Duration::ZERO).unwrap(),
        FrameOutcome::Rendered(_)
    ));
    let frame = engine.render_diagnostics().unwrap().frame.unwrap();
    assert_eq!(frame.stage, ProfileFrameStage::Submitted);
    assert_eq!(frame.extent, [24, 16]);
    assert!(frame.sample_count < profile.policy.settings.sample_count);
    assert_eq!(
        frame
            .features
            .unwrap()
            .status(RenderFeatures::DEPTH_PREPASS),
        FeatureStatus::NoDepthBuffer,
    );
    assert!(!frame.streaming_attached);
    assert_eq!(frame.actual_presentation_ns, None);

    let mut invalid = profile;
    invalid.policy.shadows.distance = f32::NAN;
    assert_eq!(
        engine.set_renderer_profile(invalid),
        Err(ProfileError::InvalidShadows)
    );
    assert_eq!(engine.render_diagnostics().unwrap().frame, Some(frame));

    engine.set_hooks(Box::new(NoHooks));
    assert!(engine.render_diagnostics().unwrap().is_pending());
}

#[test]
fn hard_budget_refusal_keeps_missing_frame_evidence() {
    let Some(mut engine) = common::engine(24, 16) else {
        return;
    };
    let profile = RendererProfile {
        budget: ResourceBudget {
            renderer_gpu_bytes: Some(1),
            ..ResourceBudget::default()
        },
        ..RendererProfile::default()
    };
    engine.set_renderer_profile(profile).unwrap();
    assert!(engine.render_frame(Duration::ZERO).is_err());
    let report = engine.render_diagnostics().unwrap();
    assert!(report.is_pending());
    assert_eq!(
        report.budget_violation.unwrap().limit,
        BudgetLimit::RendererGpu
    );
    assert_eq!(engine.submissions(), 0);
}

#[test]
fn requested_post_work_tracks_a_submitted_frame_and_omission_keeps_rust_controls() {
    use engine_render::{
        AmbientOcclusion, Bloom, PostProcessQuality, ProfilePostSettings, SsaoResolution,
        ToneMapping,
    };

    let Some(mut engine) = common::engine(97, 65) else {
        return;
    };
    let mut profile = RendererProfile::default();
    profile.policy.settings.sample_count = 1;
    profile.policy.settings.tone_mapping = ToneMapping::Clamp;
    let post = ProfilePostSettings {
        quality: PostProcessQuality {
            ambient_occlusion: SsaoResolution::Half,
            bloom_max_levels: 2,
        },
        bloom: Some(Bloom::default()),
        exposure: 0.5,
    };
    engine
        .scene_mut()
        .set_ambient_occlusion(Some(AmbientOcclusion::default()));
    profile.post = Some(post);
    engine.set_renderer_profile(profile).unwrap();
    assert!(engine.render_diagnostics().unwrap().frame.is_none());
    assert!(matches!(
        engine.render_frame(Duration::ZERO).unwrap(),
        FrameOutcome::Rendered(_)
    ));
    let frame = engine.render_diagnostics().unwrap().frame.unwrap();
    assert_eq!(frame.stage, ProfileFrameStage::Submitted);
    assert_eq!(frame.configured_exposure, 0.5);
    assert_eq!(
        frame.post_work.ambient_occlusion.unwrap().raw_extent,
        [49, 33]
    );
    assert_eq!(frame.post_work.bloom.unwrap().levels, 2);

    profile.post.as_mut().unwrap().exposure = f32::NAN;
    assert_eq!(
        engine.set_renderer_profile(profile),
        Err(ProfileError::InvalidPostSettings)
    );
    assert_eq!(engine.render_diagnostics().unwrap().frame, Some(frame));

    profile.post = None;
    engine.set_renderer_profile(profile).unwrap();
    assert_eq!(engine.scene().bloom(), post.bloom.as_ref());
    assert_eq!(engine.scene().exposure(), post.exposure);
    assert_eq!(engine.renderer().post_process_quality(), post.quality);
}
