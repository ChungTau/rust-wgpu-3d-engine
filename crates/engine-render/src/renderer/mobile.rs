//! Typed rendering profiles shared by the owning Engine and application hosts.

use super::{
    BudgetViolation, EffectiveFeatures, ForwardLightingMode, ForwardLightingReport,
    MAX_BLOOM_LEVELS, PostProcessQuality, PostProcessReport, RenderSettings, RenderStats, Renderer,
    ResourceBudget,
};
use crate::{Bloom, ResourceRetention, Scene, ShadowSettings};

/// Requested forward-lighting route. The effective mode and fallback are frame-dependent.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LightingSettings {
    /// Local-light selection and culling for the built-in shaders.
    pub forward: ForwardLightingMode,
}

/// Existing rendering controls applied as one validated request.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RenderPolicy {
    /// Output, pass and shadow map settings.
    pub settings: RenderSettings,
    /// Forward-lighting strategy.
    pub lighting: LightingSettings,
    /// Directional shadow range, cascades and biases.
    pub shadows: ShadowSettings,
}

/// Limits on streaming work and deferred uploads.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct StreamingSettings {
    /// Target for new queued upload work. The owning Engine uses this as a ceiling
    /// on new streamed staging; the Apple host also uses its ordered payload allowance.
    pub upload_budget: Option<u64>,
    /// Bytes of dropped uploads the Apple host may keep before discarding and rebuilding.
    /// Requires a scene retaining CPU copies. The owning Engine discards failed batches.
    pub deferred_limit: Option<u64>,
}

/// Optional controls for the existing post-processing passes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProfilePostSettings {
    /// AO estimator resolution and the maximum number of bloom levels.
    pub quality: PostProcessQuality,
    /// Bloom parameters. None disables bloom.
    pub bloom: Option<Bloom>,
    /// A nonnegative linear exposure multiplier, used with tone mapping.
    pub exposure: f32,
}

impl Default for ProfilePostSettings {
    fn default() -> Self {
        Self {
            quality: PostProcessQuality::default(),
            bloom: None,
            exposure: 1.0,
        }
    }
}

/// An opt-in request covering rendering, logical resource budgets and upload handling.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RendererProfile {
    /// Rendering choices for new frames.
    pub policy: RenderPolicy,
    /// Independent hard limits for the supported logical resource scopes.
    pub budget: ResourceBudget,
    /// Bounds on upload work and kept writes.
    pub streaming: StreamingSettings,
    /// Post-processing overrides. The owning Engine leaves existing controls in place
    /// when absent. Apple restores its defaults after a previously explicit override.
    pub post: Option<ProfilePostSettings>,
}

/// A profile that cannot be installed as requested.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ProfileError {
    /// A zero MSAA sample count or a colour format in the depth field.
    InvalidRenderSettings,
    /// Directional shadow settings are outside their finite valid ranges.
    InvalidShadows,
    /// A bloom parameter, mip cap or exposure is outside its valid range.
    InvalidPostSettings,
    /// Ordinary GPU resources cannot be retired with positive evidence in this host.
    UnprovenGpuRetirement,
    /// A bounded deferred queue would lose the CPU copies required to rebuild the scene.
    DeferredLimitUnavailable,
    /// The upload allowance cannot make progress.
    ZeroUploadAllowance,
    /// No new revision can be assigned.
    RevisionExhausted,
}

impl std::fmt::Display for ProfileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidRenderSettings => "invalid sample count or depth format",
            Self::InvalidShadows => "invalid directional shadow settings",
            Self::InvalidPostSettings => "invalid post-processing settings",
            Self::UnprovenGpuRetirement => {
                "the host cannot prove ordinary GPU retirement for this budget"
            }
            Self::DeferredLimitUnavailable => {
                "a deferred upload cap requires the Apple host and retained CPU copies"
            }
            Self::ZeroUploadAllowance => "a profile upload budget must be positive",
            Self::RevisionExhausted => "renderer profile revision space exhausted",
        })
    }
}

impl std::error::Error for ProfileError {}

impl RendererProfile {
    /// Validates device-independent fields. Device and host support is checked separately.
    pub fn validate(&self) -> Result<(), ProfileError> {
        let settings = self.policy.settings;
        if settings.sample_count == 0
            || settings
                .depth_format
                .is_some_and(|format| !format.has_depth_aspect())
        {
            return Err(ProfileError::InvalidRenderSettings);
        }
        if !self.policy.shadows.is_valid() {
            return Err(ProfileError::InvalidShadows);
        }
        if self.post.is_some_and(|post| {
            !post.exposure.is_finite()
                || post.exposure < 0.0
                || !(1..=MAX_BLOOM_LEVELS).contains(&post.quality.bloom_max_levels)
                || post.bloom.is_some_and(|bloom| !bloom.is_valid())
        }) {
            return Err(ProfileError::InvalidPostSettings);
        }
        if self.streaming.upload_budget == Some(0) {
            return Err(ProfileError::ZeroUploadAllowance);
        }
        Ok(())
    }

    /// Checks whether the current Apple host can enforce this request.
    pub fn validate_apple(&self, retention: ResourceRetention) -> Result<(), ProfileError> {
        self.validate()?;
        if self.budget.renderer_gpu_bytes.is_some() {
            return Err(ProfileError::UnprovenGpuRetirement);
        }
        if self.streaming.deferred_limit.is_some() && retention != ResourceRetention::KeepCpuCopies
        {
            return Err(ProfileError::DeferredLimitUnavailable);
        }
        Ok(())
    }

    /// Installs the checked render policy and logical budget on a renderer and its scene.
    /// Hosts must check their own submission and retirement guarantees before calling.
    pub fn apply_to(&self, renderer: &mut Renderer, scene: &mut Scene) -> Result<(), ProfileError> {
        self.validate()?;
        self.apply_renderer(renderer);
        scene.set_shadows(self.policy.shadows);
        if let Some(post) = self.post {
            scene.set_bloom(post.bloom);
            scene.set_exposure(post.exposure);
        }
        Ok(())
    }

    pub(crate) fn apply_renderer(&self, renderer: &mut Renderer) {
        renderer.set_settings(self.policy.settings);
        renderer.set_forward_lighting_mode(self.policy.lighting.forward);
        renderer.set_resource_budget(self.effective_budget());
        if let Some(post) = self.post {
            renderer.set_post_process_quality(post.quality);
        }
    }

    /// The hard staging cap is the stricter of the profile target and resource policy.
    fn effective_budget(&self) -> ResourceBudget {
        let mut budget = self.budget;
        budget.stream_upload_bytes_per_frame = match (
            self.streaming.upload_budget,
            budget.stream_upload_bytes_per_frame,
        ) {
            (Some(target), Some(hard)) => Some(target.min(hard)),
            (target, hard) => target.or(hard),
        };
        budget
    }
}

/// Facts from the current device and the owning host's retirement path.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RendererCapabilities {
    /// The enabled device features; individual formats can impose further restrictions.
    pub device_features: wgpu::Features,
    /// Maximum width or height of a 2D texture.
    pub max_texture_dimension_2d: u32,
    /// Maximum bound storage buffer size in bytes.
    pub max_storage_buffer_binding_size: u64,
    /// Whether this host can use positively observed submissions and actual completion
    /// callbacks for ordinary GPU resource accounting.
    pub ordinary_gpu_retirement: bool,
}

impl RendererCapabilities {
    /// Reads current device facts. The caller describes its own retirement path.
    pub fn from_device(device: &wgpu::Device, ordinary_gpu_retirement: bool) -> Self {
        let limits = device.limits();
        Self {
            device_features: device.features(),
            max_texture_dimension_2d: limits.max_texture_dimension_2d,
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            ordinary_gpu_retirement,
        }
    }
}

/// The furthest positively observed stage of a reported frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ProfileFrameStage {
    /// Rendering commands were recorded.
    Encoded,
    /// The Apple painter flushed the admitted section's writes.
    Admitted,
    /// The wgpu queue returned a submission identity.
    Submitted,
}

/// Whether the current frame provides evidence of shadow drawing.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShadowDrawState {
    /// The requested shadow map size is zero.
    Disabled,
    /// The frame recorded casters into shadow layers.
    Recorded,
    /// Shadow drawing was requested but the frame has no positive draw evidence.
    NoDrawEvidence,
}

/// Shadow draw evidence from one frame. Map size is available only with positive evidence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ShadowDrawReport {
    /// Map size requested by the configured policy.
    pub requested_size: u32,
    /// Map size used by the renderer when it recorded shadow draws.
    pub recorded_size: Option<u32>,
    /// Casters drawn according to the renderer's per-frame accounting.
    pub drawn_casters: u32,
    /// Recorded shadow draw calls.
    pub draw_calls: u32,
    /// Positive or unavailable evidence for the current frame.
    pub state: ShadowDrawState,
}

/// Settings and evidence from the most recent reported frame for this request.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderProfileFrame {
    /// The furthest observed stage. Rendering does not establish display time.
    pub stage: ProfileFrameStage,
    /// Actual framebuffer width and height, in pixels.
    pub extent: [u32; 2],
    /// Scene revision after the frame was recorded.
    pub scene_revision: u64,
    /// Logical renderer device generation.
    pub device_generation: u64,
    /// The renderer settings in effect at encoding, including legacy setter overrides.
    pub configured: RenderSettings,
    /// MSAA samples recorded by this frame.
    pub sample_count: u32,
    /// Existing per-feature effective settings and typed fallback reasons.
    pub features: Option<EffectiveFeatures>,
    /// Observed forward-lighting route and fallback.
    pub lighting: Option<ForwardLightingReport>,
    /// Directional and local-light shadow draw evidence.
    pub shadows: [ShadowDrawReport; 2],
    /// AO and bloom texture work recorded by this frame.
    pub post_work: PostProcessReport,
    /// Linear exposure configured at encode. See `features` for tone-mapping status.
    pub configured_exposure: f32,
    /// Whether the renderer actually had a stream session attached.
    pub streaming_attached: bool,
    /// GPU completion or actual display timestamps require a different observation path.
    pub actual_presentation_ns: Option<u64>,
}

/// A coherent snapshot of the most recent profile request and the evidence for it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderDiagnostics {
    /// The most recent requested profile revision.
    pub requested_revision: u64,
    /// Its full request, before hardware or scene fallback.
    pub requested: RendererProfile,
    /// Last installed revision; `None` before the first installation.
    pub applied_revision: Option<u64>,
    /// The host refused this request and preserved its previous settings.
    pub refusal: Option<ProfileError>,
    /// Device facts, only when a current device has been observed.
    pub capabilities: Option<RendererCapabilities>,
    /// Frame matching the current request, cleared by a new request, hooks or device.
    pub frame: Option<RenderProfileFrame>,
    /// A recorded hard-budget admission violation for this request.
    pub budget_violation: Option<BudgetViolation>,
}

impl RenderDiagnostics {
    /// Starts a profile request with no effective frame evidence.
    pub fn pending(requested_revision: u64, requested: RendererProfile) -> Self {
        Self {
            requested_revision,
            requested,
            applied_revision: None,
            refusal: None,
            capabilities: None,
            frame: None,
            budget_violation: None,
        }
    }

    /// The request is awaiting matching frame evidence, and has not been refused.
    pub fn is_pending(&self) -> bool {
        self.frame.is_none() && self.refusal.is_none()
    }
}

impl Renderer {
    /// Captures observed settings after recording. The host supplies its positive frame stage.
    pub fn profile_frame(
        &self,
        device: &wgpu::Device,
        scene: &Scene,
        extent: [u32; 2],
        stats: &RenderStats,
        stage: ProfileFrameStage,
    ) -> RenderProfileFrame {
        let configured = self.settings();
        let limits = device.limits();
        let shadow = |requested_size, drawn_casters, draw_calls| {
            let state = if requested_size == 0 {
                ShadowDrawState::Disabled
            } else if draw_calls == 0 {
                ShadowDrawState::NoDrawEvidence
            } else {
                ShadowDrawState::Recorded
            };
            ShadowDrawReport {
                requested_size,
                recorded_size: (state == ShadowDrawState::Recorded)
                    .then(|| super::shadows::map_size(requested_size, &limits)),
                drawn_casters,
                draw_calls,
                state,
            }
        };
        RenderProfileFrame {
            stage,
            extent,
            scene_revision: scene.revision(),
            device_generation: self.device_generation(),
            configured,
            sample_count: stats.sample_count,
            features: self.effective_features(),
            lighting: self.forward_lighting_report(),
            shadows: [
                shadow(
                    configured.shadow_map_size,
                    stats.shadow_casters,
                    stats.shadow_draw_calls,
                ),
                shadow(
                    configured.local_shadow_map_size,
                    stats.local_shadow_casters,
                    stats.local_shadow_draw_calls,
                ),
            ],
            post_work: self.post_process_report(),
            configured_exposure: scene.exposure(),
            streaming_attached: self.streaming.is_some(),
            actual_presentation_ns: None,
        }
    }
}
