//! Profile controls for the owning Engine.

use super::{Engine, native_submission_evidence};
use crate::{ProfileError, RenderDiagnostics, RendererCapabilities, RendererProfile};

impl Engine {
    /// Validates and installs a profile, then requests a frame. An invalid
    /// request leaves the previous configuration and its revision in place.
    pub fn set_renderer_profile(&mut self, profile: RendererProfile) -> Result<u64, ProfileError> {
        profile.validate()?;
        if profile.budget.renderer_gpu_bytes.is_some() && !native_submission_evidence(&self.context)
        {
            return Err(ProfileError::UnprovenGpuRetirement);
        }
        if profile.streaming.deferred_limit.is_some() {
            return Err(ProfileError::DeferredLimitUnavailable);
        }
        let revision = self
            .mobile_diagnostics
            .as_deref()
            .map_or(0, |value| value.requested_revision)
            .checked_add(1)
            .ok_or(ProfileError::RevisionExhausted)?;
        profile.apply_to(&mut self.renderer, &mut self.scene)?;
        self.config.render = profile.policy.settings;
        self.apply_sample_count();
        let mut report = RenderDiagnostics::pending(revision, profile);
        report.applied_revision = Some(revision);
        report.capabilities = self.renderer_capabilities();
        self.mobile_diagnostics = Some(Box::new(report));
        self.request_frame();
        Ok(revision)
    }

    /// Facts from the live device and this Engine's ordinary resource retirement path.
    pub fn renderer_capabilities(&self) -> Option<RendererCapabilities> {
        (!self.context.is_device_lost()).then(|| {
            RendererCapabilities::from_device(
                self.context.device(),
                native_submission_evidence(&self.context),
            )
        })
    }

    /// The current opt-in request, its latest supported frame evidence and any budget violation.
    pub fn render_diagnostics(&self) -> Option<RenderDiagnostics> {
        let mut report = *self.mobile_diagnostics.as_deref()?;
        report.capabilities = self.renderer_capabilities();
        if report.capabilities.is_none() {
            report.frame = None;
            report.budget_violation = None;
        }
        Some(report)
    }

    pub(super) fn invalidate_profile_frame(&mut self) {
        if let Some(report) = &mut self.mobile_diagnostics {
            report.frame = None;
            report.budget_violation = None;
        }
    }
}
