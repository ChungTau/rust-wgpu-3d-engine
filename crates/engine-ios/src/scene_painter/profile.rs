//! Applies ordered profile requests and reports states owned by the painter.

use engine_render::{
    ProfileFrameStage, ProfilePostSettings, RenderDiagnostics, RenderProfileFrame, RenderStats,
    Renderer, RendererCapabilities, RendererProfile,
};

use super::{MAX_DEFERRED_BYTES, ScenePainter};
use crate::scene_client::ProfileUpdate;

#[derive(Debug)]
pub(super) struct MobileProfile {
    active: Option<RendererProfile>,
    report: RenderDiagnostics,
    encoded: Option<RenderProfileFrame>,
    needs_publish: bool,
}

impl ScenePainter {
    pub(super) fn apply_profile(&mut self, revision: u64, profile: RendererProfile) {
        let prior = self.mobile.as_deref();
        let mut report = RenderDiagnostics::pending(revision, profile);
        report.applied_revision = prior.and_then(|prior| prior.report.applied_revision);
        report.capabilities = prior.and_then(|prior| prior.report.capabilities);
        let mut active = prior.and_then(|prior| prior.active);
        match profile.validate_apple(self.inbox.scene().retention()) {
            Ok(()) => {
                let reset_post =
                    profile.post.is_none() && active.is_some_and(|old| old.post.is_some());
                let scene = self.inbox.scene_mut();
                scene.set_shadows(profile.policy.shadows);
                if let Some(post) = profile
                    .post
                    .or_else(|| reset_post.then(ProfilePostSettings::default))
                {
                    scene.set_bloom(post.bloom);
                    scene.set_exposure(post.exposure);
                    if let Some(renderer) = &mut self.renderer {
                        renderer.set_post_process_quality(post.quality);
                    }
                }
                if let Some(renderer) = &mut self.renderer {
                    apply_renderer(renderer, &profile);
                }
                self.settings = profile.policy.settings;
                self.set_upload_budget(profile.streaming.upload_budget);
                self.set_deferred_limit(
                    profile
                        .streaming
                        .deferred_limit
                        .unwrap_or(MAX_DEFERRED_BYTES),
                );
                if profile
                    .streaming
                    .deferred_limit
                    .is_some_and(|limit| self.deferred.pending_bytes() > limit)
                {
                    self.reset_discarded_uploads();
                    report.capabilities = None;
                }
                self.inbox.shared().publish_features(None);
                self.redraw = true;
                active = Some(profile);
                report.applied_revision = Some(revision);
            }
            Err(error) => report.refusal = Some(error),
        }
        self.mobile = Some(Box::new(MobileProfile {
            active,
            report,
            encoded: None,
            needs_publish: true,
        }));
    }

    pub(super) fn initialize_profile_renderer(&self, renderer: &mut Renderer) {
        if let Some(mut active) = self.mobile.as_deref().and_then(|mobile| mobile.active) {
            // A legacy render-setting command after the profile remains in effect.
            active.policy.settings = self.settings;
            apply_renderer(renderer, &active);
            if let Some(post) = active.post {
                renderer.set_post_process_quality(post.quality);
            }
        }
    }

    pub(super) fn invalidate_profile_frame(&mut self, device_lost: bool) {
        if let Some(channel) = self.inbox.shared().profile.get() {
            channel.invalidate();
        }
        if let Some(mobile) = &mut self.mobile {
            mobile.encoded = None;
            mobile.report.frame = None;
            mobile.report.budget_violation = None;
            if device_lost {
                mobile.report.capabilities = None;
            }
            mobile.needs_publish = true;
        }
    }

    pub(super) fn observe_profile_frame(
        &mut self,
        device: &wgpu::Device,
        extent: [u32; 2],
        stats: Option<&RenderStats>,
    ) {
        let (Some(mobile), Some(renderer)) = (&mut self.mobile, &self.renderer) else {
            return;
        };
        let capabilities = Some(RendererCapabilities::from_device(device, false));
        if mobile.report.capabilities != capabilities {
            mobile.report.capabilities = capabilities;
            mobile.needs_publish = true;
        }
        if mobile.report.refusal.is_none() {
            mobile.report.budget_violation = renderer.resource_budget_violation();
            mobile.encoded = stats.map(|stats| {
                renderer.profile_frame(
                    device,
                    self.inbox.scene(),
                    extent,
                    stats,
                    ProfileFrameStage::Encoded,
                )
            });
        }
        // Successful frame evidence still waits for upload admission.
        mobile.needs_publish |= stats.is_none();
    }

    pub(super) fn profile_stream_trim_target(&self) -> u64 {
        self.mobile
            .as_deref()
            .and_then(|mobile| mobile.active)
            .and_then(|active| active.budget.pressure_stream_gpu_bytes)
            .unwrap_or(0)
    }

    pub(super) fn trim_profile_upload_scratch(&mut self) {
        if self.mobile.is_some()
            && let Some(renderer) = &self.renderer
        {
            renderer.trim_idle_uploads(&mut self.uploads);
            renderer.trim_idle_uploads(&mut self.deferred);
        }
    }

    pub(super) fn profile_admitted(&mut self) {
        if let Some(mobile) = &mut self.mobile
            && let Some(mut frame) = mobile.encoded.take()
        {
            // This callback precedes backend submission. It never proves execution.
            frame.stage = ProfileFrameStage::Admitted;
            mobile.report.frame = Some(frame);
            mobile.needs_publish = true;
        }
        self.publish_profile(false);
    }

    pub(super) fn drop_profile_encoding(&mut self) {
        if let Some(mobile) = &mut self.mobile {
            mobile.encoded = None;
        }
    }

    pub(super) fn publish_profile(&mut self, commands_applied: bool) {
        let (Some(mobile), Some(channel)) = (&mut self.mobile, self.inbox.shared().profile.get())
        else {
            return;
        };
        if !commands_applied && !mobile.needs_publish {
            return;
        }
        let update = ProfileUpdate {
            covered: self.inbox.received(),
            epoch: channel.epoch(),
            report: mobile.report,
        };
        mobile.needs_publish = !channel.publish(update);
        if mobile.needs_publish {
            // Retry the CPU snapshot on the next service pass, without requesting a frame.
            std::thread::current().unpark();
        }
    }
}

fn apply_renderer(renderer: &mut Renderer, active: &RendererProfile) {
    renderer.set_settings(active.policy.settings);
    renderer.set_forward_lighting_mode(active.policy.lighting.forward);
    // The Apple stream service applies its ordered allowance separately from these hard limits.
    renderer.set_resource_budget(active.budget);
}

#[cfg(test)]
#[path = "profile_tests.rs"]
mod tests;
