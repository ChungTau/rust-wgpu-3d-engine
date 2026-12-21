//! Opt-in resource admission and pressure relief.

use super::{Collector, Renderer};
use crate::{RenderError, Scene, UploadQueue};

/// Independent renderer admission and retention limits. Every `None` is unbounded.
///
/// Streaming resources also keep their existing hard global/device reservations.
/// CPU and GPU limits refer to the documented logical ownership scopes, independent
/// of process footprint and driver storage.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ResourceBudget {
    /// Maximum measured scene payload and arena capacity admitted to a frame.
    pub scene_cpu_bytes: Option<u64>,
    /// Maximum new ordinary staged payload per frame. The renderer does not
    /// charge application writes staged outside its encode.
    pub ordinary_upload_bytes_per_frame: Option<u64>,
    /// Additional cap on new stream staging per frame, in the stream's padded
    /// staging units. Existing holds remain subject to their original ledgers.
    pub stream_upload_bytes_per_frame: Option<u64>,
    /// Maximum ordinary tracked renderer GPU bytes, including admitted replacement
    /// overlap. Feature combinations without an allocation plan fail admission.
    pub renderer_gpu_bytes: Option<u64>,
    /// Maximum material pipeline entries, including cached failures. Feature
    /// pipelines have separate ownership and are outside this count.
    pub material_pipelines: Option<usize>,
    /// Maximum idle upload arena capacity retained before the next frame.
    pub idle_upload_bytes: Option<u64>,
    /// Unpinned stream residency target during elevated or critical pressure.
    pub pressure_stream_gpu_bytes: Option<u64>,
}

/// Why the last frame's resource policy rejected an allocation or frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum BudgetLimit {
    /// Scene CPU payload admission.
    SceneCpu,
    /// New ordinary upload bytes.
    OrdinaryUpload,
    /// Renderer-owned GPU resources.
    RendererGpu,
    /// Material pipeline cache admission.
    MaterialPipelines,
    /// A bounded admission path cannot account for this combination.
    Unsupported,
}

/// Details of a budget-driven refusal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BudgetViolation {
    /// Limit or unsupported scope that stopped the operation.
    pub limit: BudgetLimit,
    /// Configured budget when applicable.
    pub cap: Option<u64>,
    /// A checked prospective number when available.
    pub required: Option<u64>,
    /// Context of the operation that was refused.
    pub operation: &'static str,
}

impl BudgetViolation {
    pub(crate) fn error(self) -> RenderError {
        let detail = match (self.required, self.cap) {
            (Some(required), Some(cap)) => format!("requires {required}, limit is {cap}"),
            (None, Some(cap)) => format!("could not account for the request within limit {cap}"),
            _ => "cannot prove budget admission for this configuration".to_owned(),
        };
        RenderError::ResourceUnavailable(format!(
            "resource budget {:?}, {}: {detail}",
            self.limit, self.operation,
        ))
    }
}

pub(super) fn check_limit(
    limit: BudgetLimit,
    cap: u64,
    required: Option<u64>,
    operation: &'static str,
) -> Result<(), BudgetViolation> {
    if required.is_some_and(|required| required <= cap) {
        Ok(())
    } else {
        Err(BudgetViolation {
            limit,
            cap: Some(cap),
            required,
            operation,
        })
    }
}

/// Level of render-thread cache relief requested by the host.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub enum ResourcePressure {
    /// Normal operation.
    #[default]
    Normal,
    /// Release reusable idle staging and optional CPU caches, then attempt to
    /// trim unpinned streaming detail to the configured pressure target.
    Elevated,
    /// Additionally trim reconstructible renderer caches.
    Critical,
}

/// Result of optional cache relief on the render thread.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ResourceRelief {
    /// Bytes removed from the idle ordinary upload arena.
    pub idle_upload_bytes_released: u64,
    /// Streaming logical residency removed. GPU leases retire on completion.
    pub stream_bytes_evicted: u64,
    /// The requested pressure tier exceeded the previous one.
    pub escalated: bool,
}

#[derive(Default)]
pub(in crate::renderer) struct State {
    pub(super) settings: ResourceBudget,
    last_failure: Option<BudgetViolation>,
    pressure: ResourcePressure,
    pub(super) lifetime: Option<super::gpu::Lifetime>,
    pub(super) raw_frames_recorded: bool,
}

impl Renderer {
    /// The requested resource policy. A default renderer is unbounded here.
    pub fn resource_budget(&self) -> ResourceBudget {
        self.resource_policy.settings
    }

    /// Sets independent limits for subsequent frames and clears the prior
    /// rejection report. Existing lifetimes and stream reservations are retained.
    pub fn set_resource_budget(&mut self, budget: ResourceBudget) {
        if budget.renderer_gpu_bytes.is_some() {
            self.begin_tracking_retirement();
        } else {
            self.reset_resource_lifetime();
        }
        if let Some(cap) = budget.material_pipelines {
            self.pipelines
                .warm
                .trim(cap.saturating_sub(self.pipelines.entries.len()));
        }
        self.resource_policy.settings = budget;
        self.resource_policy.last_failure = None;
        self.set_policy_stream_upload_allowance(budget.stream_upload_bytes_per_frame);
        self.forget_effective_features();
    }

    /// The last budget refusal, cleared by the next attempt to encode a frame.
    pub fn resource_budget_violation(&self) -> Option<BudgetViolation> {
        self.resource_policy.last_failure
    }

    /// The current pressure tier for this renderer.
    pub fn resource_pressure(&self) -> ResourcePressure {
        self.resource_policy.pressure
    }

    /// Relieves reconstructible caches, preserving active leases and mirrors
    /// whose CPU sources were released. Repeated escalation at the same level
    /// does not flush caches again. A normal signal requests recovery and is
    /// accepted once measured usage clears the configured low-water thresholds.
    pub fn relieve_resource_pressure(
        &mut self,
        uploads: &mut UploadQueue,
        level: ResourcePressure,
    ) -> ResourceRelief {
        let previous = self.resource_policy.pressure;
        if level == ResourcePressure::Normal {
            if self.pressure_can_recover(uploads) {
                self.resource_policy.pressure = level;
            }
            return ResourceRelief::default();
        }
        if level <= previous {
            return ResourceRelief::default();
        }
        self.resource_policy.pressure = level;
        self.invalidate_shadow_reuse();
        self.attachments
            .evict_idle(crate::target::AttachmentIdleStatus::Pressure);
        self.refresh_resource_lifetime();
        let idle_upload_bytes_released = uploads.trim_idle_arena(0);
        self.trim_stream_cpu_caches();
        self.pipelines.discard_prepared();
        let stream_bytes_evicted = self
            .resource_policy
            .settings
            .pressure_stream_gpu_bytes
            .map_or(0, |target| self.trim_streaming(target));
        if level == ResourcePressure::Critical {
            self.trim();
            self.attachments
                .evict_idle(crate::target::AttachmentIdleStatus::Pressure);
        }
        ResourceRelief {
            idle_upload_bytes_released,
            stream_bytes_evicted,
            escalated: true,
        }
    }

    fn pressure_can_recover(&self, uploads: &UploadQueue) -> bool {
        fn low_water(cap: u64) -> u64 {
            cap - cap / 4
        }
        let settings = self.resource_policy.settings;
        if settings
            .idle_upload_bytes
            .is_some_and(|cap| uploads.arena_capacity() > low_water(cap))
        {
            return false;
        }
        if let (Some(cap), Some(stream)) = (
            settings.pressure_stream_gpu_bytes,
            self.streaming_accounting(),
        ) && stream.device.used.gpu > low_water(cap)
        {
            return false;
        }
        if let Some(cap) = settings.renderer_gpu_bytes {
            let mut counts = Collector::default();
            self.inventory_gpu(&mut counts);
            if let Some(lifetime) = &self.resource_policy.lifetime {
                lifetime.inventory(&mut counts);
            }
            if counts.inventory.ordinary.gpu > low_water(cap) {
                return false;
            }
        }
        true
    }

    pub(in crate::renderer) fn clear_resource_budget_violation(&mut self) {
        self.resource_policy.last_failure = None;
    }

    /// Releases spare staging arena capacity according to the resource budget.
    /// Host-managed queues may call this after flushing; pending writes are preserved.
    pub fn trim_idle_uploads(&self, uploads: &mut UploadQueue) {
        let cap = if self.resource_policy.pressure == ResourcePressure::Normal {
            self.resource_policy.settings.idle_upload_bytes
        } else {
            Some(0)
        };
        if let Some(cap) = cap {
            uploads.trim_idle_arena(cap);
        }
    }

    pub(in crate::renderer) fn begin_resource_policy(
        &mut self,
        scene: &Scene,
        uploads: &mut UploadQueue,
    ) -> Result<(), RenderError> {
        self.resource_policy.last_failure = None;
        let settings = self.resource_policy.settings;
        if let Some(cap) = settings.scene_cpu_bytes {
            let mut counts = Collector::default();
            counts.scene(scene);
            let required =
                (!counts.inventory.overflowed).then_some(counts.inventory.scene_cpu_bytes);
            check_limit(BudgetLimit::SceneCpu, cap, required, "scene admission")
                .map_err(|violation| self.reject_resource_budget(violation))?;
        }
        // Ordinary writes from released vertex edits are the only copy of
        // those edits. A new fallible admission point must not consume them.
        if (settings.ordinary_upload_bytes_per_frame.is_some()
            || settings.material_pipelines.is_some())
            && scene
                .meshes
                .iter()
                .any(|(_, _, entry)| entry.data.is_none() && !entry.patches.is_empty())
        {
            return Err(self.reject_resource_budget(BudgetViolation {
                limit: BudgetLimit::Unsupported,
                cap: None,
                required: None,
                operation: "budgeted frame with unrecoverable vertex patches",
            }));
        }
        self.trim_idle_uploads(uploads);
        Ok(())
    }

    pub(in crate::renderer) fn admit_material_pipelines(
        &mut self,
        additional: usize,
    ) -> Result<(), RenderError> {
        if let Some(cap) = self.resource_policy.settings.material_pipelines {
            let required = self
                .pipelines
                .entries
                .len()
                .checked_add(additional)
                .map(|n| n as u64);
            check_limit(
                BudgetLimit::MaterialPipelines,
                cap as u64,
                required,
                "material pipeline cache",
            )
            .map_err(|violation| self.reject_resource_budget(violation))?;
        }
        Ok(())
    }

    pub(in crate::renderer) fn reject_resource_budget(
        &mut self,
        violation: BudgetViolation,
    ) -> RenderError {
        self.resource_policy.last_failure = Some(violation);
        violation.error()
    }
}
