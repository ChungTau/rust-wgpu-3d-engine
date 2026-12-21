//! Bounded reuse of renderer-owned forward attachments.

use super::{AttachmentKey, AttachmentSet, Attachments, normalize_sample_count};
use crate::renderer::budget::{Collector, TextureOwner, TextureShape, texture_2d_bytes};

/// Work performed to select the current frame's base attachments.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum AttachmentAction {
    /// No attachment set has been selected.
    #[default]
    None,
    /// The active set still matched the attachment key.
    Active,
    /// An existing idle set became active again.
    Reused,
    /// A fresh base set was allocated.
    Allocated,
    /// A required attachment allocation was rejected by the device.
    Rejected,
}

/// State of the optional one-set attachment cache.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum AttachmentIdleStatus {
    /// The configured idle byte cap is zero.
    #[default]
    Disabled,
    /// Reuse is available, with no previous matching set to retain yet.
    Empty,
    /// One spare set is retained.
    Retained,
    /// The outgoing set may still be referenced by work without an ordered
    /// Engine submission.
    SubmissionUnproven,
    /// A custom hook can retain an intermediate across frame stages.
    CustomHooks,
    /// The render thread dropped optional retention under pressure.
    Pressure,
    /// The outgoing set exceeded the idle byte cap.
    ByteLimit,
    /// The size of the outgoing set could not be represented.
    SizeUnknown,
    /// Retention was shed while checking the renderer's GPU budget.
    GpuBudget,
}

/// Observable active and idle attachment memory and pool decisions.
/// Values describe logical texel storage independent of actual tile memory.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AttachmentPoolReport {
    /// Configured maximum logical bytes in the idle set.
    pub idle_cap_bytes: u64,
    /// Work performed on the most recent attachment selection.
    pub action: AttachmentAction,
    /// Current idle-set status or the reason retention was bypassed.
    pub idle_status: AttachmentIdleStatus,
    /// Fresh validated base sets installed since renderer creation.
    pub allocations: u64,
    /// Idle hits since the renderer was created.
    pub hits: u64,
    /// OIT pairs successfully allocated since the renderer was created.
    pub oit_allocations: u64,
    /// Idle sets removed while trying to fit the renderer GPU budget.
    pub budget_evictions: u64,
    /// Changes to the active view identities.
    pub generation: u64,
    /// Logical active bytes, including transient textures, if representable.
    pub active_bytes: Option<u64>,
    /// Logical active bytes requested as transient, already in active_bytes.
    pub active_transient_bytes: Option<u64>,
    /// Logical cached bytes. Zero when no idle set is held.
    pub idle_bytes: u64,
    /// Logical idle bytes requested as transient, already in idle_bytes.
    pub idle_transient_bytes: u64,
}

/// Whether a later ordered frame may reuse this set without waiting.
/// Caller-owned or hook-exposed commands cannot be proved by a later Engine
/// submission. This flag moves with the views during a swap.
#[derive(Clone, Copy, Default, Eq, PartialEq)]
pub(super) enum SubmissionProof {
    #[default]
    Fresh,
    Pending,
    Submitted,
    Exposed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PoolAccess {
    Ordered,
    Unproven,
    CustomHooks,
    Pressure,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Base {
    Active,
    Idle,
    New,
}

/// The allocation decisions shared by preflight and actual selection.
#[derive(Clone, Copy)]
pub(crate) struct AttachmentPlan {
    key: AttachmentKey,
    base: Base,
    oit: bool,
    access: PoolAccess,
    samples: u32,
    oit_growth: bool,
}

impl AttachmentPlan {
    /// Additional logical bytes for the selected base and optional OIT.
    /// Existing active, idle and retired objects are accounted independently.
    pub(crate) fn additional_bytes(self) -> Option<u64> {
        let AttachmentKey {
            width,
            height,
            color,
            depth,
            intermediate,
            ..
        } = self.key;
        let mut bytes = 0u64;
        if self.base == Base::New {
            if self.samples > 1 {
                bytes =
                    bytes.checked_add(texture_2d_bytes(width, height, 1, self.samples, color)?)?;
            }
            if let Some(depth) = depth {
                bytes =
                    bytes.checked_add(texture_2d_bytes(width, height, 1, self.samples, depth)?)?;
            }
            if let Some(format) = intermediate {
                bytes = bytes.checked_add(texture_2d_bytes(width, height, 1, 1, format)?)?;
            }
        }
        if self.oit_growth {
            for format in [
                crate::pipeline::OIT_ACCUM_FORMAT,
                crate::pipeline::OIT_REVEAL_FORMAT,
            ] {
                bytes =
                    bytes.checked_add(texture_2d_bytes(width, height, 1, self.samples, format)?)?;
            }
        }
        Some(bytes)
    }

    pub(crate) fn uses_idle(self) -> bool {
        self.base == Base::Idle
    }
}

pub(crate) struct AttachmentSelection {
    /// Attachment identities changed, even if the new base was reused.
    pub changed: bool,
    /// The OIT pair is present and complete.
    pub oit: bool,
}

impl AttachmentSet {
    fn views(&self) -> impl Iterator<Item = &wgpu::TextureView> {
        let (accum, reveal) = self
            .oit
            .as_ref()
            .map_or((None, None), |(a, b)| (Some(a), Some(b)));
        [
            self.msaa.as_ref(),
            self.depth.as_ref(),
            self.intermediate.as_ref(),
            accum,
            reveal,
        ]
        .into_iter()
        .flatten()
    }

    fn bytes(&self, transient_only: bool) -> Option<u64> {
        self.views().try_fold(0u64, |sum, view| {
            let texture = view.texture();
            if transient_only
                && !texture
                    .usage()
                    .contains(wgpu::TextureUsages::TRANSIENT_ATTACHMENT)
            {
                return Some(sum);
            }
            sum.checked_add(TextureShape::of(texture).bytes()?)
        })
    }
}

impl Attachments {
    fn allowed(&self, access: PoolAccess) -> Result<(), AttachmentIdleStatus> {
        if self.idle_cap == 0 {
            return Err(AttachmentIdleStatus::Disabled);
        }
        match access {
            PoolAccess::Ordered => Ok(()),
            PoolAccess::Unproven => Err(AttachmentIdleStatus::SubmissionUnproven),
            PoolAccess::CustomHooks => Err(AttachmentIdleStatus::CustomHooks),
            PoolAccess::Pressure => Err(AttachmentIdleStatus::Pressure),
        }
    }

    pub(super) fn oit_key(key: AttachmentKey, samples: u32) -> AttachmentKey {
        AttachmentKey {
            requested_samples: samples,
            ..key
        }
    }

    pub(crate) fn plan(&self, key: AttachmentKey, oit: bool, access: PoolAccess) -> AttachmentPlan {
        let (base, selected) = if self.active.key == Some(key) {
            (Base::Active, Some(&self.active))
        } else if let Some(idle) = self
            .idle
            .as_ref()
            .filter(|idle| idle.key == Some(key) && self.allowed(access).is_ok())
        {
            (Base::Idle, Some(idle))
        } else {
            (Base::New, None)
        };
        let samples = selected.map_or_else(
            || normalize_sample_count(key.requested_samples),
            |set| set.samples,
        );
        let needs_oit = oit && selected.is_none_or(|set| set.oit.is_none());
        // Fresh targets can resolve to another sample count after validation.
        // Reserve conservatively until the exact count is known.
        let oit_growth = needs_oit
            && (base == Base::New || !self.oit_rejections.contains(&Self::oit_key(key, samples)));
        AttachmentPlan {
            key,
            base,
            oit,
            access,
            samples,
            oit_growth,
        }
    }

    pub(crate) fn ensure(
        &mut self,
        device: &wgpu::Device,
        plan: AttachmentPlan,
    ) -> Result<AttachmentSelection, String> {
        // Keep the existing cold route's low footprint when retention
        // cannot be used. The eligible pool builds before replacing.
        let cold = plan.base == Base::New && self.allowed(plan.access).is_err();
        if cold {
            self.active = AttachmentSet::default();
            self.generation = self.generation.saturating_add(1);
        }
        let mut fresh = match plan.base {
            Base::New => match AttachmentSet::create(device, plan.key) {
                Ok(set) => Some(set),
                Err(error) => {
                    self.action = AttachmentAction::Rejected;
                    return Err(error);
                }
            },
            _ => None,
        };
        let selected = match plan.base {
            Base::Active => Some(&self.active),
            Base::Idle => self.idle.as_ref(),
            Base::New => fresh.as_ref(),
        };
        let Some(selected) = selected else {
            return Err("attachment plan lost its selected set".to_owned());
        };
        let new_oit = if plan.oit && selected.oit.is_none() {
            match self.create_oit(device, plan.key, selected.samples) {
                Ok(pair) => pair,
                Err(error) => {
                    self.action = AttachmentAction::Rejected;
                    return Err(error);
                }
            }
        } else {
            None
        };
        let replacement = match plan.base {
            Base::Active => None,
            Base::Idle => self.idle.take(),
            Base::New => fresh.take(),
        };
        self.action = match plan.base {
            Base::Active => AttachmentAction::Active,
            Base::Idle => {
                self.hits = self.hits.saturating_add(1);
                AttachmentAction::Reused
            }
            Base::New => {
                self.allocations = self.allocations.saturating_add(1);
                AttachmentAction::Allocated
            }
        };
        let mut changed = replacement.is_some();
        if let Some(set) = replacement {
            let previous = std::mem::replace(&mut self.active, set);
            self.retain_previous(previous, plan.access);
        } else if let Err(status) = self.allowed(plan.access) {
            self.evict_idle(status);
        }
        if !plan.oit {
            changed |= self.active.oit.take().is_some();
        } else if let Some(pair) = new_oit {
            self.active.oit = Some(pair);
            changed = true;
        }
        if changed && !cold {
            self.generation = self.generation.saturating_add(1);
        }
        Ok(AttachmentSelection {
            changed,
            oit: self.active.oit.is_some(),
        })
    }

    fn retain_previous(&mut self, previous: AttachmentSet, access: PoolAccess) {
        if let Err(status) = self.allowed(access) {
            self.evict_idle(status);
            return;
        }
        if previous.key.is_none() {
            self.idle_status = AttachmentIdleStatus::Empty;
            return;
        }
        if previous.proof != SubmissionProof::Submitted {
            self.idle_status = AttachmentIdleStatus::SubmissionUnproven;
            return;
        }
        match previous.bytes(false) {
            Some(0) => {
                self.idle_status = if self.idle.is_some() {
                    AttachmentIdleStatus::Retained
                } else {
                    AttachmentIdleStatus::Empty
                };
            }
            Some(bytes) if bytes <= self.idle_cap => {
                self.idle = Some(previous);
                self.idle_status = AttachmentIdleStatus::Retained;
            }
            Some(_) => self.idle_status = AttachmentIdleStatus::ByteLimit,
            None => self.idle_status = AttachmentIdleStatus::SizeUnknown,
        }
    }

    pub(crate) fn recorded(&mut self, access: PoolAccess) {
        if self.active.proof == SubmissionProof::Exposed
            || matches!(access, PoolAccess::CustomHooks | PoolAccess::Unproven)
        {
            self.active.proof = SubmissionProof::Exposed;
        } else {
            self.active.proof = SubmissionProof::Pending;
        }
    }

    pub(crate) fn submitted(&mut self) {
        if self.active.proof == SubmissionProof::Pending {
            self.active.proof = SubmissionProof::Submitted;
        }
    }

    pub(crate) fn expose_active(&mut self) {
        self.active.proof = SubmissionProof::Exposed;
    }

    pub(crate) fn set_idle_cap(&mut self, bytes: u64) {
        self.idle_cap = bytes;
        if bytes == 0 {
            self.evict_idle(AttachmentIdleStatus::Disabled);
        } else if self
            .idle
            .as_ref()
            .is_some_and(|set| set.bytes(false).is_none_or(|used| used > bytes))
        {
            self.evict_idle(AttachmentIdleStatus::ByteLimit);
        } else if self.idle_status == AttachmentIdleStatus::Disabled {
            self.idle_status = AttachmentIdleStatus::Empty;
        }
    }

    pub(crate) fn evict_idle(&mut self, status: AttachmentIdleStatus) -> bool {
        self.idle_status = if self.idle_cap == 0 {
            AttachmentIdleStatus::Disabled
        } else {
            status
        };
        let discarded = self.idle.take().is_some();
        if discarded && status == AttachmentIdleStatus::GpuBudget {
            self.budget_evictions = self.budget_evictions.saturating_add(1);
        }
        discarded
    }

    pub(crate) fn has_idle(&self) -> bool {
        self.idle.is_some()
    }

    pub(crate) fn clear(&mut self) {
        let changed = self.active.key.is_some();
        self.active = AttachmentSet::default();
        let status = if self.idle_cap == 0 {
            AttachmentIdleStatus::Disabled
        } else {
            AttachmentIdleStatus::Empty
        };
        self.evict_idle(status);
        self.oit_rejections.clear();
        #[cfg(all(test, feature = "experimental-metal"))]
        {
            self.oit_test = super::OitTestState::default();
        }
        self.action = AttachmentAction::None;
        if changed {
            self.generation = self.generation.saturating_add(1);
        }
    }

    pub(crate) fn report(&self) -> AttachmentPoolReport {
        AttachmentPoolReport {
            idle_cap_bytes: self.idle_cap,
            action: self.action,
            idle_status: self.idle_status,
            allocations: self.allocations,
            hits: self.hits,
            oit_allocations: self.oit_allocations,
            budget_evictions: self.budget_evictions,
            generation: self.generation,
            active_bytes: self.active.bytes(false),
            active_transient_bytes: self.active.bytes(true),
            idle_bytes: self
                .idle
                .as_ref()
                .and_then(|set| set.bytes(false))
                .unwrap_or(0),
            idle_transient_bytes: self
                .idle
                .as_ref()
                .and_then(|set| set.bytes(true))
                .unwrap_or(0),
        }
    }

    pub(crate) fn inventory(&self, collector: &mut Collector) {
        for view in self.active.views() {
            collector.view(TextureOwner::Attachment, view);
        }
        if let Some(idle) = &self.idle {
            for view in idle.views() {
                collector.view(TextureOwner::IdleAttachment, view);
            }
        }
    }
}
