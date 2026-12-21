mod capture;
mod view;

use std::collections::{BTreeMap, BTreeSet};
use std::mem::size_of;
use std::ops::Bound::{Excluded, Unbounded};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::streaming::cluster::{
    ClusterFeedbackStats, DispatchOrigin, FeedbackId, MipHint, QualifiedHint,
    feedback::{HintLane, HintResult, Offered},
};
use crate::streaming::ktx2::{self, PackedTexture, TextureVariantKey};
use crate::streaming::manifest::{CookedTexture, TextureVariant};
use crate::streaming::session::{
    AllocationId, OwnerId, ResidentLease, SessionError, StreamSession, TextureCandidate,
    TextureIntent, TextureTarget, TextureWait,
};
use crate::streaming::{
    Budget, Consumer, ConsumerId, Cost, Entry, PageLease, Priority, RequestId, ResourceKey,
    StreamError, TargetStamp,
};
use crate::upload::MipBytes;
use crate::{Scene, Scoped, TextureHandle};

use super::asset::{AssetCharge, cpu};
use super::selection::{self, DeviceFormats};
use super::{
    CookedAsset, CookedError, CookedInstance, MipReuse, Rejection, ResidentImage, ResidentInfo,
    TextureFailure, TextureLimits, TextureState, TextureStats,
};
use capture::{Admission, CaptureWait};
pub(crate) use view::Coverage;
use view::{CoverageState, VIEW_BINDING_BYTES};

pub(crate) struct ReadyChain {
    pub(crate) intent: Arc<TextureIntent>,
    pub(crate) levels: Vec<Arc<MipBytes>>,
    pub(crate) copy_source: Option<ResidentLease>,
    tables: AssetCharge,
    peak: (Cost, Cost),
}

pub(crate) struct ResidentChain {
    pub(crate) intent: Arc<TextureIntent>,
    pub(crate) lease: ResidentLease,
    pub(crate) epoch: u64,
    pub(crate) draw_gate: Arc<AtomicBool>,
    levels: Vec<Arc<MipBytes>>,
    _tables: AssetCharge,
    visible_use: bool,
    last_use: u64,
}

impl Drop for ResidentChain {
    fn drop(&mut self) {
        self.draw_gate.store(false, Ordering::Release);
    }
}

struct CheckedVariant {
    variant: TextureVariant,
    packed: PackedTexture,
    _charge: AssetCharge,
}

struct Logical {
    asset: CookedAsset,
    instance: CookedInstance,
    target: TextureTarget,
    index: u32,
    pbr: bool,
    manual: Option<u32>,
    environment: Option<u32>,
    observed: Option<u32>,
    stable: u8,
    suspended: bool,
    variant_index: usize,
    checked: Option<CheckedVariant>,
    ready: Option<ReadyChain>,
    resident: Option<ResidentChain>,
    tail: Option<ResidentChain>,
    failure: Option<TextureFailure>,
    terminal: bool,
    finer_failed: bool,
    mip_reuse_disabled: bool,
    blocked_goal: Option<u32>,
    wait: Option<Wait>,
    _charge: AssetCharge,
}

impl Logical {
    fn definition(&self) -> &CookedTexture {
        &self.asset.manifest().textures[self.index as usize]
    }

    fn coverage_dimensions(&self) -> [u32; 2] {
        self.checked
            .as_ref()
            .map_or(self.definition().target_dimensions, |choice| {
                choice.variant.base_dimensions
            })
    }

    fn desired(&self) -> Option<u32> {
        self.manual.or(self.environment).or(self.observed)
    }

    fn cancel_ready(&mut self) {
        if let Some(ready) = self.ready.take() {
            ready.intent.revoke();
        }
    }

    fn set_failure(
        &mut self,
        variant: Option<TextureVariantKey>,
        level: Option<u32>,
        reason: Rejection,
    ) {
        let failure = TextureFailure {
            variant,
            level,
            reason,
        };
        self.failure = Some(failure);
    }

    fn reject_variant(&mut self) -> bool {
        let dimensions = self.coverage_dimensions();
        self.wait = None;
        if let Some(resident) = &self.resident {
            self.blocked_goal = self.desired();
            self.finer_failed |= self
                .desired()
                .is_some_and(|base| base < resident.intent.key().key.part);
        } else {
            self.checked = None;
            if self.variant_index < self.definition().preferred.len() {
                self.variant_index += 1;
            } else {
                self.terminal = true;
            }
        }
        dimensions != self.coverage_dimensions()
    }

    fn replay(&self, variant: TextureVariant, level: usize) -> Option<Arc<MipBytes>> {
        self.resident.iter().chain(&self.tail).find_map(|resident| {
            let key = resident.intent.key().key;
            if key.variant != variant.key.variant {
                return None;
            }
            let slot = level.checked_sub(key.part as usize)?;
            resident.levels.get(slot).cloned()
        })
    }
}

enum Wait {
    Scheduler(u64),
    Capture(Box<CaptureWait>),
    Admission(Admission),
}

#[derive(Clone, Copy)]
struct Request {
    id: RequestId,
    stamp: TargetStamp,
    key: ResourceKey,
}

struct Capture {
    intent: Arc<TextureIntent>,
    levels: Vec<Option<Arc<MipBytes>>>,
    charge: AssetCharge,
    table_bytes: u64,
    retry_peak: CaptureWait,
    copy_source: Option<ResidentLease>,
}

enum Phase {
    Prefix {
        charge: AssetCharge,
        wait: CaptureWait,
    },
    Levels(Capture),
}

struct Build {
    handle: TextureHandle,
    target: TextureTarget,
    variant: TextureVariant,
    request: Option<Request>,
    phase: Phase,
}

enum BuildError {
    Fault(Rejection),
    Wait(Wait),
}

impl From<StreamError> for BuildError {
    fn from(error: StreamError) -> Self {
        Self::Fault(Rejection::Page(error))
    }
}

impl From<ktx2::Error> for BuildError {
    fn from(error: ktx2::Error) -> Self {
        Self::Fault(Rejection::Container(Arc::new(error)))
    }
}

impl From<CookedError> for BuildError {
    fn from(error: CookedError) -> Self {
        match error {
            CookedError::Scheduler(error) => error.into(),
            CookedError::TooLarge(reason) => Self::Fault(Rejection::TooLarge(reason)),
            _ => Self::Fault(Rejection::UploadRejected),
        }
    }
}

type TextureOpportunity = dyn Fn(Option<&TextureIntent>, bool) -> (bool, bool) + Send + Sync;

pub(super) struct Demand {
    owner: OwnerId,
    generation: u64,
    consumer_id: Option<ConsumerId>,
    opportunity: Option<Box<TextureOpportunity>>,
    upload_allowance: u64,
    receipt_available: bool,
    formats: DeviceFormats,
    global: Budget,
    device: Budget,
    retained: Budget,
    limits: TextureLimits,
    bindings: BTreeMap<TextureHandle, Logical>,
    environment: Option<TextureHandle>,
    blocked_groups: BTreeSet<u64>,
    groups_dirty: bool,
    cursor: Option<TextureHandle>,
    build: Option<Build>,
    coverage: CoverageState,
    coverage_revision: Option<u64>,
    binding_epoch: u64,
    request_epoch: u64,
    intent_epoch: u64,
    view_epoch: u64,
    feedback: Option<Box<HintLane<MipHint>>>,
    #[cfg(test)]
    cluster_cpu_exclusion: Option<ResourceKey>,
    stats: TextureStats,
}

impl Demand {
    pub(super) fn new(
        owner: OwnerId,
        generation: u64,
        (global, device, retained): (Budget, Budget, Budget),
        limits: TextureLimits,
        formats: DeviceFormats,
    ) -> Self {
        let stats = TextureStats {
            wanted: formats.wanted,
            offered: formats.caps.adapter_features,
            enabled: formats.caps.device_features,
            max_texture_dimension_2d: formats.caps.max_texture_dimension_2d,
            ..TextureStats::default()
        };
        Self {
            owner,
            generation,
            consumer_id: None,
            opportunity: None,
            upload_allowance: u64::MAX,
            receipt_available: true,
            global,
            device,
            retained,
            formats,
            limits,
            bindings: BTreeMap::new(),
            environment: None,
            blocked_groups: BTreeSet::new(),
            groups_dirty: false,
            cursor: None,
            build: None,
            coverage: CoverageState::default(),
            coverage_revision: Some(0),
            binding_epoch: 0,
            request_epoch: 0,
            intent_epoch: 0,
            view_epoch: 0,
            feedback: None,
            #[cfg(test)]
            cluster_cpu_exclusion: None,
            stats,
        }
    }

    pub(super) fn cluster_mip(
        &self,
        handle: TextureHandle,
        allocation: AllocationId,
        view_epoch: u64,
    ) -> Option<MipHint> {
        let logical = self.bindings.get(&handle)?;
        let resident = logical.resident.as_ref()?;
        let choice = logical.checked.as_ref()?;
        if allocation != resident.lease.id()
            || view_epoch != resident.epoch
            || logical.suspended
            || logical.terminal
            || logical.finer_failed
            || !resident.intent.current()
            || !resident.visible_use
        {
            return None;
        }
        let source_base = resident.intent.key().key.part;
        let next_base = selection::source_base(
            &choice.packed,
            choice.variant,
            Some(source_base),
            source_base.checked_sub(1)?,
        )?;
        if logical.replay(choice.variant, next_base as usize).is_some() {
            return None;
        }
        let key = choice.packed.mip_address(next_base as usize)?;
        let stored = choice.packed.mip_entry(next_base as usize)?.stored;
        Some(MipHint {
            texture: handle,
            binding: logical.target.binding_epoch,
            revision: logical.target.logical_revision,
            allocation,
            view_epoch,
            source_base,
            next_base,
            dimensions: choice.variant.base_dimensions,
            key,
            stored,
        })
    }

    fn cluster_offer_live(&self, offer: Offered<MipHint>) -> bool {
        let hint = offer.hint;
        offer.source.frame.owner == self.owner
            && offer.source.frame.device_generation == self.generation
            && self
                .cluster_mip(hint.texture, hint.allocation, hint.view_epoch)
                .is_some_and(|live| {
                    live.binding == hint.binding
                        && live.revision == hint.revision
                        && live.source_base == hint.source_base
                        && live.next_base == hint.next_base
                        && live.dimensions == hint.dimensions
                        && live.key == hint.key
                        && live.stored == hint.stored
                })
    }

    pub(super) fn offer_cluster(
        &mut self,
        hint: QualifiedHint<MipHint>,
        source: FeedbackId,
    ) -> HintResult {
        let offer = Offered {
            key: hint.target.key,
            stored: hint.target.stored,
            hint: hint.target,
            bit: hint.bit,
            source,
        };
        if !self.cluster_offer_live(offer) {
            return HintResult::Stale;
        }
        if HintLane::open(&mut self.feedback, &self.global, &self.retained).is_none() {
            return HintResult::Capacity;
        }
        self.feedback
            .as_mut()
            .map_or(HintResult::Capacity, |lane| lane.offer(offer))
    }

    pub(super) fn cluster_dispatch_stats(&self) -> ClusterFeedbackStats {
        self.feedback
            .as_deref()
            .map_or_else(ClusterFeedbackStats::default, HintLane::stats)
    }

    pub(super) fn clear_cluster_hints(&mut self) {
        self.feedback = None;
    }

    #[cfg(test)]
    pub(super) fn lock_cluster_cpu(&mut self, key: ResourceKey) -> bool {
        self.cluster_cpu_exclusion = Some(key);
        self.cluster_cpu_locked(key)
    }

    #[cfg(test)]
    pub(super) fn cluster_cpu_locked(&self, key: ResourceKey) -> bool {
        self.cluster_cpu_exclusion == Some(key)
    }

    fn consumer<'a>(&self, session: &'a StreamSession) -> Result<&'a Consumer, CookedError> {
        let consumer = session.texture_consumer();
        if session.owner() != self.owner || self.consumer_id.is_some_and(|id| id != consumer.id()) {
            return Err(CookedError::WrongOwner);
        }
        if session.device_generation() != Some(self.generation) {
            return Err(CookedError::StaleTarget);
        }
        Ok(consumer)
    }

    pub(super) fn bind(
        &mut self,
        session: &StreamSession,
        scene: &Scene,
        instance: &CookedInstance,
    ) -> Result<(), CookedError> {
        let consumer = self.consumer(session)?;
        let asset = scene.cooked_install(instance)?;
        asset.check_source(consumer)?;
        let mut count = 0;
        for (index, scoped) in instance.textures().iter().enumerate() {
            let handle = scene.resolve(*scoped)?;
            let binding = scene
                .cooked_texture(handle)
                .ok_or(CookedError::StaleTarget)?;
            if binding.index as usize != index || !Arc::ptr_eq(&binding.asset.0, &asset.0) {
                return Err(CookedError::StaleTarget);
            }
            if let Some(previous) = self.bindings.get(&handle) {
                if !Arc::ptr_eq(&previous.instance.0, &instance.0)
                    || previous.target.logical_revision != binding.revision
                {
                    return Err(CookedError::StaleTarget);
                }
            } else {
                count += 1;
            }
        }
        if count == 0 {
            return Ok(());
        }
        if self.bindings.len().saturating_add(count) > self.limits.max_textures as usize
            || scene.cooked_install(instance)?.manifest().materials.len()
                > self.limits.max_materials as usize
        {
            return Err(SessionError::Capacity.into());
        }
        let epoch = self
            .binding_epoch
            .checked_add(1)
            .ok_or(SessionError::IdentityExhausted)?;
        let bytes_per_binding = (4 * size_of::<Logical>()
            + size_of::<CheckedVariant>()
            + size_of::<Build>()
            + size_of::<CaptureWait>()
            + 12 * size_of::<TextureFailure>()
            + 128) as u64
            + u64::from(self.limits.max_views) * VIEW_BINDING_BYTES;
        let bytes = bytes_per_binding
            .checked_mul(count as u64)
            .ok_or(CookedError::TooLarge("texture binding"))?;
        if !fits(&self.retained, cpu(bytes)) {
            return Err(CookedError::TooLarge("texture binding retention"));
        }
        let mut charge = AssetCharge::capture(consumer, &self.retained, bytes, 0, true)?;
        let mut pending = Vec::new();
        pending
            .try_reserve_exact(count)
            .map_err(|_| StreamError::Allocation)?;
        for (index, scoped) in instance.textures().iter().enumerate() {
            let handle = scoped.handle();
            if self.bindings.contains_key(&handle) {
                continue;
            }
            let info = scene
                .cooked_texture(handle)
                .ok_or(CookedError::StaleTarget)?;
            let pbr = asset.manifest().materials.iter().any(|material| {
                let slots = material.bindings;
                [
                    slots.base_color,
                    slots.metallic_roughness,
                    slots.normal,
                    slots.occlusion,
                    slots.emissive,
                ]
                .into_iter()
                .flatten()
                .any(|binding| binding.texture == info.index)
            });
            pending.push((
                handle,
                Logical {
                    asset: asset.clone(),
                    instance: instance.clone(),
                    target: TextureTarget {
                        scene_id: scene.id(),
                        slot: handle.index(),
                        generation: handle.generation(),
                        logical_revision: info.revision,
                        device_generation: self.generation,
                        binding_epoch: epoch,
                    },
                    index: index as u32,
                    pbr,
                    manual: None,
                    environment: None,
                    observed: None,
                    stable: 0,
                    suspended: false,
                    variant_index: 0,
                    checked: None,
                    ready: None,
                    resident: None,
                    tail: None,
                    failure: None,
                    terminal: false,
                    finer_failed: false,
                    mip_reuse_disabled: false,
                    blocked_goal: None,
                    wait: None,
                    _charge: charge.split(bytes_per_binding)?,
                },
            ));
        }
        self.bindings.extend(pending);
        self.consumer_id = Some(consumer.id());
        if self.opportunity.is_none() {
            self.opportunity = Some(Box::new(session.texture_opportunity(self.generation)));
        }
        self.binding_epoch = epoch;
        self.invalidate_coverage();
        Ok(())
    }

    pub(super) fn unbind(
        &mut self,
        session: &StreamSession,
        scene: &Scene,
        instance: &CookedInstance,
    ) -> bool {
        if self.consumer(session).is_err() {
            return false;
        }
        let mut removed = false;
        for scoped in instance.textures() {
            let handle = scoped.handle();
            if self.bindings.get(&handle).is_some_and(|binding| {
                binding.target.scene_id == scene.id()
                    && Arc::ptr_eq(&binding.instance.0, &instance.0)
            }) {
                self.remove(session.texture_consumer(), handle);
                removed = true;
            }
        }
        removed
    }

    fn remove(&mut self, consumer: &Consumer, handle: TextureHandle) {
        self.cancel_build(consumer, handle);
        if let Some(mut removed) = self.bindings.remove(&handle) {
            removed.cancel_ready();
            self.groups_dirty = true;
            if removed.resident.is_some() {
                self.bump_selection();
            }
        }
        self.coverage.remove_binding(handle);
        if self.bindings.is_empty() {
            self.coverage = CoverageState::default();
        }
        self.invalidate_coverage();
    }

    fn invalidate_coverage(&mut self) {
        self.coverage_revision = self
            .coverage_revision
            .and_then(|revision| revision.checked_add(1));
        self.coverage.invalidate();
        self.groups_dirty = true;
    }

    pub(super) fn coverage_revision(&self) -> Option<u64> {
        self.coverage_revision
    }

    pub(super) fn validate(
        &mut self,
        session: &StreamSession,
        scene: &Scene,
        generation: u64,
    ) -> bool {
        let consumer = session.texture_consumer();
        if self.consumer_id.is_some_and(|id| id != consumer.id()) {
            return false;
        }
        let before = self.stats.selection_revision;
        if generation != self.generation {
            self.invalidate(session);
            return before != self.stats.selection_revision;
        }
        let mut cursor = None;
        while let Some((&handle, logical)) = next_binding(&self.bindings, cursor) {
            cursor = Some(handle);
            let current = scene.id() == logical.target.scene_id
                && scene.cooked_install(&logical.instance).is_ok()
                && scene.cooked_texture(handle).is_some_and(|binding| {
                    binding.index == logical.index
                        && binding.revision == logical.target.logical_revision
                })
                && logical.asset.check_source(consumer).is_ok();
            if !current {
                self.remove(consumer, handle);
            }
        }
        before != self.stats.selection_revision
    }

    pub(super) fn invalidate(&mut self, session: &StreamSession) {
        let consumer = session.texture_consumer();
        if self.consumer_id.is_some_and(|id| id != consumer.id()) {
            return;
        }
        while let Some((&handle, _)) = self.bindings.first_key_value() {
            self.remove(consumer, handle);
        }
        self.coverage = CoverageState::default();
    }

    pub(super) fn explicit(
        &mut self,
        session: &StreamSession,
        scene: &Scene,
        texture: Scoped<TextureHandle>,
        base: Option<u32>,
    ) -> Result<(), CookedError> {
        let consumer = self.consumer(session)?;
        let handle = scene.resolve(texture)?;
        let binding = scene
            .cooked_texture(handle)
            .ok_or(CookedError::StaleTarget)?;
        let target = self
            .bindings
            .get_mut(&handle)
            .ok_or(CookedError::StaleTarget)?;
        if target.target.scene_id != scene.id()
            || target.target.logical_revision != binding.revision
        {
            return Err(CookedError::StaleTarget);
        }
        if base.is_some_and(|base| base >= u32::BITS) {
            return Err(CookedError::TooLarge("requested texture base"));
        }
        if target.manual != base || (base.is_some() && target.suspended) {
            target.manual = base;
            target.suspended = false;
            if target.terminal {
                target.variant_index = 0;
            }
            target.terminal = false;
            target.finer_failed = false;
            target.blocked_goal = None;
            target.wait = None;
            target.cancel_ready();
            self.cancel_build(consumer, handle);
            consumer.service_notifier()();
        }
        Ok(())
    }

    pub(super) fn set_environment(
        &mut self,
        session: &StreamSession,
        selection: Option<(TextureHandle, u32)>,
    ) -> bool {
        let Ok(consumer) = self.consumer(session) else {
            return false;
        };
        let selection = selection.filter(|(handle, _)| self.bindings.contains_key(handle));
        let next = selection.map(|(handle, _)| handle);
        let previous =
            std::mem::replace(&mut self.environment, next).filter(|handle| Some(*handle) != next);
        let mut changed = false;
        for (handle, base) in previous.into_iter().map(|handle| (handle, None)).chain(
            selection
                .into_iter()
                .map(|(handle, base)| (handle, Some(base))),
        ) {
            let Some(logical) = self.bindings.get_mut(&handle) else {
                continue;
            };
            let old = logical.desired();
            logical.environment = base;
            if old != logical.desired() {
                logical.suspended = false;
                if logical.terminal {
                    logical.variant_index = 0;
                }
                logical.terminal = false;
                logical.finer_failed = false;
                logical.blocked_goal = None;
                logical.wait = None;
                logical.cancel_ready();
                self.cancel_build(consumer, handle);
                changed = true;
            }
        }
        if changed {
            self.groups_dirty = true;
            consumer.service_notifier()();
        }
        changed
    }

    pub(super) fn set_limits(&mut self, consumer: &Consumer, limits: TextureLimits) {
        self.limits = limits;
        if let Some(build) = &self.build {
            let handle = build.handle;
            if build
                .request
                .and_then(|request| consumer.entry(request.key))
                .is_some_and(|entry| entry.decoded > self.limits.max_page_bytes)
                || matches!(&build.phase, Phase::Levels(capture) if !self.fits_limits(&capture.intent))
            {
                self.cancel_build(consumer, handle);
            }
        }
        let upload = self.limits.max_upload_bytes;
        let chain = self.limits.max_chain_bytes;
        for logical in self.bindings.values_mut() {
            logical.wait = None;
            if logical.ready.as_ref().is_some_and(|ready| {
                ready.intent.bytes() > chain || ready.intent.frame_upload_bytes() > upload
            }) {
                logical.cancel_ready();
            }
            let retry = logical.failure.as_ref().is_some_and(|failure| {
                matches!(
                    failure.reason,
                    Rejection::TooLarge(_) | Rejection::Budget | Rejection::Capacity
                )
            });
            if retry {
                if logical.terminal {
                    logical.variant_index = 0;
                }
                logical.terminal = false;
                logical.finer_failed = false;
                logical.blocked_goal = None;
                logical.wait = None;
            }
        }
        self.groups_dirty = true;
        consumer.service_notifier()();
    }

    fn visible_group_ready(&self, logical: &Logical) -> bool {
        !self.coverage.incomplete
            && !self.blocked_groups.contains(&logical.target.binding_epoch)
            && logical
                .resident
                .as_ref()
                .is_some_and(|resident| resident.visible_use)
    }

    fn reconcile_groups(&mut self) {
        if !self.groups_dirty {
            return;
        }
        self.blocked_groups.clear();
        for logical in self.bindings.values() {
            if logical.observed.is_some()
                && !logical.terminal
                && logical
                    .resident
                    .as_ref()
                    .is_none_or(|resident| !resident.visible_use)
            {
                self.blocked_groups.insert(logical.target.binding_epoch);
            }
        }
        self.groups_dirty = false;
    }

    fn requested_work(&self, logical: &Logical) -> bool {
        let Some(desired) = logical.desired() else {
            return false;
        };
        if logical.suspended
            || logical.terminal
            || logical.ready.is_some()
            || logical.blocked_goal == Some(desired)
        {
            return false;
        }
        let Some(resident) = &logical.resident else {
            return true;
        };
        let Some(choice) = &logical.checked else {
            return false;
        };
        let current = resident.intent.key().key.part;
        if desired < current {
            return !logical.finer_failed
                && selection::source_base(&choice.packed, choice.variant, Some(current), desired)
                    .is_some()
                && (self.visible_group_ready(logical)
                    || (logical.environment.is_some() && resident.visible_use));
        }
        (logical.manual.is_some()
            || logical.environment.is_some()
            || (logical.stable >= 3 && !self.coverage.incomplete))
            && selection::source_base(&choice.packed, choice.variant, Some(current), desired)
                .is_some()
    }

    pub(super) fn set_upload_allowance(&mut self, bytes: u64) {
        self.upload_allowance = bytes;
    }

    pub(super) fn set_receipt_available(&mut self, available: bool) {
        self.receipt_available = available;
    }

    fn frame_available(&self, arm: bool) -> bool {
        self.receipt_available
            && self
                .opportunity
                .as_ref()
                .is_none_or(|query| query(None, arm).0)
    }

    fn can_stage(&self, ready: &ReadyChain) -> bool {
        ready.intent.current()
            && self.admission_available(Admission::new(
                ready.intent.frame_upload_bytes(),
                ready.peak,
            ))
            && self.opportunity.as_ref().is_none_or(|query| {
                let (frame, pinned) = query(Some(&ready.intent), false);
                frame && !pinned
            })
    }

    fn has_capture_slot(&self) -> bool {
        self.ready().count() < self.ready_capacity()
            || (self.frame_available(false) && !self.ready().any(|ready| self.can_stage(ready)))
    }

    pub(super) fn runnable(&self) -> bool {
        self.groups_dirty
            || self.build.as_ref().map_or_else(
                || self.next_work(None).is_some(),
                |build| build.request.is_none(),
            )
    }

    fn ready_capacity(&self) -> usize {
        // One independent CPU-ready candidate can coexist with a frame-blocked
        // candidate even at the smallest per-frame admission limit.
        self.limits
            .max_candidates_per_frame
            .saturating_add(1)
            .min(self.limits.max_textures) as usize
    }

    fn next_work(&self, consumer: Option<&Consumer>) -> Option<TextureHandle> {
        if !self.has_capture_slot() {
            return None;
        }
        let mut sweep = None;
        let mut passes = |handle: TextureHandle, logical: &Logical| {
            #[cfg(test)]
            if let Some(resident) = &logical.resident
                && let Some(hint) = self.cluster_mip(handle, resident.lease.id(), resident.epoch)
                && logical
                    .desired()
                    .is_some_and(|desired| desired < hint.source_base)
                && self.cluster_cpu_locked(hint.key)
                && self.feedback.as_ref().is_none_or(|lane| {
                    !lane
                        .offered()
                        .any(|offer| offer.key == hint.key && self.cluster_offer_live(offer))
                })
            {
                return false;
            }
            self.requested_work(logical)
                && match logical.wait.as_ref() {
                    None => true,
                    Some(Wait::Scheduler(epoch)) => {
                        consumer.is_some_and(|consumer| consumer.capacity_epoch() != *epoch)
                    }
                    Some(Wait::Capture(wait)) => sweep
                        .get_or_insert_with(|| self.capture_sweep(consumer, false))
                        .available(handle, logical, **wait),
                    Some(Wait::Admission(admission)) => self.admission_available(*admission),
                }
        };
        let cursor = self.cursor;
        let circular = || {
            self.bindings
                .range((cursor.map_or(Unbounded, Excluded), Unbounded))
                .chain(
                    self.bindings
                        .range(..)
                        .take_while(|&(&handle, _)| cursor.is_some_and(|cursor| handle <= cursor)),
                )
        };
        let tail = circular().find_map(|(&handle, logical)| {
            (logical.resident.is_none() && passes(handle, logical)).then_some(handle)
        });
        if let Some(handle) = tail {
            return Some(handle);
        }
        if let Some(lane) = &self.feedback {
            for offer in lane.offered() {
                let hint = offer.hint;
                if self.cluster_offer_live(offer)
                    && self.bindings.get(&hint.texture).is_some_and(|logical| {
                        logical.manual.is_none()
                            && logical
                                .desired()
                                .is_some_and(|desired| desired < hint.source_base)
                            && passes(hint.texture, logical)
                    })
                {
                    return Some(hint.texture);
                }
            }
        }
        circular().find_map(|(&handle, logical)| {
            (logical.resident.is_some() && passes(handle, logical)).then_some(handle)
        })
    }

    pub(super) fn owns(&self, consumer: &Consumer) -> bool {
        self.consumer_id == Some(consumer.id())
    }

    pub(super) fn may_advance(&self, consumer: &Consumer) -> bool {
        self.owns(consumer)
            && (self.groups_dirty
                || self.build.as_ref().map_or_else(
                    || self.next_work(Some(consumer)).is_some(),
                    |build| build.request.is_none(),
                ))
    }

    pub(super) fn advance(&mut self, consumer: &Consumer) -> bool {
        if self.consumer_id != Some(consumer.id()) {
            return false;
        }
        self.reconcile_groups();
        if let Some(mut lane) = self.feedback.take() {
            lane.retain_offers(|offer| self.cluster_offer_live(offer));
            self.feedback = Some(lane);
        }
        if let Some(build) = self.build.take() {
            if build.request.is_some() {
                self.build = Some(build);
                return false;
            }
            self.advance_build(consumer, build);
            return self.runnable()
                || (self.build.is_none() && self.next_work(Some(consumer)).is_some());
        }
        let Some(handle) = self.next_work(Some(consumer)) else {
            return false;
        };
        self.cursor = Some(handle);
        let Some(mut logical) = self.bindings.remove(&handle) else {
            return false;
        };
        logical.wait = None;
        if logical.observed.is_some() && logical.stable == 1 && logical.resident.is_some() {
            // A submitted visible tail and one independent bounded CPU pass
            // confirm the same coverage without manufacturing another frame.
            logical.stable = 2;
        }
        let result = self.start(consumer, handle, &mut logical);
        self.bindings.insert(handle, logical);
        match result {
            Ok(Some(build)) => self.advance_build(consumer, build),
            Ok(None) => {}
            Err((variant, level, error)) => self.fail(consumer, handle, variant, level, error),
        }
        self.may_advance(consumer)
    }

    fn start(
        &mut self,
        consumer: &Consumer,
        handle: TextureHandle,
        logical: &mut Logical,
    ) -> Result<Option<Build>, (Option<TextureVariantKey>, Option<u32>, BuildError)> {
        logical
            .asset
            .check_source(consumer)
            .map_err(|error| (None, None, error.into()))?;
        let Some(choice) = &logical.checked else {
            let candidate = logical
                .definition()
                .candidates()
                .nth(logical.variant_index)
                .map(|variant| variant.key);
            let variant = selection::select(
                logical.definition(),
                logical.variant_index,
                logical.pbr,
                &self.formats,
                consumer,
                logical.asset.source(),
                self.limits.manifest.ktx2,
            )
            .map_err(|why| (candidate, None, BuildError::Fault(why)))?;
            let Some(variant) = variant else {
                return Err((None, None, BuildError::Fault(Rejection::NoUsableVariant)));
            };
            return self
                .start_prefix(consumer, handle, logical, variant)
                .map(Some)
                .map_err(|error| (Some(variant.key), None, error));
        };
        let Some(desired) = logical.desired() else {
            return Ok(None);
        };
        let current = logical
            .resident
            .as_ref()
            .map(|resident| resident.intent.key().key.part);
        let base = selection::source_base(&choice.packed, choice.variant, current, desired);
        let Some(base) = base else {
            if current.is_none() {
                return Err((
                    Some(choice.variant.key),
                    Some(choice.variant.tail_base),
                    BuildError::Fault(Rejection::UnsupportedSampling),
                ));
            }
            return Ok(None);
        };
        // The retained authored tail already owns exactly the requested view.
        // Reuse it only when it actually replaces the finer physical selection.
        if self.limits.mip_reuse == MipReuse::CompressedSuffix
            && self.stats.selection_revision != u64::MAX
            && current.is_some_and(|current| base > current)
            && logical.tail.as_ref().is_some_and(|tail| {
                let key = tail.intent.key();
                tail.intent.copy_src()
                    && tail.intent.target() == logical.target
                    && tail.intent.encoding() == choice.variant.encoding
                    && key.source == logical.asset.source()
                    && key.key == choice.variant.key.mip_key(base)
            })
        {
            let epoch = self
                .allocate_view_epoch()
                .map_err(|error| (Some(choice.variant.key), Some(base), error.into()))?;
            if let Some(mut tail) = logical.tail.take() {
                tail.epoch = epoch;
                tail.draw_gate = Arc::new(AtomicBool::new(true));
                logical.resident = Some(tail);
                self.groups_dirty = true;
                self.bump_selection();
                return Ok(None);
            }
        }
        self.start_chain(consumer, handle, logical, choice, base)
            .map(Some)
            .map_err(|error| (Some(choice.variant.key), Some(base), error))
    }

    fn fits_limits(&self, intent: &TextureIntent) -> bool {
        intent.bytes() <= self.limits.max_chain_bytes
            && intent.frame_upload_bytes() <= self.limits.max_upload_bytes
    }

    fn check_page(
        &self,
        consumer: &Consumer,
        entry: Entry,
        priority: Priority,
    ) -> Result<(), BuildError> {
        let limits = consumer.limits();
        let root = priority == Priority::ROOT;
        let lane_limit = if root {
            limits.max_root_bytes
        } else {
            limits.max_page_bytes
        };
        if entry.decoded > self.limits.max_page_bytes
            || entry.decoded > lane_limit
            || (!root
                && [
                    limits.max_deliveries,
                    limits.max_jobs,
                    limits.max_subscriptions,
                ]
                .contains(&1))
        {
            return Err(BuildError::Fault(Rejection::TooLarge("cooked page body")));
        }
        Ok(())
    }

    fn advance_build(&mut self, consumer: &Consumer, mut build: Build) {
        let level = build.missing();
        match self.request_page(consumer, &mut build, level) {
            Ok(false) => {
                if let Phase::Levels(capture) = build.phase {
                    self.finish_chain(consumer, build.handle, build.variant, capture);
                }
            }
            Ok(true) => self.build = Some(build),
            Err(error) => self.fail(
                consumer,
                build.handle,
                Some(build.variant.key),
                level.map(|v| v as u32),
                error,
            ),
        }
    }

    fn request_page(
        &mut self,
        consumer: &Consumer,
        build: &mut Build,
        level: Option<usize>,
    ) -> Result<bool, BuildError> {
        let logical = self
            .bindings
            .get(&build.handle)
            .ok_or(BuildError::Fault(Rejection::Superseded))?;
        if logical.target != build.target || logical.desired().is_none() {
            return Err(BuildError::Fault(Rejection::Superseded));
        }
        let (key, priority) = match (&build.phase, level) {
            (Phase::Prefix { .. }, _) => (
                ResourceKey {
                    source: logical.asset.source(),
                    key: build.variant.key.prefix_key(),
                },
                Priority::ROOT,
            ),
            (Phase::Levels(_), Some(level)) => {
                let choice = logical
                    .checked
                    .as_ref()
                    .ok_or(BuildError::Fault(Rejection::Superseded))?;
                let key = choice
                    .packed
                    .mip_address(level)
                    .ok_or(ktx2::Error::Invalid("mip address"))?;
                let entry = *choice
                    .packed
                    .mip_entry(level)
                    .ok_or(ktx2::Error::Directory(key.key))?;
                (
                    key,
                    mip_priority(consumer, logical.resident.is_none(), entry),
                )
            }
            (Phase::Levels(_), None) => return Ok(false),
        };
        let epoch =
            self.request_epoch
                .checked_add(1)
                .ok_or(BuildError::Fault(Rejection::TooLarge(
                    "texture request serial",
                )))?;
        let stamp = TargetStamp {
            scene_id: build.target.scene_id,
            slot: build.target.slot,
            generation: build.target.generation,
            logical_revision: build.target.logical_revision,
            device_generation: build.target.device_generation,
            request_epoch: epoch,
        };
        let observed = consumer.capacity_epoch();
        let mut origin = DispatchOrigin::Cpu;
        if let Some(lane) = &self.feedback
            && logical.desired().is_some_and(|goal| {
                logical
                    .resident
                    .as_ref()
                    .is_some_and(|resident| goal < resident.intent.key().key.part)
            })
            && let Some(offer) = lane.offered().find(|offer| {
                offer.key == key
                    && offer.hint.texture == build.handle
                    && self.cluster_offer_live(*offer)
            })
        {
            origin = offer.origin();
        }
        #[cfg(test)]
        assert!(!self.cluster_cpu_locked(key) || matches!(origin, DispatchOrigin::Gpu(..)));
        let id = match consumer.request_cooked(key, stamp, priority) {
            Ok(id) => id,
            Err(StreamError::Backpressure) => {
                consumer.wake_on_capacity_change(observed)?;
                return Err(BuildError::Wait(Wait::Scheduler(observed)));
            }
            Err(StreamError::TooLarge) => {
                return Err(BuildError::Fault(Rejection::TooLarge(
                    "worker page admission",
                )));
            }
            Err(error) => return Err(error.into()),
        };
        #[cfg(test)]
        crate::streaming::cluster::dispatch_audit::record_dispatch(key, id, origin);
        self.request_epoch = epoch;
        if let Some(lane) = &mut self.feedback {
            lane.dispatched(key, origin, id);
        }
        build.request = Some(Request { id, stamp, key });
        Ok(true)
    }

    pub(super) fn deliver(
        &mut self,
        consumer: &Consumer,
        id: RequestId,
        stamp: TargetStamp,
        key: ResourceKey,
        page: Result<PageLease, StreamError>,
    ) {
        let expected = self.build.as_ref().and_then(|build| build.request);
        if self.consumer_id != Some(consumer.id())
            || !expected.is_some_and(|request| {
                request.id == id && request.stamp == stamp && request.key == key
            })
        {
            if let Ok(page) = page {
                self.stats.discarded_late_bytes = self
                    .stats
                    .discarded_late_bytes
                    .saturating_add(page.bytes().len() as u64);
            }
            return;
        }
        let Some(mut build) = self.build.take() else {
            return;
        };
        build.request = None;
        let level = build.missing();
        let result = match page {
            Ok(page) => self.accept_page(consumer, &mut build, level, &page),
            Err(StreamError::Backpressure) => {
                let wait = self.late_capture_wait(consumer, &build);
                Err(BuildError::Wait(Wait::Capture(Box::new(wait))))
            }
            Err(error) => Err(error.into()),
        };
        if let Some(lane) = &mut self.feedback {
            lane.delivered(key, id, result.is_ok());
        }
        match result {
            Ok(true) => self.build = Some(build),
            Ok(false) => {}
            Err(error) => self.fail(
                consumer,
                build.handle,
                Some(build.variant.key),
                level.map(|value| value as u32),
                error,
            ),
        }
    }

    fn accept_page(
        &mut self,
        consumer: &Consumer,
        build: &mut Build,
        level: Option<usize>,
        page: &PageLease,
    ) -> Result<bool, BuildError> {
        let logical = self
            .bindings
            .get_mut(&build.handle)
            .ok_or(BuildError::Fault(Rejection::Superseded))?;
        if logical.target != build.target {
            return Err(BuildError::Fault(Rejection::Superseded));
        }
        logical.asset.check_source(consumer)?;
        match &mut build.phase {
            Phase::Prefix { charge, .. } => {
                let packed = PackedTexture::from_prefix_lease(
                    logical.asset.source(),
                    build.variant.key,
                    build.variant.encoding,
                    build.variant.blob_len,
                    self.limits.manifest.ktx2,
                    page,
                    |key| consumer.entry(key),
                )?;
                build
                    .variant
                    .check_packed(&packed)
                    .map_err(|error| BuildError::Fault(Rejection::Variant(Arc::new(error))))?;
                self.stats.metadata_bytes = self
                    .stats
                    .metadata_bytes
                    .saturating_add(page.bytes().len() as u64);
                let dimensions = logical.coverage_dimensions();
                logical.checked = Some(CheckedVariant {
                    variant: build.variant,
                    packed,
                    _charge: charge.split(charge.bytes())?,
                });
                if dimensions != logical.coverage_dimensions() {
                    self.invalidate_coverage();
                }
                Ok(false)
            }
            Phase::Levels(capture) => {
                let level = level.ok_or(ktx2::Error::Invalid("unexpected complete mip chain"))?;
                let choice = logical
                    .checked
                    .as_ref()
                    .ok_or(BuildError::Fault(Rejection::Superseded))?;
                let bytes = choice.packed.mip_bytes(level, page)?;
                let len = bytes.len() as u64;
                let fresh = page.fresh_read_bytes();
                self.stats.delivered_mip_bytes = self.stats.delivered_mip_bytes.saturating_add(len);
                self.stats.fresh_mip_bytes = self.stats.fresh_mip_bytes.saturating_add(fresh);
                self.stats.shared_mip_bytes = self
                    .stats
                    .shared_mip_bytes
                    .saturating_add(len.saturating_sub(fresh));
                let (global, retained) = capture.charge.split(mip_charge(len)?)?.into_tokens();
                let mip = MipBytes::copy_from_retained(bytes, global, retained)
                    .map_err(|_| BuildError::Fault(Rejection::TooLarge("mip allocation")))?;
                let local = level - capture.intent.key().key.part as usize;
                capture.levels[local] = Some(mip);
                self.stats.captured_mip_bytes = self.stats.captured_mip_bytes.saturating_add(len);
                Ok(true)
            }
        }
    }

    fn finish_chain(
        &mut self,
        consumer: &Consumer,
        handle: TextureHandle,
        variant: TextureVariant,
        mut capture: Capture,
    ) {
        let base = capture.intent.key().key.part;
        let result = (|| -> Result<ReadyChain, CookedError> {
            let tables = capture.charge.split(capture.table_bytes)?;
            let mut levels = Vec::new();
            levels
                .try_reserve_exact(capture.levels.len())
                .map_err(|_| StreamError::Allocation)?;
            for mip in capture.levels {
                levels.push(mip.ok_or(CookedError::NoUsableVariant)?);
            }
            let peak = capture
                .intent
                .admission_peak(consumer, true)
                .ok_or(CookedError::TooLarge("texture peak"))?;
            Ok(ReadyChain {
                intent: capture.intent,
                peak,
                levels,
                copy_source: capture.copy_source,
                tables,
            })
        })();
        match result {
            Ok(ready) => {
                if let Some(logical) = self.bindings.get_mut(&handle) {
                    logical.ready = Some(ready);
                }
                consumer.service_notifier()();
            }
            Err(error) => self.fail(
                consumer,
                handle,
                Some(variant.key),
                Some(base),
                error.into(),
            ),
        }
    }

    fn fail(
        &mut self,
        consumer: &Consumer,
        handle: TextureHandle,
        variant: Option<TextureVariantKey>,
        level: Option<u32>,
        error: BuildError,
    ) {
        let Some(logical) = self.bindings.get_mut(&handle) else {
            return;
        };
        if let BuildError::Wait(wait) = error {
            let reason = match wait {
                Wait::Scheduler(_) => Rejection::Capacity,
                Wait::Capture(_) | Wait::Admission(_) => Rejection::Budget,
            };
            logical.set_failure(variant, level, reason);
            logical.wait = Some(wait);
            return;
        } else if let BuildError::Fault(why) = error {
            if matches!(why, Rejection::Superseded) {
                return;
            }
            logical.set_failure(variant, level, why);
            self.stats.faults = self.stats.faults.saturating_add(1);
        }
        if logical.reject_variant() {
            self.invalidate_coverage();
        }
        self.groups_dirty = true;
        consumer.service_notifier()();
    }

    fn cancel_build(&mut self, consumer: &Consumer, handle: TextureHandle) {
        if !self
            .build
            .as_ref()
            .is_some_and(|build| build.handle == handle)
        {
            return;
        }
        if let Some(build) = self.build.take() {
            if let Some(lane) = &mut self.feedback {
                lane.retain(|offer| offer.hint.texture != handle);
            }
            if let Some(request) = build.request {
                consumer.cancel(request.id);
            }
            if let Phase::Levels(capture) = build.phase {
                capture.intent.revoke();
            }
        }
    }

    pub(super) fn ready(&self) -> impl Iterator<Item = &ReadyChain> {
        self.bindings
            .values()
            .filter_map(|logical| logical.ready.as_ref())
    }

    pub(super) fn next_ready_after(
        &self,
        previous: Option<(bool, TextureHandle)>,
        start: Option<TextureHandle>,
    ) -> Option<&ReadyChain> {
        use std::ops::Bound::Included;

        for detail in [false, true] {
            if previous.is_some_and(|(last_detail, _)| last_detail && !detail) {
                continue;
            }
            let previous = previous
                .filter(|(last_detail, _)| *last_detail == detail)
                .map(|(_, handle)| handle);
            let matches =
                |logical: &Logical| logical.resident.is_some() == detail && logical.ready.is_some();
            if previous
                .zip(start)
                .is_none_or(|(previous, start)| previous > start)
                && let Some((_, logical)) = self
                    .bindings
                    .range((previous.or(start).map_or(Unbounded, Excluded), Unbounded))
                    .find(|(_, logical)| matches(logical))
            {
                return logical.ready.as_ref();
            }
            if let Some(start) = start {
                let from = previous.filter(|previous| *previous <= start);
                if let Some((_, logical)) = self
                    .bindings
                    .range((from.map_or(Unbounded, Excluded), Included(start)))
                    .find(|(_, logical)| matches(logical))
                {
                    return logical.ready.as_ref();
                }
            }
        }
        None
    }

    pub(super) fn resident(&self, handle: TextureHandle) -> Option<&ResidentChain> {
        self.bindings.get(&handle)?.resident.as_ref()
    }

    pub(super) fn proposal_current(&self, intent: &Arc<TextureIntent>) -> bool {
        let target = intent.target();
        let handle = TextureHandle::from_raw_parts(target.slot, target.generation);
        intent.current()
            && self.bindings.get(&handle).is_some_and(|logical| {
                logical.target == target
                    && logical
                        .ready
                        .as_ref()
                        .is_some_and(|ready| Arc::ptr_eq(intent, &ready.intent))
            })
    }

    pub(super) fn carry_view_epoch(&mut self, floor: u64) -> u64 {
        self.view_epoch = self.view_epoch.max(floor);
        self.view_epoch
    }

    pub(super) fn allocate_view_epoch(&mut self) -> Result<u64, CookedError> {
        self.view_epoch = self
            .view_epoch
            .checked_add(1)
            .ok_or(SessionError::IdentityExhausted)?;
        Ok(self.view_epoch)
    }

    pub(super) fn publish(&mut self, candidate: TextureCandidate, epoch: u64, clock: u64) -> bool {
        let intent = candidate.intent();
        let target = intent.target();
        let id = candidate.lease().id();
        if epoch == 0
            || epoch > self.view_epoch
            || id.owner != self.owner
            || id.device_generation != self.generation
            || candidate.lease().key() != intent.key()
            || candidate.lease().revision() != target.logical_revision
            || !self.proposal_current(intent)
            || self.stats.selection_revision == u64::MAX
        {
            return false;
        }
        let handle = TextureHandle::from_raw_parts(target.slot, target.generation);
        let Some(logical) = self.bindings.get_mut(&handle) else {
            return false;
        };
        if logical
            .resident
            .as_ref()
            .is_some_and(|resident| epoch <= resident.epoch)
        {
            return false;
        }
        let Some(ready) = logical.ready.take() else {
            return false;
        };
        let tail_base = logical
            .checked
            .as_ref()
            .map(|choice| choice.variant.tail_base);
        if let Some(old) = logical.resident.take()
            && tail_base == Some(old.intent.key().key.part)
        {
            old.draw_gate.store(false, Ordering::Release);
            logical.tail = Some(old);
        }
        if tail_base == Some(intent.key().key.part) {
            logical.tail = None;
        }
        logical.resident = Some(ResidentChain {
            intent: ready.intent,
            lease: candidate.lease().clone(),
            epoch,
            draw_gate: Arc::new(AtomicBool::new(true)),
            levels: ready.levels,
            _tables: ready.tables,
            visible_use: false,
            last_use: clock,
        });
        self.groups_dirty = true;
        if let Some(lane) = &mut self.feedback {
            lane.published(intent.key(), |hint| {
                hint.texture == handle
                    && hint.binding == target.binding_epoch
                    && hint.revision == target.logical_revision
            });
        }
        self.stats.published_bytes = self.stats.published_bytes.saturating_add(intent.bytes());
        self.bump_selection();
        true
    }

    pub(super) fn mark_visible(&mut self, id: AllocationId, clock: u64) {
        if let Some(resident) = self
            .bindings
            .values_mut()
            .filter_map(|logical| logical.resident.as_mut())
            .find(|resident| resident.lease.id() == id)
        {
            if !resident.visible_use {
                resident.visible_use = true;
                self.stats.newly_visible_images = self.stats.newly_visible_images.saturating_add(1);
                self.groups_dirty = true;
            }
            resident.last_use = resident.last_use.max(clock);
        }
    }

    pub(super) fn reject(&mut self, intent: &Arc<TextureIntent>, why: Rejection) {
        if !self.proposal_current(intent) {
            return;
        }
        let target = intent.target();
        let handle = TextureHandle::from_raw_parts(target.slot, target.generation);
        let Some(logical) = self.bindings.get_mut(&handle) else {
            return;
        };
        let variant = logical.checked.as_ref().map(|choice| choice.variant.key);
        let transient = matches!(
            why,
            Rejection::Deferred | Rejection::Budget | Rejection::Capacity
        );
        logical.set_failure(variant, Some(intent.key().key.part), why);
        if !transient {
            self.stats.faults = self.stats.faults.saturating_add(1);
            logical.cancel_ready();
            if logical.reject_variant() {
                self.invalidate_coverage();
            }
            self.groups_dirty = true;
        }
    }

    pub(super) fn disable_mip_reuse(&mut self, intent: &Arc<TextureIntent>) {
        if !self.proposal_current(intent) {
            return;
        }
        let target = intent.target();
        let handle = TextureHandle::from_raw_parts(target.slot, target.generation);
        if let Some(logical) = self.bindings.get_mut(&handle) {
            logical.mip_reuse_disabled = true;
            let variant = logical.checked.as_ref().map(|choice| choice.variant.key);
            logical.set_failure(
                variant,
                Some(intent.key().key.part),
                Rejection::MipReuseUnavailable,
            );
            logical.cancel_ready();
            self.stats.mip_reuse_retries = self.stats.mip_reuse_retries.saturating_add(1);
        }
    }

    pub(super) fn oldest_idle(
        &self,
        session: &StreamSession,
        force: bool,
    ) -> Option<(u64, TextureHandle)> {
        self.consumer(session).ok()?;
        self.bindings
            .iter()
            .filter_map(|(&handle, logical)| {
                let resident = logical.resident.as_ref()?;
                (self.idle_victim(session, logical, force)
                    && (force || logical.tail.is_some() || logical.observed.is_none()))
                .then_some((resident.last_use, handle))
            })
            .min()
    }

    fn idle_victim(&self, session: &StreamSession, logical: &Logical, force: bool) -> bool {
        logical
            .resident
            .as_ref()
            .is_some_and(|resident| !session.texture_in_use(resident.lease.id()))
            && (!force
                || logical
                    .tail
                    .as_ref()
                    .is_none_or(|tail| !session.texture_in_use(tail.lease.id())))
    }

    pub(super) fn trim_for_session(
        &mut self,
        session: &StreamSession,
        handle: TextureHandle,
        force: bool,
    ) -> bool {
        if self.consumer(session).is_err()
            || self
                .bindings
                .get(&handle)
                .is_none_or(|logical| !self.idle_victim(session, logical, force))
        {
            return false;
        }
        self.trim_one(session.texture_consumer(), handle, force)
    }

    pub(super) fn trim_one(
        &mut self,
        consumer: &Consumer,
        handle: TextureHandle,
        force: bool,
    ) -> bool {
        let eligible = self.bindings.get(&handle).is_some_and(|logical| {
            logical.resident.is_some()
                && (force || logical.tail.is_some() || logical.observed.is_none())
        });
        if !eligible || self.stats.selection_revision == u64::MAX {
            return false;
        }
        let Ok(epoch) = self.allocate_view_epoch() else {
            return false;
        };
        self.cancel_build(consumer, handle);
        let Some(logical) = self.bindings.get_mut(&handle) else {
            return false;
        };
        logical.cancel_ready();
        logical.wait = None;
        logical.suspended = true;
        logical.resident = if force {
            None
        } else {
            logical.tail.take().map(|mut tail| {
                tail.epoch = epoch;
                tail.draw_gate = Arc::new(AtomicBool::new(true));
                tail
            })
        };
        logical.tail = None;
        self.groups_dirty = true;
        self.bump_selection();
        true
    }

    fn bump_selection(&mut self) {
        if let Some(next) = self.stats.selection_revision.checked_add(1) {
            self.stats.selection_revision = next;
        }
    }

    pub(super) fn selection_revision(&self) -> u64 {
        self.stats.selection_revision
    }

    pub(super) fn asset_bytes(&mut self, geometry: bool, bytes: u64, current: bool) {
        let slot = if !current {
            &mut self.stats.discarded_late_bytes
        } else if geometry {
            &mut self.stats.geometry_bytes
        } else {
            &mut self.stats.metadata_bytes
        };
        *slot = slot.saturating_add(bytes);
    }

    pub(super) fn note_staged(&mut self, bytes: u64) {
        self.stats.staged_bytes = self.stats.staged_bytes.saturating_add(bytes);
    }

    pub(super) fn info(&self, handle: TextureHandle) -> Option<ResidentInfo> {
        let logical = self.bindings.get(&handle)?;
        let texture = logical.definition();
        let image = logical.resident.as_ref().and_then(|resident| {
            let encoding = resident.intent.encoding().validate_native().ok()?;
            let key = resident.intent.key().key;
            let variant = texture
                .candidates()
                .find(|candidate| candidate.key.variant == key.variant)?;
            Some(ResidentImage {
                encoding,
                format: encoding.format.wgpu_format()?,
                variant: variant.key,
                variant_dimensions: variant.base_dimensions,
                extent: resident.intent.dimensions(),
                source_base: key.part,
                last_level: key.part.checked_add(resident.intent.mips() - 1)?,
                mip_count: resident.intent.mips(),
                view_epoch: resident.epoch,
                allocation: resident.lease.id(),
                visible_use: resident.visible_use,
            })
        });
        let fallback = image
            .as_ref()
            .is_some_and(|image| image.variant == texture.fallback.key);
        let state = if logical.terminal {
            TextureState::Failed
        } else if logical.ready.is_some() {
            TextureState::Ready
        } else if logical.wait.is_some()
            || self
                .build
                .as_ref()
                .is_some_and(|build| build.handle == handle)
        {
            TextureState::Reading
        } else if image.is_some() {
            TextureState::Resident
        } else if logical.suspended {
            TextureState::Suspended
        } else {
            TextureState::Placeholder
        };
        Some(ResidentInfo {
            source: logical.asset.source(),
            asset: logical.asset.key(),
            logical_index: logical.index,
            role: texture.role,
            original_dimensions: texture.source_dimensions,
            target_dimensions: texture.target_dimensions,
            binding_epoch: logical.target.binding_epoch,
            device_generation: self.generation,
            requested_base: logical.desired(),
            state,
            image,
            fallback,
            last_failure: logical.failure.clone(),
        })
    }

    pub(super) fn stats(&self) -> TextureStats {
        let mut stats = self.stats.clone();
        stats.mip_reuse = self.limits.mip_reuse;
        stats.max_page_bytes = self.limits.max_page_bytes;
        stats.max_upload_bytes = self.limits.max_upload_bytes;
        stats.max_retained_bytes = self.limits.max_retained_bytes;
        stats.retained_cpu_bytes = self.retained.used().cpu;
        (stats.global_used, stats.global_peak) = self.global.snapshot();
        (stats.device_used, stats.device_peak) = self.device.snapshot();
        for logical in self.bindings.values() {
            if let Some(resident) = &logical.resident {
                stats.resident_gpu_bytes = stats
                    .resident_gpu_bytes
                    .saturating_add(resident.lease.bytes());
            }
            if let Some(tail) = &logical.tail {
                stats.retained_tail_gpu_bytes = stats
                    .retained_tail_gpu_bytes
                    .saturating_add(tail.lease.bytes());
            }
        }
        stats
    }
}

impl Build {
    fn missing(&self) -> Option<usize> {
        match &self.phase {
            Phase::Prefix { .. } => None,
            Phase::Levels(capture) => capture
                .levels
                .iter()
                .rposition(Option::is_none)
                .map(|index| index + capture.intent.key().key.part as usize),
        }
    }
}

fn next_binding(
    bindings: &BTreeMap<TextureHandle, Logical>,
    cursor: Option<TextureHandle>,
) -> Option<(&TextureHandle, &Logical)> {
    if let Some(cursor) = cursor {
        bindings.range((Excluded(cursor), Unbounded)).next()
    } else {
        bindings.first_key_value()
    }
}

pub(super) fn fits(budget: &Budget, cost: Cost) -> bool {
    budget
        .cap()
        .checked_sub(budget.used())
        .and_then(|room| room.checked_sub(cost))
        .is_some()
}

fn mip_priority(consumer: &Consumer, tail: bool, entry: Entry) -> Priority {
    if tail && entry.decoded <= consumer.limits().max_root_bytes {
        Priority::ROOT
    } else if tail {
        Priority::VISIBLE_MISSING
    } else {
        Priority::DETAIL
    }
}

fn mip_charge(bytes: u64) -> Result<u64, BuildError> {
    bytes
        .checked_add((size_of::<MipBytes>() + 2 * size_of::<usize>()) as u64)
        .ok_or(BuildError::Fault(Rejection::TooLarge("detached mip")))
}
