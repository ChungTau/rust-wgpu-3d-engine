use super::*;
use crate::streaming::cluster::{
    ClusterFeedbackStats, DispatchOrigin, FeedbackId, QualifiedHint,
    feedback::{HintResult, Offered},
};
use crate::streaming::geometry::{GeometryPage, GeometryPart, PAGE_PAYLOAD};
use crate::streaming::scheduler::GEOMETRY_READ_AHEAD_PAGES;
use crate::streaming::session::{GeometryTarget, PageClient};
use crate::streaming::{
    Entry, PackError, PageLease, Priority, RequestId, Reservation, TargetStamp,
};

pub(super) struct Capture {
    pub(super) binding: u64,
    pub(super) id: PageId,
    request: RequestId,
    stamp: TargetStamp,
    entry: Entry,
    pub(super) charge: AssetCharge,
}

#[derive(Clone, Copy)]
pub(super) enum PageWait {
    Capacity(u64),
    Capture { global: Cost, retained: Cost },
    Window(SetRoom),
    Selection(u64),
    Room(SetRoom),
}

impl PageWait {
    fn ready(self, runtime: &GeometryRuntime, consumer: &Consumer) -> bool {
        match self {
            Self::Selection(revision) => revision != runtime.selection_revision,
            Self::Window(need) => runtime.window_depth() == 0 || need.ready(runtime, consumer),
            Self::Room(need) => need.ready(runtime, consumer),
            Self::Capacity(epoch) => consumer.capacity_epoch() != epoch,
            Self::Capture {
                mut global,
                retained,
            } => {
                global.cpu = global.cpu.saturating_sub(consumer.capture_cpu_credit());
                room(&runtime.global, global) && room(&runtime.retained, retained)
            }
        }
    }
}

#[derive(Clone, Copy)]
struct WindowRelief {
    victim: PageId,
    need: SetRoom,
}

impl GeometryRuntime {
    pub(crate) fn offer_cluster(
        &mut self,
        hint: QualifiedHint<GeometryHint>,
        source: FeedbackId,
    ) -> HintResult {
        let offer = Offered {
            key: hint.target.key,
            stored: hint.target.stored,
            hint: hint.target,
            source,
            bit: hint.bit,
        };
        if self.cluster_location(offer).is_none() {
            return HintResult::Stale;
        }
        Self::open_feedback(&mut self.feedback, &self.global, &self.retained)
            .map_or(HintResult::Capacity, |lane| lane.offer(offer))
    }

    fn open_feedback<'a>(
        lane: &'a mut Option<Box<HintLane<GeometryHint>>>,
        global: &Budget,
        retained: &Budget,
    ) -> Option<&'a mut HintLane<GeometryHint>> {
        HintLane::open(lane, global, retained)?;
        lane.as_deref_mut()
    }

    fn cluster_location(&self, offer: Offered<GeometryHint>) -> Option<(usize, usize)> {
        let hint = offer.hint;
        let frame = offer.source.frame;
        if frame.owner != self.owner
            || frame.device_generation != self.generation
            || self
                .accepted_frame
                .is_some_and(|accepted| accepted.serial.saturating_sub(frame.serial) > 16)
        {
            return None;
        }
        let mut same = false;
        self.visit_frontier(hint.mesh, self.cut.epoch(), hint.parent, &mut |current| {
            same = current.key == hint.key
                && current.child == hint.child
                && current.binding == hint.binding
                && current.revision == hint.revision
                && current.stored == hint.stored;
            !same
        })
        .ok()?;
        same.then_some(())?;
        self.locate(PageId {
            mesh: hint.mesh,
            key: hint.key,
        })
    }

    pub(crate) fn cluster_dispatch_stats(&self) -> ClusterFeedbackStats {
        self.feedback
            .as_deref()
            .map_or_else(ClusterFeedbackStats::default, HintLane::stats)
    }

    pub(crate) fn clear_cluster_hints(&mut self) {
        self.feedback = None;
    }

    #[cfg(test)]
    pub(crate) fn lock_cluster_cpu(&mut self, key: ResourceKey) -> bool {
        self.cluster_cpu_exclusion = Some(key);
        self.cluster_cpu_locked(key)
    }

    #[cfg(test)]
    pub(crate) fn cluster_cpu_locked(&self, key: ResourceKey) -> bool {
        self.cluster_cpu_exclusion == Some(key)
    }

    pub(crate) fn ready(&self) -> impl Iterator<Item = &Arc<GeometryIntent>> {
        self.ready_ids.iter().flatten().filter_map(|&id| {
            let (install, page) = self.locate(id)?;
            let install = &self.installs[install];
            let index = install.asset.geometry_index()?;
            let node = index.pages()[page].node as usize;
            if install.nodes[node].parent.is_some()
                && install.detail_clamped(index.nodes()[node].mesh)
            {
                return None;
            }
            match &install.pages[page].state {
                PageState::Ready(ready) => Some(&ready.intent),
                _ => None,
            }
        })
    }

    fn ready_page(&self, id: PageId) -> Option<&ReadyPage> {
        let (install, page) = self.locate(id)?;
        match &self.installs[install].pages[page].state {
            PageState::Ready(ready) => Some(ready),
            _ => None,
        }
    }

    pub(super) fn prune_ready(&mut self) {
        for slot in 0..self.ready_ids.len() {
            if self.ready_ids[slot].is_some_and(|id| self.ready_page(id).is_none()) {
                self.ready_ids[slot] = None;
            }
        }
    }

    pub(super) fn window_depth(&self) -> usize {
        self.captures.iter().flatten().count()
            + self
                .ready_ids
                .iter()
                .flatten()
                .filter(|&&id| self.ready_page(id).is_some())
                .count()
    }

    pub(crate) fn take_upload(
        &mut self,
        intent: &Arc<GeometryIntent>,
        witness: GeometryProposalWitness,
    ) -> Result<(Vec<u8>, Reservation), SessionError> {
        let depth = self.window_depth();
        let was_full = depth == self.window_limit || depth == self.captures.len();
        let (install, page) = self
            .intent_location(intent)
            .ok_or(SessionError::StaleTarget)?;
        let state = &mut self.installs[install].pages[page].state;
        let ready = match std::mem::replace(state, PageState::Missing) {
            PageState::Ready(ready) => ready,
            prior => {
                *state = prior;
                return Err(SessionError::FrameState);
            }
        };
        let (global, local) = ready.bytes_charge.into_tokens();
        // The staging path now owns the bytes under both its device staging
        // reservation and the transferred global CPU reservation.
        drop(local);
        *state = PageState::Proposed(ProposedPage {
            intent: ready.intent,
            witness,
            metadata: ready.metadata,
        });
        self.prune_ready();
        self.changed();
        let drained = self.window_depth() == 0
            && self.installs.iter().any(|install| {
                install
                    .pages
                    .iter()
                    .any(|page| matches!(page.wait, Some(PageWait::Window(_))))
            });
        if !self.window_wake && (was_full || drained || self.runnable()) {
            self.window_wake = true;
            (self.notify_service)();
        }
        Ok((ready.bytes, global))
    }

    #[cfg(test)]
    pub(crate) fn proposal_current(&self, intent: &Arc<GeometryIntent>) -> bool {
        self.intent_location(intent).is_some()
    }

    pub(crate) fn reject(&mut self, intent: &Arc<GeometryIntent>, failure: GeometryFailure) {
        if let Some((install, page)) = self.intent_location(intent) {
            self.fail(install, page, failure);
        }
    }

    fn publish(&mut self, candidate: GeometryCandidate, clock: u64) -> bool {
        let Some((index, part)) = self.intent_location(candidate.intent()) else {
            return false;
        };
        let install = &mut self.installs[index];
        let Some(index) = install.asset.geometry_index() else {
            return false;
        };
        let node = index.pages()[part].node;
        let page = &mut install.pages[part];
        let PageState::Proposed(proposed) = &page.state else {
            return false;
        };
        if !proposed.witness.matches(&candidate) || candidate.finish_publication().is_err() {
            return false;
        }
        let metadata = Arc::clone(&proposed.metadata);
        let bytes = candidate.intent().bytes();
        if let Some(lane) = &mut self.feedback {
            let target = candidate.intent().target();
            lane.published(candidate.intent().key(), |hint| {
                hint.binding == target.binding_epoch
                    && hint.revision == target.logical_revision
                    && hint.mesh.index() == target.slot
                    && hint.mesh.generation() == target.generation
            });
        }
        page.state = PageState::Resident(ResidentPage {
            page: CutPage {
                candidate,
                meshlets: Arc::clone(&metadata.meshlets),
                node,
                _metadata: metadata,
            },
            last_use: clock,
            color_used: false,
            shadow_used: false,
        });
        self.info_changed();
        self.stats.published_pages = self.stats.published_pages.saturating_add(1);
        self.stats.published_bytes = self.stats.published_bytes.saturating_add(bytes);
        self.selection_dirty = true;
        true
    }

    pub(crate) fn publish_batch(
        &mut self,
        candidates: Vec<GeometryCandidate>,
        clock: u64,
        session: &StreamSession,
        first_draw: bool,
    ) -> usize {
        if self.check_session(session).is_err() {
            return 0;
        }
        let mut accepted = 0;
        for candidate in candidates {
            accepted += usize::from(self.publish(candidate, clock));
        }
        if accepted != 0 {
            for install in &mut self.installs {
                for page in &mut install.pages {
                    if matches!(page.wait, Some(PageWait::Room(_))) {
                        page.wait = None;
                    }
                }
            }
            self.stats.peak_resident_gpu_bytes =
                self.stats.peak_resident_gpu_bytes.max(self.logical_bytes());
            self.changed();
        }
        if accepted != 0 || first_draw {
            self.refresh_selection(session.texture_consumer());
        }
        if first_draw {
            (self.notify_service)();
        }
        accepted
    }

    pub(crate) fn mark_draw(
        &mut self,
        intent: &Arc<GeometryIntent>,
        allocation: AllocationId,
        color: bool,
        clock: u64,
    ) -> bool {
        let target = intent.target();
        let id = PageId {
            mesh: MeshHandle::from_raw_parts(target.slot, target.generation),
            key: intent.key(),
        };
        let Some((install, page)) = self.locate(id) else {
            return false;
        };
        let install = &mut self.installs[install];
        if !intent.current()
            || self.generation != target.device_generation
            || install.epoch != target.binding_epoch
            || install.scene != target.scene_id
        {
            return false;
        }
        let PageState::Resident(resident) = &mut install.pages[page].state else {
            return false;
        };
        if !Arc::ptr_eq(resident.page.candidate.intent(), intent)
            || resident.page.candidate.lease().id() != allocation
        {
            return false;
        }
        resident.last_use = resident.last_use.max(clock);
        let used = if color {
            &mut resident.color_used
        } else {
            &mut resident.shadow_used
        };
        let first = !std::mem::replace(used, true);
        self.selection_dirty |= first;
        first
    }

    pub(super) fn cancel_captures(
        &mut self,
        consumer: &Consumer,
        cancel: impl Fn(&Self, &Capture) -> bool,
    ) {
        for slot in 0..self.captures.len() {
            if !self.captures[slot]
                .as_ref()
                .is_some_and(|capture| cancel(self, capture))
            {
                continue;
            }
            let Some(capture) = self.captures[slot].take() else {
                continue;
            };
            consumer.cancel(capture.request);
            if let Some(lane) = &mut self.feedback {
                lane.delivered(capture.id.key, capture.request, false);
            }
            if let Some((install, page)) = self.locate(capture.id) {
                let page = &mut self.installs[install].pages[page];
                if matches!(page.state, PageState::Requested) {
                    page.revoke();
                }
            }
            self.stats.canceled_request_bytes = self
                .stats
                .canceled_request_bytes
                .saturating_add(capture.entry.stored);
            self.stats.canceled_pages = self.stats.canceled_pages.saturating_add(1);
        }
    }

    pub(super) fn cancel_unwanted(&mut self, consumer: &Consumer) {
        self.cancel_captures(consumer, |runtime, capture| {
            !runtime
                .locate(capture.id)
                .is_some_and(|(install, page)| runtime.wanted(install, page))
        });
        let mut lost_residency = false;
        for install in &mut self.installs {
            let Some(index) = install.asset.geometry_index() else {
                continue;
            };
            for (page, part) in install.pages.iter_mut().zip(index.pages()) {
                let row = &install.nodes[part.node as usize];
                let canceled = install.root_failure.is_some() || !row.wanted || row.error.is_some();
                if !canceled {
                    continue;
                }
                page.wait = None;
                let incomplete = row
                    .parent
                    .is_some_and(|parent| !install.nodes[parent as usize].verified);
                if matches!(page.state, PageState::Ready(_) | PageState::Proposed(_))
                    || (matches!(page.state, PageState::Resident(_))
                        && (incomplete || install.root_failure.is_some()))
                {
                    lost_residency |= page.state.resident().is_some();
                    page.revoke();
                    self.stats.canceled_pages = self.stats.canceled_pages.saturating_add(1);
                }
            }
        }
        self.recompute_started();
        self.prune_ready();
        if lost_residency {
            self.info_changed();
        }
    }

    pub(super) fn enforce_ceiling(&mut self, consumer: &Consumer) {
        self.cancel_captures(consumer, |runtime, capture| {
            capture.entry.stored > runtime.ceiling
                || runtime
                    .locate(capture.id)
                    .and_then(|(install, page)| {
                        Some(page_bytes(
                            &runtime.installs[install].asset.geometry_index()?.pages()[page],
                        ))
                    })
                    .is_some_and(|bytes| bytes > runtime.ceiling)
        });
        for install in &mut self.installs {
            let Some(index) = install.asset.geometry_index() else {
                continue;
            };
            for (page, part) in install.pages.iter_mut().zip(index.pages()) {
                if page.state.failed().is_some_and(ceiling_failure) {
                    page.state = PageState::Missing;
                } else if page_bytes(part) > self.ceiling
                    && matches!(page.state, PageState::Ready(_) | PageState::Proposed(_))
                {
                    page.revoke();
                }
                page.wait = None;
            }
            for node in &mut install.nodes {
                if node.error.is_some_and(ceiling_failure) {
                    node.clear_error();
                }
            }
            if install.root_failure.is_some_and(ceiling_failure) {
                install.root_failure = None;
            }
        }
        self.recompute_started();
        self.prune_ready();
        self.selection_dirty = true;
    }

    fn recompute_started(&mut self) {
        for install in &mut self.installs {
            for node in &mut install.nodes {
                node.started = false;
            }
            let Some(index) = install.asset.geometry_index() else {
                continue;
            };
            for (page, part) in install.pages.iter().zip(index.pages()) {
                if matches!(
                    page.state,
                    PageState::Requested
                        | PageState::Ready(_)
                        | PageState::Proposed(_)
                        | PageState::Resident(_)
                ) && let Some(parent) = install.nodes[part.node as usize].parent
                {
                    install.nodes[parent as usize].started = true;
                }
            }
        }
    }

    pub(super) fn intent_location(&self, intent: &GeometryIntent) -> Option<(usize, usize)> {
        if !intent.current() || intent.target().device_generation != self.generation {
            return None;
        }
        let target = intent.target();
        let id = PageId {
            mesh: MeshHandle::from_raw_parts(target.slot, target.generation),
            key: intent.key(),
        };
        let (install, page) = self.locate(id)?;
        let current = match &self.installs[install].pages[page].state {
            PageState::Ready(ready) => &ready.intent,
            PageState::Proposed(proposed) => &proposed.intent,
            _ => return None,
        };
        (std::ptr::eq(current.as_ref(), intent) && self.wanted(install, page))
            .then_some((install, page))
    }

    fn wanted(&self, install: usize, page: usize) -> bool {
        let install = &self.installs[install];
        install.root_failure.is_none()
            && install.id(page).is_some()
            && install.asset.geometry_index().is_some_and(|index| {
                let node = index.pages()[page].node;
                install.wants_node(node)
            })
    }

    fn missing(&self) -> impl Iterator<Item = (usize, usize, PageId, u8)> + '_ {
        self.installs
            .iter()
            .enumerate()
            .filter(|(_, install)| install.root_failure.is_none())
            .flat_map(move |(slot, install)| {
                let index = install.asset.geometry_index();
                install
                    .pages
                    .iter()
                    .enumerate()
                    .filter_map(move |(page, row)| {
                        if !matches!(row.state, PageState::Missing) {
                            return None;
                        }
                        let index = index?;
                        let part = &index.pages()[page];
                        let node = &install.nodes[part.node as usize];
                        if !install.wants_node(part.node)
                            || (node.parent.is_some()
                                && install.detail_clamped(index.nodes()[part.node as usize].mesh))
                        {
                            return None;
                        }
                        let id = install.id(page)?;
                        #[cfg(test)]
                        if self.cluster_cpu_locked(id.key)
                            && self.feedback.as_ref().is_none_or(|lane| {
                                !lane.offered().any(|offer| {
                                    offer.key == id.key
                                        && self.cluster_location(offer) == Some((slot, page))
                                })
                            })
                        {
                            return None;
                        }
                        let priority = match node.parent {
                            None => 0,
                            Some(parent) if install.nodes[parent as usize].started => 1,
                            Some(_) => 2,
                        };
                        Some((slot, page, id, priority))
                    })
            })
    }

    fn available_missing<'a>(
        &'a self,
        consumer: &'a Consumer,
    ) -> impl Iterator<Item = (usize, usize, PageId, u8)> + 'a {
        self.missing().filter(|&(install, page, _, _)| {
            self.installs[install].pages[page]
                .wait
                .is_none_or(|wait| wait.ready(self, consumer))
        })
    }

    fn detail_is_clamped(&self, id: PageId) -> bool {
        self.locate(id).is_some_and(|(install, page)| {
            let install = &self.installs[install];
            install.asset.geometry_index().is_some_and(|index| {
                let node = index.pages()[page].node as usize;
                install.nodes[node].parent.is_some()
                    && install.detail_clamped(index.nodes()[node].mesh)
            })
        })
    }

    fn reclaimable_ready(&self) -> Option<(PageId, u64)> {
        // Exposed Ready or an accepted read that can become exposed provides
        // progress through the ordinary delivery and upload path.
        if self.ready().next().is_some()
            || self
                .captures
                .iter()
                .flatten()
                .any(|capture| !self.detail_is_clamped(capture.id))
        {
            return None;
        }
        let mut total = 0_u64;
        let mut victim = None;
        for &id in self.ready_ids.iter().flatten() {
            if !self.detail_is_clamped(id) {
                continue;
            }
            if let Some(ready) = self.ready_page(id) {
                let bytes = ready
                    .bytes_charge
                    .bytes()
                    .saturating_add(ready.metadata._charge.bytes());
                total = total.saturating_add(bytes);
                let candidate = (bytes, std::cmp::Reverse(id));
                victim = victim.max(Some(candidate));
            }
        }
        victim.map(|(_, std::cmp::Reverse(id))| (id, total))
    }

    fn relief_opportunities<'a>(
        &'a self,
        consumer: &'a Consumer,
        victim: PageId,
        bytes: u64,
    ) -> impl Iterator<Item = WindowRelief> + 'a {
        let depth = self.window_depth();
        let roots = self.root_room(consumer).ok().flatten();
        let mut last_detail: Option<((usize, u32), Option<SetRoom>)> = None;
        self.missing().filter_map(move |(slot, page, _, _)| {
            let install = &self.installs[slot];
            install.asset.check_source(consumer).ok()?;
            let index = install.asset.geometry_index()?;
            let part = &index.pages()[page];
            let parent = install.nodes[part.node as usize].parent;
            let mut need = match parent {
                None => roots?,
                Some(parent) => {
                    let key = (slot, parent);
                    if last_detail.is_none_or(|(prior, _)| prior != key) {
                        last_detail =
                            Some((key, self.detail_room(consumer, slot, parent).ok().flatten()));
                    }
                    last_detail?.1?
                }
            };
            if let Some(root_wait) = self.root_wait {
                need = need.cover(root_wait);
            }
            let root_lane = parent.is_none() && part.stored <= consumer.limits().max_root_bytes;
            let retained = cpu(decode_bytes(part).ok()?);
            let global = consumer
                .capture_headroom(part.stored, root_lane)
                .ok()?
                .checked_add(retained)?;
            need = need.cover(SetRoom {
                global,
                retained,
                device: Cost::default(),
            });
            if let Some(wait) = install.pages[page].wait {
                match wait {
                    PageWait::Window(room) | PageWait::Room(room) => need = need.cover(room),
                    PageWait::Capture { global, retained } => {
                        need = need.cover(SetRoom {
                            global,
                            retained,
                            device: Cost::default(),
                        });
                    }
                    other if !other.ready(self, consumer) => return None,
                    _ => {}
                }
            }
            if self.window_has_room_for(consumer, depth, slot, page) && need.ready(self, consumer) {
                return None;
            }
            // Prove the entire bounded clamped cohort could relieve the CPU
            // shortfall. Release one page per step and recheck actual ledgers.
            Some(WindowRelief {
                victim,
                need: need.with_cpu_relief(bytes),
            })
        })
    }

    pub(super) fn has_window_relief(&self, consumer: &Consumer) -> bool {
        self.window_relief(consumer).is_some()
    }

    pub(super) fn receipt_work_resumed(&self) -> bool {
        self.reclaimable_ready().is_some() && self.runnable()
    }

    fn window_relief(&self, consumer: &Consumer) -> Option<WindowRelief> {
        if !self.receipt_available {
            return None;
        }
        let (victim, bytes) = self.reclaimable_ready()?;
        self.relief_opportunities(consumer, victim, bytes)
            .find(|plan| plan.need.ready(self, consumer))
    }

    fn reclaim_window_slot(&mut self, relief: WindowRelief) {
        if let Some((install, page)) = self.locate(relief.victim) {
            let page = &mut self.installs[install].pages[page];
            page.revoke();
            page.wait = None;
            self.stats.canceled_pages = self.stats.canceled_pages.saturating_add(1);
            self.prune_ready();
            self.recompute_started();
            self.changed();
        }
    }

    fn can_schedule(&self, consumer: &Consumer) -> bool {
        self.receipt_available
            && self.window_depth() < self.captures.len()
            && self.root_wait.is_none_or(|need| need.ready(self, consumer))
    }

    fn next_missing(&self, consumer: &Consumer) -> Option<(usize, usize, DispatchOrigin)> {
        if !self.can_schedule(consumer) {
            return None;
        }
        let cursor = self.cursor;
        let ordinary = self
            .available_missing(consumer)
            .min_by_key(|&(_, _, id, priority)| {
                (priority, cursor.is_some_and(|cursor| id <= cursor), id)
            });
        if let Some(lane) = &self.feedback
            && self.window_depth() < self.window_limit
            && let Some((slot, page, _, priority)) = ordinary
            && priority != 0
        {
            if let Some(offer) = lane
                .offered()
                .find(|offer| self.cluster_location(*offer) == Some((slot, page)))
            {
                return Some((slot, page, offer.origin()));
            }
            if priority == 2 {
                for offer in lane.offered() {
                    let Some((slot, page)) = self.cluster_location(offer) else {
                        continue;
                    };
                    if self.wanted(slot, page)
                        && self.installs[slot].pages[page]
                            .wait
                            .is_none_or(|wait| wait.ready(self, consumer))
                    {
                        return Some((slot, page, offer.origin()));
                    }
                }
            }
        }
        let (slot, page, _, _) = ordinary?;
        self.window_has_room_for(consumer, self.window_depth(), slot, page)
            .then_some((slot, page, DispatchOrigin::Cpu))
    }

    fn window_has_room_for(
        &self,
        consumer: &Consumer,
        depth: usize,
        slot: usize,
        page: usize,
    ) -> bool {
        depth < self.window_limit
            || (depth < self.captures.len()
                && self.feedback.is_none()
                && self
                    .read_ahead_end(consumer, slot, page)
                    .is_some_and(|end| {
                        self.installs[slot].id(page).is_some_and(|id| {
                            end > id.key.key.part && consumer.can_coalesce_geometry(id.key, end)
                        })
                    }))
    }

    fn retry_abandoned(&mut self) -> bool {
        for install in &mut self.installs {
            let Some(index) = install.asset.geometry_index() else {
                continue;
            };
            for (page, part) in install.pages.iter_mut().zip(index.pages()) {
                if let PageState::Proposed(proposed) = &page.state
                    && proposed.witness.state().is_none()
                {
                    self.stats.retried_request_bytes =
                        self.stats.retried_request_bytes.saturating_add(part.stored);
                    page.revoke();
                    self.stats.retried_pages = self.stats.retried_pages.saturating_add(1);
                    self.changed();
                    self.recompute_started();
                    return true;
                }
            }
        }
        false
    }

    fn has_abandoned(&self) -> bool {
        self.installs.iter().flat_map(|install| &install.pages).any(|page| {
            matches!(&page.state, PageState::Proposed(proposed) if proposed.witness.state().is_none())
        })
    }

    fn read_ahead_end(&self, consumer: &Consumer, slot: usize, page: usize) -> Option<u32> {
        let install = &self.installs[slot];
        let index = install.asset.geometry_index()?;
        let first = &index.pages()[page];
        if !consumer.supports_read_ahead(first.key.source) {
            return None;
        }
        let level = |node: u32| {
            std::iter::successors(install.nodes[node as usize].parent, |&parent| {
                install.nodes[parent as usize].parent
            })
            .count()
        };
        let first_level = level(first.node);
        if first_level != 0 && self.demand_sweep_pending() {
            return None;
        }
        let mesh = index.nodes()[first.node as usize].mesh;
        let mut end = first.key.key.part;
        for (offset, peer) in index.pages()[page + 1..]
            .iter()
            .take(GEOMETRY_READ_AHEAD_PAGES - 1)
            .enumerate()
        {
            let candidate = &install.pages[page + offset + 1];
            if index.nodes()[peer.node as usize].mesh != mesh
                || level(peer.node) != first_level
                || !install.wants_node(peer.node)
                || !matches!(candidate.state, PageState::Missing | PageState::Requested)
                || candidate.wait.is_some()
                || page_bytes(peer) > self.ceiling.min(self.max_buffer_size)
                || peer.stored > self.ceiling.min(consumer.limits().max_page_bytes)
            {
                break;
            }
            end = peer.key.key.part;
        }
        Some(end)
    }

    fn request(
        &mut self,
        consumer: &Consumer,
        slot: usize,
        page: usize,
        origin: DispatchOrigin,
    ) -> Result<(), GeometryFailure> {
        let Some(window_slot) = self.captures.iter().position(Option::is_none) else {
            return Ok(());
        };
        let install = &self.installs[slot];
        let id = install.id(page).ok_or(GeometryFailure::Revoked)?;
        self.cursor = Some(id);
        let index = install
            .asset
            .geometry_index()
            .ok_or(GeometryFailure::InvalidMetadata)?;
        let parent = install.nodes[index.pages()[page].node as usize].parent;
        if let Some(parent) = parent {
            match self.detail_admission(consumer, slot, parent) {
                Ok(None) => {}
                Ok(Some(wait)) => {
                    self.installs[slot].pages[page].wait = Some(wait);
                    return Ok(());
                }
                Err(reason) => {
                    self.decline_group(consumer, slot, parent, reason);
                    return Ok(());
                }
            }
        } else if self.window_depth() != 0
            && let Some(need) = self.root_room(consumer).ok().flatten()
            && !need.ready(self, consumer)
        {
            self.installs[slot].pages[page].wait = Some(PageWait::Window(need));
            return Ok(());
        }
        let install = &self.installs[slot];
        install
            .asset
            .check_source(consumer)
            .map_err(|_| GeometryFailure::SourceClosed)?;
        let index = install
            .asset
            .geometry_index()
            .ok_or(GeometryFailure::InvalidMetadata)?;
        let part = &index.pages()[page];
        let upload = page_bytes(part);
        if upload > self.max_buffer_size {
            return Err(GeometryFailure::DeviceCapacity);
        }
        if upload > self.ceiling {
            return Err(GeometryFailure::UploadTooLarge);
        }
        if part.stored > self.ceiling.min(consumer.limits().max_page_bytes) {
            return Err(GeometryFailure::PageTooLarge);
        }
        let root = install.nodes[part.node as usize].parent.is_none()
            && part.stored <= consumer.limits().max_root_bytes;
        if !root && consumer.limits().max_deliveries < 2 {
            return Err(GeometryFailure::PageTooLarge);
        }
        let entry = standalone(consumer, id.key).ok_or(GeometryFailure::UnsupportedLayout)?;
        if entry.payload != PAGE_PAYLOAD || part.stored != entry.stored {
            return Err(GeometryFailure::UnsupportedLayout);
        }
        let decode = decode_bytes(part).map_err(|_| GeometryFailure::GroupBudget)?;
        let retained = cpu(decode);
        let global = consumer
            .capture_headroom(part.stored, root)
            .map_err(classify)?
            .checked_add(retained)
            .ok_or(GeometryFailure::GroupBudget)?;
        let charge = match AssetCharge::capture(consumer, &self.retained, decode, part.stored, root)
        {
            Ok(charge) => charge,
            Err(StreamError::Backpressure) => {
                self.installs[slot].pages[page].wait = Some(PageWait::Capture { global, retained });
                return Ok(());
            }
            Err(error) => return Err(classify(error)),
        };
        let epoch = self
            .next_request
            .checked_add(1)
            .ok_or(GeometryFailure::Revoked)?;
        let stamp = TargetStamp {
            scene_id: install.scene,
            slot: id.mesh.index(),
            generation: id.mesh.generation(),
            logical_revision: id.key.key.revision,
            device_generation: self.generation,
            request_epoch: epoch,
        };
        let capacity = consumer.capacity_epoch();
        let priority = if root {
            Priority::ROOT
        } else {
            Priority::VISIBLE_MISSING
        };
        #[cfg(test)]
        assert!(!self.cluster_cpu_locked(id.key) || matches!(origin, DispatchOrigin::Gpu(..)));
        let ahead = match origin {
            DispatchOrigin::Cpu => self.read_ahead_end(consumer, slot, page),
            DispatchOrigin::Gpu(..) => None,
        };
        match consumer.request_geometry(id.key, stamp, priority, ahead) {
            Ok(request) => {
                #[cfg(test)]
                crate::streaming::cluster::dispatch_audit::record_dispatch(id.key, request, origin);
                if let Some(lane) = &mut self.feedback {
                    lane.dispatched(id.key, origin, request);
                }
                self.next_request = epoch;
                self.captures[window_slot] = Some(Capture {
                    binding: install.epoch,
                    id,
                    request,
                    stamp,
                    entry,
                    charge,
                });
                self.installs[slot].pages[page].wait = None;
                self.installs[slot].pages[page].state = PageState::Requested;
                if let Some(parent) = parent {
                    self.installs[slot].nodes[parent as usize].started = true;
                }
                self.stats.requested_pages = self.stats.requested_pages.saturating_add(1);
                self.stats.scheduling_peak_window = self
                    .stats
                    .scheduling_peak_window
                    .max(self.window_depth() as u32);
                self.stats.requested_bytes =
                    self.stats.requested_bytes.saturating_add(entry.stored);
            }
            Err(StreamError::Backpressure) => {
                consumer
                    .wake_on_capacity_change(capacity)
                    .map_err(classify)?;
                self.installs[slot].pages[page].wait = Some(PageWait::Capacity(capacity));
            }
            Err(error) => return Err(classify(error)),
        }
        Ok(())
    }

    fn decode(
        &self,
        consumer: &Consumer,
        install: usize,
        part: usize,
        capture: Capture,
        lease: &PageLease,
    ) -> Result<ReadyPage, GeometryFailure> {
        let install = &self.installs[install];
        install
            .asset
            .check_source(consumer)
            .map_err(|_| GeometryFailure::SourceClosed)?;
        if lease.entry() != capture.entry || lease.key() != capture.id.key {
            return Err(GeometryFailure::InvalidMetadata);
        }
        let index = install
            .asset
            .geometry_index()
            .ok_or(GeometryFailure::InvalidMetadata)?;
        let mut geometry = GeometryPage::from_lease(index, part as u32 + 1, lease, |key| {
            standalone(consumer, key)
        })
        .map_err(|_| GeometryFailure::InvalidMetadata)?;
        let proof = geometry.take_witness();
        let (bytes, meshlets) = geometry.into_upload();
        let node = &index.nodes()[index.pages()[part].node as usize];
        let stride = index.meshes()[node.mesh as usize].info.layout.stride;
        let target = GeometryTarget {
            scene_id: install.scene,
            slot: capture.stamp.slot,
            generation: capture.stamp.generation,
            logical_revision: capture.stamp.logical_revision,
            device_generation: self.generation,
            binding_epoch: install.epoch,
        };
        let part = &index.pages()[part];
        let intent = GeometryIntent::new(
            target,
            capture.stamp.request_epoch,
            part.key,
            stride,
            part.vertex_bytes,
            part.index_count,
            page_bytes(part) <= self.max_storage_binding_size,
        )
        .map_err(|_| GeometryFailure::InvalidMetadata)?;
        let meshlets: Arc<[Meshlet]> = meshlets.into();
        let retained = sum([
            super::bytes::<Meshlet>(meshlets.len()).map_err(|_| GeometryFailure::GroupBudget)?,
            proof.retained_bytes(),
            RECORD_OVERHEAD,
        ])
        .map_err(|_| GeometryFailure::GroupBudget)?;
        let mut charge = capture.charge;
        let bytes_charge = charge
            .split(bytes.capacity() as u64)
            .map_err(|_| GeometryFailure::GroupBudget)?;
        let charge = charge
            .shrink(retained)
            .map_err(|_| GeometryFailure::GroupBudget)?;
        Ok(ReadyPage {
            intent,
            bytes,
            bytes_charge,
            metadata: Arc::new(PageMetadata {
                meshlets,
                proof,
                _charge: charge,
            }),
        })
    }

    fn fail(&mut self, install: usize, page: usize, error: GeometryFailure) {
        let install = &mut self.installs[install];
        install.pages[page].revoke();
        install.pages[page].wait = None;
        install.pages[page].state = PageState::Failed(error);
        if let Some(index) = install.asset.geometry_index() {
            let node = &mut install.nodes[index.pages()[page].node as usize];
            node.error = Some(error);
            node.admission_limited = false;
            if let Some(parent) = node.parent {
                install.nodes[parent as usize].fail_group(error);
            } else {
                install.root_failure = Some(error);
            }
        }
        self.prune_ready();
        self.info_changed();
        self.selection_dirty = true;
        self.changed();
    }
    fn decline_group(
        &mut self,
        consumer: &Consumer,
        install: usize,
        parent: u32,
        reason: GeometryFailure,
    ) {
        let row = &mut self.installs[install].nodes[parent as usize];
        row.fail_group(reason);
        row.admission_limited = matches!(
            reason,
            GeometryFailure::ReceiptCapacity | GeometryFailure::GroupBudget
        );
        self.info_changed();
        self.selection_dirty = true;
        self.changed();
        self.refresh_selection(consumer);
    }

    fn refresh_root_capacity(&mut self, consumer: &Consumer) {
        match self.root_room(consumer) {
            Ok(Some(need)) if !need.ready(self, consumer) => {
                if need.gpu_shortfall(self) {
                    if self.awaiting_gpu_retirement(need) {
                        self.root_wait = Some(need);
                        return;
                    }
                    self.release_partial_roots(consumer);
                } else if self.window_depth() != 0 {
                    return;
                }
                self.root_wait = self.root_room(consumer).ok().flatten();
            }
            Ok(_) => self.root_wait = None,
            Err(reason) => {
                self.root_wait = None;
                let mut changed = false;
                for install in &mut self.installs {
                    if !install.roots_complete() && install.root_failure.is_none() {
                        install.root_failure = Some(reason);
                        changed = true;
                    }
                }
                if changed {
                    self.info_changed();
                    self.selection_dirty = true;
                    self.changed();
                    consumer.service_notifier()();
                }
            }
        }
    }

    fn release_partial_roots(&mut self, consumer: &Consumer) {
        self.cancel_captures(consumer, |runtime, capture| {
            let Some((install, page)) = runtime.locate(capture.id) else {
                return true;
            };
            let install = &runtime.installs[install];
            install.asset.geometry_index().is_some_and(|index| {
                install.nodes[index.pages()[page].node as usize]
                    .parent
                    .is_none()
                    && !install.roots_complete()
            })
        });
        let mut lost_residency = false;
        for install in &mut self.installs {
            if install.roots_complete() {
                continue;
            }
            let Some(index) = install.asset.geometry_index() else {
                continue;
            };
            for (page, part) in install.pages.iter_mut().zip(index.pages()) {
                if install.nodes[part.node as usize].parent.is_none()
                    && matches!(
                        page.state,
                        PageState::Ready(_) | PageState::Proposed(_) | PageState::Resident(_)
                    )
                {
                    lost_residency |= page.state.resident().is_some();
                    page.revoke();
                    self.selection_dirty = true;
                    self.stats.canceled_pages = self.stats.canceled_pages.saturating_add(1);
                }
            }
        }
        self.prune_ready();
        if lost_residency {
            self.info_changed();
        }
    }
}

impl PageClient for GeometryRuntime {
    fn deliver(
        &mut self,
        consumer: &Consumer,
        request: RequestId,
        stamp: TargetStamp,
        key: ResourceKey,
        result: Result<PageLease, StreamError>,
    ) {
        if self.listener != consumer.id() {
            return;
        }
        let Some(slot) = self.captures.iter().position(|capture| {
            capture.as_ref().is_some_and(|capture| {
                capture.request == request && capture.stamp == stamp && capture.id.key == key
            })
        }) else {
            return;
        };
        let Some(capture) = self.captures[slot].take() else {
            return;
        };
        let Some((install, part)) = self.locate(capture.id) else {
            return;
        };
        if capture.binding != self.installs[install].epoch
            || !matches!(
                self.installs[install].pages[part].state,
                PageState::Requested
            )
        {
            return;
        }
        self.installs[install].pages[part].state = PageState::Missing;
        if let Some(lane) = &mut self.feedback {
            lane.delivered(key, request, result.is_ok());
        }
        if !self.wanted(install, part) {
            if let Some(lane) = &mut self.feedback {
                lane.discard(key);
            }
            if let Ok(lease) = result {
                self.stats.late_bytes = self.stats.late_bytes.saturating_add(lease.entry().stored);
            }
            return;
        }
        let id = capture.id;
        let stored = capture.entry.stored;
        match result {
            Ok(lease) => {
                let bytes = lease.entry().stored;
                let fresh = lease.fresh_read_bytes();
                self.stats.delivered_bytes = self.stats.delivered_bytes.saturating_add(bytes);
                self.stats.fresh_read_bytes = self.stats.fresh_read_bytes.saturating_add(fresh);
                self.stats.cache_hit_bytes = self
                    .stats
                    .cache_hit_bytes
                    .saturating_add(bytes.saturating_sub(fresh));
                match self.decode(consumer, install, part, capture, &lease) {
                    Ok(ready) => {
                        self.stats.candidate_pages = self.stats.candidate_pages.saturating_add(1);
                        self.stats.candidate_bytes = self
                            .stats
                            .candidate_bytes
                            .saturating_add(ready.intent.bytes());
                        self.prune_ready();
                        let Some(slot) = self.ready_ids.iter_mut().find(|slot| slot.is_none())
                        else {
                            self.fail(install, part, GeometryFailure::GroupBudget);
                            return;
                        };
                        *slot = Some(id);
                        self.installs[install].pages[part].state = PageState::Ready(ready);
                        self.changed();
                    }
                    Err(error) => {
                        self.stats.rejected_bytes = self.stats.rejected_bytes.saturating_add(bytes);
                        if let Some(lane) = &mut self.feedback {
                            lane.discard(key);
                        }
                        self.fail(install, part, error);
                    }
                }
            }
            Err(StreamError::Backpressure) if self.installs[install].pages[part].retries < 2 => {
                self.installs[install].pages[part].retries += 1;
                self.stats.retried_request_bytes =
                    self.stats.retried_request_bytes.saturating_add(stored);
                self.stats.retried_pages = self.stats.retried_pages.saturating_add(1);
            }
            Err(error) => self.fail(install, part, classify(error)),
        }
    }

    fn accepts(&self, request: RequestId) -> bool {
        self.captures
            .iter()
            .flatten()
            .any(|capture| capture.request == request)
    }

    fn advance(&mut self, consumer: &Consumer, steps: u32) -> bool {
        if consumer.id() != self.listener || steps == 0 {
            return false;
        }
        self.refresh_retirement_pressure();
        if let Some(mut lane) = self.feedback.take() {
            lane.retain_offers(|offer| self.cluster_location(offer).is_some());
            self.feedback = Some(lane);
        }
        for _ in 0..steps {
            self.refresh_root_capacity(consumer);
            if self.retry_abandoned() {
                continue;
            }
            let Some((install, page, origin)) = self.next_missing(consumer) else {
                if let Some(relief) = self.window_relief(consumer) {
                    self.reclaim_window_slot(relief);
                    continue;
                }
                break;
            };
            if let Err(error) = self.request(consumer, install, page, origin) {
                self.fail(install, page, error);
            }
        }
        self.may_advance(consumer)
    }

    fn runnable(&self) -> bool {
        self.has_abandoned()
            || (self.root_wait.is_none()
                && self.receipt_available
                && (self.window_depth() < self.window_limit || self.reclaimable_ready().is_some())
                && self
                    .missing()
                    .any(|(install, page, _, _)| self.installs[install].pages[page].wait.is_none()))
    }

    fn may_advance(&self, consumer: &Consumer) -> bool {
        consumer.id() == self.listener
            && (self.has_abandoned()
                || (self.can_schedule(consumer)
                    && if self.window_depth() < self.window_limit {
                        self.available_missing(consumer).next().is_some()
                    } else {
                        self.next_missing(consumer).is_some()
                    })
                || self.has_window_relief(consumer))
    }

    fn refresh_waits(&mut self, consumer: &Consumer) {
        if consumer.id() != self.listener {
            return;
        }
        self.window_wake = false;
        let roots_were_blocked = self.root_wait.is_some();
        let retired = self.refresh_retirement_pressure();
        self.refresh_root_capacity(consumer);
        if let Some((install, parent, need)) = self.stranded_detail(consumer)
            && !self.awaiting_gpu_retirement(need)
        {
            self.decline_group(consumer, install, parent, GeometryFailure::GroupBudget);
        }
        if (roots_were_blocked || retired)
            && self.root_wait.is_none()
            && (self.may_advance(consumer) || self.ready().next().is_some())
        {
            consumer.service_notifier()();
        }
        let _ =
            consumer.set_texture_budget_wait(&self.device, Some(TextureWait::GeometryRoots), None);
        let _ = consumer.set_texture_budget_wait(
            &self.retained,
            Some(TextureWait::GeometryCapture),
            None,
        );
        if let Some(need) = self.root_wait {
            let local_ready = room(&self.retained, need.retained);
            let ledgers = if local_ready {
                (&self.device, TextureWait::GeometryRoots, need.device)
            } else {
                (&self.retained, TextureWait::GeometryCapture, need.retained)
            };
            if consumer
                .set_texture_budget_wait(ledgers.0, Some(ledgers.1), Some((need.global, ledgers.2)))
                .is_err()
            {
                self.refresh_root_capacity(consumer);
            }
        }
        for install in 0..self.installs.len() {
            for page in 0..self.installs[install].pages.len() {
                let ledger;
                let need;
                let slot;
                match self.installs[install].pages[page].wait {
                    Some(PageWait::Capture { global, retained }) => {
                        ledger = &self.retained;
                        need = (global, retained);
                        slot = TextureWait::GeometryCapture;
                    }
                    Some(PageWait::Room(room_need) | PageWait::Window(room_need))
                        if self.window_depth() < self.window_limit
                            && !room_need.ready(self, consumer) =>
                    {
                        if room(&self.retained, room_need.retained) {
                            ledger = &self.device;
                            need = (room_need.global, room_need.device);
                            slot = TextureWait::GeometryRoots;
                        } else {
                            ledger = &self.retained;
                            need = (room_need.global, room_need.retained);
                            slot = TextureWait::GeometryCapture;
                        }
                    }
                    _ => continue,
                }
                if let Err(error) = consumer.set_texture_budget_wait(ledger, Some(slot), Some(need))
                {
                    self.fail(install, page, classify(error));
                    consumer.service_notifier()();
                }
            }
        }
        if self.receipt_available
            && let Some((victim, bytes)) = self.reclaimable_ready()
            && self.next_missing(consumer).is_none()
        {
            for plan in self.relief_opportunities(consumer, victim, bytes) {
                let need = plan.need;
                if !need.ready(self, consumer) {
                    let (ledger, slot, local) = if room(&self.retained, need.retained) {
                        (&self.device, TextureWait::GeometryRoots, need.device)
                    } else {
                        (&self.retained, TextureWait::GeometryCapture, need.retained)
                    };
                    let mut global = need.global;
                    global.cpu = global.cpu.saturating_sub(consumer.capture_cpu_credit());
                    let _ =
                        consumer.set_texture_budget_wait(ledger, Some(slot), Some((global, local)));
                }
            }
        }
        if let Some(cohort) = &self.pressure_cohort {
            if cohort.held {
                // Graph pressure can remain too high after just one old frame
                // releases. Observe real byte relief before rechecking the cohort.
                let next_free_byte = self
                    .device
                    .cap()
                    .gpu
                    .saturating_sub(cohort.used_gpu)
                    .saturating_add(1);
                let relief = Cost {
                    gpu: next_free_byte,
                    ..Cost::default()
                };
                let _ = consumer.set_texture_budget_wait(
                    &self.device,
                    Some(TextureWait::GeometryRoots),
                    Some((Cost::default(), relief)),
                );
            } else if room(
                &self.global,
                Cost {
                    gpu: cohort.needed_gpu.0,
                    ..Cost::default()
                },
            ) && room(
                &self.device,
                Cost {
                    gpu: cohort.needed_gpu.1,
                    ..Cost::default()
                },
            ) {
                self.pressure_cohort = None;
            }
        }
        self.refresh_selection(consumer);
        if let Some(costs) = self.selection_wait
            && consumer
                .set_texture_budget_wait(
                    &self.retained,
                    Some(TextureWait::GeometryCapture),
                    Some(costs),
                )
                .is_err()
        {
            self.selection_wait = None;
            self.selection_dirty = false;
        }
    }
}

const RECORD_OVERHEAD: u64 = 512;

pub(super) fn cpu(bytes: u64) -> Cost {
    Cost {
        cpu: bytes,
        ..Cost::default()
    }
}

pub(super) fn room(ledger: &Budget, required: Cost) -> bool {
    ledger
        .cap()
        .checked_sub(required)
        .and_then(|left| left.checked_sub(ledger.used()))
        .is_some()
}

pub(super) fn page_bytes(part: &GeometryPart) -> u64 {
    part.vertex_bytes + u64::from(part.index_count) * 4
}

fn meshlet_bytes(part: &GeometryPart) -> Result<u64, SessionError> {
    super::bytes::<Meshlet>(part.meshlets as usize)
}

pub(super) fn metadata_bound(part: &GeometryPart) -> Result<u64, SessionError> {
    sum([
        part.capture_bytes.saturating_sub(page_bytes(part)),
        meshlet_bytes(part)?,
        RECORD_OVERHEAD,
    ])
}

pub(super) fn decode_bytes(part: &GeometryPart) -> Result<u64, SessionError> {
    // The typed decoder covers packed bytes and witness. The meshlets' Vec
    // allocation overlaps Arc conversion, so reserve room for that copy too.
    sum([part.capture_bytes, meshlet_bytes(part)?, RECORD_OVERHEAD])
}

fn standalone(consumer: &Consumer, key: ResourceKey) -> Option<Entry> {
    if consumer.parent(key).is_some() || consumer.dependency(key, 0).is_some() {
        return None;
    }
    consumer.entry(key)
}

fn classify(error: StreamError) -> GeometryFailure {
    match error {
        StreamError::Closed | StreamError::SourceNotReady(_) => GeometryFailure::SourceClosed,
        StreamError::TooLarge => GeometryFailure::GroupBudget,
        StreamError::Pack(error) if matches!(*error, PackError::PayloadChecksum(_)) => {
            GeometryFailure::Checksum
        }
        _ => GeometryFailure::ReadFailed,
    }
}

fn ceiling_failure(reason: GeometryFailure) -> bool {
    matches!(
        reason,
        GeometryFailure::UploadTooLarge | GeometryFailure::PageTooLarge
    )
}
