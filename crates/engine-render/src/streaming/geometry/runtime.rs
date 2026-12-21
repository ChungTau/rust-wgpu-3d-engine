use std::mem::size_of;
use std::sync::{Arc, Weak};

use super::selection::{DemandNode, GeometrySample, MissingPart, Projection, has_split_below};
use super::{
    GeometryFailure, GeometryInfo, GeometrySchedulingStatus, GeometryState, GeometryStats,
    GeometryWitness, MAX_GEOMETRY_BATCH, Meshlet,
};
use crate::streaming::cluster::{GeometryHint, feedback::HintLane};
use crate::streaming::session::{
    AllocationId, FrameId, GeometryCandidate, GeometryIntent, GeometryProposalWitness,
    GeometryRetirementObserver, GeometryScheduling, GeometrySlab, OwnerId, SessionError,
    StreamSession, TextureWait,
};
use crate::streaming::texture::{
    AssetCharge, CookedAsset, CookedError, CookedInstance, TextureLimits,
};
use crate::streaming::{Budget, Consumer, ConsumerId, Cost, ResourceKey, StreamError};
use crate::{MeshHandle, Scene};

mod capacity;
mod frontier;
mod pages;
mod slabs;
mod views;

#[cfg(test)]
mod tests;

use capacity::SetRoom;
pub(crate) use frontier::PageRange;
use pages::{Capture, PageWait};
use views::View;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct PageId {
    pub(crate) mesh: MeshHandle,
    pub(crate) key: ResourceKey,
}

#[derive(Clone)]
pub(crate) struct CutPage {
    pub(crate) candidate: GeometryCandidate,
    pub(crate) meshlets: Arc<[Meshlet]>,
    pub(crate) node: u32,
    _metadata: Arc<PageMetadata>,
}

pub(crate) struct ResidentCut {
    epoch: u64,
    meshes: Vec<CutMesh>,
    draw_page_count: usize,
    missing: Vec<MissingPart>,
    _charge: Option<AssetCharge>,
}

struct CutMesh {
    mesh: MeshHandle,
    first_page: usize,
    meshlet_count: usize,
    pages: Vec<CutPage>,
}

impl ResidentCut {
    fn empty(epoch: u64) -> Self {
        Self {
            epoch,
            meshes: Vec::new(),
            draw_page_count: 0,
            missing: Vec::new(),
            _charge: None,
        }
    }

    pub(crate) fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Raw page ranges for callers that jointly validate target and current intent.
    pub(crate) fn draw_pages(&self, mesh: MeshHandle) -> Option<(usize, &[CutPage])> {
        let row = self.draw_mesh(mesh)?;
        Some((row.first_page, &row.pages))
    }

    pub(crate) fn meshlet_count(&self, mesh: MeshHandle) -> Option<usize> {
        Some(self.draw_mesh(mesh)?.meshlet_count)
    }

    fn draw_mesh(&self, mesh: MeshHandle) -> Option<&CutMesh> {
        let index = self
            .meshes
            .binary_search_by_key(&mesh, |row| row.mesh)
            .ok()?;
        self.meshes.get(index)
    }

    pub(crate) fn draw_page_count(&self) -> usize {
        self.draw_page_count
    }

    pub(crate) fn pages(&self, mesh: MeshHandle) -> Option<&[CutPage]> {
        let (_, pages) = self.draw_pages(mesh)?;
        pages
            .iter()
            .all(|page| page.candidate.intent().current())
            .then_some(pages)
    }

    pub(crate) fn is_empty(&self) -> bool {
        !self.meshes.iter().any(|row| self.pages(row.mesh).is_some())
    }

    pub(crate) fn missing(&self) -> &[MissingPart] {
        &self.missing
    }
}

struct PageMetadata {
    meshlets: Arc<[Meshlet]>,
    proof: GeometryWitness,
    _charge: AssetCharge,
}

struct ReadyPage {
    intent: Arc<GeometryIntent>,
    bytes: Vec<u8>,
    bytes_charge: AssetCharge,
    metadata: Arc<PageMetadata>,
}

struct ProposedPage {
    intent: Arc<GeometryIntent>,
    witness: GeometryProposalWitness,
    metadata: Arc<PageMetadata>,
}

struct ResidentPage {
    page: CutPage,
    last_use: u64,
    color_used: bool,
    shadow_used: bool,
}

enum PageState {
    Missing,
    Requested,
    Ready(ReadyPage),
    Proposed(ProposedPage),
    Resident(ResidentPage),
    Failed(GeometryFailure),
}

impl PageState {
    fn revoke(&mut self) {
        match self {
            Self::Ready(ready) => ready.intent.revoke(),
            Self::Proposed(proposal) => proposal.intent.revoke(),
            Self::Resident(resident) => resident.page.candidate.intent().revoke(),
            Self::Missing | Self::Requested | Self::Failed(_) => {}
        }
        *self = Self::Missing;
    }

    fn resident(&self) -> Option<&ResidentPage> {
        match self {
            Self::Resident(resident) => Some(resident),
            _ => None,
        }
    }

    fn failed(&self) -> Option<GeometryFailure> {
        match *self {
            Self::Failed(error) => Some(error),
            _ => None,
        }
    }
}

struct Page {
    state: PageState,
    slab: Weak<GeometrySlab>,
    wait: Option<PageWait>,
    retries: u8,
    active: bool,
}

impl Default for Page {
    fn default() -> Self {
        Self {
            state: PageState::Missing,
            slab: Weak::new(),
            wait: None,
            retries: 0,
            active: false,
        }
    }
}

impl Page {
    fn revoke(&mut self) {
        self.active = false;
        self.state.revoke();
    }
}

#[derive(Default)]
struct NodeDemand {
    parent: Option<u32>,
    next_for_mesh: Option<u32>,
    started: bool,
    active_fallback: bool,
    has_split_below: bool,
    wanted: bool,
    refine: bool,
    verified: bool,
    error: Option<GeometryFailure>,
    owns_failure: bool,
    admission_limited: bool,
    pixels: f64,
}

impl NodeDemand {
    fn fail_group(&mut self, failure: GeometryFailure) {
        self.error = Some(failure);
        self.owns_failure = true;
        self.admission_limited = false;
    }

    fn clear_error(&mut self) {
        self.error = None;
        self.owns_failure = false;
        self.admission_limited = false;
    }
}

#[derive(Clone, Copy)]
struct MeshBinding {
    handle: MeshHandle,
    revision: u64,
    first_node: Option<u32>,
    roots_only: bool,
    pending_roots_only: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReceiptFallback {
    RootsOnly,
    Suppress,
}

struct Install {
    asset: CookedAsset,
    instance: CookedInstance,
    scene: u64,
    epoch: u64,
    meshes: Vec<Option<MeshBinding>>,
    nodes: Vec<NodeDemand>,
    pages: Vec<Page>,
    root_failure: Option<GeometryFailure>,
    suppressed: bool,
    pending_suppression: bool,
    views: Vec<DemandNode>,
    _charge: AssetCharge,
}

impl Install {
    fn is_empty(&self) -> bool {
        self.meshes.iter().all(Option::is_none)
    }

    fn id(&self, page: usize) -> Option<PageId> {
        let index = self.asset.geometry_index()?;
        let part = index.pages().get(page)?;
        let node = index.nodes().get(part.node as usize)?;
        Some(PageId {
            mesh: self.meshes.get(node.mesh as usize)?.as_ref()?.handle,
            key: part.key,
        })
    }

    fn roots_complete(&self) -> bool {
        if self.root_failure.is_some() {
            return false;
        }
        let Some(index) = self.asset.geometry_index() else {
            return false;
        };
        self.meshes.iter().enumerate().all(|(mesh, binding)| {
            binding.is_none()
                || index.roots(mesh as u32).is_some_and(|mut roots| {
                    roots.all(|node| {
                        index.nodes()[node as usize]
                            .parts
                            .clone()
                            .all(|part| self.pages[part as usize - 1].state.resident().is_some())
                    })
                })
        })
    }

    fn detail_clamped(&self, mesh: u32) -> bool {
        self.suppressed || self.meshes[mesh as usize].is_some_and(|binding| binding.roots_only)
    }

    fn wants_node(&self, node: u32) -> bool {
        let node = &self.nodes[node as usize];
        if !node.wanted || node.error.is_some() {
            return false;
        }
        let mut parent = node.parent;
        while let Some(id) = parent {
            let node = &self.nodes[id as usize];
            if !node.wanted || !node.refine || node.error.is_some() {
                return false;
            }
            parent = node.parent;
        }
        true
    }

    fn owns_instance(&self, instance: &CookedInstance) -> bool {
        Arc::ptr_eq(&self.instance.0, &instance.0)
    }

    fn revoke_mesh(&mut self, mesh: usize) {
        if self.meshes[mesh].take().is_none() {
            return;
        }
        let Some(index) = self.asset.geometry_index() else {
            return;
        };
        for (part, page) in index.pages().iter().zip(&mut self.pages) {
            if index.nodes()[part.node as usize].mesh as usize == mesh {
                page.revoke();
                page.slab = Weak::new();
                page.wait = None;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct PressureCohort {
    through: u64,
    used_gpu: u64,
    needed_gpu: (u64, u64),
    held: bool,
}

pub(crate) struct GeometryRuntime {
    owner: OwnerId,
    listener: ConsumerId,
    notify_service: Box<dyn Fn() + Send + Sync>,
    generation: u64,
    global: Budget,
    device: Budget,
    session_buffer_limit: u64,
    root_wait: Option<SetRoom>,
    observe_retirement: Box<GeometryRetirementObserver>,
    pressure_cohort: Option<PressureCohort>,
    retained: Budget,
    policy: TextureLimits,
    ceiling: u64,
    max_buffer_size: u64,
    max_storage_binding_size: u64,
    receipt_available: bool,
    receipt_limit: usize,
    texture_tails: (Cost, Cost),
    buffer_cost: Cost,
    installs: Vec<Install>,
    views: Vec<View>,
    window_limit: usize,
    window_wake: bool,
    captures: Vec<Option<Capture>>,
    ready_ids: Vec<Option<PageId>>,
    cursor: Option<PageId>,
    next_binding: u64,
    next_request: u64,
    next_view: u64,
    selection_revision: u64,
    info_revision: u64,
    selection_dirty: bool,
    selection_wait: Option<(Cost, Cost)>,
    cut: Arc<ResidentCut>,
    accepted_cut: u64,
    painted_cut: u64,
    accepted_frame: Option<FrameId>,
    feedback: Option<Box<HintLane<GeometryHint>>>,
    #[cfg(test)]
    cluster_cpu_exclusion: Option<ResourceKey>,
    stats: GeometryStats,
    _controls: AssetCharge,
}

struct ProjectionProgress {
    projection: Option<Projection>,
    node: Option<u32>,
}

impl GeometryRuntime {
    pub(crate) fn new(
        session: &StreamSession,
        limits: &TextureLimits,
        ceiling: u64,
        retained: Budget,
    ) -> Result<Self, CookedError> {
        let generation = session
            .device_generation()
            .ok_or(SessionError::WrongDevice)?;
        let policy = limits.clone().checked(ceiling)?;
        let (global, device) = session.texture_ledgers();
        let consumer = session.texture_consumer();
        let installs = policy.max_assets as usize;
        let views = policy.max_views as usize;
        let limits = consumer.limits();
        let hub_limit = limits
            .max_deliveries_per_consumer
            .min(limits.max_subscriptions_per_consumer)
            .min(limits.max_deliveries)
            .min(limits.max_subscriptions)
            .min(limits.max_jobs) as usize;
        let window_limit = MAX_GEOMETRY_BATCH.min(hub_limit);
        let capacity = match session.geometry_scheduling() {
            GeometryScheduling::Standard => window_limit,
            GeometryScheduling::DenseFile => {
                use crate::streaming::scheduler::GEOMETRY_READ_AHEAD_PAGES;
                // Leave one per-consumer permit for other page families and at
                // least half the hub delivery slots for other consumers.
                GEOMETRY_READ_AHEAD_PAGES
                    .min(hub_limit.saturating_sub(1))
                    .min(limits.max_deliveries as usize / 2)
                    .max(window_limit)
            }
        };
        let reserve_controls = |capacity| -> Result<AssetCharge, CookedError> {
            let bytes = sum([
                bytes::<Install>(installs)?,
                bytes::<View>(views)?,
                bytes::<Option<Capture>>(capacity)?,
                bytes::<Option<PageId>>(capacity)?,
                bytes::<PressureCohort>(1)?,
                128,
            ])?;
            Ok(AssetCharge::capture(consumer, &retained, bytes, 0, true)?)
        };
        let (capacity, controls, scheduling_status) = match reserve_controls(capacity) {
            Err(CookedError::Scheduler(StreamError::Backpressure | StreamError::TooLarge))
                if capacity > window_limit =>
            {
                (
                    window_limit,
                    reserve_controls(window_limit)?,
                    GeometrySchedulingStatus::ControlBudget,
                )
            }
            result => {
                let status = match session.geometry_scheduling() {
                    GeometryScheduling::Standard => GeometrySchedulingStatus::Standard,
                    GeometryScheduling::DenseFile if capacity > window_limit => {
                        GeometrySchedulingStatus::DenseFile
                    }
                    GeometryScheduling::DenseFile => GeometrySchedulingStatus::HubCapacity,
                };
                (capacity, result?, status)
            }
        };
        let mut view_rows = reserved(views)?;
        view_rows.resize_with(views, View::default);
        let mut captures = reserved(capacity)?;
        captures.resize_with(capacity, || None);
        let mut ready_ids = reserved(capacity)?;
        ready_ids.resize(capacity, None);
        Ok(Self {
            owner: session.owner(),
            listener: consumer.id(),
            notify_service: Box::new(consumer.service_notifier()),
            generation,
            global,
            device,
            session_buffer_limit: session.stream_buffer_limit(),
            root_wait: None,
            observe_retirement: session.geometry_retirement_observer(generation),
            pressure_cohort: None,
            retained,
            policy,
            ceiling,
            max_buffer_size: session.stream_buffer_limit(),
            max_storage_binding_size: 0,
            receipt_available: true,
            receipt_limit: session.stream_use_limit(),
            texture_tails: (Cost::default(), Cost::default()),
            buffer_cost: Cost::default(),
            installs: reserved(installs)?,
            views: view_rows,
            window_limit,
            window_wake: false,
            captures,
            ready_ids,
            cursor: None,
            next_binding: 0,
            next_request: 0,
            next_view: 0,
            selection_revision: 0,
            info_revision: 0,
            selection_dirty: false,
            selection_wait: None,
            cut: Arc::new(ResidentCut::empty(0)),
            accepted_cut: 0,
            painted_cut: 0,
            accepted_frame: None,
            feedback: None,
            #[cfg(test)]
            cluster_cpu_exclusion: None,
            stats: GeometryStats {
                scheduling_status,
                scheduling_window_limit: capacity as u32,
                ..GeometryStats::default()
            },
            _controls: controls,
        })
    }

    pub(crate) fn upload_page_limit(&self, carried: usize) -> usize {
        use super::MAX_DENSE_GEOMETRY_UPLOADS;

        let limit = self.captures.len().min(MAX_DENSE_GEOMETRY_UPLOADS);
        if limit <= MAX_GEOMETRY_BATCH {
            return MAX_GEOMETRY_BATCH;
        }
        carried
            .saturating_add(self.ready().take(limit).count())
            .clamp(MAX_GEOMETRY_BATCH, limit)
    }

    pub(crate) fn set_buffer_limits(
        &mut self,
        max_buffer_size: u64,
        max_storage_binding_size: u64,
    ) {
        self.max_buffer_size = max_buffer_size.min(self.session_buffer_limit);
        self.max_storage_binding_size = max_storage_binding_size;
    }

    pub(crate) fn set_receipt_available(&mut self, available: bool) {
        if self.receipt_available != available {
            self.receipt_available = available;
            if self.has_receipt_blocked_demand() {
                self.info_changed();
            }
            if available && self.receipt_work_resumed() {
                (self.notify_service)();
            }
        }
    }

    pub(crate) fn bind(
        &mut self,
        session: &StreamSession,
        scene: &Scene,
        instance: &CookedInstance,
    ) -> Result<(), CookedError> {
        self.check_session(session)?;
        let asset = scene.cooked_install(instance)?;
        let Some(index) = asset.geometry_index() else {
            return Ok(());
        };
        let consumer = session.texture_consumer();
        asset.check_source(consumer)?;
        if self
            .installs
            .iter()
            .any(|install| install.owns_instance(instance))
        {
            return Ok(());
        }
        if self.installs.len() == self.installs.capacity()
            || instance.meshes().len() != index.meshes().len()
        {
            return Err(SessionError::Capacity.into());
        }
        let view_rows = index
            .nodes()
            .len()
            .checked_mul(self.views.len())
            .ok_or(SessionError::TooLarge)?;
        let capacity = sum([
            bytes::<Option<MeshBinding>>(index.meshes().len())?,
            bytes::<NodeDemand>(index.nodes().len())?,
            bytes::<Page>(index.pages().len())?,
            bytes::<DemandNode>(view_rows)?,
        ])?;
        let charge = AssetCharge::capture(consumer, &self.retained, capacity, 0, true)?;
        let epoch = self
            .next_binding
            .checked_add(1)
            .ok_or(SessionError::IdentityExhausted)?;
        let mut meshes = reserved(index.meshes().len())?;
        for (mesh, handle) in instance.meshes().iter().enumerate() {
            let handle = scene.resolve(*handle)?;
            let (_, ordinal) = scene.paged_mesh(handle).ok_or(CookedError::StaleTarget)?;
            if ordinal as usize != mesh {
                return Err(CookedError::StaleTarget);
            }
            let revision = scene
                .meshes
                .get(handle.index(), handle.generation())
                .ok_or(CookedError::StaleTarget)?
                .revision;
            meshes.push(Some(MeshBinding {
                handle,
                revision,
                first_node: None,
                roots_only: false,
                pending_roots_only: false,
            }));
        }
        let mut nodes = reserved(index.nodes().len())?;
        nodes.resize_with(index.nodes().len(), NodeDemand::default);
        for (id, node) in index.nodes().iter().enumerate().rev() {
            let binding = meshes[node.mesh as usize]
                .as_mut()
                .ok_or(SessionError::InvalidResource)?;
            nodes[id].next_for_mesh = binding.first_node.replace(id as u32);
            nodes[id].has_split_below =
                has_split_below(node, index.nodes(), index.pages(), |child| {
                    nodes[child as usize].has_split_below
                });
            for child in node.children.clone() {
                nodes[child as usize].parent = Some(id as u32);
            }
        }
        for node in &mut nodes {
            node.wanted = node.parent.is_none();
        }
        let mut pages = reserved(index.pages().len())?;
        pages.resize_with(index.pages().len(), Page::default);
        let mut views = reserved(view_rows)?;
        views.resize_with(view_rows, DemandNode::default);

        let install = Install {
            asset: asset.clone(),
            instance: instance.clone(),
            scene: scene.id(),
            epoch,
            meshes,
            nodes,
            pages,
            root_failure: None,
            suppressed: false,
            pending_suppression: false,
            views,
            _charge: charge,
        };
        self.check_roots(session, Some(&install))?;
        self.stats.index_bytes = self.stats.index_bytes.saturating_add(
            asset
                .manifest()
                .geometry
                .map_or(0, |reference| reference.bytes),
        );
        self.next_binding = epoch;
        self.installs.push(install);
        self.info_changed();
        self.selection_dirty = true;
        self.changed();
        session.notify_service();
        Ok(())
    }

    pub(crate) fn unbind(
        &mut self,
        session: &StreamSession,
        _scene: &Scene,
        instance: &CookedInstance,
    ) -> bool {
        let Some(index) = self
            .installs
            .iter()
            .position(|install| install.owns_instance(instance))
        else {
            return false;
        };
        self.remove_install(session.texture_consumer(), index);
        self.refresh_cut_after_removal(session.texture_consumer());
        true
    }

    pub(crate) fn validate(&mut self, session: &StreamSession, scene: &Scene) -> bool {
        if self.check_session(session).is_err() {
            let changed = !self.installs.is_empty();
            self.invalidate(session);
            return changed;
        }
        let consumer = session.texture_consumer();
        let mut changed = false;
        for index in (0..self.installs.len()).rev() {
            let install = &mut self.installs[index];
            if install.scene != scene.id() {
                self.remove_install(consumer, index);
                changed = true;
                continue;
            }
            if install.root_failure != Some(GeometryFailure::SourceClosed)
                && install.asset.check_source(consumer).is_err()
            {
                install.root_failure = Some(GeometryFailure::SourceClosed);
                changed = true;
            }
            for mesh in 0..install.meshes.len() {
                let Some(binding) = install.meshes[mesh] else {
                    continue;
                };
                let current = scene.paged_mesh(binding.handle).is_some_and(|(_, index)| {
                    index as usize == mesh
                        && scene
                            .meshes
                            .get(binding.handle.index(), binding.handle.generation())
                            .is_some_and(|entry| entry.revision == binding.revision)
                });
                if !current {
                    install.revoke_mesh(mesh);
                    changed = true;
                }
            }
            if install.is_empty() {
                self.remove_install(consumer, index);
            }
        }
        if changed {
            self.info_changed();
            self.cancel_unwanted(consumer);
            self.refresh_cut_after_removal(consumer);
        }
        changed
    }

    pub(crate) fn invalidate(&mut self, session: &StreamSession) {
        let consumer = session.texture_consumer();
        while !self.installs.is_empty() {
            self.remove_install(consumer, self.installs.len() - 1);
        }
        self.views.fill_with(View::default);
        self.selection_dirty = false;
        self.selection_wait = None;
        self.cut = Arc::new(ResidentCut::empty(self.cut.epoch));
        self.accepted_cut = self.cut.epoch;
        self.painted_cut = self.cut.epoch;
        self.root_wait = None;
        self.pressure_cohort = None;
        let _ = session.texture_wait(TextureWait::GeometryCapture, None);
        let _ = session.texture_wait(TextureWait::GeometryRoots, None);
        self.changed();
    }

    pub(crate) fn set_service_ceiling(
        &mut self,
        session: &StreamSession,
        bytes: u64,
    ) -> Result<(), CookedError> {
        self.check_session(session)?;
        if bytes == 0 {
            return Err(CookedError::InvalidLimits);
        }
        if self.ceiling != bytes {
            self.ceiling = bytes;
            self.enforce_ceiling(session.texture_consumer());
            self.info_changed();
            self.changed();
            session.notify_service();
        }
        Ok(())
    }

    pub(crate) fn cut(&self) -> &ResidentCut {
        &self.cut
    }

    pub(crate) fn cut_snapshot(&self) -> Arc<ResidentCut> {
        Arc::clone(&self.cut)
    }

    pub(crate) fn confirm_cut(&mut self, frame: FrameId, epoch: u64) {
        if epoch != self.cut.epoch || self.accepted_frame.is_some_and(|last| frame <= last) {
            return;
        }
        self.accepted_frame = Some(frame);
        self.painted_cut = epoch;
        if self.accepted_cut != epoch {
            self.accepted_cut = epoch;
            self.stats.cut_switches = self.stats.cut_switches.saturating_add(1);
        }
    }

    pub(crate) fn acknowledge_empty_paint(&mut self, frame: FrameId, epoch: u64) {
        if epoch == self.cut.epoch && self.accepted_frame.is_none_or(|last| frame > last) {
            self.accepted_frame = Some(frame);
            self.painted_cut = epoch;
        }
    }

    pub(crate) fn needs_paint(&self) -> bool {
        self.cut.epoch != self.painted_cut && !self.cut.is_empty()
    }

    pub(crate) fn info_revision(&self) -> u64 {
        self.info_revision
    }

    fn info_changed(&mut self) {
        self.info_revision = self.info_revision.saturating_add(1);
    }

    pub(crate) fn note_staged(&mut self, bytes: u64) {
        self.stats.staged_pages = self.stats.staged_pages.saturating_add(1);
        self.stats.staged_bytes = self.stats.staged_bytes.saturating_add(bytes);
    }

    pub(crate) fn logical_bytes(&self) -> u64 {
        slabs::physical_bytes(
            self.installs
                .iter()
                .flat_map(|install| &install.pages)
                .filter_map(|page| Some(&page.state.resident()?.page.candidate)),
        )
    }

    fn changed(&mut self) {
        self.selection_revision = self.selection_revision.saturating_add(1);
    }

    fn check_session(&self, session: &StreamSession) -> Result<(), SessionError> {
        if session.owner() != self.owner || session.texture_consumer().id() != self.listener {
            return Err(SessionError::WrongOwner);
        }
        if session.device_generation() != Some(self.generation) {
            return Err(SessionError::WrongDevice);
        }
        Ok(())
    }

    fn locate(&self, id: PageId) -> Option<(usize, usize)> {
        let part = usize::try_from(id.key.key.part.checked_sub(1)?).ok()?;
        self.installs
            .iter()
            .position(|install| install.id(part) == Some(id))
            .map(|index| (index, part))
    }

    fn remove_install(&mut self, consumer: &Consumer, index: usize) {
        let epoch = self.installs[index].epoch;
        if let Some(feedback) = &mut self.feedback {
            feedback.retain(|offer| offer.hint.binding != epoch);
        }
        self.cancel_captures(consumer, |_, capture| capture.binding == epoch);
        let mut install = self.installs.remove(index);
        self.prune_ready();
        for page in &mut install.pages {
            page.revoke();
        }
        self.changed();
        self.info_changed();
    }
}

fn reserved<T>(size: usize) -> Result<Vec<T>, StreamError> {
    let mut out = Vec::new();
    out.try_reserve_exact(size)
        .map_err(|_| StreamError::Allocation)?;
    Ok(out)
}

fn bytes<T>(count: usize) -> Result<u64, SessionError> {
    size_of::<T>()
        .checked_mul(count)
        .map(|bytes| bytes as u64)
        .ok_or(SessionError::TooLarge)
}

fn sum(values: impl IntoIterator<Item = u64>) -> Result<u64, SessionError> {
    values.into_iter().try_fold(0_u64, |total, bytes| {
        total.checked_add(bytes).ok_or(SessionError::TooLarge)
    })
}
