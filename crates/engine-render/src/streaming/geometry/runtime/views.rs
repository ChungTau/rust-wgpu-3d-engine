use super::super::selection::{should_refine, walk_cut};
use super::*;
use crate::streaming::session::PageClient;

#[derive(Clone, Copy)]
enum ReceiptBuild {
    Current,
    Pending,
    Reset,
}

impl ReceiptBuild {
    fn suppressed(self, install: &Install) -> bool {
        match self {
            Self::Current => install.suppressed,
            Self::Pending => install.suppressed || install.pending_suppression,
            Self::Reset => false,
        }
    }

    fn roots_only(self, mesh: MeshBinding) -> bool {
        match self {
            Self::Current => mesh.roots_only,
            Self::Pending => mesh.roots_only || mesh.pending_roots_only,
            Self::Reset => false,
        }
    }
}

#[derive(Default)]
pub(super) struct View {
    slot: Option<u32>,
    front: Option<(usize, u64)>,
    working: Option<(usize, u64)>,
    observation: Option<(GeometrySample, ProjectionProgress)>,
    balance: u32,
}

impl GeometryRuntime {
    pub(super) fn demand_sweep_pending(&self) -> bool {
        self.views
            .iter()
            .any(|view| view.front.is_none() && view.working.is_some())
    }

    pub(crate) fn begin_view(&mut self, view: u32, restart: bool) -> Result<(), CookedError> {
        let index = self
            .views
            .iter()
            .position(|row| row.slot == Some(view))
            .or_else(|| self.views.iter().position(|row| row.slot.is_none()))
            .ok_or(SessionError::Capacity)?;
        let row = &mut self.views[index];
        row.slot = Some(view);
        if restart || row.working.is_none() {
            self.next_view = self
                .next_view
                .checked_add(1)
                .ok_or(SessionError::IdentityExhausted)?;
            let plane = row.front.map_or(0, |(plane, _)| 1 - plane);
            row.working = Some((plane, self.next_view));
            row.observation = None;
            if restart && row.front.take().is_some() {
                self.selection_dirty = true;
            }
        }
        row.balance = self.policy.max_view_samples;
        Ok(())
    }

    /// Charges an empty layer or skipped draw row to the same budget as node visits.
    pub(crate) fn spend_view_scan(&mut self, view: u32) -> bool {
        let Some(row) = self.views.iter_mut().find(|row| row.slot == Some(view)) else {
            return false;
        };
        if row.working.is_none() || row.balance == 0 {
            return false;
        }
        row.balance -= 1;
        self.stats.placement_node_visits = self.stats.placement_node_visits.saturating_add(1);
        true
    }

    /// Returns false when the caller should continue at this same placement.
    pub(crate) fn observe(&mut self, sample: GeometrySample) -> bool {
        let Some(view_index) = self
            .views
            .iter()
            .position(|row| row.slot == Some(sample.view))
        else {
            return true;
        };
        let view = &mut self.views[view_index];
        let Some((plane, epoch)) = view.working else {
            return true;
        };
        if view.balance == 0 {
            return false;
        }
        let install = self.installs.iter_mut().find_map(|install| {
            let mesh = install
                .meshes
                .iter()
                .position(|binding| binding.is_some_and(|m| m.handle == sample.mesh))?;
            let binding = install.meshes[mesh]?;
            Some((install, binding))
        });
        let Some((install, binding)) = install else {
            view.balance -= 1;
            self.stats.placement_node_visits = self.stats.placement_node_visits.saturating_add(1);
            return true;
        };
        let Some(index) = install.asset.geometry_index() else {
            return true;
        };
        let observation = view.observation.get_or_insert_with(|| {
            (
                sample,
                ProjectionProgress {
                    projection: Projection::new(sample),
                    node: binding.first_node,
                },
            )
        });
        if observation.0.node != sample.node
            || observation.0.mesh != sample.mesh
            || observation.0.instance != sample.instance
            || observation.0.placement != sample.placement
            || observation.0.population_revision != sample.population_revision
        {
            return false;
        }
        let progress = &mut observation.1;
        let nodes = index.nodes();
        let mut visits = 0;
        while let Some(node) = progress.node.filter(|_| visits < view.balance) {
            let node = node as usize;
            let demand = &install.nodes[node];
            let pixels = Projection::demand(
                progress.projection.as_ref(),
                &nodes[node],
                demand.has_split_below,
            );
            install.views[view_index * nodes.len() + node].accumulate(
                plane,
                epoch,
                pixels,
                sample.color,
            );
            progress.node = demand.next_for_mesh;
            visits += 1;
        }
        self.stats.placement_node_visits = self
            .stats
            .placement_node_visits
            .saturating_add(u64::from(visits));
        view.balance -= visits;
        if progress.node.is_none() {
            view.observation = None;
            true
        } else {
            false
        }
    }

    pub(crate) fn finish_view(
        &mut self,
        session: &StreamSession,
        view: u32,
        complete: bool,
    ) -> bool {
        let Some(row) = self.views.iter_mut().find(|row| row.slot == Some(view)) else {
            return false;
        };
        if !complete || row.observation.is_some() || row.working.is_none() {
            return false;
        }
        row.front = row.working.take();
        self.selection_dirty = true;
        self.refresh_selection(session.texture_consumer())
    }

    pub(crate) fn clear_view(&mut self, session: &StreamSession, view: u32) -> bool {
        let Some(row) = self.views.iter_mut().find(|row| row.slot == Some(view)) else {
            return false;
        };
        *row = View::default();
        self.selection_dirty = true;
        self.refresh_selection(session.texture_consumer())
    }

    pub(super) fn refresh_cut_after_removal(&mut self, consumer: &Consumer) {
        // Admission includes other bound installations. Real removal can
        // reopen an infeasible request without changing the camera.
        let mut reopened = false;
        for install in &mut self.installs {
            if install.root_failure.is_some() {
                continue;
            }
            let Some(index) = install.asset.geometry_index() else {
                continue;
            };
            for (node, row) in index.nodes().iter().zip(&mut install.nodes) {
                if install.meshes[node.mesh as usize].is_some() && row.admission_limited {
                    row.clear_error();
                    reopened = true;
                }
            }
        }
        if reopened {
            self.changed();
            self.info_changed();
        }
        let runnable = reopened && self.may_advance(consumer);
        self.selection_dirty = true;
        let switched = self.refresh_selection(consumer);
        if runnable && !switched && self.may_advance(consumer) {
            consumer.service_notifier()();
        }
        if self.cut.is_empty() && !self.cut.meshes.is_empty() {
            self.cut = Arc::new(ResidentCut::empty(self.cut.epoch.saturating_add(1)));
            self.info_changed();
        }
    }

    pub(super) fn refresh_selection(&mut self, consumer: &Consumer) -> bool {
        if !self.selection_dirty {
            return false;
        }
        let was_runnable = self.may_advance(consumer);
        self.selection_wait = None;
        // Try complete proofs before rebuilding the cut. An invalid group
        // leaves its already published parent selectable.
        let mut retry = false;
        let mut changed_info = false;
        let mut lost_demand = false;
        for install in &mut self.installs {
            changed_info |= update_demand(install, &self.views, &mut lost_demand);
            let outcome =
                verify_groups(consumer, &self.retained, install, &mut self.selection_wait);
            retry |= outcome.blocked;
            if outcome.rejected {
                changed_info = true;
                update_demand(install, &self.views, &mut lost_demand);
            }
        }
        if lost_demand {
            consumer.invalidate_read_ahead();
        }
        self.cancel_unwanted(consumer);
        let switched = match self.build_cut(consumer, ReceiptBuild::Current) {
            Ok(mut rebuilt) => {
                let switched = !same_draws(&self.cut, &rebuilt);
                if switched {
                    rebuilt.epoch = self.cut.epoch.saturating_add(1);
                    self.changed();
                    consumer.service_notifier()();
                }
                if switched || rebuilt.missing != self.cut.missing {
                    if switched {
                        self.set_active_pages(&rebuilt);
                    }
                    self.cut = Arc::new(rebuilt);
                    changed_info = true;
                }
                self.selection_dirty = retry;
                switched
            }
            Err(_) => {
                self.selection_dirty = retry || self.selection_wait.is_some();
                false
            }
        };
        if changed_info {
            self.info_changed();
        }
        if !switched && !was_runnable && self.may_advance(consumer) {
            consumer.service_notifier()();
        }
        switched
    }

    fn set_active_pages(&mut self, cut: &ResidentCut) {
        for install in &mut self.installs {
            for node in &mut install.nodes {
                node.active_fallback = false;
            }
            for page in &mut install.pages {
                page.active = false;
            }
        }
        for mesh in &cut.meshes {
            for page in &mesh.pages {
                let id = PageId {
                    mesh: mesh.mesh,
                    key: page.candidate.intent().key(),
                };
                if let Some((install, row)) = self.locate(id) {
                    let install = &mut self.installs[install];
                    install.pages[row].active = true;
                    let mut parent = install.nodes[page.node as usize].parent;
                    while let Some(id) = parent {
                        let node = &mut install.nodes[id as usize];
                        if std::mem::replace(&mut node.active_fallback, true) {
                            break;
                        }
                        parent = node.parent;
                    }
                }
            }
        }
    }

    fn build_cut(
        &mut self,
        consumer: &Consumer,
        limits: ReceiptBuild,
    ) -> Result<ResidentCut, SessionError> {
        let mut mesh_count = 0;
        let mut part_count = 0;
        let mut scratch_count = 0;
        for install in &self.installs {
            mesh_count += install.meshes.iter().flatten().count();
            part_count += install.pages.len();
            scratch_count = scratch_count.max(install.nodes.len());
        }
        if mesh_count == 0 {
            return Ok(ResidentCut::empty(self.cut.epoch));
        }
        let peak = self.cut_capture(None).map_err(|_| SessionError::TooLarge)?;
        let mut charge = match AssetCharge::capture(consumer, &self.retained, peak, 0, true) {
            Ok(charge) => charge,
            Err(error) => {
                if matches!(error, StreamError::Backpressure) {
                    self.selection_wait = capture_wait(consumer, peak);
                }
                return Err(error.into());
            }
        };
        let mut meshes = reserved(mesh_count)?;
        let mut missing = reserved(part_count)?;
        let mut scratch = reserved(scratch_count)?;
        let mut retained = sum([
            bytes::<CutMesh>(meshes.capacity())?,
            bytes::<MissingPart>(missing.capacity())?,
            bytes::<ResidentCut>(1)?,
            bytes::<usize>(2)?,
        ])?;
        for install in &self.installs {
            let Some(index) = install.asset.geometry_index() else {
                continue;
            };
            if limits.suppressed(install) {
                continue;
            }
            let drawable = install.roots_complete();
            for (mesh, binding) in install.meshes.iter().enumerate() {
                let Some(binding) = binding else {
                    continue;
                };
                let roots_only = limits.roots_only(*binding);
                let roots = index
                    .roots(mesh as u32)
                    .ok_or(SessionError::InvalidResource)?;
                let mut capacity = 0;
                if drawable {
                    if roots_only {
                        capacity = roots
                            .clone()
                            .map(|node| index.nodes()[node as usize].parts.len())
                            .sum();
                    } else {
                        let mut node = binding.first_node;
                        while let Some(id) = node {
                            capacity += index.nodes()[id as usize]
                                .parts
                                .clone()
                                .filter(|part| {
                                    install.pages[*part as usize - 1].state.resident().is_some()
                                })
                                .count();
                            node = install.nodes[id as usize].next_for_mesh;
                        }
                    }
                }
                let mut pages = reserved(capacity)?;
                if drawable {
                    walk_cut(
                        index.nodes(),
                        roots,
                        &mut scratch,
                        |node, bounds| {
                            !roots_only
                                && install.nodes[node as usize].refine
                                && install.nodes[node as usize].verified
                                && bounds.children.clone().all(|child| {
                                    let row = &install.nodes[child as usize];
                                    row.wanted
                                        && row.error.is_none()
                                        && node_resident(install, &index.nodes()[child as usize])
                                })
                        },
                        |_, bounds| {
                            for part in bounds.parts.clone() {
                                let resident = install.pages[part as usize - 1]
                                    .state
                                    .resident()
                                    .ok_or(SessionError::InvalidResource)?;
                                pages.push(resident.page.clone());
                            }
                            Ok(())
                        },
                    )?;
                }
                if !pages.is_empty() {
                    retained = sum([retained, bytes::<CutPage>(pages.capacity())?])?;
                    meshes.push(CutMesh {
                        mesh: binding.handle,
                        first_page: 0,
                        meshlet_count: pages.iter().try_fold(0_usize, |count, page| {
                            count
                                .checked_add(page.meshlets.len())
                                .ok_or(SessionError::TooLarge)
                        })?,
                        pages,
                    });
                }
            }
            for (page, part) in install.pages.iter().zip(index.pages()) {
                let bounds = &index.nodes()[part.node as usize];
                if install.nodes[part.node as usize].wanted
                    && page.state.resident().is_none()
                    && let Some(mesh) = install.meshes[bounds.mesh as usize]
                    && (!limits.roots_only(mesh)
                        || install.nodes[part.node as usize].parent.is_none())
                {
                    missing.push(MissingPart {
                        key: part.key,
                        mesh: mesh.handle,
                        node: part.node,
                        bounds: bounds.bounds,
                        error: bounds.error,
                    });
                }
            }
        }
        meshes.sort_unstable_by_key(|row| row.mesh);
        let mut draw_page_count = 0;
        for row in &mut meshes {
            row.first_page = draw_page_count;
            draw_page_count += row.pages.len();
        }
        missing.sort_unstable_by_key(|row| (row.mesh, row.key));
        let retained_charge = charge.split(retained).map_err(|_| SessionError::TooLarge)?;
        Ok(ResidentCut {
            epoch: self.cut.epoch,
            meshes,
            draw_page_count,
            missing,
            _charge: Some(retained_charge),
        })
    }

    pub(crate) fn root_page_count(&self, mesh: MeshHandle) -> Option<usize> {
        let (install, mesh) = self.installs.iter().find_map(|install| {
            let ordinal = install
                .meshes
                .iter()
                .position(|slot| slot.is_some_and(|slot| slot.handle == mesh))?;
            Some((install, ordinal as u32))
        })?;
        if !install.roots_complete() {
            return None;
        }
        let index = install.asset.geometry_index()?;
        Some(
            index
                .roots(mesh)?
                .map(|node| index.nodes()[node as usize].parts.len())
                .sum(),
        )
    }

    /// Apply receipt relief to the actual contributing meshes of this cut.
    /// The renderer owns the output stamp and picks the representative mesh for suppression.
    pub(crate) fn limit_receipt(
        &mut self,
        session: &StreamSession,
        epoch: u64,
        contributors: impl Iterator<Item = MeshHandle>,
        action: ReceiptFallback,
    ) -> Result<bool, SessionError> {
        self.check_session(session)?;
        if self.cut.epoch != epoch {
            return Ok(false);
        }
        let mut changed = false;
        for mesh in contributors {
            if self.cut.pages(mesh).is_none() {
                continue;
            }
            let Some((install, ordinal)) = self.installs.iter_mut().find_map(|install| {
                let ordinal = install
                    .meshes
                    .iter()
                    .position(|binding| binding.is_some_and(|binding| binding.handle == mesh))?;
                Some((install, ordinal))
            }) else {
                continue;
            };
            if install.suppressed {
                continue;
            }
            match action {
                ReceiptFallback::Suppress => {
                    install.pending_suppression = true;
                    changed = true;
                    break;
                }
                ReceiptFallback::RootsOnly => {
                    if let Some(binding) = &mut install.meshes[ordinal]
                        && !binding.roots_only
                        && !binding.pending_roots_only
                    {
                        binding.pending_roots_only = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            return Ok(false);
        }
        self.apply_receipt_limits(session, ReceiptBuild::Pending)?;
        if self.has_window_relief(session.texture_consumer()) {
            session.notify_service();
        }
        Ok(true)
    }

    pub(crate) fn reset_receipt_limits(
        &mut self,
        session: &StreamSession,
    ) -> Result<bool, SessionError> {
        self.check_session(session)?;
        if !self.installs.iter().any(|install| {
            install.suppressed || install.meshes.iter().flatten().any(|mesh| mesh.roots_only)
        }) {
            return Ok(false);
        }
        self.apply_receipt_limits(session, ReceiptBuild::Reset)?;
        Ok(true)
    }

    fn apply_receipt_limits(
        &mut self,
        session: &StreamSession,
        limits: ReceiptBuild,
    ) -> Result<(), SessionError> {
        let consumer = session.texture_consumer();
        // Build first so pressure leaves the active snapshot, demand and reservations intact.
        let prior_wait = self.selection_wait;
        let result = self.build_cut(consumer, limits);
        self.selection_wait = prior_wait;
        for install in &mut self.installs {
            if result.is_ok() {
                install.suppressed = limits.suppressed(install);
            }
            install.pending_suppression = false;
            for mesh in install.meshes.iter_mut().flatten() {
                if result.is_ok() {
                    mesh.roots_only = limits.roots_only(*mesh);
                }
                mesh.pending_roots_only = false;
            }
        }
        let mut cut = result?;
        let switched = !same_draws(&self.cut, &cut);
        if switched {
            cut.epoch = self.cut.epoch.saturating_add(1);
            self.set_active_pages(&cut);
            self.changed();
        }
        if switched || cut.missing != self.cut.missing {
            self.cut = Arc::new(cut);
        }
        self.info_changed();
        if matches!(limits, ReceiptBuild::Reset) {
            self.selection_dirty = true;
        }
        Ok(())
    }

    pub(crate) fn oldest_idle(&self, session: &StreamSession) -> Option<(u64, PageId)> {
        self.installs
            .iter()
            .filter_map(|install| {
                let index = install.asset.geometry_index()?;
                install
                    .pages
                    .iter()
                    .enumerate()
                    .filter_map(|(page, row)| {
                        let resident = row.state.resident()?;
                        let id = install.id(page)?;
                        let parent = install.nodes[resident.page.node as usize].parent?;
                        let node = &install.nodes[resident.page.node as usize];
                        let mesh = index.nodes()[resident.page.node as usize].mesh;
                        let idle = !row.active && (!node.wanted || install.detail_clamped(mesh));
                        let active =
                            row.active && node_resident(install, &index.nodes()[parent as usize]);
                        (idle && !session.geometry_in_use(resident.page.candidate.lease().id())
                            || active)
                            .then_some((resident.last_use, id))
                    })
                    .min()
            })
            .min()
    }

    pub(crate) fn trim_one(&mut self, session: &StreamSession, id: PageId) -> bool {
        let Some((install, page)) = self.locate(id) else {
            return false;
        };
        let Some(resident) = self.installs[install].pages[page].state.resident() else {
            return false;
        };
        let node = resident.page.node;
        let Some(parent) = self.installs[install].nodes[node as usize].parent else {
            return false;
        };
        let was_active = self.installs[install].pages[page].active;
        if !was_active && session.geometry_in_use(resident.page.candidate.lease().id()) {
            return false;
        }
        let consumer = session.texture_consumer();
        if was_active {
            self.installs[install].nodes[parent as usize].fail_group(GeometryFailure::GroupBudget);
            self.selection_dirty = true;
            self.refresh_selection(consumer);
            if self.installs[install].pages[page].active {
                self.installs[install].nodes[parent as usize].clear_error();
                self.info_changed();
                return false;
            }
        }
        self.installs[install].nodes[parent as usize].verified = false;
        self.installs[install].pages[page].revoke();
        self.selection_dirty = true;
        self.changed();
        self.info_changed();
        session.notify_service();
        true
    }

    pub(crate) fn info(&self, mesh: MeshHandle) -> Option<GeometryInfo> {
        let (install, mesh_index) = self.installs.iter().find_map(|install| {
            Some((
                install,
                install
                    .meshes
                    .iter()
                    .position(|row| row.is_some_and(|row| row.handle == mesh))?,
            ))
        })?;
        let index = install.asset.geometry_index()?;
        let fallback = self.install_failure(install).or_else(|| {
            index
                .nodes()
                .iter()
                .enumerate()
                .filter(|(_, node)| node.mesh as usize == mesh_index)
                .filter_map(|(node, _)| self.replacement_failure(install, index, node))
                .min_by_key(|failure| is_limited(*failure))
        });
        let pixels = index
            .nodes()
            .iter()
            .enumerate()
            .filter(|(_, node)| node.mesh as usize == mesh_index)
            .map(|(node, _)| install.nodes[node].pixels)
            .fold(0.0_f64, f64::max);
        let pages = self.cut.pages(mesh).unwrap_or_default();
        let missing = self
            .cut
            .missing
            .iter()
            .filter(|row| row.mesh == mesh)
            .count() as u32;
        let resident = install
            .pages
            .iter()
            .enumerate()
            .filter(|(page, row)| {
                row.state.resident().is_some()
                    && install.id(*page).is_some_and(|id| id.mesh == mesh)
            })
            .count() as u32;
        let state = match (pages.is_empty(), fallback, missing) {
            (_, Some(GeometryFailure::GroupBudget | GeometryFailure::ReceiptCapacity), _) => {
                GeometryState::Limited
            }
            (true, Some(_), _) => GeometryState::Failed,
            (true, None, _) => GeometryState::PendingRoots,
            (false, _, 0) => GeometryState::Resident,
            (false, _, _) => GeometryState::WaitingChildren,
        };
        Some(GeometryInfo {
            source: install.asset.source(),
            asset: install.asset.key(),
            mesh: mesh_index as u32,
            state,
            cut_epoch: self.cut.epoch,
            resident_pages: resident,
            active_pages: pages.len() as u32,
            missing_pages: missing,
            triangles: pages
                .iter()
                .flat_map(|page| page.meshlets.iter())
                .map(|meshlet| u64::from(meshlet.index_count / 3))
                .sum(),
            projected_error_px: pixels as f32,
            fallback,
        })
    }

    pub(crate) fn stats(&self) -> GeometryStats {
        let mut stats = self.stats.clone();
        stats.resident_gpu_bytes = self.logical_bytes();
        stats.active_gpu_bytes = slabs::physical_bytes(
            self.cut
                .meshes
                .iter()
                .filter_map(|mesh| self.cut.pages(mesh.mesh))
                .flatten()
                .map(|page| &page.candidate),
        );
        stats.pinned_gpu_bytes = slabs::physical_bytes(self.installs.iter().flat_map(|install| {
            install.pages.iter().filter_map(|page| {
                let resident = page.state.resident()?;
                let row = &install.nodes[resident.page.node as usize];
                (row.parent.is_none() || row.verified).then_some(&resident.page.candidate)
            })
        }));
        stats.peak_retained_cpu_bytes = self.retained.peak().cpu;
        stats.missing_pages = self.cut.missing().len() as u64;
        stats.limited_groups = 0;
        stats.failed_groups = 0;
        for install in &self.installs {
            if let Some(failure) = self.install_failure(install) {
                count_failure(&mut stats, failure);
                continue;
            }
            let Some(index) = install.asset.geometry_index() else {
                continue;
            };
            for node in 0..install.nodes.len() {
                if let Some(failure) = self.replacement_failure(install, index, node) {
                    count_failure(&mut stats, failure);
                }
            }
        }
        stats
    }
    fn install_failure(&self, install: &Install) -> Option<GeometryFailure> {
        install.root_failure.or_else(|| {
            (install.suppressed || (!self.receipt_available && self.root_needs_write(install)))
                .then_some(GeometryFailure::ReceiptCapacity)
        })
    }

    fn replacement_failure(
        &self,
        install: &Install,
        index: &super::super::GeometryIndex,
        parent: usize,
    ) -> Option<GeometryFailure> {
        let row = &install.nodes[parent];
        let node = &index.nodes()[parent];
        if row.owns_failure && row.error.is_some() {
            return row.error;
        }
        if !row.refine || node.children.is_empty() {
            return None;
        }
        (install.detail_clamped(node.mesh)
            || (!self.receipt_available && self.replacement_needs_write(install, index, parent)))
        .then_some(GeometryFailure::ReceiptCapacity)
    }

    pub(super) fn has_receipt_blocked_demand(&self) -> bool {
        self.installs.iter().any(|install| {
            install.root_failure.is_none()
                && !install.suppressed
                && (self.root_needs_write(install)
                    || install.asset.geometry_index().is_some_and(|index| {
                        (0..index.nodes().len())
                            .any(|parent| self.replacement_needs_write(install, index, parent))
                    }))
        })
    }

    fn root_needs_write(&self, install: &Install) -> bool {
        !install.roots_complete()
            && install.asset.geometry_index().is_some_and(|index| {
                index.pages().iter().enumerate().any(|(page, part)| {
                    let node = &install.nodes[part.node as usize];
                    node.parent.is_none()
                        && node.error.is_none()
                        && node.wanted
                        && self.page_needs_write(install, index, page)
                })
            })
    }

    fn replacement_needs_write(
        &self,
        install: &Install,
        index: &super::super::GeometryIndex,
        parent: usize,
    ) -> bool {
        let node = &index.nodes()[parent];
        let row = &install.nodes[parent];
        row.refine
            && row.error.is_none()
            && !install.detail_clamped(node.mesh)
            && node.children.clone().any(|child| {
                install.wants_node(child)
                    && index.nodes()[child as usize]
                        .parts
                        .clone()
                        .any(|part| self.page_needs_write(install, index, part as usize - 1))
            })
    }

    fn page_needs_write(
        &self,
        install: &Install,
        index: &super::super::GeometryIndex,
        page: usize,
    ) -> bool {
        let part = &index.pages()[page];
        let upload = super::pages::page_bytes(part);
        matches!(
            install.pages[page].state,
            PageState::Missing | PageState::Requested | PageState::Ready(_)
        ) && install.meshes[index.nodes()[part.node as usize].mesh as usize].is_some()
            && part.stored <= self.ceiling
            && upload <= self.ceiling.min(self.max_buffer_size)
    }
}

fn is_limited(failure: GeometryFailure) -> bool {
    matches!(
        failure,
        GeometryFailure::GroupBudget | GeometryFailure::ReceiptCapacity
    )
}

fn count_failure(stats: &mut GeometryStats, failure: GeometryFailure) {
    let counter = if is_limited(failure) {
        &mut stats.limited_groups
    } else {
        &mut stats.failed_groups
    };
    *counter = counter.saturating_add(1);
}

fn update_demand(install: &mut Install, views: &[View], lost_demand: &mut bool) -> bool {
    let Some(index) = install.asset.geometry_index() else {
        return false;
    };
    let mut changed_info = false;
    let roots_ready = install.roots_complete();
    let sweep_pending = views
        .iter()
        .any(|view| view.front.is_none() && view.working.is_some());
    for (id, node) in index.nodes().iter().enumerate() {
        let parent = install.nodes[id].parent;
        let mut pixels = 0.0_f64;
        let complete_color = node.parts.clone().all(|part| {
            install.pages[part as usize - 1]
                .state
                .resident()
                .is_some_and(|row| row.color_used)
        });
        let complete_shadow = node.parts.clone().all(|part| {
            install.pages[part as usize - 1]
                .state
                .resident()
                .is_some_and(|row| row.shadow_used)
        });
        for (view, row) in views.iter().enumerate() {
            if let Some((plane, epoch)) = row.front {
                let demand = &install.views[view * index.nodes().len() + id];
                if complete_color {
                    pixels = pixels.max(demand.pixels(plane, epoch, true));
                }
                if complete_shadow {
                    pixels = pixels.max(demand.pixels(plane, epoch, false));
                }
            }
        }
        let live = install.root_failure.is_none() && install.meshes[node.mesh as usize].is_some();
        let wanted = live
            && parent.is_none_or(|parent| {
                let parent = &install.nodes[parent as usize];
                roots_ready && parent.wanted && parent.refine && parent.error.is_none()
            });
        let row = &mut install.nodes[id];
        changed_info |= row.wanted != wanted;
        *lost_demand |= row.wanted && !wanted;
        row.wanted = wanted;
        changed_info |= row.pixels as f32 != pixels as f32;
        row.pixels = pixels;
        if pixels < 1.0
            && !sweep_pending
            && row.error.is_some_and(|error| {
                matches!(
                    error,
                    GeometryFailure::GroupBudget | GeometryFailure::ReceiptCapacity
                )
            })
        {
            row.clear_error();
            changed_info = true;
        }
        // An expired view can no longer start new work. Keep its already verified
        // selection while the replacement sweep is incomplete.
        let preserve = sweep_pending && row.verified && row.refine;
        let refine =
            wanted && row.error.is_none() && (preserve || should_refine(row.refine, pixels));
        changed_info |= row.refine != refine;
        *lost_demand |= row.refine && !refine;
        row.refine = refine;
    }
    changed_info
}

#[derive(Default)]
struct GroupProofOutcome {
    blocked: bool,
    rejected: bool,
}

fn verify_groups(
    consumer: &Consumer,
    retained: &Budget,
    install: &mut Install,
    wait: &mut Option<(Cost, Cost)>,
) -> GroupProofOutcome {
    let mut result = GroupProofOutcome::default();
    let Some(index) = install.asset.geometry_index() else {
        return result;
    };
    for (parent, node) in index.nodes().iter().enumerate() {
        if !install.nodes[parent].refine
            || install.detail_clamped(node.mesh)
            || install.nodes[parent].verified
            || node.children.is_empty()
        {
            continue;
        }
        if node
            .children
            .clone()
            .any(|child| install.nodes[child as usize].error.is_some())
        {
            install.nodes[parent].admission_limited = false;
            install.nodes[parent].error = node
                .children
                .clone()
                .find_map(|child| install.nodes[child as usize].error);
            result.rejected = true;
            continue;
        }
        let inputs = || {
            std::iter::once(node.parts.clone())
                .chain(
                    node.children
                        .clone()
                        .map(|child| index.nodes()[child as usize].parts.clone()),
                )
                .flatten()
        };
        if inputs().any(|part| install.pages[part as usize - 1].state.resident().is_none()) {
            continue;
        }
        let count = inputs().count();
        let capture = index
            .sibling_capture_bytes(parent as u32)
            .ok()
            .and_then(|need| need.checked_add(bytes::<(u32, &GeometryWitness)>(count).ok()?));
        let Some(capture) = capture else {
            install.nodes[parent].fail_group(GeometryFailure::InvalidMetadata);
            result.rejected = true;
            continue;
        };
        let _charge = match AssetCharge::capture(consumer, retained, capture, 0, true) {
            Ok(charge) => charge,
            Err(StreamError::Backpressure) => {
                *wait = capture_wait(consumer, capture);
                result.blocked = true;
                return result;
            }
            Err(_) => {
                install.nodes[parent].fail_group(GeometryFailure::GroupBudget);
                result.rejected = true;
                continue;
            }
        };
        let Ok(mut proofs) = reserved(count) else {
            install.nodes[parent].fail_group(GeometryFailure::GroupBudget);
            result.rejected = true;
            continue;
        };
        proofs.extend(inputs().filter_map(|part| {
            let resident = install.pages[part as usize - 1].state.resident()?;
            Some((part, &resident.page._metadata.proof))
        }));
        if index.validate_siblings(parent as u32, &proofs).is_ok() {
            install.nodes[parent].verified = true;
        } else {
            install.nodes[parent].fail_group(GeometryFailure::InvalidMetadata);
            result.rejected = true;
        }
    }
    result
}

fn node_resident(install: &Install, node: &super::super::GeometryNode) -> bool {
    node.parts
        .clone()
        .all(|part| install.pages[part as usize - 1].state.resident().is_some())
}

fn same_draws(current: &ResidentCut, proposed: &ResidentCut) -> bool {
    current.meshes.len() == proposed.meshes.len()
        && current
            .meshes
            .iter()
            .zip(&proposed.meshes)
            .all(|(old, new)| {
                old.mesh == new.mesh
                    && old.pages.len() == new.pages.len()
                    && old
                        .pages
                        .iter()
                        .zip(&new.pages)
                        .all(|(old, new)| old.candidate.lease().id() == new.candidate.lease().id())
            })
}

fn capture_wait(consumer: &Consumer, cpu: u64) -> Option<(Cost, Cost)> {
    let local = Cost {
        cpu,
        ..Cost::default()
    };
    let global = consumer
        .capture_headroom(0, true)
        .ok()?
        .checked_add(local)?;
    Some((global, local))
}
