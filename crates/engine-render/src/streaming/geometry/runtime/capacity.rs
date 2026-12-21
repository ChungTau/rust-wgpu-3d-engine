use std::collections::BTreeSet;

use super::pages::{cpu, decode_bytes, metadata_bound, page_bytes, room};
use super::*;

const FRAME_SLOT: Cost = Cost {
    slots: 1,
    cpu: 0,
    staging: 0,
    gpu: 0,
};

/// Whole-set residency plus the largest single capture or upload it needs.
/// Taking the peak separately lets a group span multiple frames.
#[derive(Default)]
struct Requirement {
    steady: Cost,
    steady_slabs: BTreeSet<*const GeometrySlab>,
    future: Cost,
    read: Cost,
    decode: u64,
    staging: u64,
    draw_pages: usize,
}

impl Requirement {
    fn add(
        &mut self,
        runtime: &GeometryRuntime,
        consumer: &Consumer,
        part: &super::super::GeometryPart,
        page: &Page,
        root: bool,
        draw: bool,
    ) -> Result<(), GeometryFailure> {
        let upload = page_bytes(part);
        if upload > runtime.max_buffer_size {
            return Err(GeometryFailure::DeviceCapacity);
        }
        if upload > runtime.ceiling {
            return Err(GeometryFailure::UploadTooLarge);
        }
        if part.stored > runtime.ceiling.min(consumer.limits().max_page_bytes) {
            return Err(GeometryFailure::PageTooLarge);
        }

        let root_lane = root && part.stored <= consumer.limits().max_root_bytes;
        let limits = consumer.limits();
        if !root_lane
            && [
                limits.max_deliveries,
                limits.max_subscriptions,
                limits.max_jobs,
                runtime.global.cap().slots,
            ]
            .contains(&1)
        {
            return Err(GeometryFailure::PageTooLarge);
        }

        let metadata = match &page.state {
            PageState::Ready(page) => page.metadata._charge.bytes(),
            PageState::Proposed(page) => page.metadata._charge.bytes(),
            PageState::Resident(page) => page.page._metadata._charge.bytes(),
            _ => metadata_bound(part).map_err(|_| GeometryFailure::GroupBudget)?,
        };
        let slab = match &page.state {
            PageState::Resident(page) => page.page.candidate.slab().cloned(),
            PageState::Proposed(page) => page.witness.slab(),
            _ => slabs::available(&page.slab, part.key),
        };
        let steady_gpu = match &slab {
            Some(slab) if self.steady_slabs.insert(Arc::as_ptr(slab)) => slab.bytes(),
            Some(_) => 0,
            None => upload,
        };
        let allocation = Cost {
            cpu: metadata,
            gpu: steady_gpu,
            slots: 1,
            ..Cost::default()
        };
        self.steady = add(self.steady, allocation)?;
        self.draw_pages += usize::from(draw);
        let needs_cpu = matches!(page.state, PageState::Missing | PageState::Failed(_));
        let needs_gpu =
            needs_cpu || matches!(page.state, PageState::Ready(_) | PageState::Requested);
        if needs_gpu {
            self.future = add(
                self.future,
                Cost {
                    cpu: if needs_cpu { metadata } else { 0 },
                    gpu: if slab.is_some() { 0 } else { upload },
                    ..allocation
                },
            )?;
            self.staging = self.staging.max(upload);
        }
        if needs_cpu {
            let decode = decode_bytes(part).map_err(|_| GeometryFailure::GroupBudget)?;
            let read = consumer
                .capture_headroom(part.stored, root_lane)
                .map_err(|_| GeometryFailure::GroupBudget)?;
            // The decoded page is already represented by its future metadata above.
            let scratch = decode.saturating_sub(metadata);
            self.decode = self.decode.max(scratch);
            self.read.cpu = self.read.cpu.max(read.cpu.saturating_add(scratch));
            self.read.slots = self.read.slots.max(read.slots);
        }
        Ok(())
    }

    fn device(&self, residency: Cost) -> Result<Cost, GeometryFailure> {
        add(
            FRAME_SLOT,
            Cost {
                staging: self.staging,
                gpu: residency.gpu,
                slots: residency.slots,
                ..Cost::default()
            },
        )
    }

    fn global(
        &self,
        consumer: &Consumer,
        device: Cost,
        retained: u64,
        cut: u64,
    ) -> Result<Cost, GeometryFailure> {
        let base = consumer
            .capture_headroom(0, true)
            .map_err(|_| GeometryFailure::GroupBudget)?;
        let peak = self.read.cpu.max(base.cpu.saturating_add(cut));
        let deliveries = if consumer.limits().max_deliveries > 1 {
            2
        } else {
            1
        };
        add(
            device,
            Cost {
                cpu: retained
                    .checked_add(peak)
                    .ok_or(GeometryFailure::GroupBudget)?,
                slots: self.read.slots.max(deliveries),
                ..Cost::default()
            },
        )
    }
}

#[derive(Clone, Copy)]
pub(super) struct SetRoom {
    pub(super) global: Cost,
    pub(super) device: Cost,
    pub(super) retained: Cost,
}

impl SetRoom {
    pub(super) fn with_cpu_relief(mut self, bytes: u64) -> Self {
        self.global.cpu = self.global.cpu.saturating_sub(bytes);
        self.retained.cpu = self.retained.cpu.saturating_sub(bytes);
        self
    }

    pub(super) fn cover(self, other: Self) -> Self {
        fn maximum(a: Cost, b: Cost) -> Cost {
            Cost {
                cpu: a.cpu.max(b.cpu),
                staging: a.staging.max(b.staging),
                gpu: a.gpu.max(b.gpu),
                slots: a.slots.max(b.slots),
            }
        }
        Self {
            global: maximum(self.global, other.global),
            device: maximum(self.device, other.device),
            retained: maximum(self.retained, other.retained),
        }
    }

    pub(super) fn gpu_shortfall(self, runtime: &GeometryRuntime) -> bool {
        self.global.gpu
            > runtime
                .global
                .cap()
                .gpu
                .saturating_sub(runtime.global.used().gpu)
            || self.device.gpu
                > runtime
                    .device
                    .cap()
                    .gpu
                    .saturating_sub(runtime.device.used().gpu)
    }

    pub(super) fn ready(self, runtime: &GeometryRuntime, consumer: &Consumer) -> bool {
        let mut global = self.global;
        global.cpu = global.cpu.saturating_sub(consumer.capture_cpu_credit());
        room(&runtime.global, global)
            && room(&runtime.device, self.device)
            && room(&runtime.retained, self.retained)
    }
}

impl GeometryRuntime {
    pub(crate) fn set_shared_obligations(&mut self, textures: (Cost, Cost), buffers: Cost) {
        self.texture_tails = textures;
        self.buffer_cost = buffers;
    }

    pub(crate) fn check_shared_roots(&self, session: &StreamSession) -> Result<(), CookedError> {
        self.check_roots(session, None)
    }

    pub(super) fn check_roots(
        &self,
        session: &StreamSession,
        extra: Option<&Install>,
    ) -> Result<(), CookedError> {
        let consumer = session.texture_consumer();
        let requirement = self
            .requirement(consumer, extra, None, false)
            .map_err(root_error)?;
        if requirement.steady.slots == 0 {
            return Ok(());
        }
        self.check_permanent(consumer, &requirement, extra, false)
            .map_err(root_error)
    }

    pub(super) fn detail_admission(
        &mut self,
        consumer: &Consumer,
        install: usize,
        parent: u32,
    ) -> Result<Option<PageWait>, GeometryFailure> {
        let Some(need) = self.detail_room(consumer, install, parent)? else {
            return Ok(Some(PageWait::Selection(self.selection_revision)));
        };
        self.live_detail(consumer, need)
    }

    pub(super) fn detail_room(
        &self,
        consumer: &Consumer,
        install: usize,
        parent: u32,
    ) -> Result<Option<SetRoom>, GeometryFailure> {
        let group = Some((install, parent));
        let combined = self.requirement(consumer, None, group, true)?;
        if self
            .check_permanent(consumer, &combined, None, true)
            .is_err()
        {
            let solo = self.requirement(consumer, None, group, false)?;
            self.check_permanent(consumer, &solo, None, true)?;
            if !self.installs[install].nodes[parent as usize].started {
                return Ok(None);
            }
            return self.live_room(consumer, &solo, false).map(Some);
        }
        self.live_room(consumer, &combined, false).map(Some)
    }

    fn live_detail(
        &mut self,
        consumer: &Consumer,
        need: SetRoom,
    ) -> Result<Option<PageWait>, GeometryFailure> {
        if need.ready(self, consumer) {
            return Ok(None);
        }
        if self.window_depth() != 0 {
            return Ok(Some(PageWait::Window(need)));
        }
        if need.gpu_shortfall(self) && !self.awaiting_gpu_retirement(need) {
            return Err(GeometryFailure::GroupBudget);
        }
        Ok(Some(PageWait::Room(need)))
    }

    fn relevant_geometry_frame(&self, through: u64) -> Option<u64> {
        (self.observe_retirement)(through, &|lease| {
            if GeometryCandidate::lease_slab(lease)
                .is_some_and(|slab| self.slab_retirement_is_funded_elsewhere(slab))
            {
                return false;
            }
            let key = lease.key();
            let Some(part) = key.key.part.checked_sub(1) else {
                return false;
            };
            // Already-published pages are live obligations rather than expected
            // relief. Check each installation at the exact source part only.
            !self.installs.iter().any(|install| {
                let page = part as usize;
                install.id(page).is_some_and(|id| id.key == key)
                    && install.pages[page]
                        .state
                        .resident()
                        .is_some_and(|resident| resident.page.candidate.lease().id() == lease.id())
            })
        })
    }

    pub(super) fn awaiting_gpu_retirement(&mut self, need: SetRoom) -> bool {
        if let Some(cohort) = &self.pressure_cohort {
            return cohort.held;
        }
        let used_gpu = self.device.used().gpu;
        let Some(through) = self.relevant_geometry_frame(u64::MAX) else {
            return false;
        };
        self.pressure_cohort = Some(PressureCohort {
            through,
            used_gpu,
            needed_gpu: (need.global.gpu, need.device.gpu),
            held: true,
        });
        true
    }

    pub(super) fn refresh_retirement_pressure(&mut self) -> bool {
        let Some(cohort) = self.pressure_cohort.as_ref().filter(|cohort| cohort.held) else {
            return false;
        };
        let used_gpu = self.device.used().gpu;
        let held = self.relevant_geometry_frame(cohort.through).is_some();
        self.pressure_cohort = Some(PressureCohort {
            used_gpu,
            held,
            ..*cohort
        });
        if held {
            return false;
        }
        self.root_wait = None;
        for install in &mut self.installs {
            for page in &mut install.pages {
                if matches!(page.wait, Some(PageWait::Room(_) | PageWait::Window(_))) {
                    page.wait = None;
                }
            }
        }
        true
    }

    pub(super) fn stranded_detail(&self, consumer: &Consumer) -> Option<(usize, u32, SetRoom)> {
        let group = self
            .installs
            .iter()
            .enumerate()
            .find_map(|(slot, install)| {
                let index = install.asset.geometry_index()?;
                install
                    .nodes
                    .iter()
                    .enumerate()
                    .rev()
                    .find_map(|(id, row)| {
                        (row.started
                            && row.wanted
                            && row.refine
                            && !row.verified
                            && row.error.is_none()
                            && !install.detail_clamped(index.nodes()[id].mesh))
                        .then_some((slot, id as u32))
                    })
            })?;
        let plan = self.requirement(consumer, None, Some(group), true).ok()?;
        let need = self.live_room(consumer, &plan, true).ok()?;
        need.gpu_shortfall(self).then_some((group.0, group.1, need))
    }

    pub(super) fn root_room(
        &self,
        consumer: &Consumer,
    ) -> Result<Option<SetRoom>, GeometryFailure> {
        if self
            .installs
            .iter()
            .all(|install| install.root_failure.is_some() || install.roots_complete())
        {
            return Ok(None);
        }
        let requirement = self.requirement(consumer, None, None, false)?;
        self.check_permanent(consumer, &requirement, None, false)?;
        self.live_room(consumer, &requirement, false).map(Some)
    }

    fn live_room(
        &self,
        consumer: &Consumer,
        requirement: &Requirement,
        after_drain: bool,
    ) -> Result<SetRoom, GeometryFailure> {
        let future = add(requirement.future, self.texture_tails.1)?;
        let device = requirement.device(future)?;
        let cut = self.cut_capture(None)?;
        let mut global = requirement.global(consumer, device, future.cpu, cut)?;
        let mut retained = future.cpu.saturating_add(requirement.decode.max(cut));
        if after_drain {
            // This is a pressure test, not an admission predicate. An actual
            // additional capture never credits a live payload or decoder.
            let ready = self
                .ready_ids
                .iter()
                .flatten()
                .filter_map(|&id| {
                    let (install, page) = self.locate(id)?;
                    match &self.installs[install].pages[page].state {
                        PageState::Ready(ready) => Some(ready.bytes_charge.bytes()),
                        _ => None,
                    }
                })
                .fold(0, u64::saturating_add);
            let captures = self
                .captures
                .iter()
                .flatten()
                .filter_map(|capture| {
                    let (install, page) = self.locate(capture.id)?;
                    let index = self.installs[install].asset.geometry_index()?;
                    let metadata = metadata_bound(&index.pages()[page]).ok()?;
                    Some(capture.charge.bytes().saturating_sub(metadata))
                })
                .fold(0, u64::saturating_add);
            let own = ready.saturating_add(captures);
            global.cpu = global.cpu.saturating_sub(own);
            retained = retained.saturating_sub(own);
        }
        Ok(SetRoom {
            global,
            device,
            retained: cpu(retained),
        })
    }

    pub(super) fn room_for_optional_slab(
        &self,
        consumer: &Consumer,
        install: usize,
        node: u32,
        slab_bytes: u64,
    ) -> bool {
        let group = self.installs[install].nodes[node as usize]
            .parent
            .map(|parent| (install, parent));
        let Ok(requirement) = self.requirement(consumer, None, group, true) else {
            return false;
        };
        let Some(future_gpu) = requirement.future.gpu.checked_add(slab_bytes) else {
            return false;
        };
        // Count the new slab on top of the standalone forecast. Some peer
        // groups may yet be waiting for demand or retirement.
        let need = slabs::gpu(future_gpu);
        room(&self.global, need) && room(&self.device, need)
    }

    fn check_permanent(
        &self,
        consumer: &Consumer,
        requirement: &Requirement,
        extra: Option<&Install>,
        detail: bool,
    ) -> Result<(), GeometryFailure> {
        let cut = self.cut_capture(extra)?;
        let current_cut = self.cut._charge.as_ref().map_or(0, AssetCharge::bytes);
        let resident_cpu = self
            .installs
            .iter()
            .chain(extra)
            .try_fold(self._controls.bytes(), |total, install| {
                total.checked_add(install._charge.bytes())
            })
            .ok_or(GeometryFailure::GroupBudget)?;
        let all = add(
            add(requirement.steady, self.texture_tails.0)?,
            self.buffer_cost,
        )?;
        let permanent_cpu = all
            .cpu
            .checked_add(resident_cpu)
            .and_then(|total| total.checked_add(current_cut))
            .ok_or(GeometryFailure::GroupBudget)?;
        let device = requirement.device(all)?;
        let global = requirement.global(consumer, device, permanent_cpu, cut)?;
        let retained = permanent_cpu.saturating_add(requirement.decode.max(cut));
        if self.device.cap().checked_sub(device).is_none()
            || consumer
                .permanent_budget_room()
                .checked_sub(global)
                .is_none()
            || retained > self.retained.cap().cpu
        {
            return Err(GeometryFailure::GroupBudget);
        }
        let mut min_uses = requirement.draw_pages.saturating_mul(2);
        if detail {
            let prior_uses = self
                .cut
                .meshes
                .iter()
                .map(|mesh| mesh.pages.len())
                .sum::<usize>()
                .saturating_mul(2)
                .saturating_add(1);
            min_uses = min_uses.max(prior_uses);
        }
        if min_uses > self.receipt_limit {
            return Err(GeometryFailure::ReceiptCapacity);
        }
        Ok(())
    }

    fn requirement(
        &self,
        consumer: &Consumer,
        extra: Option<&Install>,
        group: Option<(usize, u32)>,
        include_started: bool,
    ) -> Result<Requirement, GeometryFailure> {
        let mut requirement = Requirement::default();
        let detail = group.is_some();
        for (slot, install) in self.installs.iter().chain(extra).enumerate() {
            let Some(index) = install.asset.geometry_index() else {
                continue;
            };
            if install.root_failure.is_some() {
                continue;
            }
            let group = group
                .filter(|(owner, _)| *owner == slot)
                .map(|(_, node)| node);
            let includes = |id: u32| {
                let node = &install.nodes[id as usize];
                group == Some(id)
                    || (!install.detail_clamped(index.nodes()[id as usize].mesh)
                        && include_started
                        && node.started
                        && !node.verified
                        && node.wanted
                        && node.refine
                        && node.error.is_none())
            };
            for parent in (0..install.nodes.len() as u32).filter(|&id| includes(id)) {
                let parent_row = &index.nodes()[parent as usize];
                let proofs = parent_row.parts.len()
                    + parent_row
                        .children
                        .clone()
                        .map(|node| index.nodes()[node as usize].parts.len())
                        .sum::<usize>();
                let scratch = index
                    .sibling_capture_bytes(parent)
                    .ok()
                    .and_then(|scratch| {
                        scratch.checked_add(bytes::<(u32, &GeometryWitness)>(proofs).ok()?)
                    })
                    .ok_or(GeometryFailure::GroupBudget)?;
                let headroom = consumer
                    .capture_headroom(0, true)
                    .map_err(|_| GeometryFailure::GroupBudget)?;
                requirement.decode = requirement.decode.max(scratch);
                requirement.read.cpu = requirement
                    .read
                    .cpu
                    .max(headroom.cpu.saturating_add(scratch));
            }
            let drawable = detail && install.roots_complete();
            for (page, part) in index.pages().iter().enumerate() {
                if install.id(page).is_none() {
                    continue;
                };
                let node = &install.nodes[part.node as usize];
                let root = node.parent.is_none();
                let active = detail && install.pages[page].active;
                let replacement = node.parent.is_some_and(includes);
                let ancestor = detail && (node.active_fallback || includes(part.node));
                if !root && !active && !replacement && !ancestor {
                    continue;
                }
                let replaced = includes(part.node);
                let draw = if drawable {
                    replacement || active && !replaced
                } else {
                    root
                };
                requirement.add(self, consumer, part, &install.pages[page], root, draw)?;
            }
        }
        Ok(requirement)
    }

    pub(super) fn cut_capture(&self, extra: Option<&Install>) -> Result<u64, GeometryFailure> {
        let mut meshes = 0;
        let mut parts = 0;
        let mut scratch = 0;
        for install in self.installs.iter().chain(extra) {
            meshes += install.meshes.iter().flatten().count();
            parts += install.pages.len();
            scratch = scratch.max(install.nodes.len());
        }
        (|| {
            sum([
                bytes::<super::CutMesh>(meshes)?,
                bytes::<CutPage>(parts)?,
                bytes::<MissingPart>(parts)?,
                bytes::<u32>(scratch)?,
                bytes::<ResidentCut>(1)?,
                bytes::<usize>(2)?,
            ])
        })()
        .map_err(|_| GeometryFailure::GroupBudget)
    }
}

fn add(a: Cost, b: Cost) -> Result<Cost, GeometryFailure> {
    a.checked_add(b).ok_or(GeometryFailure::GroupBudget)
}

fn root_error(failure: GeometryFailure) -> CookedError {
    CookedError::TooLarge(match failure {
        GeometryFailure::ReceiptCapacity => "geometry root receipt",
        GeometryFailure::DeviceCapacity
        | GeometryFailure::UploadTooLarge
        | GeometryFailure::PageTooLarge => "geometry root page",
        _ => "complete geometry roots",
    })
}
