use std::ops::Range;

use super::{CutPage, GeometryRuntime, PageState};
use crate::MeshHandle;
use crate::streaming::cluster::GeometryHint;
use crate::streaming::session::SessionError;

/// Exact byte and element ranges of one authenticated resident geometry page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PageRange {
    pub(crate) vertex_bytes: Range<u64>,
    pub(crate) index_bytes: Range<u64>,
    pub(crate) vertex_count: u32,
    pub(crate) index_count: u32,
    pub(crate) stride: u32,
}

impl CutPage {
    pub(crate) fn draw_range(&self, stride: u32) -> Result<PageRange, SessionError> {
        let intent = self.candidate.intent();
        let lease = self.candidate.lease();
        if !intent.current() {
            return Err(SessionError::StaleTarget);
        }
        let target = intent.target();
        if lease.descriptor() != intent.descriptor()
            || lease.key() != intent.key()
            || lease.revision() != target.logical_revision
            || lease.id().device_generation != target.device_generation
            || intent.epoch() == 0
        {
            return Err(SessionError::InvalidResource);
        }
        let (page_stride, vertex_bytes, index_count) = intent.layout();
        if stride != page_stride || stride == 0 || !vertex_bytes.is_multiple_of(u64::from(stride)) {
            return Err(SessionError::InvalidResource);
        }
        let vertex_count =
            u32::try_from(vertex_bytes / u64::from(stride)).map_err(|_| SessionError::TooLarge)?;
        let index_end = vertex_bytes
            .checked_add(u64::from(index_count) * 4)
            .filter(|end| *end == lease.bytes())
            .ok_or(SessionError::InvalidResource)?;
        // The typed page parser checked every contiguous triangle range and
        // its absolute page-local indices before producing this immutable list.
        let last = self.meshlets.last().ok_or(SessionError::InvalidResource)?;
        if last.first_vertex.checked_add(last.vertex_count) != Some(vertex_count)
            || last.first_index.checked_add(last.index_count) != Some(index_count)
        {
            return Err(SessionError::InvalidResource);
        }
        Ok(PageRange {
            vertex_bytes: 0..vertex_bytes,
            index_bytes: vertex_bytes..index_end,
            vertex_count,
            index_count,
            stride,
        })
    }
}

impl GeometryRuntime {
    /// Visit cold parts of a single immediate replacement of a drawn patch.
    /// A visitor can stop early when the recording's request budget is spent.
    pub(crate) fn visit_frontier(
        &self,
        mesh: MeshHandle,
        epoch: u64,
        parent: u32,
        visit: &mut dyn FnMut(GeometryHint) -> bool,
    ) -> Result<(), SessionError> {
        let mut allowance = u32::MAX;
        self.visit_frontier_bounded(mesh, epoch, parent, &mut allowance, visit)
    }

    pub(crate) fn visit_frontier_bounded(
        &self,
        mesh: MeshHandle,
        epoch: u64,
        parent: u32,
        allowance: &mut u32,
        visit: &mut dyn FnMut(GeometryHint) -> bool,
    ) -> Result<(), SessionError> {
        if self.cut.epoch != epoch {
            return Err(SessionError::StaleTarget);
        }
        let (_, pages) = self.cut.draw_pages(mesh).ok_or(SessionError::StaleTarget)?;
        let first = pages.first().ok_or(SessionError::StaleTarget)?;
        let target = first.candidate.intent().target();
        let install = self
            .installs
            .binary_search_by_key(&target.binding_epoch, |row| row.epoch)
            .ok()
            .map(|row| &self.installs[row])
            .ok_or(SessionError::StaleTarget)?;
        let index = install
            .asset
            .geometry_index()
            .ok_or(SessionError::StaleTarget)?;
        let row = index
            .nodes()
            .get(parent as usize)
            .ok_or(SessionError::StaleTarget)?;
        let binding = install.meshes[row.mesh as usize].ok_or(SessionError::StaleTarget)?;
        take_steps(allowance, row.parts.end - row.parts.start)?;
        take_steps(allowance, row.children.end - row.children.start)?;
        if binding.handle != mesh
            || target.logical_revision != install.asset.manifest().key.revision
            || target.slot != mesh.index()
            || target.generation != mesh.generation()
            || target.device_generation != self.generation
            || target.scene_id != install.scene
            || !row.parts.clone().all(|part| {
                let page = &install.pages[part as usize - 1];
                page.active
                    && page.state.resident().is_some_and(|resident| {
                        let intent = resident.page.candidate.intent();
                        intent.current() && intent.target() == target
                    })
            })
        {
            return Err(SessionError::StaleTarget);
        }
        let demand = &install.nodes[parent as usize];
        if !self.receipt_available
            || install.root_failure.is_some()
            || install.pending_suppression
            || binding.pending_roots_only
            || install.detail_clamped(row.mesh)
            || !demand.has_split_below
            || demand.error.is_some()
            || row
                .children
                .clone()
                .any(|child| install.nodes[child as usize].error.is_some())
        {
            return Ok(());
        }
        for child in row.children.clone() {
            let child_row = &index.nodes()[child as usize];
            take_steps(allowance, child_row.parts.end - child_row.parts.start)?;
            for part in child_row.parts.clone() {
                let at = part as usize - 1;
                if !matches!(install.pages[at].state, PageState::Missing) {
                    continue;
                }
                let entry = &index.pages()[at];
                if !visit(GeometryHint {
                    mesh,
                    binding: install.epoch,
                    revision: target.logical_revision,
                    parent,
                    child,
                    key: entry.key,
                    stored: entry.stored,
                    parent_bounds: row.bounds,
                    child_bounds: child_row.bounds,
                    error: row.error,
                    has_split_below: demand.has_split_below,
                    prior_refine: demand.refine,
                }) {
                    return Ok(());
                }
            }
        }
        Ok(())
    }
}

fn take_steps(allowance: &mut u32, count: u32) -> Result<(), SessionError> {
    *allowance = allowance.checked_sub(count).ok_or(SessionError::Capacity)?;
    Ok(())
}
