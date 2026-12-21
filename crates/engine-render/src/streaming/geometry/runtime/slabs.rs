//! Maps eligible adjacent source pages to fixed physical slab slots.

use std::collections::BTreeSet;
use std::sync::{Arc, Weak};

use super::{GeometryCandidate, GeometryIntent, GeometryRuntime, PageState, StreamSession};
use crate::streaming::session::{GEOMETRY_SLAB_PAGES, GeometrySlab, GeometrySlabPlan};
use crate::streaming::{Cost, ResourceKey};

impl GeometryRuntime {
    pub(crate) fn has_funded_slab(&self, intent: &GeometryIntent) -> bool {
        self.intent_location(intent).is_some_and(|(install, page)| {
            let row = &self.installs[install].pages[page];
            available(&row.slab, intent.key()).is_some()
        })
    }

    pub(crate) fn prepare_slab(
        &mut self,
        session: &StreamSession,
        intent: &GeometryIntent,
        allow_new: bool,
        create: impl FnOnce(u64) -> wgpu::Buffer,
    ) -> Option<Arc<GeometrySlab>> {
        let (slot, page) = self.intent_location(intent)?;
        let install = &self.installs[slot];
        if let Some(slab) = install.pages[page].slab.upgrade() {
            return slab.available(intent.key().key.part).then_some(slab);
        }
        if !allow_new {
            return None;
        }
        let index = install.asset.geometry_index()?;
        let parts = index.pages();
        let part = parts.get(page)?;
        let node = &index.nodes()[part.node as usize];
        let level = index.node_level(part.node)?;
        let compatible = |peer: usize| {
            let part = &parts[peer];
            index.nodes()[part.node as usize].mesh == node.mesh
                && index.node_level(part.node) == Some(level)
        };
        // Fixed source buckets avoid unbounded scans and ensure requests
        // arriving out of order still choose the same offsets and slot owner.
        let bound = page / GEOMETRY_SLAB_PAGES * GEOMETRY_SLAB_PAGES;
        let first = (bound..page)
            .rev()
            .find(|&peer| !compatible(peer))
            .map_or(bound, |peer| peer + 1);
        let end = (page + 1..(bound + GEOMETRY_SLAB_PAGES).min(parts.len()))
            .find(|&peer| !compatible(peer))
            .unwrap_or_else(|| (bound + GEOMETRY_SLAB_PAGES).min(parts.len()));
        if (first..end).any(|peer| {
            let row = &install.pages[peer];
            !install.wants_node(parts[peer].node)
                || !matches!(
                    row.state,
                    PageState::Missing | PageState::Requested | PageState::Ready(_)
                )
                || row.slab.strong_count() != 0
        }) {
            return None;
        }
        let plan = GeometrySlabPlan::new(
            intent.target(),
            parts[first].key,
            intent.layout().0,
            parts[first..end]
                .iter()
                .map(|part| (part.vertex_bytes, part.index_count)),
        )?;
        // The optional reservation must leave enough room for the currently
        // admitted replacement work even before its pages can claim slots.
        if plan.bytes() > self.max_buffer_size
            || !self.room_for_optional_slab(
                session.texture_consumer(),
                slot,
                part.node,
                plan.bytes(),
            )
        {
            return None;
        }
        let slab = session.create_geometry_slab(plan, create)?;
        let weak = Arc::downgrade(&slab);
        for page in &mut self.installs[slot].pages[first..end] {
            page.slab = weak.clone();
        }
        Some(slab)
    }

    pub(super) fn slab_retirement_is_funded_elsewhere(&self, slab: &Arc<GeometrySlab>) -> bool {
        self.installs
            .iter()
            .flat_map(|install| &install.pages)
            .any(|page| {
                // A live logical sibling leaves the GPU charge in place after
                // this receipt retires. Pending proposals can keep it live too.
                match &page.state {
                    PageState::Proposed(page) => page
                        .witness
                        .slab()
                        .is_some_and(|other| Arc::ptr_eq(&other, slab)),
                    PageState::Resident(page) => page
                        .page
                        .candidate
                        .slab()
                        .is_some_and(|other| Arc::ptr_eq(other, slab)),
                    _ => false,
                }
            })
    }
}

pub(super) fn available(slab: &Weak<GeometrySlab>, key: ResourceKey) -> Option<Arc<GeometrySlab>> {
    let slab = slab.upgrade()?;
    slab.available(key.key.part).then_some(slab)
}

pub(super) fn physical_bytes<'a>(pages: impl Iterator<Item = &'a GeometryCandidate>) -> u64 {
    let mut counted = BTreeSet::new();
    pages.fold(0_u64, |sum, page| {
        let bytes = match page.slab() {
            Some(slab) if counted.insert(Arc::as_ptr(slab)) => slab.bytes(),
            Some(_) => 0,
            None => page.intent().bytes(),
        };
        sum.saturating_add(bytes)
    })
}

pub(super) fn gpu(bytes: u64) -> Cost {
    Cost {
        gpu: bytes,
        ..Cost::default()
    }
}
