use std::mem::size_of;
use std::sync::Arc;

use crate::renderer::cluster::RequestDictionary;
use crate::streaming::session::ResidentLease;
use crate::streaming::{Budget, Cost, RequestId, Reservation, ResourceKey};

use super::{ClusterFeedbackStats, DispatchOrigin, FeedbackId, FrameStamp};

/// Evidence prepared by the renderer and consumed once by the native submitting host.
pub(crate) struct FeedbackTicket {
    pub(crate) id: FeedbackId,
    pub(crate) stamp: FrameStamp,
    pub(crate) readback: ResidentLease,
    pub(crate) words: u32,
    pub(crate) dictionary: Arc<RequestDictionary>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HintResult {
    Accepted,
    Stale,
    Capacity,
}

#[derive(Clone, Copy)]
pub(crate) struct Offered<T> {
    pub(crate) key: ResourceKey,
    pub(crate) stored: u64,
    pub(crate) hint: T,
    pub(crate) source: FeedbackId,
    pub(crate) bit: u32,
}

impl<T> Offered<T> {
    pub(crate) fn origin(&self) -> DispatchOrigin {
        DispatchOrigin::Gpu(self.source, self.bit)
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Status {
    Offered,
    Requested(RequestId),
    Delivered,
}

struct Row<T> {
    offer: Offered<T>,
    status: Status,
}

/// A charged, opt-in hint lane. Each entry tracks one real worker request to publication.
pub(crate) struct HintLane<T> {
    rows: [Option<Row<T>>; 8],
    stats: ClusterFeedbackStats,
    _global: Reservation,
    _retained: Reservation,
}

impl<T: Copy> HintLane<T> {
    pub(crate) fn open(
        lane: &mut Option<Box<Self>>,
        global: &Budget,
        retained: &Budget,
    ) -> Option<()> {
        if lane.is_none() {
            let cost = Cost {
                cpu: size_of::<Self>() as u64,
                ..Cost::default()
            };
            let global = global.reserve(cost).ok()?;
            let retained = retained.reserve(cost).ok()?;
            *lane = Some(Box::new(Self {
                rows: std::array::from_fn(|_| None),
                stats: ClusterFeedbackStats::default(),
                _global: global,
                _retained: retained,
            }));
        }
        Some(())
    }

    pub(crate) fn offer(&mut self, offer: Offered<T>) -> HintResult {
        let existing = self
            .rows
            .iter_mut()
            .find(|slot| slot.as_ref().is_some_and(|row| row.offer.key == offer.key));
        let slot = if let Some(slot) = existing {
            if slot.as_ref().is_some_and(|row| {
                row.status != Status::Offered || row.offer.source >= offer.source
            }) {
                return HintResult::Stale;
            }
            slot
        } else if let Some(slot) = self.rows.iter_mut().find(|slot| slot.is_none()) {
            slot
        } else {
            return HintResult::Capacity;
        };
        *slot = Some(Row {
            offer,
            status: Status::Offered,
        });
        self.stats.hints_accepted = self.stats.hints_accepted.saturating_add(1);
        HintResult::Accepted
    }

    pub(crate) fn offered(&self) -> impl Iterator<Item = Offered<T>> + '_ {
        self.rows
            .iter()
            .flatten()
            .filter_map(|row| (row.status == Status::Offered).then_some(row.offer))
    }

    pub(crate) fn retain(&mut self, mut live: impl FnMut(Offered<T>) -> bool) {
        for slot in &mut self.rows {
            if slot.as_ref().is_some_and(|row| !live(row.offer)) {
                *slot = None;
            }
        }
    }

    pub(crate) fn retain_offers(&mut self, mut live: impl FnMut(Offered<T>) -> bool) {
        for slot in &mut self.rows {
            if slot
                .as_ref()
                .is_some_and(|row| row.status == Status::Offered && !live(row.offer))
            {
                *slot = None;
            }
        }
    }

    pub(crate) fn dispatched(
        &mut self,
        key: ResourceKey,
        origin: DispatchOrigin,
        request: RequestId,
    ) {
        let Some(row) = self.rows.iter_mut().flatten().find(|row| {
            row.offer.key == key && row.offer.origin() == origin && row.status == Status::Offered
        }) else {
            return;
        };
        row.status = Status::Requested(request);
        self.stats.matching_reads = self.stats.matching_reads.saturating_add(1);
        self.stats.matching_read_bytes = self
            .stats
            .matching_read_bytes
            .saturating_add(row.offer.stored);
    }

    pub(crate) fn delivered(&mut self, key: ResourceKey, request: RequestId, successful: bool) {
        let Some(slot) = self.rows.iter_mut().find(|slot| {
            slot.as_ref()
                .is_some_and(|row| row.offer.key == key && row.status == Status::Requested(request))
        }) else {
            return;
        };
        let Some(row) = slot.as_mut() else { return };
        if successful {
            row.status = Status::Delivered;
            self.stats.delivered = self.stats.delivered.saturating_add(1);
            self.stats.delivered_bytes =
                self.stats.delivered_bytes.saturating_add(row.offer.stored);
        } else {
            *slot = None;
        }
    }

    pub(crate) fn published(&mut self, key: ResourceKey, target: impl Fn(T) -> bool) {
        let Some(slot) = self.rows.iter_mut().find(|slot| {
            slot.as_ref().is_some_and(|row| {
                row.offer.key == key && row.status == Status::Delivered && target(row.offer.hint)
            })
        }) else {
            return;
        };
        if let Some(row) = slot.take() {
            self.stats.published = self.stats.published.saturating_add(1);
            self.stats.published_bytes =
                self.stats.published_bytes.saturating_add(row.offer.stored);
        }
    }

    pub(crate) fn discard(&mut self, key: ResourceKey) {
        self.retain(|offer| offer.key != key);
    }

    pub(crate) fn stats(&self) -> ClusterFeedbackStats {
        self.stats
    }
}
