//! Device-local warm storage, separate from draw indices and prepared jobs.

use std::cmp::Reverse;
use std::collections::HashMap;

use crate::pipeline::PipelineKey;

use super::super::pipeline_cache::Prepared;
use super::{PipelinePriority, PipelineWarmupCounts};

struct Entry {
    value: Prepared,
    priority: PipelinePriority,
    order: u64,
}

#[derive(Default)]
pub(in crate::renderer) struct WarmCache {
    values: HashMap<PipelineKey, Entry>,
    sequence: u64,
    cap: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
    measure: bool,
}

impl WarmCache {
    pub(in crate::renderer) fn measure(&mut self, enabled: bool) {
        self.measure = enabled;
        self.hits = 0;
        self.misses = 0;
        self.evictions = 0;
    }

    pub(in crate::renderer) fn start(&mut self, cap: usize) {
        self.measure = true;
        self.cap = cap;
        self.trim(cap);
    }

    pub(in crate::renderer) fn counts(&self) -> PipelineWarmupCounts {
        PipelineWarmupCounts {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            resident: self.values.len(),
        }
    }

    pub(in crate::renderer) fn keys(&self) -> impl Iterator<Item = &PipelineKey> {
        self.values.keys()
    }

    pub(in crate::renderer) fn inventory(&self, collector: &mut super::super::budget::Collector) {
        collector.cpu((self.values.capacity() * size_of::<(PipelineKey, Entry)>()) as u64);
    }

    pub(in crate::renderer) fn contains(&self, key: &PipelineKey) -> bool {
        self.values.contains_key(key)
    }

    pub(in crate::renderer) fn contains_promote(
        &mut self,
        key: &PipelineKey,
        priority: PipelinePriority,
    ) -> bool {
        if let Some(entry) = self.values.get_mut(key) {
            entry.priority = entry.priority.min(priority);
            true
        } else {
            false
        }
    }

    pub(in crate::renderer) fn reserve(
        &mut self,
        queued: usize,
        priority: PipelinePriority,
    ) -> bool {
        if queued >= self.cap {
            return false;
        }
        if queued + self.values.len() == self.cap {
            return self.evict(|_, previous| previous > priority);
        }
        true
    }

    pub(in crate::renderer) fn insert(
        &mut self,
        key: PipelineKey,
        value: Prepared,
        priority: PipelinePriority,
    ) {
        self.sequence = self.sequence.saturating_add(1);
        self.values.insert(
            key,
            Entry {
                value,
                priority,
                order: self.sequence,
            },
        );
    }

    pub(in crate::renderer) fn take(&mut self, key: &PipelineKey) -> Option<Prepared> {
        let entry = self.values.remove(key)?;
        self.hits = self.hits.saturating_add(1);
        Some(entry.value)
    }

    pub(in crate::renderer) fn miss(&mut self) {
        if self.measure {
            self.misses = self.misses.saturating_add(1);
        }
    }

    pub(in crate::renderer) fn before_draws(&mut self, required: &[PipelineKey], remaining: usize) {
        // Matching warm keys are about to move into the installed table.
        // Only unmatched preparations can consume the remaining slots.
        let max = remaining + required.iter().filter(|key| self.contains(key)).count();
        while self.values.len() > max && self.evict(|key, _| !required.contains(key)) {}
    }

    pub(in crate::renderer) fn trim(&mut self, cap: usize) {
        while self.values.len() > cap && self.evict(|_, _| true) {}
    }

    pub(in crate::renderer) fn retain(&mut self, mut eligible: impl FnMut(&PipelineKey) -> bool) {
        let before = self.values.len();
        self.values.retain(|key, _| eligible(key));
        self.evictions = self
            .evictions
            .saturating_add((before - self.values.len()) as u64);
    }

    pub(in crate::renderer) fn clear(&mut self) {
        self.evictions = self.evictions.saturating_add(self.values.len() as u64);
        self.values = HashMap::new();
    }

    fn evict(&mut self, mut eligible: impl FnMut(&PipelineKey, PipelinePriority) -> bool) -> bool {
        let key = self
            .values
            .iter()
            .filter(|(key, entry)| eligible(key, entry.priority))
            .max_by_key(|(_, entry)| (entry.priority, Reverse(entry.order)))
            .map(|(key, _)| key.clone());
        if let Some(key) = key {
            self.values.remove(&key);
            self.evictions = self.evictions.saturating_add(1);
            true
        } else {
            false
        }
    }
}
