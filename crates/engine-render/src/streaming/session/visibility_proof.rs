use std::mem::size_of;
use std::ops::Deref;
use std::sync::{Arc, Mutex, Weak};

use crate::streaming::Budget;
use crate::streaming::budget::{
    OPTIONAL_CPU_REGISTRY_BYTES, OptionalCpuReservation, OptionalCpuRetention, lock,
};

use super::{AllocationId, GeometryCandidate, GeometryIntent, StreamSession, Timeline, Usage};

const MAX_PAGES: usize = 8;
const MAX_BYTES: u64 = 256 << 10;
const STRIDE: u64 = 48;
const ARC_HEADER: u64 = (2 * size_of::<usize>()) as u64;
const CONTROLS: u64 = size_of::<Proofs>() as u64;

struct ProofCharge {
    global: OptionalCpuReservation,
    device: OptionalCpuReservation,
}

impl ProofCharge {
    fn split(&mut self, bytes: u64) -> Self {
        Self {
            global: self.global.split(bytes),
            device: self.device.split(bytes),
        }
    }

    fn cpu_bytes(&self) -> u64 {
        self.global.bytes()
    }
}

struct Entry {
    allocation: AllocationId,
    intent: Weak<GeometryIntent>,
    positions: Vec<[f32; 3]>,
    charge: ProofCharge,
}

/// Keeps exact positions and their reservation alive through ledger pressure.
pub(crate) struct PositionPin(Arc<Entry>);

impl Deref for PositionPin {
    type Target = [[f32; 3]];

    fn deref(&self) -> &Self::Target {
        self.0.positions.as_slice()
    }
}

struct Proofs {
    entries: [Option<Arc<Entry>>; MAX_PAGES],
    next: usize,
    generation: u64,
    _controls: ProofCharge,
    global: Budget,
    device: Budget,
}

impl Proofs {
    fn room(&self, additional: u64) -> bool {
        let retained = self
            .entries
            .iter()
            .flatten()
            .map(|entry| entry.charge.cpu_bytes())
            .sum::<u64>();
        CONTROLS + OPTIONAL_CPU_REGISTRY_BYTES + retained + additional <= MAX_BYTES
    }

    fn unregister(&self, timeline: &Timeline) {
        self.global.unregister_optional_cpu(timeline);
        self.device.unregister_optional_cpu(timeline);
    }
}

#[derive(Default)]
enum State {
    #[default]
    Empty,
    Installing(u64),
    Cancelled,
    Live(Box<Proofs>),
    Releasing,
}

// The existing timeline's Arc anchors the ledger weak handles. An idle renderer
// holds no separate proof allocation once the two registries and payload are released.
#[derive(Default)]
pub(super) struct VisibilityProof(Mutex<State>);

impl OptionalCpuRetention for Timeline {
    fn detach(&self) -> bool {
        self.release_visibility_proof(None, false)
    }
}

impl Timeline {
    pub(super) fn cancel_visibility_proof(&self, generation: Option<u64>) {
        self.release_visibility_proof(generation, true);
    }

    fn release_visibility_proof(&self, generation: Option<u64>, cancel_install: bool) -> bool {
        let matches = |current| generation.is_none_or(|generation| generation == current);
        let proofs = {
            let mut state = lock(&self.visibility_proof.0);
            match std::mem::replace(&mut *state, State::Releasing) {
                State::Live(proofs) if matches(proofs.generation) => proofs,
                State::Installing(current) if cancel_install && matches(current) => {
                    *state = State::Cancelled;
                    return false;
                }
                previous => {
                    *state = previous;
                    return false;
                }
            }
        };
        proofs.unregister(self);
        drop(proofs);
        *lock(&self.visibility_proof.0) = State::Empty;
        true
    }
}

impl StreamSession {
    pub(crate) fn discard_visibility_proof(&self) {
        self.timeline.cancel_visibility_proof(None);
    }

    pub(crate) fn prune_visibility_proof(&self) {
        let Some(generation) = self
            .device_generation()
            .filter(|_| self.visibility_proof_room(0))
        else {
            self.discard_visibility_proof();
            return;
        };
        let snapshot = {
            let state = lock(&self.timeline.visibility_proof.0);
            let State::Live(proofs) = &*state else { return };
            proofs.entries.clone()
        };
        let stale = snapshot.map(|slot| {
            slot.filter(|entry| {
                entry.allocation.device_generation != generation
                    || !entry
                        .intent
                        .upgrade()
                        .is_some_and(|intent| intent.current())
            })
        });
        let mut released = [const { None }; MAX_PAGES];
        let empty = {
            let mut state = lock(&self.timeline.visibility_proof.0);
            let State::Live(proofs) = &mut *state else {
                return;
            };
            for ((slot, was_stale), released) in proofs
                .entries
                .iter_mut()
                .zip(stale.iter())
                .zip(&mut released)
            {
                if let (Some(entry), Some(before)) = (slot.as_ref(), was_stale)
                    && Arc::ptr_eq(entry, before)
                {
                    *released = slot.take();
                }
            }
            proofs.entries.iter().all(Option::is_none)
        };
        drop(released);
        if empty {
            self.discard_visibility_proof();
        }
    }

    pub(crate) fn visibility_positions(&self, page: &GeometryCandidate) -> Option<PositionPin> {
        let intent = page.intent();
        let allocation = page.lease().id();
        if self.device_generation() != Some(allocation.device_generation) {
            return None;
        }
        let state = lock(&self.timeline.visibility_proof.0);
        let State::Live(proofs) = &*state else {
            return None;
        };
        if !intent.current() {
            return None;
        }
        proofs.entries.iter().flatten().find_map(|entry| {
            (entry.allocation == allocation && entry.intent.as_ptr() == Arc::as_ptr(intent))
                .then(|| PositionPin(Arc::clone(entry)))
        })
    }

    pub(crate) fn capture_visibility_proof(&self, candidate: &GeometryCandidate, bytes: &[u8]) {
        let intent = candidate.intent();
        let (stride, vertex_bytes, index_count) = intent.layout();
        let allocation = candidate.lease().id();
        if u64::from(stride) != STRIDE
            || !intent.current()
            || !candidate
                .lease()
                .descriptor()
                .usages
                .contains(Usage::STORAGE)
        {
            return;
        }
        self.prune_visibility_proof();
        if self.visibility_positions(candidate).is_some() {
            return;
        }
        let count = index_count as usize;
        let Some(entry_bytes) = (count as u64)
            .checked_mul(size_of::<[f32; 3]>() as u64)
            .and_then(|bytes| bytes.checked_add(size_of::<Entry>() as u64 + ARC_HEADER))
        else {
            return;
        };
        if CONTROLS + OPTIONAL_CPU_REGISTRY_BYTES + entry_bytes > MAX_BYTES {
            return;
        }
        let first = match &*lock(&self.timeline.visibility_proof.0) {
            State::Empty => true,
            State::Live(proofs) if proofs.room(entry_bytes) => false,
            _ => return,
        };
        let controls = if first { CONTROLS } else { 0 };
        let room = if first {
            OPTIONAL_CPU_REGISTRY_BYTES
        } else {
            0
        };
        if !self.visibility_proof_room(controls + entry_bytes + room) {
            return;
        }
        let (global, device) = self.texture_ledgers();
        let Ok(global_charge) = global.reserve_optional_cpu(controls + entry_bytes) else {
            return;
        };
        let Ok(device_charge) = device.reserve_optional_cpu(controls + entry_bytes) else {
            return;
        };
        let mut charge = ProofCharge {
            global: global_charge,
            device: device_charge,
        };
        if self.device_generation() != Some(allocation.device_generation)
            || !self.visibility_proof_room(room)
        {
            return;
        }
        let Some(positions) = positions(bytes, vertex_bytes, count) else {
            return;
        };
        if !intent.current() {
            return;
        }
        let control_charge = first.then(|| charge.split(controls));
        let entry = Arc::new(Entry {
            allocation,
            intent: Arc::downgrade(intent),
            positions,
            charge,
        });
        if let Some(controls) = control_charge {
            let mut entries = [const { None }; MAX_PAGES];
            entries[0] = Some(entry);
            let proofs = Box::new(Proofs {
                entries,
                next: 1,
                generation: allocation.device_generation,
                _controls: controls,
                global: global.clone(),
                device: device.clone(),
            });
            let mut state = lock(&self.timeline.visibility_proof.0);
            if !matches!(*state, State::Empty) {
                return;
            }
            *state = State::Installing(allocation.device_generation);
            drop(state);

            let revocable: Arc<dyn OptionalCpuRetention> = self.timeline.clone();
            let registered = global.register_optional_cpu(&revocable)
                && device.register_optional_cpu(&revocable)
                && self.device_generation() == Some(allocation.device_generation);
            let mut state = lock(&self.timeline.visibility_proof.0);
            if registered && matches!(*state, State::Installing(_)) && intent.current() {
                *state = State::Live(proofs);
            } else {
                drop(state);
                proofs.unregister(&self.timeline);
                drop(proofs);
                *lock(&self.timeline.visibility_proof.0) = State::Empty;
                return;
            }
        } else {
            let replaced = {
                let mut state = lock(&self.timeline.visibility_proof.0);
                let State::Live(proofs) = &mut *state else {
                    return;
                };
                if !intent.current() || !proofs.room(entry_bytes) {
                    return;
                }
                let slot = proofs
                    .entries
                    .iter()
                    .position(Option::is_none)
                    .unwrap_or(proofs.next);
                proofs.next = (slot + 1) % MAX_PAGES;
                proofs.entries[slot].replace(entry)
            };
            drop(replaced);
        }
        global.notify_optional_cpu_published();
        device.notify_optional_cpu_published();
    }
}

fn positions(bytes: &[u8], vertex_bytes: u64, count: usize) -> Option<Vec<[f32; 3]>> {
    let split = usize::try_from(vertex_bytes).ok()?;
    let (vertices, indices) = bytes.split_at_checked(split)?;
    let (indices, remainder) = indices.as_chunks::<4>();
    if !remainder.is_empty() || indices.len() != count || !vertex_bytes.is_multiple_of(STRIDE) {
        return None;
    }
    let mut output = Vec::new();
    output.try_reserve_exact(count).ok()?;
    if output.capacity() > count {
        return None;
    }
    for &index in indices {
        let offset = usize::try_from(u64::from(u32::from_le_bytes(index)) * STRIDE).ok()?;
        let vertex = vertices.get(offset..offset.checked_add(STRIDE as usize)?)?;
        let packed = vertex.first_chunk::<48>()?;
        let (words, _) = packed.as_chunks::<4>();
        let [x, y, z, nx, ny, nz, u, v, r, g, b, a] = words else {
            return None;
        };
        let position = [*x, *y, *z].map(f32::from_le_bytes);
        let attributes = [*nx, *ny, *nz, *r, *g, *b, *a].map(f32::from_le_bytes);
        let uv = [*u, *v].map(f32::from_le_bytes);
        if !position.iter().all(|value| value.is_finite())
            || !attributes.iter().all(|value| value.abs() <= 1024.0)
            || !uv.iter().all(|value| value.abs() <= 4096.0)
        {
            return None;
        }
        output.push(position);
    }
    Some(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proof_reads_exact_index_order_and_refuses_invalid_pages() {
        let mut bytes = vec![0; 96];
        for (base, p) in [(0, [1.0_f32, 2.0, 3.0]), (48, [4.0, 5.0, 6.0])] {
            for (axis, value) in p.into_iter().enumerate() {
                let offset = base + axis * 4;
                bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
        for index in [1_u32, 0, 1] {
            bytes.extend_from_slice(&index.to_le_bytes());
        }
        assert_eq!(
            positions(&bytes, 96, 3).unwrap(),
            [[4., 5., 6.], [1., 2., 3.], [4., 5., 6.]]
        );
        assert!(positions(&bytes, 96, 2).is_none());
        assert!(positions(&bytes[..bytes.len() - 1], 96, 3).is_none());
        bytes[96..100].copy_from_slice(&2_u32.to_le_bytes());
        assert!(positions(&bytes, 96, 3).is_none());
        bytes[96..100].copy_from_slice(&0_u32.to_le_bytes());
        bytes[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(positions(&bytes, 96, 3).is_none());
        bytes[..4].copy_from_slice(&0.0_f32.to_le_bytes());
        bytes[12..16].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(positions(&bytes, 96, 3).is_none());
        bytes[12..16].copy_from_slice(&0.0_f32.to_le_bytes());
        bytes[24..28].copy_from_slice(&4097.0_f32.to_le_bytes());
        assert!(positions(&bytes, 96, 3).is_none());
    }
}
