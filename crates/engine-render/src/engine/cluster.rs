use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use crate::Scene;
use crate::renderer::Renderer;
use crate::streaming::cluster::{
    ClusterFeedbackStats, FeedbackPermit, TargetHint, feedback::FeedbackTicket,
};
use crate::streaming::session::{ClusterServiceWake, FrameId, SubmittedFrame};

const PENDING: u8 = 0;
const MAPPED: u8 = 1;
const FAILED: u8 = 2;
const HEADER_WORDS: usize = 4;
const MAX_BITS: usize = 4096;
const MAX_WORDS: usize = HEADER_WORDS + MAX_BITS / 32;

struct MapSignal {
    status: AtomicU8,
    notify: AtomicBool,
}

struct Mapping {
    signal: Arc<MapSignal>,
    buffer: wgpu::Buffer,
    size: u64,
}

impl Mapping {
    fn take(&self) -> Option<Box<[u32]>> {
        let view = self.buffer.slice(..self.size).get_mapped_range().ok()?;
        let count = usize::try_from(self.size / 4).ok()?;
        if view.len() != count.checked_mul(4)? {
            return None;
        }
        let mut words = vec![0; count];
        for (word, &bytes) in words.iter_mut().zip(view.as_chunks::<4>().0) {
            *word = u32::from_le_bytes(bytes);
        }
        Some(words.into_boxed_slice())
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        self.signal.notify.store(false, Ordering::Release);
        if self.signal.status.load(Ordering::Acquire) != FAILED {
            self.buffer.unmap();
        }
    }
}

enum Payload {
    Mapping(Mapping),
    Report { words: Box<[u32]>, cursor: usize },
}

struct InFlight {
    ticket: FeedbackTicket,
    accepted: Option<bool>,
    payload: Payload,
}

/// Only this native Engine owner opens a readback mapping.
pub(super) struct DesktopFeedback {
    slots: [Option<InFlight>; 3],
    next: u64,
    provisional: Option<FeedbackPermit>,
    stats: ClusterFeedbackStats,
}

impl DesktopFeedback {
    pub(super) fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| None),
            next: 0,
            provisional: None,
            stats: ClusterFeedbackStats::default(),
        }
    }

    pub(super) fn permit(&mut self) -> Option<FeedbackPermit> {
        self.provisional = None;
        let Some(slot) = self.slots.iter().position(Option::is_none) else {
            self.stats.busy = self.stats.busy.saturating_add(1);
            return None;
        };
        self.next = self.next.checked_add(1)?;
        let permit = FeedbackPermit {
            slot: u8::try_from(slot).ok()?,
            generation: self.next,
        };
        self.provisional = Some(permit);
        Some(permit)
    }

    pub(super) fn submitted(
        &mut self,
        ticket: FeedbackTicket,
        submitted: &SubmittedFrame,
        wake: &ClusterServiceWake,
    ) {
        let id = ticket.id;
        let expected_permit = FeedbackPermit {
            slot: id.slot,
            generation: id.generation,
        };
        let provisional = self.provisional.take();
        let bytes = u64::from(ticket.words) * 4;
        let buffer = ticket.readback.downcast_resource::<wgpu::Buffer>();
        let slot = self
            .slots
            .get_mut(usize::from(id.slot))
            .filter(|slot| slot.is_none());
        let allocation = ticket.readback.id();
        if provisional != Some(expected_permit)
            || id.frame != submitted.id()
            || id.attempt != submitted.attempt()
            || ticket.stamp.frame != id.frame
            || ticket.stamp.attempt != id.attempt
            || ticket.dictionary.stamp() != ticket.stamp
            || allocation.owner != id.frame.owner
            || allocation.device_generation != id.frame.device_generation
            || feedback_word_count(ticket.dictionary.len()) != Some(ticket.words as usize)
            || bytes > ticket.readback.bytes()
        {
            self.stats.stale = self.stats.stale.saturating_add(1);
            return;
        }
        let (Some(slot), Some(buffer)) = (slot, buffer) else {
            self.stats.failed = self.stats.failed.saturating_add(1);
            return;
        };
        if bytes > buffer.size() || !buffer.usage().contains(wgpu::BufferUsages::MAP_READ) {
            self.stats.failed = self.stats.failed.saturating_add(1);
            return;
        }
        let buffer = buffer.clone();
        let signal = Arc::new(MapSignal {
            status: AtomicU8::new(PENDING),
            notify: AtomicBool::new(true),
        });
        let completion = signal.clone();
        let wake = wake.clone();
        let pin = ticket.readback.clone();
        super::map_cluster_readback(&buffer, bytes, move |result| {
            completion.status.store(
                if result.is_ok() { MAPPED } else { FAILED },
                Ordering::Release,
            );
            if completion.notify.load(Ordering::Acquire) {
                wake.notify(id.frame.device_generation);
            }
            drop(pin);
        });
        *slot = Some(InFlight {
            ticket,
            accepted: None,
            payload: Payload::Mapping(Mapping {
                signal,
                buffer,
                size: bytes,
            }),
        });
        self.stats.copies = self.stats.copies.saturating_add(1);
        self.stats.copy_bytes = self.stats.copy_bytes.saturating_add(bytes);
    }

    pub(super) fn accepted(&mut self, frame: FrameId, accepted: bool) {
        if let Some(slot) = self
            .slots
            .iter_mut()
            .flatten()
            .find(|slot| slot.ticket.id.frame == frame)
        {
            slot.accepted = Some(accepted);
        }
    }

    pub(super) fn pending(&self) -> bool {
        self.slots.iter().any(Option::is_some)
    }

    pub(super) fn cancel(&mut self) {
        self.stats.canceled = self
            .stats
            .canceled
            .saturating_add(self.slots.iter().flatten().count() as u64);
        self.provisional = None;
        self.slots.fill_with(|| None);
    }

    pub(super) fn stats(&self) -> ClusterFeedbackStats {
        self.stats
    }

    pub(super) fn service(
        &mut self,
        renderer: &mut Renderer,
        scene: &Scene,
        mut events: u32,
        mut bytes: u64,
    ) {
        let mut order = [0_usize, 1, 2];
        order.sort_by_key(|&index| self.slots[index].as_ref().map(|slot| slot.ticket.id));
        for index in order {
            let Some(mut slot) = self.slots[index].take() else {
                continue;
            };
            if slot.accepted == Some(false)
                || slot.ticket.id.frame.device_generation != renderer.device_generation()
            {
                self.stats.canceled = self.stats.canceled.saturating_add(1);
                continue;
            }
            if let Payload::Mapping(mapping) = &slot.payload {
                let state = mapping.signal.status.load(Ordering::Acquire);
                if state == FAILED {
                    self.stats.failed = self.stats.failed.saturating_add(1);
                    continue;
                }
                #[cfg(test)]
                if state == MAPPED && causality::faults::hold_mapping(slot.ticket.id) {
                    self.slots[index] = Some(slot);
                    break;
                }
                if state != MAPPED || slot.accepted.is_none() || events == 0 || bytes == 0 {
                    self.slots[index] = Some(slot);
                    break;
                }
                if mapping.size > bytes {
                    self.stats.canceled = self.stats.canceled.saturating_add(1);
                    continue;
                }
                bytes -= mapping.size;
                let words = mapping.take();
                #[cfg(test)]
                let words = words.and_then(|words| causality::observe_mapped(&slot.ticket, words));
                let Some(words) = words else {
                    self.stats.failed = self.stats.failed.saturating_add(1);
                    continue;
                };
                if !valid_report(&words, slot.ticket.dictionary.len()) {
                    self.stats.overflow = self.stats.overflow.saturating_add(1);
                    continue;
                }
                slot.payload = Payload::Report { words, cursor: 0 };
            }
            let Payload::Report { words, cursor } = &mut slot.payload else {
                continue;
            };
            let mut selected = [0_u32; MAX_WORDS];
            let Some(mask) = selected.get_mut(..words.len()) else {
                continue;
            };
            let header = &words[..HEADER_WORDS];
            mask[..HEADER_WORDS].copy_from_slice(header);
            let mut any = false;
            while *cursor < slot.ticket.dictionary.len() && events != 0 && bytes != 0 {
                let bit = *cursor;
                *cursor += 1;
                let word = HEADER_WORDS + bit / 32;
                let flag = 1_u32 << (bit % 32);
                if words[word] & flag == 0 {
                    continue;
                }
                let Some(target) = slot.ticket.dictionary.target(bit as u32) else {
                    continue;
                };
                let stored = match target {
                    TargetHint::Geometry(hint) => hint.stored,
                    TargetHint::Mip(hint) => hint.stored,
                };
                if stored > bytes {
                    continue;
                }
                mask[word] |= flag;
                events -= 1;
                bytes -= stored;
                any = true;
            }
            if (any || *cursor == slot.ticket.dictionary.len())
                && !renderer
                    .accept_cluster_feedback(scene, &slot.ticket, mask)
                    .valid
            {
                #[cfg(test)]
                causality::faults::rejected_report(slot.ticket.id);
                continue;
            }
            if *cursor < slot.ticket.dictionary.len() {
                self.slots[index] = Some(slot);
                break;
            }
        }
    }
}

fn feedback_word_count(bits: usize) -> Option<usize> {
    (bits != 0 && bits <= MAX_BITS).then_some(HEADER_WORDS + bits.div_ceil(32))
}

fn valid_report(words: &[u32], bits: usize) -> bool {
    if feedback_word_count(bits) != Some(words.len()) {
        return false;
    }
    let [overflow, tested, retained, reserved] = words[..HEADER_WORDS] else {
        return false;
    };
    if overflow != 0 || reserved != 0 || tested > 65_536 || retained > tested {
        return false;
    }
    let remainder = bits % 32;
    remainder == 0 || words.last().is_some_and(|word| word >> remainder == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_checks_bit_count_overflow_and_header() {
        assert!(valid_report(&[0, 65, 63, 0, u32::MAX, 1], 33));
        assert!(valid_report(&[0, 0, 0, 0, 0], 32));
        for invalid in [
            [1, 65, 63, 0, 0, 0],
            [0, 65, 66, 0, 0, 0],
            [0, 65, 63, 1, 0, 0],
            [0, 65_537, 63, 0, 0, 0],
            [0, 65, 63, 0, 0, 2],
        ] {
            assert!(!valid_report(&invalid, 33));
        }
        assert!(!valid_report(&[0, 65, 63, 0, 1], 33));
        assert!(!valid_report(&[0, 65, 63, 0, 1, 0], 32));
        assert_eq!(feedback_word_count(4096), Some(132));
        assert_eq!(feedback_word_count(4097), None);
        assert_eq!(feedback_word_count(0), None);
    }

    #[test]
    fn unconsumed_permit_is_reissued_with_a_new_generation() {
        let mut feedback = DesktopFeedback::new();
        let first = feedback.permit().unwrap();
        let second = feedback.permit().unwrap();
        assert_eq!(first.slot, second.slot);
        assert!(second.generation > first.generation);
        assert!(!feedback.pending());
        feedback.cancel();
        assert!(!feedback.pending());
        assert!(feedback.permit().unwrap().generation > second.generation);
    }
}

#[cfg(test)]
pub(crate) mod causality;

#[cfg(test)]
pub(super) mod arguments;

#[cfg(test)]
pub(super) fn take_test_arguments(
    device: &wgpu::Device,
) -> (
    crate::streaming::cluster::FrameStamp,
    Vec<[u32; 5]>,
    Vec<[u32; 5]>,
) {
    arguments::take(device)
}
