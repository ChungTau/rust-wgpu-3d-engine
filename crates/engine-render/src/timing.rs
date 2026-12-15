//! GPU time of the engine's main pass. Each frame's pass writes its start and end timestamps into
//! a pair of queries of a small ring ([`Renderer::write_main_pass_timestamps`]). Once that frame's
//! work has completed, a later frame resolves the pair into a readback buffer, which is mapped
//! after that frame's submit and read before the next one. Readings arrive a few frames late and
//! nothing ever waits.
//!
//! The resolve waits for completion because on Metal a pass's end timestamp is only guaranteed
//! once its command buffer has completed; resolved in the same command buffer it can still hold
//! the previous value.
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::renderer::Renderer;

/// Frames whose timestamps can be in flight at once; a frame finding none free is not timed.
const SLOTS: u32 = 4;
/// Bytes of one reading: the start and end ticks.
const READING_BYTES: u64 = 16;

/// The next frame may use it.
const FREE: u8 = 0;
/// Written by a frame not yet submitted.
const RECORDED: u8 = 1;
/// Submitted; waiting for the GPU to finish it.
const RUNNING: u8 = 2;
/// The frame has completed: a later frame may resolve it.
const COMPLETED: u8 = 3;
/// Resolved by a frame not yet submitted.
const RESOLVING: u8 = 4;
/// Mapping requested.
const MAPPING: u8 = 5;
/// Mapped: ready to read.
const MAPPED: u8 = 6;
/// The mapping failed.
const FAILED: u8 = 7;

#[derive(Debug)]
struct Slot {
    readback: wgpu::Buffer,
    state: Arc<AtomicU8>,
}

impl Slot {
    fn state(&self) -> u8 {
        self.state.load(Ordering::Acquire)
    }

    fn set(&self, state: u8) {
        self.state.store(state, Ordering::Release);
    }
}

/// What [`GpuTimer::before_encode`] asks of the frame.
#[derive(Debug, Default)]
pub(crate) struct FrameTiming {
    /// The slot the frame's main pass writes, if any.
    slot: Option<usize>,
    /// Resolves of completed frames, to submit with this frame.
    pub(crate) resolve: Option<wgpu::CommandBuffer>,
}

/// The engine's GPU timer for one device.
#[derive(Debug)]
pub(crate) struct GpuTimer {
    queries: wgpu::QuerySet,
    /// One 256-byte stretch per slot (resolve offsets are 256-byte aligned).
    resolved: wgpu::Buffer,
    slots: Vec<Slot>,
    /// Nanoseconds per timestamp tick.
    period: f32,
    /// The end tick of the last reading accepted.
    last_end: u64,
    latest: Option<Duration>,
}

impl GpuTimer {
    /// `None` if `device` lacks [`wgpu::Features::TIMESTAMP_QUERY`].
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("engine main pass timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: 2 * SLOTS,
        });
        let resolved = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine timestamp resolve"),
            size: u64::from(SLOTS) * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let slots = (0..SLOTS)
            .map(|_| Slot {
                readback: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("engine timestamp readback"),
                    size: READING_BYTES,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                state: Arc::new(AtomicU8::new(FREE)),
            })
            .collect();
        Some(Self {
            queries,
            resolved,
            slots,
            period: queue.get_timestamp_period(),
            last_end: 0,
            latest: None,
        })
    }

    /// The most recent reading.
    pub(crate) fn latest(&self) -> Option<Duration> {
        self.latest
    }

    /// Before a frame is encoded: reads what has arrived, resolves the slots of completed frames
    /// and has `renderer` write this frame's timestamps into a free slot.
    pub(crate) fn before_encode(
        &mut self,
        device: &wgpu::Device,
        renderer: &mut Renderer,
    ) -> FrameTiming {
        self.collect();
        let mut encoder: Option<wgpu::CommandEncoder> = None;
        for (index, slot) in self.slots.iter().enumerate() {
            if slot.state() != COMPLETED {
                continue;
            }
            let encoder = encoder.get_or_insert_with(|| {
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("engine timestamp resolve"),
                })
            });
            let first = 2 * index as u32;
            let offset = index as u64 * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;
            encoder.resolve_query_set(&self.queries, first..first + 2, &self.resolved, offset);
            encoder.copy_buffer_to_buffer(&self.resolved, offset, &slot.readback, 0, READING_BYTES);
            slot.set(RESOLVING);
        }
        let slot = self
            .slots
            .iter()
            .position(|slot| slot.state() == FREE)
            .filter(|&index| renderer.write_main_pass_timestamps(&self.queries, 2 * index as u32));
        if let Some(index) = slot {
            self.slots[index].set(RECORDED);
        }
        FrameTiming {
            slot,
            resolve: encoder.map(wgpu::CommandEncoder::finish),
        }
    }

    /// After the frame (and its resolves) were submitted: waits for the frame's completion
    /// and maps what it resolved. Callbacks run when the device is polled.
    pub(crate) fn submitted(&mut self, queue: &wgpu::Queue, frame: &FrameTiming) {
        for slot in &self.slots {
            if slot.state() != RESOLVING {
                continue;
            }
            slot.set(MAPPING);
            let state = Arc::clone(&slot.state);
            slot.readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let next = if result.is_ok() { MAPPED } else { FAILED };
                    state.store(next, Ordering::Release);
                });
        }
        if let Some(slot) = frame.slot.and_then(|index| self.slots.get(index)) {
            slot.set(RUNNING);
            let state = Arc::clone(&slot.state);
            queue.on_submitted_work_done(move || state.store(COMPLETED, Ordering::Release));
        }
    }

    /// The frame was not submitted (nor its resolves): its slot is free again and the resolves
    /// are left to a later frame.
    pub(crate) fn abandoned(&mut self, frame: FrameTiming) {
        for slot in &self.slots {
            if slot.state() == RESOLVING {
                slot.set(COMPLETED);
            }
        }
        if let Some(slot) = frame.slot.and_then(|index| self.slots.get(index)) {
            slot.set(FREE);
        }
    }

    /// Reads every mapped slot and frees it.
    fn collect(&mut self) {
        for slot in &self.slots {
            match slot.state() {
                MAPPED => {
                    let ticks = slot
                        .readback
                        .slice(..)
                        .get_mapped_range()
                        .ok()
                        .map(|view| (word(&view, 0), word(&view, 1)));
                    slot.readback.unmap();
                    let time = ticks.and_then(|ticks| reading(ticks, self.last_end, self.period));
                    if let (Some(time), Some((_, end))) = (time, ticks) {
                        self.last_end = end;
                        self.latest = Some(time);
                    }
                    slot.set(FREE);
                }
                FAILED => slot.set(FREE),
                _ => {}
            }
        }
    }
}

/// The `index`th little-endian `u64` of `bytes`.
fn word(bytes: &[u8], index: usize) -> u64 {
    let mut word = [0; 8];
    word.copy_from_slice(&bytes[index * 8..index * 8 + 8]);
    u64::from_le_bytes(word)
}

/// The time between `start` and `end` ticks, if they are a reading later than `last_end`: a
/// pair the GPU did not write holds zeros or an earlier reading.
fn reading((start, end): (u64, u64), last_end: u64, period: f32) -> Option<Duration> {
    if start == 0 || end <= start || end <= last_end {
        return None;
    }
    let nanos = (end - start) as f64 * f64::from(period);
    Some(Duration::from_nanos(nanos.round() as u64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reading_is_a_later_interval() {
        assert_eq!(
            reading((1_000, 3_000), 0, 1.0),
            Some(Duration::from_nanos(2_000))
        );
        assert_eq!(
            reading((1_000, 3_000), 500, 41.666_668),
            Some(Duration::from_nanos(83_333))
        );
        // Zeros, an empty or reversed interval, or one not after the last reading.
        assert_eq!(reading((0, 0), 0, 1.0), None);
        assert_eq!(reading((0, 10), 0, 1.0), None);
        assert_eq!(reading((5, 5), 0, 1.0), None);
        assert_eq!(reading((7, 5), 0, 1.0), None);
        assert_eq!(reading((1_000, 3_000), 3_000, 1.0), None);
        assert_eq!(reading((1_000, 3_000), 4_000, 1.0), None);
    }

    #[test]
    fn words_are_little_endian() {
        let mut bytes = [0u8; 16];
        bytes[0] = 1;
        bytes[9] = 2;
        assert_eq!((word(&bytes, 0), word(&bytes, 1)), (1, 512));
    }
}
