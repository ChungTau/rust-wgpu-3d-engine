//! Frame-time statistics: the median and the 95th percentile of the CPU time and the GPU time of
//! the last [`FrameTimes::SAMPLES`] presented frames.
//!
//! * **CPU time**: the render thread's time for a presented frame, the painter's encode plus the
//!   admitted Frame section (uploads, submit, present). Waiting for a drawable is not counted.
//! * **GPU time**: the sum, over the command buffers that the frame's section committed, of the
//!   time the GPU ran each one (Metal's `GPUEndTime - GPUStartTime`). Where the driver reports no
//!   such time (possible on the simulator), the latest completed-handler time minus the earliest
//!   scheduled-handler time of those buffers.
//!
//! The render thread keeps the samples ([`FrameSamples`]) and publishes the four values to the
//! mailbox at most once every [`PUBLISH_EVERY`] new samples (and when it goes idle), where the UI
//! thread reads them with [`Status::frame_times`](crate::Status::frame_times).

/// Frame-time statistics of the last presented frames, in microseconds. Plain data; every value
/// is 0 before its first sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FrameTimes {
    /// Median render-thread time of a presented frame: encode plus the admitted section.
    pub cpu_p50_us: u32,
    /// 95th percentile of the same.
    pub cpu_p95_us: u32,
    /// Median GPU time of a presented frame.
    pub gpu_p50_us: u32,
    /// 95th percentile of the same.
    pub gpu_p95_us: u32,
}

impl FrameTimes {
    /// How many of the latest presented frames the statistics cover.
    pub const SAMPLES: usize = 128;
}

/// New samples between two publications while frames keep coming.
pub(crate) const PUBLISH_EVERY: u32 = 8;

/// A median and a 95th percentile, as one word: a reader of the word sees a consistent pair.
pub(crate) const fn pack((p50, p95): (u32, u32)) -> u64 {
    ((p95 as u64) << 32) | p50 as u64
}

/// The pair of [`pack`].
pub(crate) const fn unpack(word: u64) -> (u32, u32) {
    (word as u32, (word >> 32) as u32)
}

/// Nanoseconds to whole microseconds, rounded up so that a sample of any time is never 0;
/// saturating.
const fn micros(ns: u64) -> u32 {
    let us = ns.div_ceil(1_000);
    if us > u32::MAX as u64 {
        u32::MAX
    } else {
        us as u32
    }
}

/// The last [`FrameTimes::SAMPLES`] samples of one value, in microseconds.
#[derive(Clone, Debug)]
pub(crate) struct Ring {
    samples: [u32; FrameTimes::SAMPLES],
    len: usize,
    next: usize,
}

impl Default for Ring {
    fn default() -> Self {
        Self {
            samples: [0; FrameTimes::SAMPLES],
            len: 0,
            next: 0,
        }
    }
}

impl Ring {
    /// Replaces the oldest once full.
    pub(crate) fn push(&mut self, us: u32) {
        self.samples[self.next] = us;
        self.next = (self.next + 1) % FrameTimes::SAMPLES;
        self.len = (self.len + 1).min(FrameTimes::SAMPLES);
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// The median and the 95th percentile, by nearest rank (the smallest sample that at least
    /// that share of the samples does not exceed); `(0, 0)` with no sample. Sorts a copy.
    pub(crate) fn percentiles(&self) -> (u32, u32) {
        let mut copy = self.samples;
        let samples = &mut copy[..self.len];
        if samples.is_empty() {
            return (0, 0);
        }
        let rank = |percent: usize| (percent * samples.len()).div_ceil(100).max(1) - 1;
        let (p50, p95) = (rank(50), rank(95));
        let median = *samples.select_nth_unstable(p50).1;
        // Still a permutation of the samples: the second selection is as good as the first.
        let high = *samples.select_nth_unstable(p95).1;
        (median, high)
    }
}

/// The render thread's samples of both values, and what is not yet published.
#[derive(Clone, Debug, Default)]
pub(crate) struct FrameSamples {
    cpu: Ring,
    gpu: Ring,
    /// Samples added since the last publication.
    fresh: u32,
}

impl FrameSamples {
    /// The CPU time of a presented frame.
    pub(crate) fn push_cpu(&mut self, ns: u64) {
        self.cpu.push(micros(ns));
        self.fresh += 1;
    }

    /// The GPU time of a presented frame.
    pub(crate) fn push_gpu(&mut self, ns: u64) {
        self.gpu.push(micros(ns));
        self.fresh += 1;
    }

    /// The statistics, if they are due: once [`PUBLISH_EVERY`] new samples came, at once while
    /// there are few CPU samples (so that the first values appear with the first frames), and
    /// whenever there is a new one and `idle` (no frame was presented in the pass, so none may
    /// follow soon).
    pub(crate) fn take_due(&mut self, idle: bool) -> Option<FrameTimes> {
        let starting = self.cpu.len() <= PUBLISH_EVERY as usize;
        let due = self.fresh >= PUBLISH_EVERY || (self.fresh > 0 && (idle || starting));
        if !due {
            return None;
        }
        self.fresh = 0;
        Some(self.times())
    }

    /// The statistics now.
    pub(crate) fn times(&self) -> FrameTimes {
        let (cpu_p50_us, cpu_p95_us) = self.cpu.percentiles();
        let (gpu_p50_us, gpu_p95_us) = self.gpu.percentiles();
        FrameTimes {
            cpu_p50_us,
            cpu_p95_us,
            gpu_p50_us,
            gpu_p95_us,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(samples: impl IntoIterator<Item = u32>) -> Ring {
        let mut ring = Ring::default();
        samples.into_iter().for_each(|us| ring.push(us));
        ring
    }

    #[test]
    fn no_sample_is_zero() {
        assert_eq!(Ring::default().percentiles(), (0, 0));
        assert_eq!(FrameSamples::default().times(), FrameTimes::default());
    }

    #[test]
    fn fewer_samples_than_the_ring_holds() {
        assert_eq!(ring([7]).percentiles(), (7, 7));
        // Nearest rank: of 1 to 3, the median is 2 and the 95th percentile 3.
        assert_eq!(ring([3, 1, 2]).percentiles(), (2, 3));
        // Of 1 to 10: ranks 5 and 10.
        assert_eq!(ring((1..=10).rev()).percentiles(), (5, 10));
        // Of 1 to 100: ranks 50 and 95.
        assert_eq!(ring((1..=100).rev()).percentiles(), (50, 95));
    }

    #[test]
    fn exactly_as_many_samples_as_the_ring_holds() {
        let full = ring((1..=128).rev());
        assert_eq!(full.len(), 128);
        // Ranks 64 and ceil(121.6) = 122.
        assert_eq!(full.percentiles(), (64, 122));
    }

    #[test]
    fn the_oldest_samples_are_replaced() {
        // 128 samples of 1000, then 64 of 1 to 64: the first 64 of 1000 are gone.
        let mut wrapped = ring([1_000; 128]);
        (1..=64).for_each(|us| wrapped.push(us));
        assert_eq!(wrapped.len(), 128);
        assert_eq!(wrapped.percentiles(), (64, 1_000));
        // Another 64: no 1000 is left.
        (65..=128).for_each(|us| wrapped.push(us));
        assert_eq!(wrapped.percentiles(), (64, 122));
    }

    #[test]
    fn all_equal() {
        assert_eq!(ring([16_667; 128]).percentiles(), (16_667, 16_667));
        assert_eq!(ring([5; 3]).percentiles(), (5, 5));
    }

    #[test]
    fn nanoseconds_round_up_to_microseconds_and_saturate() {
        assert_eq!(micros(0), 0);
        assert_eq!(micros(1), 1);
        assert_eq!(micros(1_000), 1);
        assert_eq!(micros(1_001), 2);
        assert_eq!(micros(u64::MAX), u32::MAX);
    }

    #[test]
    fn a_pair_packs_into_one_word() {
        assert_eq!(unpack(pack((3, 9))), (3, 9));
        assert_eq!(unpack(pack((u32::MAX, 0))), (u32::MAX, 0));
        assert_eq!(unpack(0), (0, 0));
    }

    #[test]
    fn publication_comes_at_once_at_first_then_every_eight_samples_or_when_idle() {
        let mut samples = FrameSamples::default();
        assert_eq!(samples.take_due(true), None, "nothing new");
        for frame in 1..=8 {
            samples.push_cpu(1_000 * frame);
            let due = samples.take_due(false).expect("while starting");
            assert_eq!(due.cpu_p50_us as u64, frame.div_ceil(2));
        }
        // From the ninth on, every eighth sample.
        for _ in 0..7 {
            samples.push_cpu(2_000);
            assert_eq!(samples.take_due(false), None);
        }
        samples.push_cpu(2_000);
        assert!(samples.take_due(false).is_some());
        // A GPU sample alone, published once the render thread is idle.
        samples.push_gpu(500);
        assert_eq!(samples.take_due(false), None);
        let idle = samples.take_due(true).unwrap();
        assert_eq!((idle.gpu_p50_us, idle.gpu_p95_us), (1, 1));
        assert_eq!(samples.take_due(true), None);
    }
}
