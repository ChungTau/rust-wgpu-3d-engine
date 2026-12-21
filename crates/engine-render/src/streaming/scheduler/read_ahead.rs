use std::ops::Range;

use super::super::budget::{
    OPTIONAL_CPU_REGISTRY_BYTES, OptionalCpuReservation, OptionalCpuRetention,
};
use super::state::{Index, IoStats};
use super::*;

pub(super) const MAX_WINDOW_BYTES: u64 = 512 * 1024;
const IDLE: Duration = Duration::from_millis(50);

#[derive(Default)]
pub(super) struct ReadAhead(Mutex<Option<Window>>);

pub(super) struct Window {
    index: Weak<Index>,
    range: Range<u64>,
    bytes: Vec<u8>,
    first_part: u32,
    consumed: u16,
    used_bytes: u64,
    expires: Instant,
    budget: Budget,
    trace: Arc<Mutex<IoStats>>,
    _memory: OptionalCpuReservation,
}

impl ReadAhead {
    pub(super) fn copy(&self, index: &Arc<Index>, entry: Entry, dst: &mut [u8]) -> bool {
        let mut retained = lock(&self.0);
        let Some(window) = retained.as_mut() else {
            return false;
        };
        if !Weak::ptr_eq(&window.index, &Arc::downgrade(index)) || window.expires <= Instant::now()
        {
            return false;
        }
        window.copy(entry, dst)
    }

    pub(super) fn install(self: &Arc<Self>, window: Window) {
        let mut retained = lock(&self.0);
        debug_assert!(retained.is_none());
        if window
            .budget
            .register_optional_cpu(&(self.clone() as Arc<dyn OptionalCpuRetention>))
        {
            *retained = Some(window);
        }
    }

    pub(super) fn clear(&self) {
        self.detach();
    }

    pub(super) fn deadline(&self) -> Option<Instant> {
        let mut retained = lock(&self.0);
        if let Some(window) = retained.as_ref()
            && window.expires > Instant::now()
        {
            return Some(window.expires);
        }
        self.release(&mut retained);
        None
    }

    fn release(&self, slot: &mut Option<Window>) -> bool {
        let Some(window) = slot.take() else {
            return false;
        };
        window.budget.unregister_optional_cpu(self);
        drop(window);
        true
    }
}

impl OptionalCpuRetention for ReadAhead {
    fn detach(&self) -> bool {
        self.release(&mut lock(&self.0))
    }
}

impl Window {
    pub(super) fn read(
        shared: &Shared,
        index: &Arc<Index>,
        first: Entry,
        last_part: u32,
        reserved: Cost,
    ) -> Result<Option<Self>, PackError> {
        let Some(range) = index
            .pack
            .read_ahead_range(first, last_part, MAX_WINDOW_BYTES)
        else {
            return Ok(None);
        };
        let len = range.end - range.start;
        let Some(reserved) = reserved.checked_add(Cost {
            cpu: OPTIONAL_CPU_REGISTRY_BYTES,
            ..Cost::default()
        }) else {
            return Ok(None);
        };
        let Ok(memory) = shared.budget.reserve_optional_cpu_protecting(len, reserved) else {
            return Ok(None);
        };
        let mut bytes = Vec::new();
        if bytes.try_reserve_exact(len as usize).is_err() || bytes.capacity() as u64 != len {
            return Ok(None);
        }
        bytes.resize(len as usize, 0);
        let result = catch_unwind(AssertUnwindSafe(|| {
            index.pack.read_range(range.start, &mut bytes)
        }));
        {
            let mut trace = lock(&shared.trace);
            if matches!(result, Ok(Ok(()))) {
                trace.read_ahead.window_reads = trace.read_ahead.window_reads.saturating_add(1);
                trace.read_ahead.window_bytes = trace.read_ahead.window_bytes.saturating_add(len);
            } else {
                trace.read_ahead.window_failures =
                    trace.read_ahead.window_failures.saturating_add(1);
            }
        }
        match result {
            Ok(Ok(())) => Ok(Some(Self {
                index: Arc::downgrade(index),
                range,
                bytes,
                first_part: first.key.part,
                consumed: 0,
                used_bytes: 0,
                expires: Instant::now() + IDLE,
                budget: shared.budget.clone(),
                trace: shared.trace.clone(),
                _memory: memory,
            })),
            Ok(Err(PackError::SourceChanged)) => Err(PackError::SourceChanged),
            _ => Ok(None),
        }
    }

    pub(super) fn copy(&mut self, entry: Entry, dst: &mut [u8]) -> bool {
        let Some(bit) = entry
            .key
            .part
            .checked_sub(self.first_part)
            .and_then(|shift| 1u16.checked_shl(shift))
        else {
            return false;
        };
        let Some(offset) = entry.offset.checked_sub(self.range.start) else {
            return false;
        };
        let Some(end) = offset.checked_add(entry.stored) else {
            return false;
        };
        if end > self.bytes.len() as u64 || dst.len() as u64 != entry.stored {
            return false;
        }
        dst.copy_from_slice(&self.bytes[offset as usize..end as usize]);
        if self.consumed & bit == 0 {
            self.consumed |= bit;
            self.used_bytes += entry.stored;
        }
        self.expires = Instant::now() + IDLE;
        true
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        let mut trace = lock(&self.trace);
        trace.read_ahead.window_waste_bytes = trace
            .read_ahead
            .window_waste_bytes
            .saturating_add(self.bytes.len() as u64 - self.used_bytes);
    }
}
