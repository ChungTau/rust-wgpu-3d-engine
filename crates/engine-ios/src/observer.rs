//! The command-queue observer: it sees every Metal command buffer that wgpu makes, and when each
//! one is scheduled and completed.
//!
//! wgpu-hal creates every command buffer from one `MTLCommandQueue`, with `commandBuffer` or
//! `commandBufferWithUnretainedReferences`, and never hands that queue to Metal itself. The
//! observer puts an object of its own in the queue's place ([`open_observed`]). It answers those
//! two selectors, returns the real queue's buffers unchanged with two handlers attached, and
//! forwards anything else to the real queue, counting each forward. It does not claim to conform
//! to the protocol, so it declares no method that differs between OS versions, and nothing can
//! check its conformance at run time.
//!
//! What it sees is creation, the status whenever the render thread looks, and the two handlers.
//! It does not see `commit`: a commit happened before the first status read at or past
//! `Committed`. What follows from that is in [`records`](crate::records).
//!
//! # Upgrade checklist
//!
//! The observer is sound for exactly the wgpu version pinned in `Cargo.toml` (wgpu and wgpu-hal
//! 31.0.1); a test fails if another version is resolved. Before changing the pin, check in the
//! new wgpu-hal Metal backend and wgpu-core, and update this list:
//!
//! 1. **Selectors sent to the queue.** Only `commandBuffer` and
//!    `commandBufferWithUnretainedReferences` (command encoders, the hidden buffers of `submit`
//!    and `present`, and `wait_for_idle`), plus messages that `NSObject` answers itself (for
//!    example `description` for `Debug`, and the retain and release of the queue's owner). Any
//!    other selector, such as residency-set or event methods, is forwarded and makes every
//!    record of the process incomplete ([`MissingReason::Forwarded`](crate::MissingReason)).
//!    (In `wgpu-hal` 31.0.1, `Adapter::open` also runs `icb_probe` on a short-lived local
//!    `MTLCommandQueue` and synchronously waits for completion with `waitUntilCompleted()` before
//!    returning; that runs inside the admitted `Open`/`Rebuild` section before any surface exists.)
//! 2. **Internal labels.** The hidden buffer of a present is labelled
//!    [`PRESENT_LABEL`](crate::records::PRESENT_LABEL), and the staged writes that device creation
//!    or `Device::create_buffer` tail zero-initialisation (in `wgpu 31.0.1`) begin are labelled
//!    [`PENDING_WRITES_LABEL`](crate::records::PENDING_WRITES_LABEL). When `PendingWrites::pre_submit`
//!    hoists staging/buffer barriers in `wgpu-core 31.0.1`, it also emits a
//!    `"(wgpu internal) PendingWrites Transit"` buffer ahead of `PendingWrites` (+1 Metal buffer
//!    per presented frame). `InstanceFlags::DISCARD_HAL_LABELS` must stay off, or every present
//!    and pending-writes buffer looks missing.
//! 3. **One present buffer per frame.** Each `Queue::present` commits exactly one new buffer with
//!    that label, on the queue it was given, from the calling thread.
//! 4. **`create_device_from_hal` checks.** It skips wgpu-core's own request checks, so
//!    [`open_observed`] repeats them (features supported and not experimental, limits within the
//!    adapter's). Compare with `Adapter::request_device` in wgpu-core.
//! 5. **Queue drop.** Dropping a wgpu queue waits for the GPU to become idle, which commits a
//!    command buffer outside any section; the queue module therefore never drops one.
//!
//! # Threads
//!
//! The records live in a thread-local of the render thread. A buffer created on any other
//! thread, or while the records are in use, has no record and is counted as unseen, which makes
//! the records incomplete for good. The handlers run on threads of Metal's choosing: they write
//! atomics of their own buffer's [`Outcome`] and nothing else, never wait, and catch any panic.
use std::cell::RefCell;
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::NonNull;
use std::sync::Arc;

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, NSObject, ProtocolObject, Sel};
use objc2::{AnyThread, DefinedClass, define_class, msg_send, sel};
use objc2_metal::{MTLCommandBuffer, MTLCommandQueue};
use wgpu::hal::{self, Adapter as _, Queue as _, api::Metal};

use crate::ledger::{
    DeviceId, Finished, Ledger, LedgerDiagnostics, MissingReason, Present, SectionId, SectionKind,
    Snapshot, Swept,
};
use crate::records::{self, Counters, Outcome};
use crate::sys::Uptime;
use crate::time::Nanos;

type Buffer = ProtocolObject<dyn MTLCommandBuffer>;
type RawQueue = ProtocolObject<dyn MTLCommandQueue>;
type Records = records::Records<Retained<Buffer>>;

impl records::Buffer for Retained<Buffer> {
    fn status(&self) -> u64 {
        MTLCommandBuffer::status(&**self).0 as u64
    }

    fn has_label(&self, label: &str) -> bool {
        MTLCommandBuffer::label(&**self).is_some_and(|own| own.to_string() == label)
    }
}

/// Metal may run and drop handlers on any thread, so what they capture must be safe to share and
/// to drop anywhere.
fn shareable<T: Send + Sync + 'static>(value: T) -> T {
    value
}

fn scheduled(outcome: &Outcome, buffer: &Buffer) {
    outcome.scheduled(&Uptime, || buffer.status().0 as u64);
}

fn completed(outcome: &Outcome, buffer: &Buffer) {
    let status = || buffer.status().0 as u64;
    let error = || buffer.error().map(|error| error.code() as i64);
    let gpu = || gpu_seconds(buffer);
    outcome.completed(&Uptime, status, error, gpu);
}

/// When the GPU started and finished running a completed buffer, in host seconds (0 for what
/// Metal does not know, which it may report on the simulator); none from a buffer that does not
/// answer them. Sent as messages: the typed methods need a feature of `objc2-metal` that the
/// lock file does not enable.
fn gpu_seconds(buffer: &Buffer) -> Option<(f64, f64)> {
    let answers = |selector: Sel| -> bool {
        // SAFETY: `respondsToSelector:` is an NSObject method with this type.
        unsafe { msg_send![buffer, respondsToSelector: selector] }
    };
    if !answers(sel!(GPUStartTime)) || !answers(sel!(GPUEndTime)) {
        return None;
    }
    // SAFETY: the buffer answers both; they are read-only properties of `MTLCommandBuffer`
    // (iOS 10.3, macOS 10.15) of type `CFTimeInterval`, a double, which Metal documents as
    // readable in the completed handler, where this is called (only after the status read
    // Completed, so never on a buffer in its last release).
    unsafe {
        let start: f64 = msg_send![buffer, GPUStartTime];
        let end: f64 = msg_send![buffer, GPUEndTime];
        Some((start, end))
    }
}

fn attach_handlers(buffer: &Buffer, outcome: &Arc<Outcome>) {
    let handler = |action: fn(&Outcome, &Buffer), panicked: fn(&Outcome)| {
        let outcome = Arc::clone(outcome);
        RcBlock::new(shareable(move |buffer: NonNull<Buffer>| {
            // A panic must not unwind into Metal.
            let ran = catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: Metal passes the buffer the handler is attached to, alive for the
                // call. Only `status`, `error` and, of a completed one, its GPU times are read,
                // which handlers may read. It may be in its last release, if it was never
                // committed, so nothing here retains it.
                action(&outcome, unsafe { buffer.as_ref() });
            }));
            if ran.is_err() {
                panicked(&outcome);
            }
        }))
    };
    let scheduled = handler(scheduled, Outcome::scheduled_panicked);
    let completed = handler(completed, Outcome::completed_panicked);
    // SAFETY: both block pointers are valid for the calls, and Metal copies the blocks. The
    // buffer was just created and is not committed, as adding a handler requires.
    unsafe {
        buffer.addScheduledHandler(RcBlock::as_ptr(&scheduled));
        buffer.addCompletedHandler(RcBlock::as_ptr(&completed));
    }
}

thread_local! {
    /// The render thread's records. On any other thread there are none, so a buffer created there
    /// is counted as unseen rather than recorded across threads.
    static RECORDS: RefCell<Option<Records>> = const { RefCell::new(None) };
}

/// Runs `action` on this thread's records, if it has some that are not in use.
fn with_records<R>(action: impl FnOnce(&mut Records) -> R) -> Option<R> {
    RECORDS.with(|records| records.try_borrow_mut().ok()?.as_mut().map(action))
}

/// Safe to use from any thread: the real queue and the counters are, and the records are not
/// reached through it.
struct Ivars {
    real: Retained<RawQueue>,
    counters: Arc<Counters>,
    device: DeviceId,
}

define_class!(
    // SAFETY: NSObject has no subclassing requirements, and there is no Drop impl. The methods
    // have the types of the same selectors on MTLCommandQueue and NSObject.
    #[unsafe(super(NSObject))]
    #[name = "W3DObservedCommandQueue"]
    #[ivars = Ivars]
    struct ObservedQueue;

    impl ObservedQueue {
        #[unsafe(method_id(commandBuffer))]
        fn command_buffer(&self) -> Option<Retained<Buffer>> {
            self.observe(self.ivars().real.commandBuffer())
        }

        #[unsafe(method_id(commandBufferWithUnretainedReferences))]
        fn unretained_command_buffer(&self) -> Option<Retained<Buffer>> {
            self.observe(self.ivars().real.commandBufferWithUnretainedReferences())
        }

        #[unsafe(method(forwardingTargetForSelector:))]
        fn forwarding_target(&self, _selector: Sel) -> *mut AnyObject {
            self.ivars().counters.note_forwarded();
            // The real queue lives as long as this object, which outlives the forwarded message.
            Retained::as_ptr(&self.ivars().real).cast_mut().cast()
        }
    }
);

impl ObservedQueue {
    fn new(real: Retained<RawQueue>, counters: Arc<Counters>, device: DeviceId) -> Retained<Self> {
        let this = Self::alloc().set_ivars(Ivars {
            real,
            counters,
            device,
        });
        // SAFETY: NSObject's designated initializer, with the ivars set.
        unsafe { msg_send![super(this), init] }
    }

    /// Records the buffer and returns it unchanged, whatever happens to the record.
    fn observe(&self, buffer: Option<Retained<Buffer>>) -> Option<Retained<Buffer>> {
        let buffer = buffer?;
        let ivars = self.ivars();
        let seen = catch_unwind(AssertUnwindSafe(|| {
            let record = |records: &mut Records| {
                let outcome = Outcome::new(&ivars.counters);
                attach_handlers(&buffer, &outcome);
                records.created(ivars.device, buffer.clone(), outcome);
            };
            with_records(record).is_some()
        }));
        if !matches!(seen, Ok(true)) {
            ivars.counters.note_unseen();
        }
        Some(buffer)
    }

    /// Gives wgpu-hal the observer in the place of a queue.
    fn into_queue(this: Retained<Self>) -> Retained<RawQueue> {
        // SAFETY: wgpu-hal 31.0.1 sends a queue only `commandBuffer` and
        // `commandBufferWithUnretainedReferences` (see the upgrade checklist), and messages that
        // NSObject answers; the class defines both with the protocol's types and forwards
        // anything else to the real queue. The protocol object's Send and Sync are sound: the
        // class is both (asserted below). Conformance is not claimed at run time.
        unsafe { Retained::cast_unchecked(this) }
    }
}

const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<ObservedQueue>();
};

/// Opens a device as wgpu does, with the observer in front of its queue, on the thread whose
/// records the observer uses (the render thread). `create_device_from_hal` skips wgpu-core's own
/// request checks, so those that apply are repeated here.
pub(crate) fn open_observed(
    adapter: &wgpu::Adapter,
    desc: &wgpu::DeviceDescriptor<'_>,
) -> Result<(wgpu::Device, wgpu::Queue, DeviceId), String> {
    check(desc, adapter.features(), &adapter.limits())?;
    let opened = {
        // SAFETY: the guard is only used to open a device; nothing is destroyed through it, and
        // it is dropped before the adapter is used again.
        let adapter = unsafe { adapter.as_hal::<Metal>() }.ok_or("not a Metal adapter")?;
        // SAFETY: the features and limits were checked against this adapter just now.
        unsafe {
            adapter.open(
                desc.required_features,
                &desc.required_limits,
                &desc.memory_hints,
            )
        }
        .map_err(|error| error.to_string())?
    };
    let real: Retained<RawQueue> = Retained::from(opened.queue.as_raw());
    let counters = Arc::new(Counters::default());
    let added = with_records(|records| records.add_device(Arc::clone(&counters)));
    let id = added.ok_or("no records on this thread")?;
    let observed = ObservedQueue::into_queue(ObservedQueue::new(real, counters, id));
    // SAFETY: a fresh HAL queue around the native queue that `open` made, with the same period.
    // The HAL queue that `open` returned is dropped unused, which only releases its reference.
    let queue = unsafe {
        let period = opened.queue.get_timestamp_period();
        hal::metal::Queue::queue_from_raw(observed, period)
    };
    let device = hal::OpenDevice {
        device: opened.device,
        queue,
    };
    // SAFETY: the device was opened from this adapter with exactly these features and limits.
    let (device, queue) = unsafe { adapter.create_device_from_hal::<Metal>(device, desc) }
        .map_err(|error| error.to_string())?;
    Ok((device, queue, id))
}

/// The checks of wgpu-core's `request_device` that apply to a device opened through the HAL.
fn check(
    desc: &wgpu::DeviceDescriptor<'_>,
    features: wgpu::Features,
    limits: &wgpu::Limits,
) -> Result<(), String> {
    if !features.contains(desc.required_features) {
        return Err("unsupported feature".to_owned());
    }
    if desc
        .required_features
        .intersects(wgpu::Features::all_experimental_mask())
    {
        return Err("experimental feature".to_owned());
    }
    if !desc.required_limits.check_limits(limits) {
        return Err("limit exceeded".to_owned());
    }
    Ok(())
}

/// The render thread's ledger, on the thread that made it and no other: that thread has the
/// records.
pub(crate) struct Observer(PhantomData<*const ()>);

const _: () = {
    // Ambiguous, and so no build, for a type that may be sent to another thread.
    trait NotSend<A> {
        const YES: () = ();
    }
    impl<T: ?Sized> NotSend<()> for T {}
    impl<T: ?Sized + Send> NotSend<u8> for T {}
    <Observer as NotSend<_>>::YES
};

impl Observer {
    /// Creates the records of the calling thread, replacing any it had.
    pub(crate) fn new() -> Self {
        let records = Records::new(Arc::new(Uptime));
        RECORDS.with(|slot| *slot.borrow_mut() = Some(records));
        Self(PhantomData)
    }

    fn records<R>(&self, action: impl FnOnce(&mut Records) -> R) -> R {
        with_records(action).expect("the render thread's records, not in use")
    }
}

impl Ledger for Observer {
    fn frame_begin(&mut self, frame: u64, epoch: u64, generation: u64) {
        self.records(|records| records.frame_begin(frame, epoch, generation));
    }

    fn section_begin(&mut self, kind: SectionKind, epoch: u64, generation: u64) {
        self.records(|records| records.section_begin(kind, epoch, generation));
    }

    fn section_end(&mut self, present: Present) -> Swept {
        self.records(|records| records.section_end(present))
    }

    fn completed(&mut self, section: SectionId, now: Nanos) -> Option<Nanos> {
        self.records(|records| records.completed(section, now))
    }

    fn drop_frame(&mut self, frame: u64) {
        self.records(|records| records.drop_frame(frame));
    }

    fn drop_refused_frame(&mut self, frame: u64) {
        self.records(|records| records.drop_refused_frame(frame));
    }

    fn nearly_full(&self) -> bool {
        self.records(|records| records.nearly_full())
    }

    fn snapshot(&mut self, epoch: u64) -> Snapshot {
        self.records(|records| records.snapshot(epoch))
    }

    fn resolved(&mut self, epoch: u64) -> bool {
        self.records(|records| records.resolved(epoch))
    }

    fn finished(&mut self, generation: u64) -> Finished {
        self.records(|records| records.finished(generation))
    }

    fn missing(&self) -> Option<MissingReason> {
        self.records(|records| Ledger::missing(records))
    }

    fn diagnostics(&mut self) -> LedgerDiagnostics {
        self.records(|records| records.diagnostics())
    }

    fn frame_gpu_ns(&mut self) -> Option<u64> {
        self.records(|records| records.frame_gpu_ns())
    }
}

#[cfg(test)]
#[path = "observer_tests.rs"]
mod tests;
