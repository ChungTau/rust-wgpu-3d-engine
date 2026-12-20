//! The observer against a fake Metal queue, and against this host's own GPU.
use super::*;
use crate::ledger::MissingReason;
use crate::time::Clock;
use objc2::rc::autoreleasepool;
use objc2_foundation::NSString;
use objc2_metal::MTLCommandBufferStatus;
use std::cell::Cell;

type Handlers = RefCell<Vec<RcBlock<dyn Fn(NonNull<Buffer>)>>>;

thread_local! {
    /// The handlers that releases ran on this thread.
    static RAN_IN_RELEASE: Cell<u32> = const { Cell::new(0) };
}

/// A status that makes the fake's `status` panic, as a stand-in for a fault in a handler.
const PANICS: usize = 99;

struct BufferIvars {
    status: Cell<usize>,
    /// It answers `GPUStartTime` and `GPUEndTime`.
    timed: Cell<bool>,
    /// What it answers.
    gpu: Cell<(f64, f64)>,
    scheduled: Handlers,
    completed: Handlers,
}

define_class!(
    // SAFETY: NSObject has no subclassing requirements; the methods have the protocol's types.
    // The Drop impl only runs handlers that the buffer holds.
    #[unsafe(super(NSObject))]
    #[name = "W3DFakeCommandBuffer"]
    #[ivars = BufferIvars]
    struct FakeBuffer;

    impl FakeBuffer {
        #[unsafe(method(status))]
        fn status(&self) -> usize {
            let status = self.ivars().status.get();
            assert_ne!(status, PANICS, "injected");
            status
        }

        #[unsafe(method_id(error))]
        fn error(&self) -> Option<Retained<NSObject>> {
            None
        }

        #[unsafe(method(GPUStartTime))]
        fn gpu_start_time(&self) -> f64 {
            self.ivars().gpu.get().0
        }

        #[unsafe(method(GPUEndTime))]
        fn gpu_end_time(&self) -> f64 {
            self.ivars().gpu.get().1
        }

        #[unsafe(method(respondsToSelector:))]
        fn responds_to(&self, selector: Sel) -> bool {
            if selector == sel!(GPUStartTime) || selector == sel!(GPUEndTime) {
                self.ivars().timed.get()
            } else {
                // SAFETY: NSObject's own answer, with its type.
                unsafe { msg_send![super(self), respondsToSelector: selector] }
            }
        }

        #[unsafe(method_id(label))]
        fn label(&self) -> Option<Retained<NSString>> {
            Some(NSString::from_str("fake"))
        }

        #[unsafe(method(addScheduledHandler:))]
        fn add_scheduled(&self, block: &block2::Block<dyn Fn(NonNull<Buffer>)>) {
            self.ivars().scheduled.borrow_mut().push(block.copy());
        }

        #[unsafe(method(addCompletedHandler:))]
        fn add_completed(&self, block: &block2::Block<dyn Fn(NonNull<Buffer>)>) {
            self.ivars().completed.borrow_mut().push(block.copy());
        }
    }
);

impl Drop for FakeBuffer {
    /// As Metal does: the last release runs both handlers of a buffer never committed.
    fn drop(&mut self) {
        let ivars = self.ivars();
        if ivars.status.get() == 0 {
            for handlers in [&ivars.scheduled, &ivars.completed] {
                let count = handlers.borrow().len() as u32;
                RAN_IN_RELEASE.with(|ran| ran.set(ran.get() + count));
                self.run(handlers, 0);
            }
        }
    }
}

impl FakeBuffer {
    fn new() -> Retained<Self> {
        let this = Self::alloc().set_ivars(BufferIvars {
            status: Cell::new(0),
            timed: Cell::new(true),
            gpu: Cell::new((0.0, 0.0)),
            scheduled: Handlers::default(),
            completed: Handlers::default(),
        });
        // SAFETY: NSObject's designated initializer, with the ivars set.
        unsafe { msg_send![super(this), init] }
    }

    fn run(&self, handlers: &Handlers, status: usize) {
        self.ivars().status.set(status);
        let pointer = NonNull::from(self).cast::<Buffer>();
        for handler in handlers.borrow().iter() {
            handler.call((pointer,));
        }
    }

    fn schedule(&self) {
        self.run(&self.ivars().scheduled, 3);
    }

    fn complete(&self) {
        self.run(&self.ivars().completed, 4);
    }
}

struct QueueIvars {
    last: RefCell<Option<Retained<FakeBuffer>>>,
}

define_class!(
    // SAFETY: as above, with no Drop impl.
    #[unsafe(super(NSObject))]
    #[name = "W3DFakeCommandQueue"]
    #[ivars = QueueIvars]
    struct FakeQueue;

    impl FakeQueue {
        #[unsafe(method_id(commandBuffer))]
        fn command_buffer(&self) -> Option<Retained<NSObject>> {
            let buffer = FakeBuffer::new();
            *self.ivars().last.borrow_mut() = Some(buffer.clone());
            Some(Retained::into_super(buffer))
        }

        #[unsafe(method_id(commandBufferWithUnretainedReferences))]
        fn unretained(&self) -> Option<Retained<NSObject>> {
            None
        }

        /// The observer does not implement it.
        #[unsafe(method(w3dForwardedProbe:))]
        fn forwarded_probe(&self, value: usize) -> usize {
            value + 1
        }
    }
);

impl FakeQueue {
    fn new() -> Retained<Self> {
        let this = Self::alloc().set_ivars(QueueIvars {
            last: RefCell::new(None),
        });
        // SAFETY: NSObject's designated initializer, with the ivars set.
        unsafe { msg_send![super(this), init] }
    }

    fn last(&self) -> Retained<FakeBuffer> {
        self.ivars().last.borrow().clone().unwrap()
    }
}

struct Rig {
    observer: Observer,
    fake: Retained<FakeQueue>,
    queue: Retained<RawQueue>,
}

/// An observed fake queue, with an Upload section open on this thread.
fn rig() -> Rig {
    let mut observer = Observer::new();
    let counters = Arc::new(Counters::default());
    let id = with_records(|records| records.add_device(Arc::clone(&counters))).unwrap();
    let fake = FakeQueue::new();
    // SAFETY: the fake answers both selectors that the observer sends, with the protocol's types.
    let real: Retained<RawQueue> = unsafe { Retained::cast_unchecked(fake.clone()) };
    let queue = ObservedQueue::new(real, counters, id);
    observer.section_begin(SectionKind::Upload, 1, 1);
    Rig {
        observer,
        fake,
        queue: ObservedQueue::into_queue(queue),
    }
}

impl Rig {
    /// A buffer that this section commits.
    fn committed(&mut self) -> Retained<FakeBuffer> {
        self.queue.commandBuffer().unwrap();
        self.fake.last().ivars().status.set(2);
        let swept = self.observer.section_end(Present::NotApplicable);
        assert_eq!(swept.committed, 1);
        self.observer.snapshot(1);
        self.fake.last()
    }

    /// Unseen and forwarded, so far.
    fn counted(&mut self) -> (u64, u64) {
        let snapshot = self.observer.snapshot(1);
        (snapshot.unseen, snapshot.forwarded)
    }
}

fn retains(object: &AnyObject) -> usize {
    // SAFETY: a method of NSObject, with its type.
    unsafe { msg_send![object, retainCount] }
}

#[test]
fn a_buffer_is_returned_unchanged_and_followed_to_its_end() {
    let mut rig = rig();
    let returned = rig.queue.commandBuffer().unwrap();
    let buffer = rig.fake.last();
    assert_eq!(
        Retained::as_ptr(&returned).cast::<()>(),
        Retained::as_ptr(&buffer).cast::<()>()
    );
    drop(returned);
    let held = retains(&buffer);
    buffer.ivars().status.set(2);
    let swept = rig.observer.section_end(Present::NotApplicable);
    assert_eq!((swept.committed, swept.presents_seen), (1, 0));
    assert_eq!(retains(&buffer), held - 1, "let go once seen committed");
    rig.observer.snapshot(1);
    assert_eq!(rig.observer.finished(1), Finished::Waiting);
    buffer.schedule();
    assert_eq!(rig.observer.finished(1), Finished::Waiting);
    buffer.complete();
    assert!(rig.observer.resolved(1));
    assert_eq!(rig.observer.finished(1), Finished::Completed);
    assert!(
        rig.observer
            .completed(swept.section, Uptime.now())
            .is_some()
    );
    assert_eq!(rig.counted(), (0, 0));
    assert!(!rig.observer.nearly_full());
}

#[test]
fn a_dropped_frames_buffers_are_released() {
    let mut rig = rig();
    rig.observer.section_end(Present::NotApplicable);
    rig.observer.frame_begin(1, 1, 1);
    autoreleasepool(|_| drop(rig.queue.commandBuffer()));
    let buffer = rig.fake.last();
    let held = retains(&buffer);
    rig.observer.drop_frame(1);
    assert_eq!(retains(&buffer), held - 1);
    assert_eq!(
        rig.observer.finished(1),
        Finished::Completed,
        "nothing to wait for"
    );
    // A handler that shows it was committed after all.
    buffer.complete();
    assert_eq!(
        rig.observer.finished(1),
        Finished::Missing(MissingReason::HandlerAfterLetGo)
    );
}

/// The records may be in use while they release it, and its handlers run in the release.
#[test]
fn the_release_of_a_buffer_never_committed_runs_its_handlers_and_is_no_fault() {
    let frames: [fn(&mut Observer); 2] = [
        |observer| observer.drop_frame(1),
        |observer| {
            observer.section_begin(SectionKind::Frame, 1, 1);
            observer.section_end(Present::Error);
        },
    ];
    for (end, held) in [(frames[0], false), (frames[1], false), (frames[1], true)] {
        let mut rig = rig();
        rig.observer.section_end(Present::NotApplicable);
        rig.observer.frame_begin(1, 1, 1);
        autoreleasepool(|_| drop(rig.queue.commandBuffer()));
        let pooled = rig.fake.ivars().last.take().unwrap();
        RAN_IN_RELEASE.set(0);
        let pooled = held.then_some(pooled);
        assert_eq!(RAN_IN_RELEASE.get(), 0, "the records hold it");
        end(&mut rig.observer);
        assert_eq!(RAN_IN_RELEASE.get(), if held { 0 } else { 2 });
        drop(pooled);
        assert_eq!(RAN_IN_RELEASE.get(), 2);
        assert_eq!(rig.counted(), (0, 0));
        assert_eq!(rig.observer.snapshot(1).uncommitted, 0);
        assert_eq!(rig.observer.finished(1), Finished::Completed);
    }
}

#[test]
fn a_nil_buffer_is_passed_on_and_not_recorded() {
    let mut rig = rig();
    assert!(rig.queue.commandBufferWithUnretainedReferences().is_none());
    assert_eq!(rig.observer.snapshot(1).created_total, 0);
    assert_eq!(rig.counted(), (0, 0));
}

#[test]
fn a_handler_on_another_thread_is_seen() {
    let mut rig = rig();
    let buffer = rig.committed();
    // Metal calls from its own threads; the fake is not Send, so it goes over by address.
    let address = Retained::as_ptr(&buffer) as usize;
    std::thread::spawn(move || {
        // SAFETY: the buffer lives until the join below; its handlers only touch atomics, and
        // nothing else uses it meanwhile.
        let buffer = unsafe { &*(address as *const FakeBuffer) };
        buffer.schedule();
        buffer.complete();
    })
    .join()
    .unwrap();
    assert_eq!(rig.observer.finished(1), Finished::Completed);
}

#[test]
fn a_panic_in_the_completed_handler_stays_in_it_and_never_finishes() {
    let mut rig = rig();
    let buffer = rig.committed();
    buffer.schedule();
    assert_eq!(rig.observer.missing(), None);
    buffer.run(&buffer.ivars().completed, PANICS);
    buffer.ivars().status.set(4);
    // Admission and close-out learn it at once.
    assert_eq!(rig.observer.missing(), Some(MissingReason::Handler));
    assert!(!rig.observer.resolved(1));
    assert_eq!(
        rig.observer.finished(1),
        Finished::Missing(MissingReason::Handler)
    );
}

#[test]
fn a_panic_in_the_scheduled_handler_leaves_the_completed_one() {
    let mut rig = rig();
    let buffer = rig.committed();
    buffer.run(&buffer.ivars().scheduled, PANICS);
    buffer.ivars().status.set(3);
    assert_eq!(rig.observer.missing(), None);
    assert_eq!(rig.observer.finished(1), Finished::Waiting);
    buffer.complete();
    assert_eq!(rig.observer.finished(1), Finished::Completed);
}

#[test]
fn a_buffer_made_without_records_is_counted_as_unseen() {
    let mut rig = rig();
    let records = RECORDS.with(|records| records.borrow_mut().take());
    assert!(rig.queue.commandBuffer().is_some());
    RECORDS.with(|slot| *slot.borrow_mut() = records);
    assert_eq!(rig.observer.missing(), Some(MissingReason::Unseen));
    assert_eq!(rig.counted(), (1, 0));
    assert_eq!(rig.observer.snapshot(1).created_total, 0);
}

#[test]
fn a_buffer_made_while_the_records_are_in_use_is_counted_as_unseen() {
    let mut rig = rig();
    with_records(|_| assert!(rig.queue.commandBuffer().is_some()));
    assert_eq!(rig.observer.snapshot(1).created_total, 0);
    assert_eq!(rig.counted(), (1, 0));
    rig.observer.section_end(Present::NotApplicable);
    assert_eq!(
        rig.observer.finished(1),
        Finished::Missing(MissingReason::Unseen)
    );
}

#[test]
fn the_runtime_forwards_other_selectors_to_the_real_queue_and_counts_them() {
    let mut rig = rig();
    let selector = objc2::sel!(w3dForwardedProbe:);
    let class = AnyObject::class((*rig.queue).as_ref());
    assert!(class.instance_method(selector).is_none());
    // `msg_send!` checks the selector in debug builds, so this is the plain runtime call.
    type Send = unsafe extern "C-unwind" fn(*const RawQueue, Sel, usize) -> usize;
    // SAFETY: objc_msgSend called with the signature of the method it ends up in (the fake's
    // `w3dForwardedProbe:`, which takes and returns a usize), on a live object.
    let answer = unsafe {
        let send: Send =
            std::mem::transmute(objc2::ffi::objc_msgSend as unsafe extern "C-unwind" fn());
        send(Retained::as_ptr(&rig.queue), selector, 41)
    };
    assert_eq!(answer, 42);
    assert_eq!(rig.observer.missing(), Some(MissingReason::Forwarded));
    assert_eq!(rig.counted(), (0, 1));
    rig.observer.section_end(Present::NotApplicable);
    assert_eq!(
        rig.observer.finished(1),
        Finished::Missing(MissingReason::Forwarded)
    );
}

/// What differs between OS versions is neither declared, defined nor claimed.
#[test]
fn the_class_claims_no_protocol_and_defines_only_its_selectors() {
    let rig = rig();
    let class = AnyObject::class((*rig.queue).as_ref());
    assert_eq!(class.name(), c"W3DObservedCommandQueue");
    assert!(class.adopted_protocols().is_empty());
    let defined = class.instance_methods();
    let mut names: Vec<_> = defined.iter().map(|m| m.name().name()).collect();
    names.retain(|name| !name.to_bytes().starts_with(b".")); // the runtime's own
    names.sort();
    let expected = [
        c"commandBuffer",
        c"commandBufferWithUnretainedReferences",
        c"dealloc",
        c"forwardingTargetForSelector:",
    ];
    assert_eq!(names, expected);
}

#[test]
fn the_statuses_are_metals() {
    let metal = [
        MTLCommandBufferStatus::NotEnqueued,
        MTLCommandBufferStatus::Enqueued,
        MTLCommandBufferStatus::Committed,
        MTLCommandBufferStatus::Scheduled,
        MTLCommandBufferStatus::Completed,
        MTLCommandBufferStatus::Error,
    ];
    use records::status::*;
    let ours = [
        NOT_ENQUEUED,
        ENQUEUED,
        COMMITTED,
        SCHEDULED,
        COMPLETED,
        ERROR,
    ];
    assert_eq!(metal.map(|status| status.0 as u64), ours);
}

#[test]
fn device_requests_are_checked_as_wgpu_would() {
    let allowed = wgpu::Limits::downlevel_defaults();
    let desc = |features, limits| wgpu::DeviceDescriptor {
        required_features: features,
        required_limits: limits,
        ..Default::default()
    };
    let none = wgpu::Features::empty();
    assert!(check(&desc(none, allowed.clone()), none, &allowed).is_ok());

    let feature = wgpu::Features::TIMESTAMP_QUERY;
    assert!(check(&desc(feature, allowed.clone()), none, &allowed).is_err());
    assert!(check(&desc(feature, allowed.clone()), feature, &allowed).is_ok());

    let experimental = wgpu::Features::all_experimental_mask();
    assert!(check(&desc(experimental, allowed.clone()), experimental, &allowed).is_err());

    let mut above = allowed.clone();
    above.max_texture_dimension_2d += 1;
    assert!(check(&desc(none, above), none, &allowed).is_err());
}

/// This host's own GPU, with no surface. Nothing here is evidence of scheduling on an iPhone.
mod metal {
    use super::*;

    struct Gpu {
        observer: Observer,
        device: wgpu::Device,
        queue: wgpu::Queue,
        target: wgpu::Buffer,
    }

    impl Drop for Gpu {
        fn drop(&mut self) {
            // Dropping a queue waits for the GPU and commits a buffer: in tests too, they are
            // never dropped.
            let device = self.device.clone();
            let queue = self.queue.clone();
            std::mem::forget((device, queue));
        }
    }

    /// None, and says so, if the host has no Metal device.
    fn gpu() -> Option<Gpu> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let request = instance.request_adapter(&Default::default());
        let Ok(adapter) = pollster::block_on(request) else {
            println!("SKIPPED: no Metal device on this host");
            return None;
        };
        let mut observer = Observer::new();
        observer.section_begin(SectionKind::Open, 1, 1);
        let desc = wgpu::DeviceDescriptor {
            required_limits: wgpu::Limits::downlevel_defaults(),
            ..Default::default()
        };
        let (device, queue, id) = open_observed(&adapter, &desc).unwrap();
        assert_eq!(id, DeviceId(1));
        let swept = observer.section_end(Present::NotApplicable);
        assert_eq!(swept.committed, 0, "device creation's writes stay open");
        let target = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 1 << 16,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Some(Gpu {
            observer,
            device,
            queue,
            target,
        })
    }

    impl Gpu {
        fn upload(&mut self, epoch: u64) -> Swept {
            self.observer.section_begin(SectionKind::Upload, epoch, 1);
            let mut encoder = self.device.create_command_encoder(&Default::default());
            encoder.clear_buffer(&self.target, 1 << 15, None);
            self.queue.write_buffer(&self.target, 0, &[1; 64]);
            self.queue.submit([encoder.finish()]);
            self.observer.section_end(Present::NotApplicable)
        }

        fn finished(&mut self) -> Finished {
            for _ in 0..500 {
                match self.observer.finished(1) {
                    Finished::Waiting => std::thread::sleep(std::time::Duration::from_millis(10)),
                    finished => return finished,
                }
            }
            panic!("Metal did not finish in five seconds");
        }
    }

    #[test]
    fn real_buffers_are_recorded_and_finish() {
        let Some(mut gpu) = gpu() else { return };
        let swept = gpu.upload(1);
        // The device's staged writes, the commands, and wgpu's own signal buffer if any.
        assert!(swept.committed >= 2, "{swept:?}");
        assert_eq!(swept.presents_seen, 0);
        assert_eq!(gpu.finished(), Finished::Completed);
        assert_eq!(gpu.observer.missing(), None);
        let snapshot = gpu.observer.snapshot(1);
        assert_eq!((snapshot.uncommitted, snapshot.complete), (0, true));
        assert_eq!((snapshot.unseen, snapshot.forwarded), (0, 0));
        assert_eq!(snapshot.device, Some(DeviceId(1)));
        println!("real upload: {swept:?}, {snapshot:?}");
    }

    #[test]
    fn a_real_frame_is_timed_on_the_gpu() {
        let Some(mut gpu) = gpu() else { return };
        gpu.observer.frame_begin(1, 1, 1);
        gpu.observer.section_begin(SectionKind::Frame, 1, 1);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&gpu.target, 0, None);
        gpu.queue.submit([encoder.finish()]);
        // Without a surface there is no present buffer, which taints the records; the frame is
        // timed all the same.
        let swept = gpu.observer.section_end(Present::Ok);
        assert!(swept.committed >= 1, "{swept:?}");
        let ns = (0..500)
            .find_map(|_| {
                // Settles the records, which time the frames that finished.
                gpu.observer.diagnostics();
                let ns = gpu.observer.frame_gpu_ns();
                if ns.is_none() {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                ns
            })
            .expect("Metal did not finish in five seconds");
        assert!(ns > 0);
        assert_eq!(gpu.observer.diagnostics().listed, 0);
        assert_eq!(gpu.observer.frame_gpu_ns(), None, "once");
        println!("real frame on the GPU: {ns} ns");
    }

    #[test]
    fn a_real_buffer_made_on_another_thread_is_missing() {
        let Some(mut gpu) = gpu() else { return };
        gpu.upload(1);
        assert_eq!(gpu.finished(), Finished::Completed);
        let (device, target) = (&gpu.device, &gpu.target);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut encoder = device.create_command_encoder(&Default::default());
                encoder.clear_buffer(target, 0, None);
                encoder.finish();
            });
        });
        assert_eq!(gpu.finished(), Finished::Missing(MissingReason::Unseen));
        assert_eq!(gpu.observer.missing(), Some(MissingReason::Unseen));
        assert!(!gpu.observer.snapshot(1).complete);
    }
}

#[test]
fn the_completed_handler_reads_the_gpu_times_only_of_a_completed_buffer_that_has_them() {
    let buffer = FakeBuffer::new();
    // SAFETY: the fake answers every selector that the handlers send, with the protocol's types.
    let native = unsafe { &*Retained::as_ptr(&buffer).cast::<Buffer>() };
    let completed_with = |status: usize, timed: bool| {
        let outcome = Outcome::new(&Arc::default());
        buffer.ivars().status.set(status);
        buffer.ivars().timed.set(timed);
        completed(&outcome, native);
        assert!(outcome.completed_ran().is_some());
        outcome.gpu_ns()
    };
    buffer.ivars().gpu.set((10.0, 10.0025));
    assert_eq!(completed_with(4, true), Some(2_500_000));
    // Not of an errored buffer, nor of one that does not answer.
    assert_eq!(completed_with(5, true), None);
    assert_eq!(completed_with(4, false), None);
    // Nor when Metal reports 0, as it may on the simulator.
    buffer.ivars().gpu.set((0.0, 0.0));
    assert_eq!(completed_with(4, true), None);
}
