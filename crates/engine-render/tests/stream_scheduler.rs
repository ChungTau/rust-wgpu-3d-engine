//! End-to-end scheduler tests with exact-read instrumented, blocking, and faulty sources.

use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use engine_render::streaming::{
    Budget, Consumer, Cost, DrainReport, Event, FileSource, Key, MemorySource, Pack, PackError,
    PackLimits, PackWriter, PageLease, PageSpec, Priority, RequestId, ResourceKey, Source,
    SourceId, SourceStatus, StreamError, StreamHub, StreamLimits, TargetStamp,
};

const TIMEOUT: Duration = Duration::from_secs(5);

fn limits() -> PackLimits {
    PackLimits {
        max_entries: 32,
        max_dependencies: 16,
        max_directory_bytes: 3000,
        max_page_bytes: 1024,
        max_decoded_bytes: 32768,
        max_dependency_depth: 8,
    }
}

fn stream_limits() -> StreamLimits {
    StreamLimits {
        max_page_bytes: 1024,
        max_root_bytes: 128,
        cache_low_water_bytes: 0,
        ..StreamLimits::default()
    }
}

fn budget() -> Budget {
    Budget::new(Cost {
        cpu: 1 << 20,
        gpu: 1024,
        staging: 1024,
        slots: 64,
    })
}

fn id(namespace: u64) -> SourceId {
    SourceId {
        namespace,
        version: 1,
    }
}

fn key(part: u32) -> Key {
    Key {
        asset: 1,
        revision: 1,
        variant: 0,
        kind: 1,
        part,
    }
}

fn resource(source: SourceId, part: u32) -> ResourceKey {
    ResourceKey {
        source,
        key: key(part),
    }
}

fn target(epoch: u64) -> TargetStamp {
    TargetStamp {
        scene_id: 21,
        slot: 2,
        generation: 7,
        logical_revision: 18,
        device_generation: 4,
        request_epoch: epoch,
    }
}

struct Fixture {
    file: PathBuf,
    bytes: Arc<[u8]>,
    offsets: Vec<u64>,
}

impl Fixture {
    fn new(payloads: &[Vec<u8>]) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let file = std::env::temp_dir().join(format!(
            "w3d-scheduler-test-{}-{}.pack",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let dependency = [key(1)];
        let specs: Vec<_> = payloads
            .iter()
            .enumerate()
            .map(|(part, bytes)| {
                let mut spec = PageSpec::whole(key(part as u32), bytes.len() as u64);
                if part != 0 {
                    spec.parent = Some(key(0));
                }
                if part > 1 {
                    spec.dependencies = &dependency;
                }
                [spec]
            })
            .collect();
        let mut writer = PackWriter::new(limits());
        for (bytes, pages) in payloads.iter().zip(&specs) {
            writer.push_blob(bytes, pages).unwrap();
        }
        writer.finish(&file).unwrap();
        let bytes: Arc<[u8]> = std::fs::read(&file).unwrap().into();
        let pack = Pack::open(Arc::new(MemorySource::new(id(1), bytes.clone())), limits()).unwrap();
        let offsets = pack.entries().iter().map(|entry| entry.offset).collect();
        Self {
            file,
            bytes,
            offsets,
        }
    }

    fn basic(count: usize) -> Self {
        let payloads: Vec<_> = (0..count).map(|part| vec![part as u8; 24]).collect();
        Self::new(&payloads)
    }

    fn memory(&self, id: SourceId) -> Arc<dyn Source> {
        Arc::new(MemorySource::new(id, self.bytes.clone()))
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.file);
    }
}

struct Probe {
    backing: MemorySource,
    attempts: mpsc::Sender<(u64, usize)>,
    gate: Option<(u64, Mutex<mpsc::Receiver<()>>)>,
    fail_offset: Option<u64>,
    failures: AtomicUsize,
    panic_offset: Option<u64>,
}

impl Probe {
    fn new(fixture: &Fixture, id: SourceId) -> (Self, mpsc::Receiver<(u64, usize)>) {
        let (sender, receiver) = mpsc::channel();
        (
            Self {
                backing: MemorySource::new(id, fixture.bytes.clone()),
                attempts: sender,
                gate: None,
                fail_offset: None,
                failures: AtomicUsize::new(0),
                panic_offset: None,
            },
            receiver,
        )
    }

    fn pause(&mut self, offset: u64) -> mpsc::Sender<()> {
        let (sender, receiver) = mpsc::channel();
        self.gate = Some((offset, Mutex::new(receiver)));
        sender
    }
}

impl Source for Probe {
    fn id(&self) -> SourceId {
        self.backing.id()
    }
    fn len(&self) -> u64 {
        self.backing.len()
    }
    fn external_bytes(&self) -> u64 {
        self.backing.external_bytes()
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        let _ = self.attempts.send((offset, dst.len()));
        if let Some((at, release)) = &self.gate {
            if offset == *at {
                release.lock().unwrap().recv_timeout(TIMEOUT).unwrap();
            }
        }
        assert_ne!(self.panic_offset, Some(offset), "intentional source panic");
        if self.fail_offset == Some(offset)
            && self
                .failures
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |remaining| {
                    remaining.checked_sub(1)
                })
                .is_ok()
        {
            if let Some(first) = dst.first_mut() {
                *first = 255;
            }
            return Err(io::ErrorKind::Interrupted.into());
        }
        self.backing.read_exact_at(offset, dst)
    }
}

fn listen(hub: &StreamHub) -> (Consumer, mpsc::Receiver<()>) {
    let (sender, receiver) = mpsc::channel();
    let consumer = hub
        .subscribe(Arc::new(move || {
            let _ = sender.send(());
        }))
        .unwrap();
    (consumer, receiver)
}

fn await_wake(receiver: &mpsc::Receiver<()>) {
    receiver.recv_timeout(TIMEOUT).unwrap();
}

fn until(mut predicate: impl FnMut() -> bool) {
    let deadline = Instant::now() + TIMEOUT;
    while !predicate() {
        assert!(Instant::now() < deadline, "streaming condition timed out");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn event(consumer: &Consumer) -> Event {
    let mut next = None;
    until(|| {
        consumer.drain(1, u64::MAX, |event| next = Some(event));
        next.is_some()
    });
    next.unwrap()
}

fn opened(consumer: &Consumer, id: SourceId) {
    assert!(matches!(event(consumer), Event::Open { source, result: Ok(()) } if source == id));
}

fn page(
    consumer: &Consumer,
    expected: RequestId,
    stamp: TargetStamp,
    key: ResourceKey,
) -> PageLease {
    match event(consumer) {
        Event::Page {
            request,
            target,
            key: read_key,
            result,
        } => {
            assert_eq!((request, target, read_key), (expected, stamp, key));
            result.unwrap()
        }
        event => panic!("expected page, got {event:?}"),
    }
}

#[test]
fn opens_notify_existing_consumers_and_late_joiners_query_the_index() {
    let fixture = Fixture::basic(3);
    let hub = StreamHub::new(budget(), stream_limits()).unwrap();
    let (left, lw) = listen(&hub);
    let (right, rw) = listen(&hub);
    let source_id = id(1);
    let source = fixture.memory(source_id);
    assert_eq!(hub.open(source.clone(), limits()).unwrap(), source_id);
    assert_eq!(hub.open(source, limits()).unwrap(), source_id);
    assert!(matches!(
        hub.open(fixture.memory(source_id), limits()),
        Err(StreamError::SourceConflict(rejected)) if rejected == source_id
    ));
    await_wake(&lw);
    await_wake(&rw);
    opened(&left, source_id);
    opened(&right, source_id);
    let (late, late_wake) = listen(&hub);
    assert!(matches!(
        late.source_status(source_id),
        Some(SourceStatus::Ready)
    ));
    assert_eq!(
        late.parent(resource(source_id, 1)),
        Some(resource(source_id, 0))
    );
    assert_eq!(
        late.dependency(resource(source_id, 2), 0),
        Some(resource(source_id, 1))
    );
    assert_eq!(late.dependency(resource(source_id, 1), 1), None);
    assert_eq!(late.entry(resource(source_id, 1)).unwrap().stored, 24);
    assert!(late_wake.try_recv().is_err());
    let stats = hub.stats();
    assert_eq!(stats.external_source_bytes, fixture.bytes.len() as u64);
    assert_eq!(stats.successful_reads, 2);
    assert_eq!(stats.read_bytes, 64 + 3 * 80 + 4);
    assert_eq!(stats.deliveries, 0);
}

#[test]
fn file_and_memory_sources_with_equal_local_keys_do_not_alias() {
    let first = Fixture::basic(2);
    let second = Fixture::new(&[vec![9; 24], vec![99; 24]]);
    let hub = StreamHub::new(budget(), stream_limits()).unwrap();
    let (consumer, _) = listen(&hub);
    let source_id = id(1);
    let other_id = id(2);
    hub.open(
        Arc::new(FileSource::open(source_id, &first.file).unwrap()),
        limits(),
    )
    .unwrap();
    opened(&consumer, source_id);
    hub.open(second.memory(other_id), limits()).unwrap();
    opened(&consumer, other_id);
    for (id, value) in [(source_id, 1), (other_id, 99)] {
        let key = resource(id, 1);
        let request = consumer.request(key, target(1), Priority::ROOT).unwrap();
        assert_eq!(
            page(&consumer, request, target(1), key).bytes(),
            &[value; 24]
        );
    }
    assert_eq!(hub.stats().successful_reads, 6);
    assert_eq!(hub.stats().last_read.unwrap().source, other_id);
}

#[test]
fn cancellation_during_read_keeps_only_current_owners_and_shares_the_page() {
    let fixture = Fixture::basic(2);
    let (mut source, attempts) = Probe::new(&fixture, id(1));
    let release = source.pause(fixture.offsets[1]);
    let hub = StreamHub::new(budget(), stream_limits()).unwrap();
    let (left, lw) = listen(&hub);
    let (right, rw) = listen(&hub);
    let (cancelled, cw) = listen(&hub);
    hub.open(Arc::new(source), limits()).unwrap();
    for (consumer, wake) in [(&left, &lw), (&right, &rw), (&cancelled, &cw)] {
        await_wake(wake);
        opened(consumer, id(1));
    }
    let _ = attempts.recv_timeout(TIMEOUT).unwrap();
    let _ = attempts.recv_timeout(TIMEOUT).unwrap();
    let key = resource(id(1), 1);
    let old = left.request(key, target(1), Priority::DETAIL).unwrap();
    assert_eq!(
        attempts.recv_timeout(TIMEOUT).unwrap(),
        (fixture.offsets[1], 24)
    );
    let others = right.request(key, target(8), Priority::DETAIL).unwrap();
    let orphan = cancelled
        .request(key, target(4), Priority::PREFETCH)
        .unwrap();
    assert!(left.cancel(old));
    assert!(cancelled.cancel(orphan));
    assert!(!right.cancel(old));
    let new = left.request(key, target(2), Priority::ROOT).unwrap();
    assert_ne!(new, old);
    assert_eq!(
        left.request(key, target(2), Priority::PREFETCH).unwrap(),
        new
    );
    release.send(()).unwrap();
    await_wake(&lw);
    await_wake(&rw);
    let left_page = page(&left, new, target(2), key);
    let right_page = page(&right, others, target(8), key);
    assert_eq!(left_page.bytes().as_ptr(), right_page.bytes().as_ptr());
    assert_eq!(hub.stats().read_bytes, 64 + 2 * 80 + 24);
    assert!(attempts.try_recv().is_err());
    assert!(cw.try_recv().is_err());
    assert!(!left.cancel(old));
}

#[test]
fn byte_limited_drains_leave_fifo_untouched_and_wake_only_on_empty_transition() {
    let fixture = Fixture::basic(3);
    let hub = StreamHub::new(budget(), stream_limits()).unwrap();
    let (consumer, wake) = listen(&hub);
    hub.open(fixture.memory(id(1)), limits()).unwrap();
    await_wake(&wake);
    opened(&consumer, id(1));
    for part in 0..2 {
        consumer
            .request(resource(id(1), part), target(1), Priority::ROOT)
            .unwrap();
    }
    await_wake(&wake);
    until(|| hub.stats().jobs == 0);
    assert_eq!(
        consumer.drain(5, 23, |_| panic!("oversize delivery")),
        DrainReport {
            count: 0,
            bytes: 0,
            next_required: Some(24),
            more: true
        },
    );
    assert!(wake.try_recv().is_err());
    let report = consumer.drain(5, 25, |_| {});
    assert_eq!(
        report,
        DrainReport {
            count: 1,
            bytes: 24,
            next_required: Some(24),
            more: true
        }
    );
    assert_eq!(consumer.drain(1, 24, |_| {}).bytes, 24);
    consumer
        .request(resource(id(1), 2), target(1), Priority::ROOT)
        .unwrap();
    await_wake(&wake);
    assert_eq!(consumer.drain(1, 24, |_| {}).count, 1);
}

#[test]
fn root_headroom_survives_a_consumer_with_no_delivery_budget() {
    let fixture = Fixture::new(&[vec![0; 24], vec![1; 24], vec![3; 129]]);
    let mut limits_override = stream_limits();
    limits_override.max_deliveries = 2;
    limits_override.max_deliveries_per_consumer = 1;
    let ledger = budget();
    let hub = StreamHub::new(ledger.clone(), limits_override).unwrap();
    let (slow, slow_wake) = listen(&hub);
    let (fast, fast_wake) = listen(&hub);
    hub.open(fixture.memory(id(1)), limits()).unwrap();
    await_wake(&slow_wake);
    await_wake(&fast_wake);
    opened(&slow, id(1));
    opened(&fast, id(1));
    assert!(matches!(
        fast.request(resource(id(1), 2), target(1), Priority::ROOT),
        Err(StreamError::TooLarge)
    ));
    let detail = resource(id(1), 0);
    slow.request(detail, target(1), Priority::DETAIL).unwrap();
    await_wake(&slow_wake);
    let key = resource(id(1), 1);
    let request = fast.request(key, target(2), Priority::ROOT).unwrap();
    await_wake(&fast_wake);
    assert_eq!(ledger.used().slots, 2);
    assert_eq!(page(&fast, request, target(2), key).bytes(), &[1; 24]);
    assert_eq!(ledger.used().slots, 1);
    assert!(matches!(event(&slow), Event::Page { result: Ok(_), .. }));
    assert_eq!(ledger.used().slots, 0);
}

#[test]
fn eighth_dispatch_serves_oldest_feasible_work_amid_urgent_roots() {
    let fixture = Fixture::basic(12);
    let (mut source, attempts) = Probe::new(&fixture, id(1));
    let release = source.pause(fixture.offsets[0]);
    let hub = StreamHub::new(
        budget(),
        StreamLimits {
            max_deliveries_per_consumer: 16,
            ..stream_limits()
        },
    )
    .unwrap();
    let (consumer, _) = listen(&hub);
    hub.open(Arc::new(source), limits()).unwrap();
    opened(&consumer, id(1));
    let _ = attempts.recv_timeout(TIMEOUT).unwrap();
    let _ = attempts.recv_timeout(TIMEOUT).unwrap();
    consumer
        .request(resource(id(1), 0), target(0), Priority::ROOT)
        .unwrap();
    assert_eq!(
        attempts.recv_timeout(TIMEOUT).unwrap().0,
        fixture.offsets[0]
    );
    consumer
        .request(resource(id(1), 1), target(0), Priority::PREFETCH)
        .unwrap();
    for part in 2..12 {
        consumer
            .request(resource(id(1), part), target(0), Priority::ROOT)
            .unwrap();
    }
    release.send(()).unwrap();
    let order: Vec<_> = (0..11)
        .map(|_| attempts.recv_timeout(TIMEOUT).unwrap().0)
        .collect();
    assert_eq!(&order[..6], &fixture.offsets[2..8]);
    assert_eq!(order[6], fixture.offsets[1]);
    assert_eq!(&order[7..], &fixture.offsets[8..12]);
}

#[test]
fn another_consumers_capacity_release_wakes_after_the_refusal_arm_race() {
    let fixture = Fixture::basic(4);
    let (mut source, attempts) = Probe::new(&fixture, id(1));
    let release = source.pause(fixture.offsets[0]);
    let hub = StreamHub::new(
        budget(),
        StreamLimits {
            max_jobs: 3,
            max_subscriptions: 3,
            ..stream_limits()
        },
    )
    .unwrap();
    let (slow, slow_wake) = listen(&hub);
    hub.open(Arc::new(source), limits()).unwrap();
    await_wake(&slow_wake);
    opened(&slow, id(1));
    let (retry, wake) = listen(&hub);
    let _ = attempts.recv_timeout(TIMEOUT).unwrap();
    let _ = attempts.recv_timeout(TIMEOUT).unwrap();
    let reading = slow
        .request(resource(id(1), 0), target(0), Priority::ROOT)
        .unwrap();
    let _ = attempts.recv_timeout(TIMEOUT).unwrap();
    let pending = slow
        .request(resource(id(1), 1), target(0), Priority::PREFETCH)
        .unwrap();
    let snapshot = retry.capacity_epoch();
    let key = resource(id(1), 2);
    assert!(matches!(
        retry.request(key, target(1), Priority::DETAIL),
        Err(StreamError::Backpressure)
    ));
    let essential = slow
        .request(resource(id(1), 3), target(0), Priority::ROOT)
        .unwrap();
    assert!(slow.cancel(pending));
    assert!(slow.cancel(essential));
    retry.wake_on_capacity_change(snapshot).unwrap();
    // Wake is mediated by the blocked worker. Releases racing registration
    // must still be noticed when it finishes the current read.
    release.send(()).unwrap();
    await_wake(&wake);
    let request = retry.request(key, target(1), Priority::DETAIL).unwrap();
    assert_ne!(request, reading);
    await_wake(&wake);
    assert_eq!(page(&retry, request, target(1), key).bytes(), &[2; 24]);
    assert!(wake.try_recv().is_err());
}

#[test]
fn a_dual_ledger_wait_rechecks_both_limits_and_wakes_only_once() {
    let global = budget();
    let device = budget();
    let hub = StreamHub::new(global.clone(), stream_limits()).unwrap();
    let (consumer, wake) = listen(&hub);
    let gpu = Cost {
        gpu: global.cap().gpu,
        ..Cost::default()
    };
    let device_blocker = device.reserve(gpu).unwrap();
    let global_blocker = global.reserve(gpu).unwrap();
    consumer
        .wake_on_budget_available(gpu, &device, gpu)
        .unwrap();
    drop(device_blocker);
    assert!(wake.recv_timeout(Duration::from_millis(30)).is_err());
    drop(global_blocker);
    await_wake(&wake);
    drop(global.reserve(gpu).unwrap());
    assert!(wake.recv_timeout(Duration::from_millis(30)).is_err());
    let holds = device.reserve(gpu).unwrap();
    drop(holds);
    consumer
        .wake_on_budget_available(gpu, &device, gpu)
        .unwrap();
    await_wake(&wake);
}

#[test]
fn lru_respects_pins_real_use_and_key_identity() {
    let fixture = Fixture::basic(3);
    let ledger = budget();
    let hub = StreamHub::new(ledger.clone(), stream_limits()).unwrap();
    let (consumer, _) = listen(&hub);
    hub.open(fixture.memory(id(1)), limits()).unwrap();
    opened(&consumer, id(1));
    let fixed = ledger.used().cpu;
    let mut pinned = Vec::new();
    for part in 0..3 {
        let key = resource(id(1), part);
        let request = consumer.request(key, target(1), Priority::ROOT).unwrap();
        pinned.push(page(&consumer, request, target(1), key));
    }
    assert_eq!(hub.trim(0), 0);
    assert_eq!(hub.stats().cached_bytes, 72);
    pinned[0].mark_used();
    pinned.clear();
    assert_eq!(hub.trim(48), 24);
    let observed = hub.stats().successful_reads;
    for part in [0, 2, 1] {
        let key = resource(id(1), part);
        let request = consumer.request(key, target(2), Priority::ROOT).unwrap();
        assert_eq!(
            page(&consumer, request, target(2), key).bytes(),
            &[part as u8; 24]
        );
        assert_eq!(
            hub.stats().successful_reads,
            observed + u64::from(part == 1)
        );
    }
    assert_eq!(hub.trim(0), 72);
    assert_eq!(ledger.used().cpu, fixed);
}

#[test]
fn dropping_a_last_pin_reclaims_cpu_pressure_without_a_host_retry() {
    let fixture = Fixture::basic(2);
    let ledger = budget();
    let hub = StreamHub::new(ledger.clone(), stream_limits()).unwrap();
    let (consumer, wake) = listen(&hub);
    hub.open(fixture.memory(id(1)), limits()).unwrap();
    await_wake(&wake);
    opened(&consumer, id(1));
    let first = resource(id(1), 0);
    let request = consumer.request(first, target(1), Priority::ROOT).unwrap();
    await_wake(&wake);
    let pin = page(&consumer, request, target(1), first);
    let hold = ledger
        .reserve(Cost {
            cpu: ledger.cap().cpu - ledger.used().cpu,
            ..Cost::default()
        })
        .unwrap();
    let other = resource(id(1), 1);
    let request = consumer.request(other, target(1), Priority::ROOT).unwrap();
    assert_eq!(hub.trim(0), 0);
    drop(pin);
    await_wake(&wake);
    assert_eq!(page(&consumer, request, target(1), other).bytes(), &[1; 24]);
    assert_eq!(hub.stats().cached_pages, 1);
    assert_eq!(ledger.used().cpu, ledger.cap().cpu);
    drop(hold);
}

#[test]
fn retry_is_bounded_and_telemetry_distinguishes_unknown_failed_reads() {
    let fixture = Fixture::basic(2);
    let (mut source, attempts) = Probe::new(&fixture, id(1));
    source.fail_offset = Some(fixture.offsets[1]);
    source.failures.store(9, Ordering::Relaxed);
    let hub = StreamHub::new(budget(), stream_limits()).unwrap();
    let (consumer, _) = listen(&hub);
    hub.open(Arc::new(source), limits()).unwrap();
    opened(&consumer, id(1));
    let _ = attempts.recv_timeout(TIMEOUT).unwrap();
    let _ = attempts.recv_timeout(TIMEOUT).unwrap();
    let key = resource(id(1), 1);
    let request = consumer.request(key, target(1), Priority::ROOT).unwrap();
    let outcome = event(&consumer);
    assert!(
        matches!(outcome, Event::Page { request: id, result: Err(StreamError::Pack(error)), .. }
        if id == request && matches!(&*error, PackError::Io(io) if io.kind() == io::ErrorKind::Interrupted))
    );
    assert_eq!(
        attempts.try_iter().collect::<Vec<_>>(),
        vec![(fixture.offsets[1], 24); 3]
    );
    let stats = hub.stats();
    assert_eq!(stats.unknown_reads, 3);
    assert_eq!(stats.successful_reads, 2);
    assert_eq!(stats.cached_bytes, 0);
}

#[test]
fn bad_checksum_and_source_panics_never_publish_and_are_quarantined() {
    let fixture = Fixture::basic(3);
    let mut damaged = fixture.bytes.to_vec();
    damaged[fixture.offsets[1] as usize] ^= 0xff;
    let (mut source, _) = Probe::new(&fixture, id(1));
    source.backing = MemorySource::new(id(1), damaged.into());
    source.panic_offset = Some(fixture.offsets[2]);
    let hub = StreamHub::new(budget(), stream_limits()).unwrap();
    let (consumer, _) = listen(&hub);
    hub.open(Arc::new(source), limits()).unwrap();
    opened(&consumer, id(1));
    for epoch in 0..2 {
        let _ = consumer
            .request(resource(id(1), 1), target(epoch), Priority::DETAIL)
            .unwrap();
        assert!(
            matches!(event(&consumer), Event::Page { result: Err(StreamError::Pack(error)), .. }
            if matches!(&*error, PackError::PayloadChecksum(key) if key.part == 1))
        );
        let _ = consumer
            .request(resource(id(1), 2), target(epoch), Priority::DETAIL)
            .unwrap();
        assert!(matches!(
            event(&consumer),
            Event::Page {
                result: Err(StreamError::SourcePanicked),
                ..
            }
        ));
    }
    assert_eq!(hub.stats().successful_reads, 3);
    assert_eq!(hub.stats().unknown_reads, 1);
    let key = resource(id(1), 0);
    let request = consumer.request(key, target(1), Priority::ROOT).unwrap();
    assert_eq!(page(&consumer, request, target(1), key).bytes(), &[0; 24]);
}

#[test]
fn owner_drop_revokes_deliveries_without_joining_a_blocked_source() {
    let fixture = Fixture::basic(3);
    let (mut source, attempts) = Probe::new(&fixture, id(1));
    let release = source.pause(fixture.offsets[2]);
    let ledger = budget();
    let hub = StreamHub::new(ledger.clone(), stream_limits()).unwrap();
    let (consumer, wake) = listen(&hub);
    hub.open(Arc::new(source), limits()).unwrap();
    await_wake(&wake);
    opened(&consumer, id(1));
    let _ = attempts.recv_timeout(TIMEOUT).unwrap();
    let _ = attempts.recv_timeout(TIMEOUT).unwrap();
    let key = resource(id(1), 0);
    let request = consumer.request(key, target(1), Priority::ROOT).unwrap();
    await_wake(&wake);
    let pin = page(&consumer, request, target(1), key);
    consumer
        .request(resource(id(1), 1), target(1), Priority::DETAIL)
        .unwrap();
    await_wake(&wake);
    let _ = attempts.recv_timeout(TIMEOUT).unwrap();
    let _ = attempts.recv_timeout(TIMEOUT).unwrap();
    consumer
        .request(resource(id(1), 2), target(1), Priority::DETAIL)
        .unwrap();
    assert_eq!(
        attempts.recv_timeout(TIMEOUT).unwrap().0,
        fixture.offsets[2]
    );
    drop(hub);
    assert_eq!(ledger.used().slots, 1);
    assert!(matches!(
        consumer.request(key, target(2), Priority::ROOT),
        Err(StreamError::Closed)
    ));
    assert_eq!(
        consumer
            .drain(100, u64::MAX, |_| panic!("late delivery"))
            .count,
        0
    );
    release.send(()).unwrap();
    until(|| ledger.used().slots == 0);
    assert_eq!(pin.bytes(), &[0; 24]);
    drop(pin);
    drop(consumer);
    until(|| ledger.used() == Cost::default());
    assert!(wake.try_recv().is_err());
}

#[test]
fn a_retried_open_preserves_readiness_order_and_one_edge_wake() {
    let fixture = Fixture::basic(2);
    let hub = StreamHub::new(budget(), stream_limits()).unwrap();
    let (consumer, wake) = listen(&hub);
    hub.open(fixture.memory(id(1)), limits()).unwrap();
    await_wake(&wake);
    opened(&consumer, id(1));

    let (mut second, attempts) = Probe::new(&fixture, id(2));
    let release = second.pause(0);
    second.fail_offset = Some(0);
    second.failures.store(1, Ordering::Relaxed);
    hub.open(Arc::new(second), limits()).unwrap();
    assert_eq!(attempts.recv_timeout(TIMEOUT).unwrap(), (0, 64));
    let key = resource(id(1), 1);
    let request = consumer.request(key, target(1), Priority::ROOT).unwrap();
    release.send(()).unwrap();
    assert_eq!(attempts.recv_timeout(TIMEOUT).unwrap(), (0, 64));
    // A suspended worker can wake after the backoff deadline and start the
    // retry immediately. Assert readiness order in either order of execution.
    let page_ready_before_open = hub.stats().jobs == 0;
    release.send(()).unwrap();
    await_wake(&wake);
    until(|| {
        hub.stats().jobs == 0 && matches!(hub.source_status(id(2)), Some(SourceStatus::Ready))
    });
    assert!(wake.try_recv().is_err());
    if !page_ready_before_open {
        opened(&consumer, id(2));
    }
    assert_eq!(page(&consumer, request, target(1), key).bytes(), &[1; 24]);
    if page_ready_before_open {
        opened(&consumer, id(2));
    }
}

#[test]
fn a_source_cannot_be_forgotten_while_opening_reading_or_pinned() {
    let fixture = Fixture::basic(2);
    let (mut source, attempts) = Probe::new(&fixture, id(1));
    let release = source.pause(fixture.offsets[0]);
    let ledger = budget();
    let hub = StreamHub::new(
        ledger.clone(),
        StreamLimits {
            max_sources: 1,
            max_cached_pages: 0,
            ..stream_limits()
        },
    )
    .unwrap();
    let base = ledger.used().cpu;
    let (consumer, _) = listen(&hub);
    hub.open(Arc::new(source), limits()).unwrap();
    assert!(matches!(
        hub.forget_source(id(1)),
        Err(StreamError::Backpressure)
    ));
    opened(&consumer, id(1));
    let _ = attempts.recv_timeout(TIMEOUT).unwrap();
    let _ = attempts.recv_timeout(TIMEOUT).unwrap();
    let key = resource(id(1), 0);
    let abandoned = consumer.request(key, target(1), Priority::ROOT).unwrap();
    assert_eq!(
        attempts.recv_timeout(TIMEOUT).unwrap().0,
        fixture.offsets[0]
    );
    assert!(consumer.cancel(abandoned));
    assert!(matches!(
        hub.forget_source(id(1)),
        Err(StreamError::Backpressure)
    ));
    let request = consumer.request(key, target(2), Priority::ROOT).unwrap();
    release.send(()).unwrap();
    let pin = page(&consumer, request, target(2), key);
    assert_eq!(hub.stats().cached_pages, 0);
    assert!(matches!(
        hub.forget_source(id(1)),
        Err(StreamError::Backpressure)
    ));
    let latest = SourceId {
        version: 2,
        ..id(1)
    };
    assert!(matches!(
        hub.open(fixture.memory(latest), limits()),
        Err(StreamError::Backpressure)
    ));
    drop(pin);
    assert!(hub.forget_source(id(1)).unwrap());
    assert!(!hub.forget_source(id(1)).unwrap());
    assert_eq!(ledger.used().cpu, base);
    assert!(hub.source_status(id(1)).is_none());
    assert_eq!(hub.stats().external_source_bytes, 0);
    hub.open(fixture.memory(latest), limits()).unwrap();
    opened(&consumer, latest);
    assert!(
        matches!(consumer.request(key, target(3), Priority::ROOT), Err(StreamError::SourceNotReady(source))
        if source == id(1))
    );
}

#[test]
fn every_global_single_slot_cap_is_root_only() {
    let fixture = Fixture::basic(2);
    for selected in 0..4 {
        let ledger = Budget::new(Cost {
            slots: if selected == 3 { 1 } else { 64 },
            ..budget().cap()
        });
        let mut config = stream_limits();
        match selected {
            0 => config.max_deliveries = 1,
            1 => config.max_subscriptions = 1,
            2 => config.max_jobs = 1,
            _ => {}
        }
        let hub = StreamHub::new(ledger.clone(), config).unwrap();
        let (consumer, wake) = listen(&hub);
        hub.open(fixture.memory(id(1)), limits()).unwrap();
        await_wake(&wake);
        opened(&consumer, id(1));
        let before = hub.stats();
        let key = resource(id(1), 1);
        for priority in [
            Priority::VISIBLE_MISSING,
            Priority::DETAIL,
            Priority::PREFETCH,
        ] {
            assert!(
                matches!(
                    consumer.request(key, target(1), priority),
                    Err(StreamError::TooLarge)
                ),
                "single-slot configuration {selected} accepted {priority:?}"
            );
        }
        assert_eq!(hub.stats(), before);
        assert!(wake.try_recv().is_err());

        let request = consumer.request(key, target(1), Priority::ROOT).unwrap();
        assert_eq!(
            consumer.request(key, target(1), Priority::DETAIL).unwrap(),
            request
        );
        assert!(matches!(
            consumer.request(key, target(2), Priority::DETAIL),
            Err(StreamError::TooLarge)
        ));
        await_wake(&wake);
        assert_eq!(page(&consumer, request, target(1), key).bytes(), &[1; 24]);
        assert_eq!(hub.stats().successful_reads, before.successful_reads + 1);
        assert_eq!(ledger.used().slots, 0);
    }
}

#[test]
fn rejected_root_promotion_preserves_existing_detail_and_valid_promotion_keeps_id() {
    let fixture = Fixture::new(&[vec![1; 24], vec![2; 160], vec![3; 24]]);
    let (mut source, attempts) = Probe::new(&fixture, id(1));
    let gate = source.pause(fixture.offsets[0]);
    let hub = StreamHub::new(budget(), stream_limits()).unwrap();
    let (consumer, _) = listen(&hub);
    hub.open(Arc::new(source), limits()).unwrap();
    opened(&consumer, id(1));
    for _ in 0..2 {
        attempts.recv_timeout(TIMEOUT).unwrap();
    }
    let blocker = resource(id(1), 0);
    let large = resource(id(1), 1);
    let small = resource(id(1), 2);
    let blocking = consumer
        .request(blocker, target(0), Priority::ROOT)
        .unwrap();
    assert_eq!(
        attempts.recv_timeout(TIMEOUT).unwrap().0,
        fixture.offsets[0]
    );
    let detail = consumer
        .request(large, target(1), Priority::DETAIL)
        .unwrap();
    assert!(matches!(
        consumer.request(large, target(1), Priority::ROOT),
        Err(StreamError::TooLarge)
    ));
    assert_eq!(
        consumer
            .request(large, target(1), Priority::PREFETCH)
            .unwrap(),
        detail
    );
    let promoted = consumer
        .request(small, target(2), Priority::PREFETCH)
        .unwrap();
    assert_eq!(
        consumer.request(small, target(2), Priority::ROOT).unwrap(),
        promoted
    );
    gate.send(()).unwrap();
    assert_eq!(
        page(&consumer, blocking, target(0), blocker).bytes(),
        &[1; 24]
    );
    assert_eq!(
        page(&consumer, promoted, target(2), small).bytes(),
        &[3; 24]
    );
    assert_eq!(page(&consumer, detail, target(1), large).bytes(), &[2; 160]);
}
