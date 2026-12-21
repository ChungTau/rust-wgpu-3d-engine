#![cfg(test)]

use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;

use super::super::{Key, MemorySource, Pack, PackWriter, PageSpec, geometry::PAGE_PAYLOAD};
use super::state::PAGE_OVERHEAD;
use super::*;

const PAGE: usize = 33;
const PARTS: u32 = 18;
const TIMEOUT: Duration = Duration::from_secs(5);
const LIMITS: PackLimits = PackLimits {
    max_directory_bytes: 4096,
    max_entries: PARTS,
    max_dependencies: 0,
    max_page_bytes: PAGE as u64,
    max_decoded_bytes: PAGE as u64 * PARTS as u64,
    max_dependency_depth: 1,
};
const SOURCE: SourceId = SourceId {
    namespace: 5,
    version: 1,
};

fn key(part: u32) -> ResourceKey {
    ResourceKey {
        source: SOURCE,
        key: Key {
            asset: 42,
            revision: 1,
            variant: 0,
            kind: super::super::manifest::GEOMETRY_KIND,
            part,
        },
    }
}

fn pack_bytes(corrupt: Option<u32>) -> Arc<[u8]> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "w3d-read-ahead-{}-{}.pack",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let payloads: Vec<_> = (1..=PARTS).map(|part| [part as u8; PAGE]).collect();
    let mut writer = PackWriter::new(LIMITS);
    let specs: Vec<_> = (1..=PARTS)
        .map(|part| PageSpec {
            payload: PAGE_PAYLOAD,
            ..PageSpec::whole(key(part).key, PAGE as u64)
        })
        .collect();
    for (payload, spec) in payloads.iter().zip(&specs) {
        writer
            .push_blob(payload, std::slice::from_ref(spec))
            .unwrap();
    }
    writer.finish(&path).unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    if let Some(part) = corrupt {
        let pack = Pack::open(
            Arc::new(MemorySource::new(SOURCE, bytes.clone().into())),
            LIMITS,
        )
        .unwrap();
        let offset = pack.entry(key(part).key).unwrap().offset as usize;
        bytes[offset] ^= 1;
    }
    bytes.into()
}

struct LogSource {
    bytes: MemorySource,
    reads: Mutex<Vec<ReadRange>>,
    enabled: bool,
    fail_window: bool,
    gate: Option<(u64, mpsc::Sender<()>, Mutex<mpsc::Receiver<()>>)>,
}

impl Source for LogSource {
    fn id(&self) -> SourceId {
        self.bytes.id()
    }

    fn len(&self) -> u64 {
        self.bytes.len()
    }

    fn supports_read_ahead(&self) -> bool {
        self.enabled
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        lock(&self.reads).push(ReadRange {
            source: self.id(),
            offset,
            bytes: dst.len() as u64,
        });
        if let Some((start, entered, release)) = &self.gate
            && offset == *start
            && dst.len() > PAGE
        {
            entered.send(()).unwrap();
            lock(release).recv_timeout(TIMEOUT).unwrap();
        }
        if self.fail_window && offset > 64 && dst.len() > PAGE {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "wide range"));
        }
        self.bytes.read_exact_at(offset, dst)
    }
}

fn backing(corrupt: Option<u32>, enabled: bool, fail_window: bool) -> LogSource {
    LogSource {
        bytes: MemorySource::new(SOURCE, pack_bytes(corrupt)),
        reads: Mutex::default(),
        enabled,
        fail_window,
        gate: None,
    }
}

fn open(hub: &StreamHub, source: Arc<LogSource>) {
    hub.open(source, LIMITS).unwrap();
    until(|| matches!(hub.source_status(SOURCE), Some(SourceStatus::Ready)));
}

fn rig() -> (StreamHub, Budget) {
    let budget = Budget::new(Cost {
        cpu: 1 << 20,
        slots: 32,
        ..Cost::default()
    });
    let hub = StreamHub::new(
        budget.clone(),
        StreamLimits {
            max_cached_pages: 0,
            max_page_bytes: PAGE as u64,
            max_root_bytes: PAGE as u64,
            ..StreamLimits::default()
        },
    )
    .unwrap();
    (hub, budget)
}

fn until(mut check: impl FnMut() -> bool) {
    let start = Instant::now();
    loop {
        if check() {
            return;
        }
        assert!(start.elapsed() < TIMEOUT, "worker timed out");
        thread::yield_now();
    }
}

fn request(consumer: &Consumer, part: u32, last: u32) -> RequestId {
    consumer
        .request_geometry(
            key(part),
            TargetStamp {
                scene_id: 1,
                slot: 1,
                generation: 1,
                logical_revision: 1,
                device_generation: 1,
                request_epoch: u64::from(part),
            },
            Priority::VISIBLE_MISSING,
            Some(last),
        )
        .unwrap()
}

fn result(consumer: &Consumer, expected: RequestId) -> Result<PageLease, StreamError> {
    let mut outcome = None;
    until(|| {
        consumer.drain(1, PAGE as u64, |event| {
            if let Event::Page {
                request, result, ..
            } = event
            {
                assert_eq!(request, expected);
                outcome = Some(result);
            }
        });
        outcome.is_some()
    });
    outcome.unwrap()
}

fn check_page(consumer: &Consumer, part: u32, end: u32) {
    let lease = result(consumer, request(consumer, part, end)).unwrap();
    assert_eq!(lease.bytes(), &[part as u8; PAGE]);
}

#[test]
fn one_physical_window_serves_independent_consumers_and_preserves_page_crc() {
    let (hub, _) = rig();
    let source = Arc::new(backing(Some(3), true, false));
    open(&hub, source.clone());
    let first = hub.subscribe(Arc::new(|| ())).unwrap();
    let other = hub.subscribe(Arc::new(|| ())).unwrap();
    check_page(&first, 1, PARTS);
    check_page(&other, 2, 2);
    let error = result(&first, request(&first, 3, 3)).unwrap_err();
    assert!(matches!(error, StreamError::Pack(error)
        if matches!(&*error, PackError::PayloadChecksum(k) if *k == key(3).key)));
    check_page(&other, 4, 4);
    let reads = lock(&source.reads);
    assert_eq!(reads.len(), 4);
    assert_eq!(reads[2].bytes, 15 * 48 + PAGE as u64);
    assert_eq!(reads[3].bytes, PAGE as u64);
    assert_eq!(hub.stats().successful_reads, reads.len() as u64);
    let stats = hub.read_ahead_stats();
    assert_eq!(stats.window_pages, 2);
    assert_eq!(stats.checksum_failures, 1);
    assert_eq!(stats.window_waste_bytes, reads[2].bytes - 3 * PAGE as u64);
}

#[test]
fn default_custom_and_failed_windows_use_exact_ranges() {
    for enabled in [false, true] {
        let (hub, _) = rig();
        let source = Arc::new(backing(None, enabled, true));
        open(&hub, source.clone());
        let consumer = hub.subscribe(Arc::new(|| ())).unwrap();
        check_page(&consumer, 1, 2);
        check_page(&consumer, 2, 2);
        assert_eq!(hub.stats().successful_reads, 4);
        assert_eq!(hub.stats().unknown_reads, u64::from(enabled));
        assert_eq!(hub.read_ahead_stats().window_failures, u64::from(enabled));
        assert_eq!(lock(&source.reads).len(), 4 + usize::from(enabled));
    }
}

#[test]
fn insufficient_scratch_room_still_admits_exact_pages_with_root_headroom() {
    let (hub, budget) = rig();
    let source = Arc::new(backing(None, true, false));
    open(&hub, source.clone());
    let consumer = hub.subscribe(Arc::new(|| ())).unwrap();
    let page = PAGE_OVERHEAD + PAGE as u64;
    let _tight = budget
        .reserve(Cost {
            cpu: budget.cap().cpu - budget.used().cpu - 2 * page,
            ..Cost::default()
        })
        .unwrap();
    check_page(&consumer, 1, PARTS);
    check_page(&consumer, 2, PARTS);
    assert_eq!(hub.read_ahead_stats().window_reads, 0);
    assert!(
        lock(&source.reads)[2..]
            .iter()
            .all(|read| read.bytes == PAGE as u64)
    );
}

#[test]
fn cancellation_while_reading_discards_window_and_reopen_requires_source_io() {
    let (hub, _) = rig();
    let mut source = backing(None, true, false);
    let pack = Pack::open(Arc::new(source.bytes.clone()), LIMITS).unwrap();
    let start = pack.entry(key(1).key).unwrap().offset;
    let (entered_tx, entered) = mpsc::channel();
    let (release, release_rx) = mpsc::channel();
    source.gate = Some((start, entered_tx, Mutex::new(release_rx)));
    let source = Arc::new(source);
    open(&hub, source.clone());
    let consumer = hub.subscribe(Arc::new(|| ())).unwrap();
    let doomed = request(&consumer, 1, PARTS);
    entered.recv_timeout(TIMEOUT).unwrap();
    assert!(consumer.cancel(doomed));
    assert!(matches!(
        hub.forget_source(SOURCE),
        Err(StreamError::Backpressure)
    ));
    release.send(()).unwrap();
    until(|| hub.stats().jobs == 0);
    assert_eq!(hub.read_ahead_stats().window_pages, 1);
    assert_eq!(
        consumer
            .drain(8, 1024, |_| panic!("cancelled delivery"))
            .count,
        0
    );

    until(|| match hub.forget_source(SOURCE) {
        Ok(true) => true,
        Err(StreamError::Backpressure) => false,
        outcome => panic!("unexpected source teardown result: {outcome:?}"),
    });
    let replacement = Arc::new(backing(None, true, false));
    open(&hub, replacement.clone());
    check_page(&consumer, 2, 2);
    assert_eq!(lock(&replacement.reads)[2].bytes, PAGE as u64);
}
