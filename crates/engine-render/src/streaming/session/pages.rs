use crate::streaming::{
    Budget, Consumer, Cost, PageLease, RequestId, ResourceKey, StreamError, TargetStamp,
};

use super::{ServiceReport, SessionError, StreamSession};

/// Renderer-local handler for verified non-buffer pages and bounded CPU transitions.
pub(crate) trait PageClient {
    /// Validate the full request identity and consume the result before returning.
    fn deliver(
        &mut self,
        consumer: &Consumer,
        request: RequestId,
        target: TargetStamp,
        key: ResourceKey,
        result: Result<PageLease, StreamError>,
    );

    /// Use up to the given steps and report whether further scheduling can progress now.
    fn advance(&mut self, consumer: &Consumer, steps: u32) -> bool;

    /// Whether local scheduling can progress immediately without an external wake.
    fn runnable(&self) -> bool;
}

/// Independent admission waits owned by a single cooked runtime.
///
/// Capture accumulates the asset and texture predicates waiting to enter the
/// single detached texture capture. Frame and Upload serve recording sweeps.
/// Clear the corresponding slot before each sweep or when cancelling its work.
/// Keep blocked waits armed so exact readiness or actual pressure relief can wake it.
#[derive(Clone, Copy)]
pub(crate) enum TextureWait {
    Capture,
    Upload,
    Frame,
}

impl StreamSession {
    pub(crate) fn service_with_pages(
        &mut self,
        max_events: u32,
        max_bytes: u64,
        client: &mut dyn PageClient,
    ) -> ServiceReport {
        self.service_inner(max_events, max_bytes, Some(client))
    }

    #[cfg(test)]
    fn cancel_page(&self, request: RequestId) -> bool {
        self.consumer.cancel(request)
    }

    pub(crate) fn notify_service(&self) {
        self.consumer.service_notifier()();
    }

    pub(crate) fn texture_ledgers(&self) -> (Budget, Budget) {
        (self.global.clone(), self.device.clone())
    }

    pub(crate) fn texture_wait(
        &self,
        slot: TextureWait,
        cost: Option<(Cost, Cost)>,
    ) -> Result<(), SessionError> {
        self.consumer
            .set_texture_budget_wait(&self.device, Some(slot), cost)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::io;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use super::*;
    use crate::streaming::session::{BufferStatus, BufferTarget, Retirement, SessionLimits};
    use crate::streaming::{
        Event, Key, MemorySource, Pack, PackError, PackLimits, PackWriter, PageSpec, Priority,
        Source, SourceId, StreamHub, StreamLimits,
    };

    const SOURCE: SourceId = SourceId {
        namespace: 19,
        version: 1,
    };
    const TIMEOUT: Duration = Duration::from_secs(5);
    const QUIET: Duration = Duration::from_millis(40);
    const LIMITS: PackLimits = PackLimits {
        max_entries: 5,
        max_dependencies: 0,
        max_directory_bytes: 400,
        max_page_bytes: 128,
        max_decoded_bytes: 512,
        max_dependency_depth: 1,
    };
    const BUFFER: ResourceKey = key(1, 0);
    const TAIL: ResourceKey = key(4, 0);
    const LARGE: ResourceKey = key(4, 1);
    const TOO_LARGE: ResourceKey = key(4, 2);

    const fn key(kind: u16, part: u32) -> ResourceKey {
        ResourceKey {
            source: SOURCE,
            key: Key {
                asset: 1,
                revision: 1,
                variant: 0,
                kind,
                part,
            },
        }
    }

    const STAMP: TargetStamp = TargetStamp {
        scene_id: 7,
        slot: 3,
        generation: 4,
        logical_revision: 5,
        device_generation: 1,
        request_epoch: 1,
    };

    const TARGET: BufferTarget = BufferTarget {
        scene_id: STAMP.scene_id,
        slot: STAMP.slot,
        generation: STAMP.generation,
        logical_revision: STAMP.logical_revision,
        device_generation: STAMP.device_generation,
        size: 16,
    };

    fn fixture() -> Arc<[u8]> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "w3d-mixed-{}-{}.pack",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut writer = PackWriter::new(LIMITS);
        let entries: [(&[u8], [PageSpec<'_>; 1]); 4] = [
            (&[7; 16], [PageSpec::whole(BUFFER.key, 16)]),
            (&[9; 16], [PageSpec::whole(TAIL.key, 16)]),
            (&[11; 64], [PageSpec::whole(LARGE.key, 64)]),
            (&[13; 128], [PageSpec::whole(TOO_LARGE.key, 128)]),
        ];
        for (bytes, pages) in &entries {
            writer.push_blob(bytes, pages).unwrap();
        }
        writer.finish(&path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        bytes.into()
    }

    fn caps() -> Cost {
        Cost {
            cpu: 1 << 20,
            gpu: 128,
            staging: 128,
            slots: 16,
        }
    }

    fn stream_limits() -> StreamLimits {
        StreamLimits {
            max_root_bytes: 64,
            max_page_bytes: 64,
            ..StreamLimits::default()
        }
    }

    fn hub(limits: StreamLimits) -> StreamHub {
        StreamHub::new(Budget::new(caps()), limits).unwrap()
    }

    fn listen(hub: &StreamHub) -> (Consumer, Receiver<()>) {
        let (sender, wake) = mpsc::channel();
        let consumer = hub
            .subscribe(Arc::new(move || {
                let _ = sender.send(());
            }))
            .unwrap();
        (consumer, wake)
    }

    fn session(hub: &StreamHub) -> (StreamSession, Retirement, Receiver<()>) {
        let (consumer, wake) = listen(hub);
        let mut session =
            StreamSession::new(consumer, Budget::new(caps()), SessionLimits::default()).unwrap();
        let retirement = session.attach_host().unwrap();
        session.activate_device(STAMP.device_generation).unwrap();
        (session, retirement, wake)
    }

    fn open(hub: &StreamHub, bytes: Arc<[u8]>) {
        hub.open(Arc::new(MemorySource::new(SOURCE, bytes)), LIMITS)
            .unwrap();
    }

    fn expect_open(consumer: &Consumer, wake: &Receiver<()>) {
        wake.recv_timeout(TIMEOUT).unwrap();
        assert_eq!(
            consumer
                .drain(1, 0, |event| {
                    assert!(matches!(
                        event,
                        Event::Open {
                            source: SOURCE,
                            result: Ok(())
                        }
                    ));
                })
                .count,
            1
        );
    }

    fn take_page(consumer: &Consumer, request: RequestId) -> Result<PageLease, StreamError> {
        let mut outcome = None;
        assert_eq!(
            consumer
                .drain(1, 64, |event| {
                    let Event::Page {
                        request: id,
                        result,
                        ..
                    } = event
                    else {
                        panic!("expected a page");
                    };
                    assert_eq!(id, request);
                    outcome = Some(result);
                })
                .count,
            1
        );
        outcome.unwrap()
    }

    fn no_wake(wake: &Receiver<()>) {
        assert_eq!(
            wake.recv_timeout(QUIET),
            Err(mpsc::RecvTimeoutError::Timeout)
        );
    }

    #[derive(Default)]
    struct Client {
        todo: VecDeque<ResourceKey>,
        waiting: Vec<(RequestId, TargetStamp, ResourceKey)>,
        outcomes: Vec<(ResourceKey, Result<u64, StreamError>)>,
        probes: usize,
        blocked: bool,
    }

    impl Client {
        fn request(&mut self, consumer: &Consumer, key: ResourceKey) {
            let request = consumer.request_cooked(key, STAMP, Priority::ROOT).unwrap();
            self.waiting.push((request, STAMP, key));
        }
    }

    impl PageClient for Client {
        fn deliver(
            &mut self,
            consumer: &Consumer,
            request: RequestId,
            target: TargetStamp,
            key: ResourceKey,
            result: Result<PageLease, StreamError>,
        ) {
            // Reacquiring the scheduler here would deadlock if delivery held its lock.
            assert!(consumer.entry(key).is_some());
            let index = self
                .waiting
                .iter()
                .position(|id| *id == (request, target, key))
                .unwrap();
            self.waiting.swap_remove(index);
            self.outcomes.push((
                key,
                result.map(|page| {
                    assert_eq!(page.key(), key);
                    assert!(consumer.stats().deliveries > 0);
                    page.fresh_read_bytes()
                }),
            ));
        }

        fn advance(&mut self, consumer: &Consumer, steps: u32) -> bool {
            assert_eq!(steps, 1);
            self.probes += 1;
            self.blocked = false;
            if let Some(key) = self.todo.pop_front() {
                let epoch = consumer.capacity_epoch();
                match consumer.request_cooked(key, STAMP, Priority::ROOT) {
                    Ok(request) => self.waiting.push((request, STAMP, key)),
                    Err(StreamError::Backpressure) => {
                        self.blocked = true;
                        self.todo.push_front(key);
                        consumer.wake_on_capacity_change(epoch).unwrap();
                    }
                    Err(error) => self.outcomes.push((key, Err(error))),
                }
            }
            self.runnable()
        }

        fn runnable(&self) -> bool {
            !self.todo.is_empty() && !self.blocked
        }
    }

    #[test]
    fn mixed_service_rotates_with_one_grant_and_routes_colliding_stamps_by_kind() {
        let hub = hub(StreamLimits {
            max_cached_pages: 0,
            max_deliveries: 1,
            max_deliveries_per_consumer: 1,
            max_subscriptions: 1,
            max_subscriptions_per_consumer: 1,
            max_jobs: 1,
            ..stream_limits()
        });
        let (mut session, _retirement, wake) = session(&hub);
        open(&hub, fixture());
        wake.recv_timeout(TIMEOUT).unwrap();
        session.bind_buffer(TARGET, BUFFER).unwrap();
        let mut client = Client {
            todo: [TOO_LARGE, TAIL].into(),
            ..Client::default()
        };

        assert_eq!(session.service_with_pages(0, 0, &mut client).count, 0);
        assert_eq!(client.probes, 0);
        let opened = session.service_with_pages(1, 64, &mut client);
        assert_eq!(opened.count, 1);
        assert!(opened.more);
        assert!(!opened.changed);
        assert_eq!(client.probes, 0);

        let mut delivered = u32::from(opened.count != 0);
        let mut changed = 0;
        for _ in 0..10 {
            let report = session.service_with_pages(1, 64, &mut client);
            delivered += report.count;
            changed += u32::from(report.changed);
            if client.outcomes.len() == 2
                && session.buffer_status(TARGET) == Some(BufferStatus::Ready)
            {
                break;
            }
            if !report.more {
                wake.recv_timeout(TIMEOUT).unwrap();
            }
        }
        assert_eq!(delivered, 3);
        assert_eq!(changed, 1);
        assert!(matches!(
            &client.outcomes[..],
            [(TOO_LARGE, Err(StreamError::TooLarge)), (TAIL, Ok(16))]
        ));
        assert_eq!(session.buffer_status(TARGET), Some(BufferStatus::Ready));
        assert!(!session.service_with_pages(1, 64, &mut client).more);
        assert_eq!(hub.stats().subscriptions, 0);
    }

    #[test]
    fn oversized_ready_page_does_not_hide_a_later_fitting_wake_or_corrupt_result() {
        let hub = hub(StreamLimits {
            max_deliveries: 2,
            max_deliveries_per_consumer: 2,
            ..stream_limits()
        });
        let (mut session, _retirement, wake) = session(&hub);
        let mut fixture = fixture().to_vec();
        let pack = Pack::open(
            Arc::new(MemorySource::new(SOURCE, fixture.clone().into())),
            LIMITS,
        )
        .unwrap();
        fixture[pack.entry(TAIL.key).unwrap().offset as usize] ^= 0xff;
        open(&hub, fixture.into());
        expect_open(&session.consumer, &wake);

        let mut client = Client::default();
        let detail = session
            .consumer
            .request_cooked(LARGE, STAMP, Priority::DETAIL)
            .unwrap();
        client.waiting.push((detail, STAMP, LARGE));
        wake.recv_timeout(TIMEOUT).unwrap();
        let report = session.service_with_pages(1, 16, &mut client);
        assert_eq!(report.next_required, Some(64));
        assert_eq!(report.count, 0);
        assert!(!report.more);
        no_wake(&wake);

        session.bind_buffer(TARGET, BUFFER).unwrap();
        for _ in 0..2 {
            let report = session.service_with_pages(1, 16, &mut client);
            if session.buffer_status(TARGET) == Some(BufferStatus::Requested) {
                break;
            }
            assert!(report.more);
        }
        assert_eq!(session.buffer_status(TARGET), Some(BufferStatus::Requested));
        wake.recv_timeout(TIMEOUT).unwrap();
        let fifo = session
            .consumer
            .drain(1, 16, |_| panic!("public FIFO skipped a page"));
        assert_eq!(fifo.next_required, Some(64));
        let report = session.service_with_pages(1, 16, &mut client);
        assert_eq!(
            (report.count, report.bytes, report.next_required),
            (1, 16, Some(64))
        );
        assert!(report.changed);
        assert!(!report.more);

        client.request(&session.consumer, TAIL);
        wake.recv_timeout(TIMEOUT).unwrap();
        let corrupt = session.service_with_pages(1, 0, &mut client);
        assert_eq!(
            (corrupt.count, corrupt.bytes, corrupt.next_required),
            (1, 0, Some(64))
        );
        assert!(!corrupt.changed);
        assert!(!corrupt.more);
        assert!(
            matches!(&client.outcomes[..], [(TAIL, Err(StreamError::Pack(error)))]
            if matches!(&**error, PackError::PayloadChecksum(key) if *key == TAIL.key))
        );

        let large = session.service_with_pages(1, 64, &mut client);
        assert_eq!((large.count, large.bytes), (1, 64));
        assert!(!large.changed);
        assert!(!large.more);
        assert!(matches!(client.outcomes.last(), Some((LARGE, Ok(64)))));
        no_wake(&wake);
    }

    #[test]
    fn capture_keeps_real_room_and_late_pressure_releases_only_the_cooked_subscriber() {
        let hub = hub(StreamLimits {
            max_cached_pages: 0,
            ..stream_limits()
        });
        let (cooked, wake_cooked) = listen(&hub);
        let (ordinary, wake_ordinary) = listen(&hub);
        open(&hub, fixture());
        expect_open(&cooked, &wake_cooked);
        expect_open(&ordinary, &wake_ordinary);
        let global = cooked.budget();
        let initial = global.used();
        assert_eq!(cooked.limits().max_root_bytes, 64);
        assert!(matches!(
            cooked.reserve_capture(0, 65, true),
            Err(StreamError::TooLarge)
        ));
        assert!(matches!(
            cooked.reserve_capture(u64::MAX, 0, false),
            Err(StreamError::TooLarge)
        ));
        let needed = cooked.capture_headroom(64, true).unwrap();
        assert_eq!(cooked.capture_headroom(0, true).unwrap(), needed);
        assert_eq!(
            cooked.capture_headroom(64, false).unwrap(),
            needed.checked_add(needed).unwrap()
        );

        let detached = cooked.reserve_capture(256, 64, true).unwrap();
        assert_eq!(global.used().cpu, initial.cpu + 256);
        assert_eq!(global.used().slots, initial.slots);
        let stolen = global
            .reserve(Cost {
                cpu: global.cap().cpu - global.used().cpu - needed.cpu + 1,
                ..Cost::default()
            })
            .unwrap();

        let before = hub.stats().read_bytes;
        let ordinary_request = ordinary.request(LARGE, STAMP, Priority::ROOT).unwrap();
        let doomed = cooked.request_cooked(LARGE, STAMP, Priority::ROOT).unwrap();
        wake_cooked.recv_timeout(TIMEOUT).unwrap();
        assert!(matches!(
            take_page(&cooked, doomed),
            Err(StreamError::Backpressure)
        ));
        assert_eq!(hub.stats().read_bytes, before);
        assert_eq!(hub.stats().subscriptions, 1);
        no_wake(&wake_cooked);
        no_wake(&wake_ordinary);

        drop(detached);
        wake_ordinary.recv_timeout(TIMEOUT).unwrap();
        let original = take_page(&ordinary, ordinary_request).unwrap();
        assert_eq!(original.fresh_read_bytes(), 64);
        assert_eq!(original.clone().fresh_read_bytes(), 0);
        drop(original);
        drop(stolen);
        let retry = cooked.request_cooked(LARGE, STAMP, Priority::ROOT).unwrap();
        wake_cooked.recv_timeout(TIMEOUT).unwrap();
        assert_eq!(take_page(&cooked, retry).unwrap().fresh_read_bytes(), 64);
        assert_eq!(hub.stats().read_bytes - before, 128);
        assert_eq!(global.used(), initial);
    }

    struct GatedSource {
        memory: MemorySource,
        block_at: u64,
        started: Sender<()>,
        release: Mutex<Receiver<()>>,
        entered: AtomicBool,
    }

    impl Source for GatedSource {
        fn id(&self) -> SourceId {
            self.memory.id()
        }

        fn len(&self) -> u64 {
            self.memory.len()
        }

        fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
            if offset == self.block_at && !self.entered.swap(true, Ordering::Relaxed) {
                self.started.send(()).unwrap();
                self.release.lock().unwrap().recv_timeout(TIMEOUT).unwrap();
            }
            self.memory.read_exact_at(offset, dst)
        }
    }

    #[test]
    fn late_subscribers_share_reads_with_and_without_cache_and_release_pins() {
        for (cache, cancel) in [(0, false), (1, false), (1, true)] {
            let hub = hub(StreamLimits {
                max_cached_pages: cache,
                ..stream_limits()
            });
            let (mut session, _retirement, first_wake) = session(&hub);
            let (second, second_wake) = listen(&hub);
            let bytes = fixture();
            let pack =
                Pack::open(Arc::new(MemorySource::new(SOURCE, bytes.clone())), LIMITS).unwrap();
            let block_at = pack.entry(TAIL.key).unwrap().offset;
            let (started, reading) = mpsc::channel();
            let (go, release) = mpsc::channel();
            hub.open(
                Arc::new(GatedSource {
                    memory: MemorySource::new(SOURCE, bytes),
                    block_at,
                    started,
                    release: Mutex::new(release),
                    entered: AtomicBool::new(false),
                }),
                LIMITS,
            )
            .unwrap();
            expect_open(&session.consumer, &first_wake);
            expect_open(&second, &second_wake);
            let before = hub.stats().read_bytes;

            let mut client = Client::default();
            client.request(&session.consumer, TAIL);
            let first = client.waiting[0].0;
            reading.recv_timeout(TIMEOUT).unwrap();
            let other = second.request_cooked(TAIL, STAMP, Priority::ROOT).unwrap();
            assert_eq!(
                second.request_cooked(TAIL, STAMP, Priority::ROOT).unwrap(),
                other
            );
            if cancel {
                assert!(session.cancel_page(first));
                client.waiting.clear();
            }
            go.send(()).unwrap();
            second_wake.recv_timeout(TIMEOUT).unwrap();
            let later = take_page(&second, other).unwrap();
            assert_eq!(later.fresh_read_bytes(), 0);
            if cancel {
                no_wake(&first_wake);
                assert_eq!(session.service_with_pages(1, 64, &mut client).count, 0);
            } else {
                first_wake.recv_timeout(TIMEOUT).unwrap();
                assert_eq!(session.service_with_pages(1, 64, &mut client).count, 1);
                assert!(matches!(&client.outcomes[..], [(TAIL, Ok(16))]));
            }

            assert_eq!(hub.stats().read_bytes - before, 16);
            if cache == 0 {
                drop(later);
            } else {
                assert_eq!(hub.trim(0), 0);
                let cached = second.request_cooked(TAIL, STAMP, Priority::ROOT).unwrap();
                second_wake.recv_timeout(TIMEOUT).unwrap();
                assert_eq!(take_page(&second, cached).unwrap().fresh_read_bytes(), 0);
                let global = second.budget();
                let room = second.capture_headroom(16, true).unwrap();
                let needed = global.cap().cpu - global.used().cpu - room.cpu + 1;
                assert!(matches!(
                    second.reserve_capture(needed, 16, true),
                    Err(StreamError::Backpressure)
                ));
                drop(later);
                let capture = second.reserve_capture(needed, 16, true).unwrap();
                assert_eq!(hub.stats().cached_pages, 0);
                drop(capture);
            }
            assert_eq!(hub.stats().read_bytes - before, 16);
            let source = second.pin_source(SOURCE).unwrap();
            assert!(matches!(
                hub.forget_source(SOURCE),
                Err(StreamError::Backpressure)
            ));
            drop(source);
            assert!(hub.forget_source(SOURCE).unwrap());
            hub.close();
            assert!(matches!(
                second.request_cooked(TAIL, STAMP, Priority::ROOT),
                Err(StreamError::Closed)
            ));
        }
    }

    #[test]
    fn later_capacity_arm_cannot_overwrite_an_unclaimed_worker_wake() {
        let hub = hub(stream_limits());
        let (consumer, wake) = listen(&hub);
        open(&hub, fixture());
        expect_open(&consumer, &wake);
        let newer = SourceId {
            version: 2,
            ..SOURCE
        };
        let (entered, reading) = mpsc::channel();
        let (go, release) = mpsc::channel();
        hub.open(
            Arc::new(GatedSource {
                memory: MemorySource::new(newer, fixture()),
                block_at: 0,
                started: entered,
                release: Mutex::new(release),
                entered: AtomicBool::new(false),
            }),
            LIMITS,
        )
        .unwrap();
        reading.recv_timeout(TIMEOUT).unwrap();

        let (late, late_wake) = listen(&hub);
        let initial = late.capacity_epoch();
        late.wake_on_capacity_change(initial).unwrap();
        assert!(hub.forget_source(SOURCE).unwrap());
        let advanced = late.capacity_epoch();
        assert_ne!(initial, advanced);
        late.wake_on_capacity_change(advanced).unwrap();

        go.send(()).unwrap();
        wake.recv_timeout(TIMEOUT).unwrap();
        assert_eq!(
            consumer
                .drain(1, 0, |event| {
                    assert!(
                        matches!(event, Event::Open { source, result: Ok(()) } if source == newer)
                    );
                })
                .count,
            1
        );
        late_wake.recv_timeout(TIMEOUT).unwrap();
        assert!(
            !late
                .drain(1, 0, |_| panic!("late subscriber received open"))
                .more
        );
        no_wake(&late_wake);
        no_wake(&wake);
    }

    #[test]
    fn a_later_index_wakes_a_now_impossible_capture_wait_once() {
        let hub = hub(stream_limits());
        let (first, first_wake) = listen(&hub);
        open(&hub, fixture());
        expect_open(&first, &first_wake);
        let global = first.budget();
        let room = Cost {
            cpu: global.cap().cpu - global.used().cpu,
            ..Cost::default()
        };

        let (entered, reading) = mpsc::channel();
        let (go, release) = mpsc::channel();
        hub.open(
            Arc::new(GatedSource {
                memory: MemorySource::new(
                    SourceId {
                        version: 2,
                        ..SOURCE
                    },
                    fixture(),
                ),
                block_at: 0,
                started: entered,
                release: Mutex::new(release),
                entered: AtomicBool::new(false),
            }),
            LIMITS,
        )
        .unwrap();
        reading.recv_timeout(TIMEOUT).unwrap();
        let (mut late, _retirement, late_wake) = session(&hub);
        late.texture_wait(TextureWait::Capture, Some((room, Cost::default())))
            .unwrap();
        let mut client = Client::default();
        assert!(!late.service_with_pages(1, 64, &mut client).more);
        go.send(()).unwrap();
        late_wake.recv_timeout(TIMEOUT).unwrap();
        assert!(matches!(
            late.texture_wait(TextureWait::Capture, Some((room, Cost::default()))),
            Err(SessionError::Scheduler(StreamError::TooLarge))
        ));
        assert!(!late.service_with_pages(1, 64, &mut client).more);
        no_wake(&late_wake);
    }

    #[test]
    fn incomparable_capture_predicates_progress_on_real_relief() {
        let hub = hub(stream_limits());
        let (session, _, wake) = session(&hub);
        let (global, device) = session.texture_ledgers();
        let cpu_hold = global
            .reserve(Cost {
                cpu: global.cap().cpu - global.used().cpu,
                ..Cost::default()
            })
            .unwrap();
        let gpu_hold = device
            .reserve(Cost {
                gpu: device.cap().gpu,
                ..Cost::default()
            })
            .unwrap();
        let cpu_wait = (
            Cost {
                cpu: 16,
                ..Cost::default()
            },
            Cost::default(),
        );
        let gpu_wait = (
            Cost::default(),
            Cost {
                gpu: 16,
                ..Cost::default()
            },
        );
        session.texture_wait(TextureWait::Capture, None).unwrap();
        session
            .texture_wait(TextureWait::Capture, Some(cpu_wait))
            .unwrap();
        session
            .texture_wait(TextureWait::Capture, Some(gpu_wait))
            .unwrap();
        no_wake(&wake);
        drop(gpu_hold);
        wake.recv_timeout(TIMEOUT).unwrap();
        no_wake(&wake);
        session
            .texture_wait(TextureWait::Capture, Some(cpu_wait))
            .unwrap();
        drop(cpu_hold);
        wake.recv_timeout(TIMEOUT).unwrap();
        no_wake(&wake);
    }

    #[test]
    fn independent_texture_waits_wake_on_actual_capacity_and_clear_on_replace() {
        let hub = hub(stream_limits());
        let (mut session, _retirement, wake) = session(&hub);
        let (global, device) = session.texture_ledgers();
        let cpu = Cost {
            cpu: caps().cpu - global.used().cpu,
            ..Cost::default()
        };
        let staging = Cost {
            staging: 128,
            ..Cost::default()
        };
        let slots = Cost {
            slots: 16,
            ..Cost::default()
        };
        let cpu_hold = global.reserve(cpu).unwrap();
        let mut upload_hold = device.reserve(staging).unwrap();
        let frame_hold = device.reserve(slots).unwrap();
        let capture = session.consumer.capture_headroom(64, true).unwrap();
        session
            .texture_wait(TextureWait::Capture, Some((capture, Cost::default())))
            .unwrap();
        session
            .texture_wait(TextureWait::Upload, Some((Cost::default(), staging)))
            .unwrap();
        session
            .texture_wait(TextureWait::Frame, Some((Cost::default(), slots)))
            .unwrap();
        no_wake(&wake);
        drop(
            upload_hold
                .split(Cost {
                    staging: 64,
                    ..Cost::default()
                })
                .unwrap(),
        );
        no_wake(&wake);
        drop(cpu_hold);
        wake.recv_timeout(TIMEOUT).unwrap();
        no_wake(&wake);
        drop(frame_hold);
        wake.recv_timeout(TIMEOUT).unwrap();
        no_wake(&wake);

        let new_device = Budget::new(caps());
        let new_hold = new_device.reserve(staging).unwrap();
        session.replace_device(2, new_device).unwrap();
        session
            .texture_wait(TextureWait::Frame, Some((Cost::default(), staging)))
            .unwrap();
        drop(upload_hold);
        no_wake(&wake);
        drop(new_hold);
        wake.recv_timeout(TIMEOUT).unwrap();
        no_wake(&wake);
        session.notify_service();
        wake.recv_timeout(TIMEOUT).unwrap();
        no_wake(&wake);
    }
}
