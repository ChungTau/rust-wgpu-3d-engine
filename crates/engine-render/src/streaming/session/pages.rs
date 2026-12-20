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

    /// Whether this client owns a pending request. Delivery still checks its full identity.
    fn accepts(&self, _request: RequestId) -> bool {
        false
    }

    /// Use up to the given steps and report whether further scheduling can progress now.
    fn advance(&mut self, consumer: &Consumer, steps: u32) -> bool;

    /// Whether local scheduling can progress immediately without an external wake.
    fn runnable(&self) -> bool;

    /// Also consider current scheduler and ledger state on an external wake.
    fn may_advance(&self, _consumer: &Consumer) -> bool {
        self.runnable()
    }

    /// Recheck admission waits after service, even if this client could not schedule.
    /// An earlier wake may have been consumed before its capacity could be claimed.
    fn refresh_waits(&mut self, _consumer: &Consumer) {}
}

/// Multiplex two renderer-local page clients over one service allowance.
pub(crate) struct PagePair<'a> {
    pub(crate) first: &'a mut dyn PageClient,
    pub(crate) second: &'a mut dyn PageClient,
    pub(crate) second_next: &'a mut bool,
}

impl PageClient for PagePair<'_> {
    fn deliver(
        &mut self,
        consumer: &Consumer,
        request: RequestId,
        target: TargetStamp,
        key: ResourceKey,
        result: Result<PageLease, StreamError>,
    ) {
        let client = if self.second.accepts(request) {
            &mut self.second
        } else {
            &mut self.first
        };
        client.deliver(consumer, request, target, key, result);
    }

    fn advance(&mut self, consumer: &Consumer, steps: u32) -> bool {
        if steps == 0 {
            return false;
        }
        let mut first_ready = self.first.may_advance(consumer);
        let mut second_ready = self.second.may_advance(consumer);
        for _ in 0..steps {
            // Each selected attempt takes a step, even if it loses a reservation
            // race. The return value describes subsequent progress.
            if first_ready && (!second_ready || !*self.second_next) {
                *self.second_next = true;
                first_ready = self.first.advance(consumer, 1);
                second_ready = self.second.may_advance(consumer);
            } else if second_ready {
                *self.second_next = false;
                second_ready = self.second.advance(consumer, 1);
                first_ready = self.first.may_advance(consumer);
            } else {
                break;
            }
        }
        first_ready || second_ready
    }

    fn runnable(&self) -> bool {
        self.first.runnable() || self.second.runnable()
    }

    fn refresh_waits(&mut self, consumer: &Consumer) {
        self.first.refresh_waits(consumer);
        self.second.refresh_waits(consumer);
    }
}

/// Independent admission waits owned by the cooked runtimes.
///
/// Capture slots accumulate predicates waiting to enter the corresponding
/// detached capture. Frame and Upload slots serve recording sweeps.
/// Clear the corresponding slot before each sweep or when cancelling its work.
/// Keep blocked waits armed so exact readiness or actual pressure relief can wake it.
#[derive(Clone, Copy)]
pub(crate) enum TextureWait {
    Capture,
    Upload,
    Frame,
    // Slot 3 belongs to the private retained texture CPU ledger.
    GeometryCapture = 4,
    GeometryUpload,
    GeometryFrame,
    GeometryRoots,
}

impl TextureWait {
    pub(crate) const SLOT_COUNT: usize = Self::GeometryRoots as usize + 1;
}

impl StreamSession {
    pub(crate) fn service_with_pages(
        &mut self,
        max_events: u32,
        max_bytes: u64,
        client: &mut dyn PageClient,
    ) -> ServiceReport {
        let report = self.service_inner(max_events, max_bytes, Some(client));
        if max_events != 0 {
            client.refresh_waits(&self.consumer);
        }
        report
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
        ConsumerId, Event, Key, MemorySource, Pack, PackError, PackLimits, PackWriter, PageSpec,
        Priority, Source, SourceId, StreamHub, StreamLimits,
    };

    const SOURCE: SourceId = SourceId {
        namespace: 19,
        version: 1,
    };
    const TIMEOUT: Duration = Duration::from_secs(5);
    const QUIET: Duration = Duration::from_millis(40);
    const LIMITS: PackLimits = PackLimits {
        max_entries: 6,
        max_dependencies: 0,
        max_directory_bytes: 480,
        max_page_bytes: 128,
        max_decoded_bytes: 512,
        max_dependency_depth: 1,
    };
    const BUFFER: ResourceKey = key(1, 0);
    const TAIL: ResourceKey = key(4, 0);
    const LARGE: ResourceKey = key(4, 1);
    const TOO_LARGE: ResourceKey = key(4, 2);
    const LEGACY: ResourceKey = key(5, 7);
    const GEOMETRY: ResourceKey = key(5, 8);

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
        let entries: [(&[u8], [PageSpec<'_>; 1]); 6] = [
            (&[7; 16], [PageSpec::whole(BUFFER.key, 16)]),
            (&[9; 16], [PageSpec::whole(TAIL.key, 16)]),
            (&[11; 64], [PageSpec::whole(LARGE.key, 64)]),
            (&[13; 128], [PageSpec::whole(TOO_LARGE.key, 128)]),
            (&[15; 16], [PageSpec::whole(LEGACY.key, 16)]),
            (&[17; 16], [PageSpec::whole(GEOMETRY.key, 16)]),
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
        refreshes: usize,
        listener: Option<ConsumerId>,
        blocked_epoch: Option<u64>,
        gate: Option<(TextureWait, Budget)>,
    }

    impl Client {
        fn track(&mut self, consumer: &Consumer, request: RequestId, key: ResourceKey) {
            assert!(self.listener.is_none_or(|id| id == consumer.id()));
            self.listener = Some(consumer.id());
            self.waiting.push((request, STAMP, key));
        }

        fn request(&mut self, consumer: &Consumer, key: ResourceKey) -> RequestId {
            let request = consumer.request_cooked(key, STAMP, Priority::ROOT).unwrap();
            self.track(consumer, request, key);
            request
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
            if self.listener != Some(consumer.id()) {
                return;
            }
            let Some(index) = self
                .waiting
                .iter()
                .position(|id| *id == (request, target, key))
            else {
                return;
            };
            self.waiting.swap_remove(index);
            self.outcomes.push((
                key,
                result.map(|page| {
                    // Delivery must allow reentry into the scheduler.
                    assert!(consumer.entry(key).is_some());
                    assert_eq!(page.key(), key);
                    assert!(consumer.stats().deliveries > 0);
                    page.fresh_read_bytes()
                }),
            ));
        }

        fn accepts(&self, request: RequestId) -> bool {
            self.waiting.iter().any(|entry| entry.0 == request)
        }

        fn advance(&mut self, consumer: &Consumer, steps: u32) -> bool {
            assert_eq!(steps, 1);
            self.probes += 1;
            self.blocked_epoch = None;
            if let Some((slot, budget)) = self.gate.take() {
                consumer
                    .set_texture_budget_wait(&budget, Some(slot), None)
                    .unwrap();
            }
            if let Some(key) = self.todo.pop_front() {
                let epoch = consumer.capacity_epoch();
                match consumer.request_cooked(key, STAMP, Priority::ROOT) {
                    Ok(request) => self.track(consumer, request, key),
                    Err(StreamError::Backpressure) => {
                        self.blocked_epoch = Some(epoch);
                        self.todo.push_front(key);
                        consumer.wake_on_capacity_change(epoch).unwrap();
                    }
                    Err(error) => self.outcomes.push((key, Err(error))),
                }
            }
            self.may_advance(consumer)
        }

        fn runnable(&self) -> bool {
            !self.todo.is_empty() && self.blocked_epoch.is_none() && self.gate.is_none()
        }

        fn may_advance(&self, consumer: &Consumer) -> bool {
            !self.todo.is_empty()
                && self.blocked_epoch != Some(consumer.capacity_epoch())
                && self
                    .gate
                    .as_ref()
                    .is_none_or(|(_, budget)| budget.used() == Cost::default())
        }

        fn refresh_waits(&mut self, consumer: &Consumer) {
            self.refreshes += 1;
            if let Some((slot, budget)) = &self.gate {
                consumer
                    .set_texture_budget_wait(
                        budget,
                        Some(*slot),
                        Some((Cost::default(), budget.cap())),
                    )
                    .unwrap();
            }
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
        assert_eq!((client.probes, client.refreshes), (0, 0));
        let opened = session.service_with_pages(1, 64, &mut client);
        assert_eq!(opened.count, 1);
        assert!(opened.more);
        assert!(!opened.changed);
        assert_eq!((client.probes, client.refreshes), (0, 1));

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
    fn mixed_pair_rotates_legacy_texture_geometry_and_buffers_with_one_grant() {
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
        expect_open(&session.consumer, &wake);

        let targets: [BufferTarget; 6] = std::array::from_fn(|index| BufferTarget {
            slot: STAMP.slot + index as u32,
            ..TARGET
        });
        for target in targets {
            session.bind_buffer(target, BUFFER).unwrap();
        }
        let mut first = Client {
            todo: [LEGACY, TAIL, LEGACY, TAIL].into(),
            ..Client::default()
        };
        let mut second = Client {
            todo: [GEOMETRY; 4].into(),
            ..Client::default()
        };
        let mut second_next = false;
        let mut delivered = 0;
        let mut schedule = Vec::new();

        let buffers_started = |session: &StreamSession| {
            targets
                .iter()
                .filter(|&&target| session.buffer_status(target) != Some(BufferStatus::Waiting))
                .count()
        };
        for _ in 0..20 {
            let before = buffers_started(&session);
            let (first_probes, second_probes) = (first.probes, second.probes);
            let first_key = first.todo.front().copied();
            let report = session.service_with_pages(
                1,
                16,
                &mut PagePair {
                    first: &mut first,
                    second: &mut second,
                    second_next: &mut second_next,
                },
            );
            assert!(report.count <= 1);
            assert_eq!(report.bytes, 16 * u64::from(report.count));
            delivered += report.count;
            let buffer_steps = buffers_started(&session) - before;
            let steps =
                buffer_steps + (first.probes - first_probes) + (second.probes - second_probes);
            assert!(steps <= 1);
            if steps == 1 {
                let key = if first.probes != first_probes {
                    first_key.unwrap()
                } else if second.probes != second_probes {
                    GEOMETRY
                } else {
                    BUFFER
                };
                schedule.push(key);
                wake.recv_timeout(TIMEOUT).unwrap();
            }
            if delivered == 14 {
                assert!(!report.more);
                break;
            }
        }
        assert_eq!(delivered, 14);
        assert_eq!(
            schedule,
            [
                BUFFER, LEGACY, BUFFER, GEOMETRY, BUFFER, TAIL, BUFFER, GEOMETRY, BUFFER, LEGACY,
                BUFFER, GEOMETRY, TAIL, GEOMETRY,
            ]
        );
        assert_eq!((first.outcomes.len(), second.outcomes.len()), (4, 4));
        assert!(
            first
                .outcomes
                .iter()
                .chain(&second.outcomes)
                .all(|(_, result)| matches!(result, Ok(16)))
        );
        assert!(
            targets
                .iter()
                .all(|&target| session.buffer_status(target) == Some(BufferStatus::Ready))
        );
        assert_eq!(hub.stats().subscriptions, 0);
        no_wake(&wake);
    }

    #[test]
    fn pair_refreshes_a_blocked_side_after_a_consumed_capacity_wake() {
        for blocked_second in [false, true] {
            let hub = hub(stream_limits());
            let (mut session, _, wake) = session(&hub);
            open(&hub, fixture());
            expect_open(&session.consumer, &wake);

            let device = Budget::new(Cost {
                gpu: 16,
                ..Cost::default()
            });
            let hold = device.reserve(device.cap()).unwrap();
            let mut blocked = Client {
                todo: [GEOMETRY].into(),
                gate: Some((TextureWait::GeometryCapture, device.clone())),
                ..Client::default()
            };
            let mut ready = Client {
                todo: [TAIL].into(),
                ..Client::default()
            };
            let mut second_next = blocked_second;
            let (first, second) = if blocked_second {
                (&mut ready, &mut blocked)
            } else {
                (&mut blocked, &mut ready)
            };
            let mut pair = PagePair {
                first,
                second,
                second_next: &mut second_next,
            };
            assert_eq!(session.service_with_pages(0, 16, &mut pair).count, 0);
            assert_eq!(session.service_with_pages(1, 16, &mut pair).count, 0);
            wake.recv_timeout(TIMEOUT).unwrap();
            assert_eq!(session.service_with_pages(1, 16, &mut pair).count, 1);
            no_wake(&wake);

            drop(hold);
            wake.recv_timeout(TIMEOUT).unwrap();
            let hold = device.reserve(device.cap()).unwrap();
            let pressure = session.service_with_pages(1, 16, &mut pair);
            assert_eq!(pressure.count, 0);
            assert!(!pressure.more);
            no_wake(&wake);
            drop(hold);
            wake.recv_timeout(TIMEOUT).unwrap();
            assert!(!pair.runnable());
            assert_eq!(session.service_with_pages(1, 16, &mut pair).count, 0);
            wake.recv_timeout(TIMEOUT).unwrap();
            let settled = session.service_with_pages(1, 16, &mut pair);
            assert_eq!(settled.count, 1);
            assert!(!settled.more);
            assert_eq!((blocked.probes, ready.probes), (1, 1));
            assert_eq!((blocked.refreshes, ready.refreshes), (5, 5));
            assert!(matches!(blocked.outcomes.as_slice(), [(GEOMETRY, Ok(16))]));
            assert!(matches!(ready.outcomes.as_slice(), [(TAIL, Ok(16))]));
            no_wake(&wake);
        }
    }

    #[test]
    fn pair_uses_the_request_owner_and_ignores_canceled_and_mismatched_deliveries() {
        let hub = hub(stream_limits());
        let (mut session, _, wake) = session(&hub);
        let (other, other_wake) = listen(&hub);
        let bytes = fixture();
        let pack = Pack::open(Arc::new(MemorySource::new(SOURCE, bytes.clone())), LIMITS).unwrap();
        let (started, reading) = mpsc::channel();
        let (go, release) = mpsc::channel();
        hub.open(
            Arc::new(GatedSource {
                memory: MemorySource::new(SOURCE, bytes),
                block_at: pack.entry(TAIL.key).unwrap().offset,
                started,
                release: Mutex::new(release),
                entered: AtomicBool::new(false),
            }),
            LIMITS,
        )
        .unwrap();
        expect_open(&session.consumer, &wake);
        expect_open(&other, &other_wake);
        let mut first = Client::default();
        let mut second = Client::default();
        let canceled = second.request(&session.consumer, TAIL);
        reading.recv_timeout(TIMEOUT).unwrap();
        assert!(session.cancel_page(canceled));
        second.waiting.retain(|entry| entry.0 != canceled);
        first.request(&session.consumer, LEGACY);
        let live = second.request(&session.consumer, GEOMETRY);
        let mut second_next = false;
        let mut pair = PagePair {
            first: &mut first,
            second: &mut second,
            second_next: &mut second_next,
        };
        let old_stamp = TargetStamp {
            request_epoch: 0,
            ..STAMP
        };
        let wrong_source = ResourceKey {
            source: SourceId {
                version: 2,
                ..SOURCE
            },
            ..GEOMETRY
        };
        for (consumer, request, stamp, key) in [
            (&other, live, STAMP, GEOMETRY),
            (&session.consumer, live, old_stamp, GEOMETRY),
            (&session.consumer, live, STAMP, LEGACY),
            (&session.consumer, live, STAMP, wrong_source),
            (&session.consumer, canceled, STAMP, TAIL),
        ] {
            pair.deliver(consumer, request, stamp, key, Err(StreamError::Closed));
        }

        go.send(()).unwrap();
        wake.recv_timeout(TIMEOUT).unwrap();
        let zero_bytes = session.service_with_pages(1, 0, &mut pair);
        assert_eq!((zero_bytes.count, zero_bytes.next_required), (0, Some(16)));
        assert!(!zero_bytes.more);

        let mut delivered = 0;
        let mut more = true;
        for _ in 0..3 {
            if !more {
                wake.recv_timeout(TIMEOUT).unwrap();
            }
            let report = session.service_with_pages(1, 16, &mut pair);
            assert!(report.count <= 1);
            delivered += report.count;
            if delivered == 2 {
                break;
            }
            more = report.more;
        }
        assert_eq!(delivered, 2);
        assert!(matches!(first.outcomes.as_slice(), [(LEGACY, Ok(16))]));
        assert!(matches!(second.outcomes.as_slice(), [(GEOMETRY, Ok(16))]));
        assert!(first.waiting.is_empty());
        assert!(second.waiting.is_empty());
        assert_eq!(hub.stats().subscriptions, 0);

        // Closing an idle source registration leaves a stale request terminal.
        assert!(hub.forget_source(SOURCE).unwrap());
        second.todo.push_back(GEOMETRY);
        let report = session.service_with_pages(
            1,
            16,
            &mut PagePair {
                first: &mut first,
                second: &mut second,
                second_next: &mut second_next,
            },
        );
        assert_eq!(report.count, 0);
        assert!(!report.more);
        assert!(matches!(
            second.outcomes.last(),
            Some((GEOMETRY, Err(StreamError::SourceNotReady(SOURCE))))
        ));
        while wake.try_recv().is_ok() {}
        no_wake(&wake);
        no_wake(&other_wake);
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
        client.track(&session.consumer, detail, LARGE);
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
    fn cooked_waits_preserve_independent_slots_and_clear_on_device_change() {
        let hub = hub(stream_limits());
        let (mut session, _, wake) = session(&hub);
        let slots = [
            Some(TextureWait::Capture),
            Some(TextureWait::Upload),
            Some(TextureWait::Frame),
            None,
            Some(TextureWait::GeometryCapture),
            Some(TextureWait::GeometryUpload),
            Some(TextureWait::GeometryFrame),
            Some(TextureWait::GeometryRoots),
        ];
        assert_eq!(slots.len(), TextureWait::SLOT_COUNT);

        let cost = Cost {
            cpu: 16,
            ..Cost::default()
        };
        let ledgers = slots.map(|_| Budget::new(cost));
        let set_wait = |session: &StreamSession, index: usize, blocked: bool| {
            let ledger = &ledgers[index];
            let costs = blocked.then_some((Cost::default(), cost));
            if let Some(slot) = slots[index] {
                session
                    .consumer
                    .set_texture_budget_wait(ledger, Some(slot), costs)
                    .unwrap();
            } else {
                session
                    .consumer
                    .set_texture_retention_wait(ledger, costs)
                    .unwrap();
            }
        };
        let arm_waits = |session: &StreamSession| {
            ledgers
                .iter()
                .enumerate()
                .map(|(index, ledger)| {
                    let hold = ledger.reserve(cost).unwrap();
                    set_wait(session, index, true);
                    hold
                })
                .collect::<Vec<_>>()
        };

        let holds = arm_waits(&session);
        no_wake(&wake);
        set_wait(&session, 6, false);
        for (index, hold) in holds.into_iter().enumerate() {
            drop(hold);
            if index != 6 {
                wake.recv_timeout(TIMEOUT).unwrap();
            }
        }
        no_wake(&wake);

        let holds = arm_waits(&session);
        set_wait(&session, 3, false);
        let mut holds: Vec<_> = holds.into_iter().map(Some).collect();
        drop(holds[3].take());
        no_wake(&wake);
        drop(holds[6].take());
        wake.recv_timeout(TIMEOUT).unwrap();
        session.activate_device(2).unwrap();
        drop(holds);
        no_wake(&wake);

        let holds = arm_waits(&session);
        session.replace_device(3, Budget::new(caps())).unwrap();
        drop(holds);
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
