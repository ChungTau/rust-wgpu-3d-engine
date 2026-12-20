#[cfg(test)]
mod cases {
    use std::io;
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc;
    use std::thread;

    use super::super::super::{Key, MemorySource, PackWriter, PageSpec, Reservation};
    use super::super::*;

    const TIMEOUT: Duration = Duration::from_secs(5);
    const QUIET: Duration = Duration::from_millis(40);

    fn limits() -> PackLimits {
        PackLimits {
            max_directory_bytes: 80,
            max_entries: 1,
            max_dependencies: 0,
            max_page_bytes: 16,
            max_decoded_bytes: 16,
            max_dependency_depth: 1,
        }
    }

    fn budget() -> Budget {
        Budget::new(Cost {
            cpu: 1 << 20,
            staging: 128,
            gpu: 128,
            slots: 64,
        })
    }

    fn hub() -> StreamHub {
        StreamHub::new(
            budget(),
            StreamLimits {
                max_root_bytes: 16,
                ..StreamLimits::default()
            },
        )
        .unwrap()
    }

    fn source_id(namespace: u64) -> SourceId {
        SourceId {
            namespace,
            version: 0,
        }
    }

    fn fixture() -> Arc<[u8]> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "w3d-watch-{}-{}.pack",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let key = Key {
            asset: 1,
            revision: 1,
            variant: 0,
            kind: 1,
            part: 0,
        };
        let page = [PageSpec::whole(key, 16)];
        let mut writer = PackWriter::new(limits());
        writer.push_blob(&[7; 16], &page).unwrap();
        writer.finish(&path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        bytes.into()
    }

    struct GatedSource {
        memory: MemorySource,
        header: AtomicUsize,
        fail_first_header: bool,
        entered: mpsc::Sender<usize>,
        release: Mutex<mpsc::Receiver<()>>,
    }

    impl Source for GatedSource {
        fn id(&self) -> SourceId {
            self.memory.id()
        }
        fn len(&self) -> u64 {
            self.memory.len()
        }

        fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
            if offset == 0 {
                let attempt = self.header.fetch_add(1, Ordering::Relaxed);
                self.entered.send(attempt).unwrap();
                self.release.lock().unwrap().recv_timeout(TIMEOUT).unwrap();
                if attempt == 0 && self.fail_first_header {
                    return Err(io::ErrorKind::Interrupted.into());
                }
            }
            self.memory.read_exact_at(offset, dst)
        }
    }

    struct Control {
        entered: mpsc::Receiver<usize>,
        release: mpsc::Sender<()>,
    }

    fn open_gated(hub: &StreamHub, source: SourceId, bytes: Arc<[u8]>, fail: bool) -> Control {
        let (entered, wait) = mpsc::channel();
        let (proceed, release) = mpsc::channel();
        hub.open(
            Arc::new(GatedSource {
                memory: MemorySource::new(source, bytes),
                header: AtomicUsize::new(0),
                fail_first_header: fail,
                entered,
                release: Mutex::new(release),
            }),
            limits(),
        )
        .unwrap();
        Control {
            entered: wait,
            release: proceed,
        }
    }

    fn listen(hub: &StreamHub) -> (Consumer, mpsc::Receiver<()>) {
        let (sender, wake) = mpsc::channel();
        let consumer = hub
            .subscribe(Arc::new(move || {
                let _ = sender.send(());
            }))
            .unwrap();
        (consumer, wake)
    }

    fn no_wake(wake: &mpsc::Receiver<()>) {
        assert_eq!(
            wake.recv_timeout(QUIET),
            Err(mpsc::RecvTimeoutError::Timeout)
        );
    }

    fn no_event(consumer: &Consumer) {
        assert_eq!(
            consumer.drain(8, 64, |_| panic!("unexpected delivery")),
            DrainReport::default()
        );
    }

    struct OptionalProbe {
        retained: Mutex<Option<Reservation>>,
        attempted: mpsc::Sender<()>,
    }

    impl crate::streaming::budget::OptionalCpuRetention for OptionalProbe {
        fn detach(&self) -> bool {
            let _ = self.attempted.send(());
            let charge = self.retained.lock().unwrap().take();
            charge.is_some()
        }
    }

    #[test]
    fn optional_cpu_publication_rechecks_a_parked_aliased_budget_wait() {
        let hub = hub();
        let (consumer, wake) = listen(&hub);
        let budget = &consumer.budget();
        let (attempted, attempt) = mpsc::channel();
        let probe = Arc::new(OptionalProbe {
            retained: Mutex::new(None),
            attempted,
        });
        let erasure: Arc<dyn crate::streaming::budget::OptionalCpuRetention> = probe.clone();
        let retained = budget
            .reserve(Cost {
                cpu: 512,
                ..Cost::default()
            })
            .unwrap();
        assert!(budget.register_optional_cpu(&erasure));
        let free = budget.cap().cpu - budget.used().cpu;
        let first = Cost {
            cpu: free / 2,
            ..Cost::default()
        };
        let second = Cost {
            cpu: free - first.cpu + 1,
            ..Cost::default()
        };
        consumer
            .wake_on_budget_available(first, budget, second)
            .unwrap();
        attempt.recv_timeout(TIMEOUT).unwrap();
        assert!(wake.try_recv().is_err());

        *probe.retained.lock().unwrap() = Some(retained);
        budget.notify_optional_cpu_published();
        wake.recv_timeout(TIMEOUT).unwrap();
        let actual = budget.reserve(first.checked_add(second).unwrap()).unwrap();
        assert!(probe.retained.lock().unwrap().is_none());
        budget.unregister_optional_cpu(erasure.as_ref());
        drop(actual);
        no_wake(&wake);
    }

    #[test]
    fn cooked_read_waits_only_for_recoverable_optional_cpu() {
        for optional in [false, true] {
            let hub = hub();
            let (consumer, wake) = listen(&hub);
            let budget = consumer.budget();
            let source = source_id(94);
            hub.open(Arc::new(MemorySource::new(source, fixture())), limits())
                .unwrap();
            wake.recv_timeout(TIMEOUT).unwrap();
            assert_eq!(
                consumer
                    .drain(1, 0, |event| {
                        assert!(matches!(event, Event::Open { result: Ok(()), .. }));
                    })
                    .count,
                1
            );

            let cost = |cpu| Cost {
                cpu,
                ..Cost::default()
            };
            let read = 16
                + super::super::state::PAGE_OVERHEAD
                + consumer.capture_headroom(0, false).unwrap().cpu;
            let regular = budget.cap().cpu - budget.used().cpu - read;
            let filler = budget
                .reserve(cost(regular + u64::from(!optional)))
                .unwrap();
            let key = ResourceKey {
                source,
                key: Key {
                    asset: 1,
                    revision: 1,
                    variant: 0,
                    kind: 1,
                    part: 0,
                },
            };
            let target = TargetStamp {
                scene_id: 1,
                slot: 1,
                generation: 1,
                logical_revision: 1,
                device_generation: 1,
                request_epoch: 1,
            };

            let (attempted, attempt) = mpsc::channel();
            let probe: Arc<dyn crate::streaming::budget::OptionalCpuRetention> =
                Arc::new(OptionalProbe {
                    retained: Mutex::new(None),
                    attempted,
                });
            let pin = optional.then(|| {
                let charge = budget.reserve_optional_cpu(1).unwrap();
                assert!(budget.register_optional_cpu(&probe));
                charge
            });
            let request = consumer
                .request_cooked(key, target, Priority::DETAIL)
                .unwrap();
            if let Some(pin) = pin {
                attempt.recv_timeout(TIMEOUT).unwrap();
                assert!(wake.try_recv().is_err());
                budget.unregister_optional_cpu(probe.as_ref());
                assert_eq!(budget.room_and_optional_cpu().1, 1);
                assert_eq!(budget.room_and_optional_cpu().0.cpu + 1, read);
                no_wake(&wake);
                drop(pin);
            }
            wake.recv_timeout(TIMEOUT).unwrap();
            assert_eq!(
                consumer
                    .drain(1, 16, |event| {
                        let Event::Page {
                            request: actual,
                            result,
                            ..
                        } = event
                        else {
                            panic!("expected cooked page result");
                        };
                        assert_eq!(actual, request);
                        if optional {
                            assert_eq!(result.unwrap().bytes(), &[7; 16]);
                        } else {
                            assert!(matches!(result, Err(StreamError::Backpressure)));
                        }
                    })
                    .count,
                1
            );
            drop(filler);
            no_wake(&wake);
        }
    }

    #[test]
    fn mandatory_capture_and_open_reclaim_cpu_before_returning_capacity() {
        let hub = hub();
        let (consumer, wake) = listen(&hub);
        let budget = &consumer.budget();
        let (attempted, attempt) = mpsc::channel();
        let probe = Arc::new(OptionalProbe {
            retained: Mutex::new(None),
            attempted,
        });
        let erasure: Arc<dyn crate::streaming::budget::OptionalCpuRetention> = probe.clone();
        assert!(budget.register_optional_cpu(&erasure));

        let retained = Cost {
            cpu: 512,
            ..Cost::default()
        };
        *probe.retained.lock().unwrap() = Some(budget.reserve(retained).unwrap());
        let capture_headroom = consumer.capture_headroom(0, false).unwrap();
        let cap = budget.cap().cpu;
        let capture_bytes = cap - budget.used().cpu - capture_headroom.cpu + 1;
        let actual = consumer.reserve_capture(capture_bytes, 0, false).unwrap();
        attempt.try_recv().unwrap();
        assert!(probe.retained.lock().unwrap().is_none());
        drop(actual);

        *probe.retained.lock().unwrap() = Some(budget.reserve(retained).unwrap());
        let source = source_id(98);
        let pack_limits = limits();
        let peak = pack_limits.open_peak_bytes().unwrap()
            + super::super::state::Index::failure_bytes(pack_limits.max_entries as u64).unwrap();
        let filler = Cost {
            cpu: cap - budget.used().cpu - capture_headroom.cpu - peak + 1,
            ..Cost::default()
        };
        let filler = budget.reserve(filler).unwrap();
        hub.open(Arc::new(MemorySource::new(source, fixture())), pack_limits)
            .unwrap();
        attempt.try_recv().unwrap();
        assert!(probe.retained.lock().unwrap().is_none());
        wake.recv_timeout(TIMEOUT).unwrap();
        assert_eq!(
            consumer
                .drain(1, 0, |event| {
                    assert!(
                        matches!(event, Event::Open { source: id, result: Ok(()) } if id == source)
                    )
                })
                .count,
            1
        );
        drop(filler);
        budget.unregister_optional_cpu(erasure.as_ref());
        no_wake(&wake);
    }

    #[test]
    fn late_watchers_keep_independent_terminal_interests_without_open_events() {
        let hub = hub();
        let (ordinary, normal_wake) = listen(&hub);
        let valid = source_id(1);
        let invalid = source_id(2);
        let a = open_gated(&hub, valid, fixture(), false);
        a.entered.recv_timeout(TIMEOUT).unwrap();
        let b = open_gated(&hub, invalid, vec![0; 64].into(), false);
        let (late, wake) = listen(&hub);
        let (closing, closing_wake) = listen(&hub);
        let (query_only, query_wake) = listen(&hub);
        for _ in 0..5 {
            assert!(matches!(
                late.watch_source_status(valid),
                Some(SourceStatus::Opening)
            ));
            assert!(matches!(
                late.watch_source_status(invalid),
                Some(SourceStatus::Opening)
            ));
            assert!(matches!(
                ordinary.watch_source_status(valid),
                Some(SourceStatus::Opening)
            ));
            assert!(matches!(
                ordinary.watch_source_status(invalid),
                Some(SourceStatus::Opening)
            ));
        }
        assert!(late.watch_source_status(source_id(3)).is_none());
        assert!(matches!(
            closing.watch_source_status(valid),
            Some(SourceStatus::Opening)
        ));
        assert!(matches!(
            closing.watch_source_status(invalid),
            Some(SourceStatus::Opening)
        ));
        assert!(matches!(
            query_only.source_status(valid),
            Some(SourceStatus::Opening)
        ));
        closing.close();
        assert_eq!(hub.stats().deliveries, 2);

        a.release.send(()).unwrap();
        b.entered.recv_timeout(TIMEOUT).unwrap();
        wake.recv_timeout(TIMEOUT).unwrap();
        normal_wake.recv_timeout(TIMEOUT).unwrap();
        assert!(matches!(
            late.source_status(valid),
            Some(SourceStatus::Ready)
        ));
        assert!(matches!(
            late.source_status(invalid),
            Some(SourceStatus::Opening)
        ));
        assert_eq!(
            ordinary
                .drain(1, 0, |event| {
                    assert!(
                        matches!(event, Event::Open { source, result: Ok(()) } if source == valid)
                    );
                })
                .count,
            1
        );
        no_event(&late);
        assert!(wake.try_recv().is_err());

        b.release.send(()).unwrap();
        wake.recv_timeout(TIMEOUT).unwrap();
        normal_wake.recv_timeout(TIMEOUT).unwrap();
        assert!(matches!(
            late.watch_source_status(invalid),
            Some(SourceStatus::Failed(_))
        ));
        assert_eq!(
            ordinary
                .drain(1, 0, |event| {
                    assert!(
                        matches!(event, Event::Open { source, result: Err(_) } if source == invalid)
                    );
                })
                .count,
            1
        );
        no_event(&late);
        no_event(&closing);
        no_event(&query_only);
        assert_eq!(hub.stats().deliveries, 0);
        assert!(closing_wake.try_recv().is_err());
        assert!(query_wake.try_recv().is_err());

        let (after, after_wake) = listen(&hub);
        assert!(matches!(
            after.watch_source_status(valid),
            Some(SourceStatus::Ready)
        ));
        assert!(matches!(
            after.watch_source_status(invalid),
            Some(SourceStatus::Failed(_))
        ));
        let notifier = after.service_notifier();
        notifier();
        after_wake.recv_timeout(TIMEOUT).unwrap();
        // The worker has processed the new subscription and must remain quiet.
        assert!(after_wake.try_recv().is_err());
        assert!(normal_wake.try_recv().is_err());
        no_wake(&wake);
    }

    #[test]
    fn late_watch_survives_transient_retry_without_waking_on_attempt_failure() {
        let hub = hub();
        let id = source_id(1);
        let gate = open_gated(&hub, id, fixture(), true);
        assert_eq!(gate.entered.recv_timeout(TIMEOUT).unwrap(), 0);
        let (late, wake) = listen(&hub);
        assert!(matches!(
            late.watch_source_status(id),
            Some(SourceStatus::Opening)
        ));
        gate.release.send(()).unwrap();
        assert_eq!(gate.entered.recv_timeout(TIMEOUT).unwrap(), 1);
        assert!(wake.try_recv().is_err());
        assert_eq!(hub.stats().unknown_reads, 1);
        assert!(matches!(
            late.watch_source_status(id),
            Some(SourceStatus::Opening)
        ));
        gate.release.send(()).unwrap();
        wake.recv_timeout(TIMEOUT).unwrap();
        assert!(matches!(
            late.watch_source_status(id),
            Some(SourceStatus::Ready)
        ));
        no_event(&late);
        no_wake(&wake);
    }

    #[test]
    fn service_notifier_coalesces_on_worker_and_allows_callback_reentry() {
        let hub = Arc::new(hub());
        let gate = open_gated(&hub, source_id(1), fixture(), false);
        gate.entered.recv_timeout(TIMEOUT).unwrap();
        let caller = thread::current().id();
        let weak = Arc::downgrade(&hub);
        let (sender, wake) = mpsc::channel();
        let consumer = hub
            .subscribe(Arc::new(move || {
                let hub = weak.upgrade().unwrap();
                let stats = hub.stats();
                assert_eq!(stats.deliveries, 0);
                assert!(matches!(
                    hub.source_status(source_id(1)),
                    Some(SourceStatus::Ready)
                ));
                sender.send(thread::current().id()).unwrap();
            }))
            .unwrap();
        let notifier = consumer.service_notifier();
        thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..8 {
                        notifier();
                    }
                });
            }
        });
        assert!(wake.try_recv().is_err());
        gate.release.send(()).unwrap();
        assert_ne!(wake.recv_timeout(TIMEOUT).unwrap(), caller);
        no_event(&consumer);
        notifier();
        assert_ne!(wake.recv_timeout(TIMEOUT).unwrap(), caller);
        consumer.close();
        notifier();
        drop(hub);
        notifier();
        assert_eq!(
            wake.recv_timeout(QUIET),
            Err(mpsc::RecvTimeoutError::Timeout)
        );
    }

    fn page_cost(bytes: u64, slots: u32) -> Cost {
        Cost {
            gpu: bytes,
            staging: bytes * 2,
            slots,
            ..Cost::default()
        }
    }

    #[test]
    fn a_ready_small_page_wait_survives_larger_and_generic_waits_on_two_ledgers() {
        let hub = hub();
        let gate = open_gated(&hub, source_id(1), fixture(), false);
        gate.entered.recv_timeout(TIMEOUT).unwrap();
        let (consumer, wake) = listen(&hub);
        let global = consumer.budget();
        let device = budget();
        let gpu_pressure = Cost {
            gpu: 112,
            ..Cost::default()
        };
        let staging_pressure = Cost {
            staging: 128,
            ..Cost::default()
        };
        let mut held_global_gpu = global.reserve(gpu_pressure).unwrap();
        let held_device_gpu = device.reserve(gpu_pressure).unwrap();
        let held_global_staging = global.reserve(staging_pressure).unwrap();
        let held_device_staging = device.reserve(staging_pressure).unwrap();
        consumer
            .set_page_budget_wait(&device, Some(page_cost(16, 2)))
            .unwrap();

        drop(held_global_staging);
        drop(held_device_staging);
        // The smaller predicate already fits, but the worker has no chance to
        // claim it until the source returns. The larger arm cannot replace it.
        consumer
            .set_page_budget_wait(&device, Some(page_cost(20, 2)))
            .unwrap();
        let copy = Cost {
            gpu: 128,
            ..Cost::default()
        };
        consumer
            .wake_on_budget_available(copy, &device, copy)
            .unwrap();
        assert!(wake.try_recv().is_err());
        gate.release.send(()).unwrap();
        wake.recv_timeout(TIMEOUT).unwrap();

        drop(held_device_gpu);
        consumer
            .set_page_budget_wait(&device, Some(page_cost(20, 2)))
            .unwrap();
        no_wake(&wake);
        drop(
            held_global_gpu
                .split(Cost {
                    gpu: 4,
                    ..Cost::default()
                })
                .unwrap(),
        );
        wake.recv_timeout(TIMEOUT).unwrap();
        no_wake(&wake);
        drop(held_global_gpu);
        wake.recv_timeout(TIMEOUT).unwrap();
        no_wake(&wake);
        no_event(&consumer);
    }

    #[test]
    fn simultaneously_ready_service_page_and_generic_conditions_share_one_wake() {
        let hub = hub();
        let gate = open_gated(&hub, source_id(1), fixture(), false);
        gate.entered.recv_timeout(TIMEOUT).unwrap();
        let (consumer, wake) = listen(&hub);
        let device = budget();
        let hold = device
            .reserve(Cost {
                gpu: 128,
                ..Cost::default()
            })
            .unwrap();
        let generic = Cost {
            gpu: 128,
            ..Cost::default()
        };
        consumer
            .wake_on_budget_available(generic, &device, generic)
            .unwrap();
        consumer
            .set_page_budget_wait(&device, Some(page_cost(16, 2)))
            .unwrap();
        drop(hold);
        consumer.service_notifier()();
        gate.release.send(()).unwrap();
        wake.recv_timeout(TIMEOUT).unwrap();
        no_wake(&wake);
        no_event(&consumer);
    }

    #[test]
    fn slot_shape_waits_are_independent_and_none_clears_both() {
        let hub = hub();
        let device = budget();
        let (consumer, wake) = listen(&hub);
        let slot = Cost {
            slots: 63,
            ..Cost::default()
        };
        let staging = Cost {
            staging: 128,
            ..Cost::default()
        };
        let held_slot = device.reserve(slot).unwrap();
        let held_staging = device.reserve(staging).unwrap();
        consumer
            .set_page_budget_wait(&device, Some(page_cost(16, 2)))
            .unwrap();
        consumer
            .set_page_budget_wait(&device, Some(page_cost(20, 1)))
            .unwrap();
        drop(held_staging);
        wake.recv_timeout(TIMEOUT).unwrap();
        no_wake(&wake);
        drop(held_slot);
        wake.recv_timeout(TIMEOUT).unwrap();

        let new_staging = device.reserve(staging).unwrap();
        consumer
            .set_page_budget_wait(&device, Some(page_cost(16, 1)))
            .unwrap();
        consumer
            .set_page_budget_wait(&device, Some(page_cost(16, 2)))
            .unwrap();
        consumer.set_page_budget_wait(&device, None).unwrap();
        drop(new_staging);
        no_wake(&wake);
    }
}
