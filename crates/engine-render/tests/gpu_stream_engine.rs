//! Desktop streaming through the public Engine API and actual native submissions.

mod common;
#[path = "../examples/streaming/scene.rs"]
mod scene;

use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use engine_render::prelude::*;
use engine_render::streaming::{
    session::{SessionError, SessionLimits, StreamSession},
    Budget, Cost, MemorySource, Source, SourceId, StreamHub,
};
use engine_render::{FrameOutcome, OffscreenTarget, SkipReason};

use scene::{center, page, DETAIL, FALLBACK, PAGE_SIZE, ROOT, SOURCE};

const WAIT: Duration = Duration::from_secs(5);
const WIDTH: u32 = 65;
const HEIGHT: u32 = 17;
const COPY_BYTES: u64 = 512 * 17;

struct GatedSource {
    memory: MemorySource,
    entered: mpsc::SyncSender<()>,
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
        if offset == 224 {
            self.entered
                .send(())
                .map_err(|_| io::ErrorKind::Interrupted)?;
            self.release
                .lock()
                .unwrap()
                .recv_timeout(WAIT)
                .map_err(|_| io::ErrorKind::TimedOut)?;
        }
        self.memory.read_exact_at(offset, dst)
    }
}

fn pack_data() -> Vec<u8> {
    static ID: AtomicU64 = AtomicU64::new(0);
    let label = format!(
        "r6-engine-{}-{}.w3d",
        std::process::id(),
        ID.fetch_add(1, Ordering::Relaxed)
    );
    let file = std::env::var_os("CARGO_TARGET_DIR")
        .map_or_else(std::env::temp_dir, PathBuf::from)
        .join(label);
    scene::write_pack(&file).unwrap();
    let data = std::fs::read(&file).unwrap();
    std::fs::remove_file(file).unwrap();
    data
}

fn install(engine: &mut Engine, hub: &StreamHub, budget: Budget) -> BufferHandle {
    let thread = std::thread::current();
    let consumer = hub.subscribe(Arc::new(move || thread.unpark())).unwrap();
    engine
        .attach_streaming(StreamSession::new(consumer, budget, SessionLimits::default()).unwrap())
        .unwrap();
    scene::install(engine).unwrap()
}

fn open(hub: &StreamHub, data: Vec<u8>) {
    hub.open(
        Arc::new(MemorySource::new(SOURCE, data.into())),
        scene::pack_limits(),
    )
    .unwrap();
}

fn next_frame(engine: &mut Engine) -> RenderStats {
    let start = Instant::now();
    loop {
        if let FrameOutcome::Rendered(stats) = engine.render_frame(start.elapsed()).unwrap() {
            return stats;
        }
        let remaining = WAIT.saturating_sub(start.elapsed());
        assert!(!remaining.is_zero(), "stream did not request a frame");
        std::thread::park_timeout(
            engine
                .streaming_service_delay()
                .map_or(remaining, |delay| delay.min(remaining)),
        );
    }
}

fn tick(engine: &mut Engine) -> FrameOutcome {
    engine.render_frame(Duration::from_secs(1)).unwrap()
}

fn draw_color(engine: &Engine) -> [u8; 4] {
    center(&engine.read_headless_pixels().unwrap()).unwrap()
}

fn gpu_idle(engine: &Engine) {
    engine
        .device()
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
}

#[test]
fn two_desktop_engines_share_one_read_and_keep_independent_residents() {
    let (Some(mut first), Some(mut second)) =
        (common::engine(WIDTH, HEIGHT), common::engine(WIDTH, HEIGHT))
    else {
        return;
    };
    let global = Budget::new(scene::limits());
    let first_device = Budget::new(scene::limits());
    let second_device = Budget::new(scene::limits());
    let hub = StreamHub::new(global.clone(), scene::stream_limits()).unwrap();
    let a = install(&mut first, &hub, first_device.clone());
    let b = install(&mut second, &hub, second_device.clone());
    open(&hub, pack_data());
    next_frame(&mut first);
    next_frame(&mut second);
    assert_eq!(draw_color(&first), FALLBACK);
    assert_eq!(draw_color(&second), FALLBACK);

    let a = first.scene().scoped(a);
    let b = second.scene().scoped(b);
    first.bind_stream_buffer(a, page(0)).unwrap();
    second.bind_stream_buffer(b, page(0)).unwrap();
    first.service_streaming(8, 16);
    second.service_streaming(8, 16);
    next_frame(&mut first);
    next_frame(&mut second);
    assert_eq!(draw_color(&first), ROOT);
    assert_eq!(draw_color(&second), ROOT);
    assert_eq!(hub.stats().successful_reads, 3);
    assert_eq!(hub.stats().read_bytes, 240);
    assert_eq!(global.used().gpu, 2 * PAGE_SIZE);
    assert_eq!(first_device.used().gpu, PAGE_SIZE);
    assert_eq!(second_device.used().gpu, PAGE_SIZE);

    assert_eq!(first.trim_streaming(0), PAGE_SIZE);
    next_frame(&mut first);
    assert_eq!(draw_color(&first), FALLBACK);
    assert_eq!(draw_color(&second), ROOT);
    assert_eq!(first_device.used().gpu, 0);
    assert_eq!(second_device.used().gpu, PAGE_SIZE);
    assert_eq!(tick(&mut second), FrameOutcome::Skipped(SkipReason::Idle));
    drop(first);
    drop(second);
    assert_eq!(global.used().gpu, 0);
}

#[test]
fn temporary_device_budget_pressure_wakes_without_submitting_fallback_frames() {
    let Some(mut engine) = common::engine(WIDTH, HEIGHT) else {
        return;
    };
    let global = Budget::new(scene::limits());
    let device = Budget::new(Cost {
        gpu: PAGE_SIZE,
        ..scene::limits()
    });
    let hub = StreamHub::new(global, scene::stream_limits()).unwrap();
    let (wake, notified) = mpsc::channel();
    let consumer = hub
        .subscribe(Arc::new(move || {
            let _ = wake.send(());
        }))
        .unwrap();
    engine
        .attach_streaming(
            StreamSession::new(consumer, device.clone(), SessionLimits::default()).unwrap(),
        )
        .unwrap();
    let buffer = scene::install(&mut engine).unwrap();
    next_frame(&mut engine);
    let blocker = device
        .reserve(Cost {
            gpu: PAGE_SIZE,
            ..Cost::default()
        })
        .unwrap();
    open(&hub, pack_data());
    let buffer = engine.scene().scoped(buffer);
    engine.bind_stream_buffer(buffer, page(0)).unwrap();
    let start = Instant::now();
    while engine.streaming_stats().unwrap().ready_buffers == 0 {
        assert_eq!(tick(&mut engine), FrameOutcome::Skipped(SkipReason::Idle));
        assert!(start.elapsed() < WAIT);
        if engine.streaming_stats().unwrap().ready_buffers == 0 {
            notified.recv_timeout(WAIT).unwrap();
        }
    }
    assert_eq!(engine.streaming_service_delay(), None);
    assert_eq!(engine.submissions(), 1);
    while notified.try_recv().is_ok() {}
    drop(blocker);
    notified
        .recv_timeout(WAIT)
        .expect("one-shot budget wake with no other work");
    assert!(matches!(tick(&mut engine), FrameOutcome::Rendered(_)));
    assert_eq!(draw_color(&engine), ROOT);
    assert_eq!(engine.submissions(), 2);
}

#[test]
fn late_page_does_not_overwrite_a_cpu_write_or_schedule_a_redraw() {
    let Some(mut engine) = common::engine(WIDTH, HEIGHT) else {
        return;
    };
    let hub = StreamHub::new(Budget::new(scene::limits()), scene::stream_limits()).unwrap();
    let handle = install(&mut engine, &hub, Budget::new(scene::limits()));
    next_frame(&mut engine);
    let scoped = engine.scene().scoped(handle);
    let (entered, reading) = mpsc::sync_channel(1);
    let (release, blocked) = mpsc::sync_channel(1);
    hub.open(
        Arc::new(GatedSource {
            memory: MemorySource::new(SOURCE, pack_data().into()),
            entered,
            release: Mutex::new(blocked),
        }),
        scene::pack_limits(),
    )
    .unwrap();
    engine.bind_stream_buffer(scoped, page(0)).unwrap();
    let start = Instant::now();
    loop {
        assert_eq!(tick(&mut engine), FrameOutcome::Skipped(SkipReason::Idle));
        if reading.try_recv().is_ok() {
            break;
        }
        assert!(start.elapsed() < WAIT);
        std::thread::park_timeout(Duration::from_millis(5));
    }

    let yellow = [255, 255, 0, 255];
    engine
        .scene_mut()
        .update_buffer(handle, 0, &scene::color_bytes(yellow))
        .unwrap();
    assert!(matches!(tick(&mut engine), FrameOutcome::Rendered(_)));
    release.send(()).unwrap();
    let start = Instant::now();
    while hub.stats().jobs != 0 {
        assert_eq!(tick(&mut engine), FrameOutcome::Skipped(SkipReason::Idle));
        assert!(start.elapsed() < WAIT);
        std::thread::park_timeout(Duration::from_millis(5));
    }
    assert_eq!(tick(&mut engine), FrameOutcome::Skipped(SkipReason::Idle));
    assert_eq!(draw_color(&engine), yellow);
    assert_eq!(engine.streaming_stats().unwrap().bindings, 0);
    assert_eq!(engine.submissions(), 2);
}

#[test]
fn offscreen_paths_charge_one_padded_copy_until_ticket_release() {
    let Some(mut engine) = common::engine(WIDTH, HEIGHT) else {
        return;
    };
    let global = Budget::new(scene::limits());
    let device = Budget::new(Cost {
        gpu: COPY_BYTES + 2 * PAGE_SIZE,
        ..scene::limits()
    });
    let hub = StreamHub::new(global.clone(), scene::stream_limits()).unwrap();
    let buffer = install(&mut engine, &hub, device.clone());
    open(&hub, pack_data());
    let buffer = engine.scene().scoped(buffer);
    let target = OffscreenTarget::new(
        engine.device(),
        WIDTH,
        HEIGHT,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .unwrap();
    engine.bind_stream_buffer(buffer, page(0)).unwrap();
    let start = Instant::now();
    while engine.streaming_stats().unwrap().ready_buffers == 0 {
        engine.service_streaming(8, 16);
        assert!(start.elapsed() < WAIT);
        std::thread::park_timeout(Duration::from_millis(5));
    }
    engine.render_to(&target).unwrap();
    assert_eq!(
        center(&target.read_pixels(engine.device(), engine.queue()).unwrap()).unwrap(),
        ROOT
    );
    engine.bind_stream_buffer(buffer, page(1)).unwrap();
    let start = Instant::now();
    while engine.streaming_stats().unwrap().ready_buffers == 0 {
        engine.service_streaming(8, 16);
        assert!(start.elapsed() < WAIT);
        std::thread::park_timeout(Duration::from_millis(5));
    }
    let mut copy = engine.begin_render_to_image(WIDTH, HEIGHT).unwrap();
    gpu_idle(&engine);
    assert_eq!(device.used().gpu, PAGE_SIZE + COPY_BYTES);
    assert_eq!(global.used().gpu, PAGE_SIZE + COPY_BYTES);
    assert_eq!(device.used().staging, 0);
    let submissions = engine.submissions();
    assert!(engine.begin_render_to_image(WIDTH, HEIGHT).is_err());
    assert_eq!(engine.submissions(), submissions);
    let image = copy.wait(engine.device(), WAIT).unwrap().unwrap();
    assert_eq!(center(&image).unwrap(), DETAIL);
    assert_eq!(device.used().gpu, PAGE_SIZE);

    let image = engine.render_to_image(WIDTH, HEIGHT).unwrap();
    assert_eq!(center(&image).unwrap(), DETAIL);
    assert_eq!(device.used().gpu, PAGE_SIZE);
    assert_eq!(device.peak().gpu, COPY_BYTES + 2 * PAGE_SIZE);
}

#[test]
fn real_copy_can_retire_after_both_ticket_and_engine_drop() {
    let Some(mut engine) = common::engine(WIDTH, HEIGHT) else {
        return;
    };
    let device_budget = Budget::new(scene::limits());
    let hub = StreamHub::new(Budget::new(scene::limits()), scene::stream_limits()).unwrap();
    install(&mut engine, &hub, device_budget.clone());
    let device = engine.device().clone();
    let queue = engine.queue().clone();
    let ticket = engine.begin_render_to_image(WIDTH, HEIGHT).unwrap();
    drop(ticket);
    drop(engine);
    assert_eq!(
        device_budget.used().gpu,
        COPY_BYTES,
        "the GPU copy has not been observed"
    );
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    assert_eq!(device_budget.used().gpu, 0);
    assert_eq!(device_budget.used().slots, 0);
    drop(queue);
}

#[test]
fn explicit_device_destruction_retires_only_the_old_generation() {
    let Some(mut engine) = common::engine(WIDTH, HEIGHT) else {
        return;
    };
    let hub = StreamHub::new(Budget::new(scene::limits()), scene::stream_limits()).unwrap();
    let old_budget = Budget::new(scene::limits());
    let buffer = install(&mut engine, &hub, old_budget.clone());
    let buffer = engine.scene().scoped(buffer);
    open(&hub, pack_data());
    next_frame(&mut engine);
    engine.bind_stream_buffer(buffer, page(0)).unwrap();
    next_frame(&mut engine);
    let ticket = engine.begin_render_to_image(WIDTH, HEIGHT).unwrap();
    let old = engine.device().clone();
    old.destroy();
    assert!(
        !engine.context().is_device_lost(),
        "destroy is only a request until observed"
    );
    old.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    assert!(engine.context().is_device_lost());
    let reason = engine.context().errors().device_lost_reason().unwrap();
    assert!(reason.starts_with("Destroyed"), "{reason}");
    assert!(matches!(
        engine.render_frame(Duration::ZERO),
        Err(RenderError::DeviceLost)
    ));
    assert_eq!(engine.streaming_stats().unwrap().held_frames, 0);

    engine.recover_device().unwrap();
    assert!(matches!(
        engine.bind_stream_buffer(buffer, page(0)),
        Err(SessionError::WrongDevice)
    ));
    let new_budget = Budget::new(scene::limits());
    engine.replace_streaming_device(new_budget.clone()).unwrap();
    next_frame(&mut engine);
    assert_eq!(draw_color(&engine), FALLBACK);
    engine.bind_stream_buffer(buffer, page(0)).unwrap();
    next_frame(&mut engine);
    assert_eq!(draw_color(&engine), ROOT);
    drop(ticket);
    assert_eq!(old_budget.used().gpu, 0);
    assert_eq!(new_budget.used().gpu, PAGE_SIZE);
}

#[test]
fn corrupt_upgrade_keeps_the_previous_resident_until_explicit_unbind() {
    let Some(mut engine) = common::engine(WIDTH, HEIGHT) else {
        return;
    };
    let hub = StreamHub::new(Budget::new(scene::limits()), scene::stream_limits()).unwrap();
    let handle = install(&mut engine, &hub, Budget::new(scene::limits()));
    let mut data = pack_data();
    data[240] ^= 1;
    open(&hub, data);
    next_frame(&mut engine);
    let buffer = engine.scene().scoped(handle);
    engine.bind_stream_buffer(buffer, page(0)).unwrap();
    next_frame(&mut engine);
    assert_eq!(draw_color(&engine), ROOT);
    engine.bind_stream_buffer(buffer, page(1)).unwrap();
    let start = Instant::now();
    loop {
        assert_eq!(tick(&mut engine), FrameOutcome::Skipped(SkipReason::Idle));
        let status = hub.stats();
        if status.read_bytes == 256 && status.jobs == 0 && status.deliveries == 0 {
            break;
        }
        assert!(start.elapsed() < WAIT);
        std::thread::park_timeout(Duration::from_millis(5));
    }
    assert_eq!(engine.submissions(), 2);
    assert_eq!(draw_color(&engine), ROOT);
    assert!(engine.unbind_stream_buffer(buffer));
    next_frame(&mut engine);
    assert_eq!(draw_color(&engine), FALLBACK);
}

#[test]
fn refused_image_preserves_the_blocked_page_wake() {
    let Some(mut engine) = common::engine(WIDTH, HEIGHT) else {
        return;
    };
    let ledger = Budget::new(scene::limits());
    let hub = StreamHub::new(Budget::new(scene::limits()), scene::stream_limits()).unwrap();
    let (wake, notified) = mpsc::channel();
    let consumer = hub
        .subscribe(Arc::new(move || {
            let _ = wake.send(());
        }))
        .unwrap();
    engine
        .attach_streaming(
            StreamSession::new(consumer, ledger.clone(), SessionLimits::default()).unwrap(),
        )
        .unwrap();
    let buffer = scene::install(&mut engine).unwrap();
    next_frame(&mut engine);

    let gpu = ledger
        .reserve(Cost {
            gpu: ledger.cap().gpu - PAGE_SIZE,
            ..Cost::default()
        })
        .unwrap();
    let staging = ledger
        .reserve(Cost {
            staging: ledger.cap().staging,
            ..Cost::default()
        })
        .unwrap();
    open(&hub, pack_data());
    let buffer = engine.scene().scoped(buffer);
    engine.bind_stream_buffer(buffer, page(0)).unwrap();
    let start = Instant::now();
    while engine.streaming_stats().unwrap().ready_buffers == 0 {
        assert_eq!(tick(&mut engine), FrameOutcome::Skipped(SkipReason::Idle));
        if engine.streaming_stats().unwrap().ready_buffers == 0 {
            notified
                .recv_timeout(WAIT.saturating_sub(start.elapsed()))
                .unwrap();
        }
    }
    while notified.try_recv().is_ok() {}
    assert_eq!(engine.streaming_service_delay(), None);
    assert!(engine.begin_render_to_image(WIDTH, HEIGHT).is_err());
    assert_eq!(engine.submissions(), 1);

    // The page fits on release of staging alone. The image remains refused.
    drop(staging);
    notified
        .recv_timeout(WAIT)
        .expect("staging release must wake the blocked page");
    assert!(matches!(tick(&mut engine), FrameOutcome::Rendered(_)));
    assert_eq!(draw_color(&engine), ROOT);
    assert_eq!(engine.submissions(), 2);
    assert!(engine.begin_render_to_image(WIDTH, HEIGHT).is_err());
    assert_eq!(engine.submissions(), 2);
    drop(gpu);
    assert_eq!(
        notified.recv_timeout(Duration::from_millis(100)),
        Err(mpsc::RecvTimeoutError::Timeout),
        "explicit image retry must not install an idle wake"
    );
    let image = engine.render_to_image(WIDTH, HEIGHT).unwrap();
    assert_eq!(center(&image).unwrap(), ROOT);
    assert_eq!(engine.submissions(), 3);
}

#[test]
fn one_frame_limit_supports_first_image_upload_and_image_replacement() {
    let Some(mut engine) = common::engine(WIDTH, HEIGHT) else {
        return;
    };
    let global = Budget::new(scene::limits());
    let device = Budget::new(scene::limits());
    let hub = StreamHub::new(global.clone(), scene::stream_limits()).unwrap();
    let (wake, notified) = mpsc::channel();
    let consumer = hub
        .subscribe(Arc::new(move || {
            let _ = wake.send(());
        }))
        .unwrap();
    let mut limits = SessionLimits::default();
    limits.max_frames = 1;
    engine
        .attach_streaming(StreamSession::new(consumer, device.clone(), limits).unwrap())
        .unwrap();
    let buffer = scene::install(&mut engine).unwrap();
    let buffer = engine.scene().scoped(buffer);
    engine.bind_stream_buffer(buffer, page(0)).unwrap();
    assert_eq!(
        center(&engine.render_to_image(WIDTH, HEIGHT).unwrap()).unwrap(),
        FALLBACK
    );
    open(&hub, pack_data());

    let wait_page = |engine: &mut Engine| {
        let start = Instant::now();
        loop {
            engine.service_streaming(8, PAGE_SIZE);
            if engine.streaming_stats().unwrap().ready_buffers == 1 {
                break;
            }
            notified
                .recv_timeout(WAIT.saturating_sub(start.elapsed()))
                .unwrap();
        }
    };
    wait_page(&mut engine);
    assert_eq!(
        center(&engine.render_to_image(WIDTH, HEIGHT).unwrap()).unwrap(),
        ROOT
    );
    assert_eq!(device.peak().gpu, COPY_BYTES + PAGE_SIZE);
    assert_eq!(device.peak().staging, 2 * PAGE_SIZE);
    assert_eq!(device.peak().slots, 3);
    assert_eq!(engine.streaming_stats().unwrap().held_frames, 0);
    assert_eq!(engine.streaming_stats().unwrap().resident_buffers, 1);

    engine.bind_stream_buffer(buffer, page(1)).unwrap();
    wait_page(&mut engine);
    assert_eq!(
        center(&engine.render_to_image(WIDTH, HEIGHT).unwrap()).unwrap(),
        DETAIL
    );
    assert_eq!(global.peak().gpu, COPY_BYTES + 2 * PAGE_SIZE);
    assert_eq!(device.peak().gpu, COPY_BYTES + 2 * PAGE_SIZE);
    assert_eq!(device.peak().slots, 4);

    assert!(matches!(tick(&mut engine), FrameOutcome::Rendered(_)));
    assert_eq!(draw_color(&engine), DETAIL);
    assert_eq!(
        center(&engine.render_to_image(WIDTH, HEIGHT).unwrap()).unwrap(),
        DETAIL
    );
    assert_eq!(engine.submissions(), 5);
    assert_eq!(tick(&mut engine), FrameOutcome::Skipped(SkipReason::Idle));
    assert_eq!(engine.streaming_service_delay(), None);
}

#[test]
fn partial_allowance_schedules_one_more_useful_frame_after_completion() {
    let Some(mut engine) = common::engine(WIDTH, HEIGHT) else {
        return;
    };
    let hub = StreamHub::new(Budget::new(scene::limits()), scene::stream_limits()).unwrap();
    let first = install(&mut engine, &hub, Budget::new(scene::limits()));
    let second = engine.scene_mut().add_buffer(scene::color_bytes(FALLBACK));
    next_frame(&mut engine);
    engine
        .renderer_mut()
        .set_stream_upload_allowance(Some(PAGE_SIZE));
    open(&hub, pack_data());
    engine
        .bind_stream_buffer(engine.scene().scoped(first), page(0))
        .unwrap();
    engine
        .bind_stream_buffer(engine.scene().scoped(second), page(1))
        .unwrap();
    let start = Instant::now();
    while engine.streaming_stats().unwrap().ready_buffers != 2 {
        engine.service_streaming(8, 2 * PAGE_SIZE);
        assert!(start.elapsed() < WAIT);
        std::thread::park_timeout(Duration::from_millis(5));
    }
    assert!(matches!(tick(&mut engine), FrameOutcome::Rendered(_)));
    gpu_idle(&engine);
    assert_eq!(engine.streaming_stats().unwrap().resident_buffers, 1);
    assert_eq!(engine.streaming_service_delay(), Some(Duration::ZERO));
    assert!(matches!(tick(&mut engine), FrameOutcome::Rendered(_)));
    gpu_idle(&engine);
    assert_eq!(engine.streaming_stats().unwrap().resident_buffers, 2);
    assert_eq!(engine.streaming_service_delay(), None);
    assert_eq!(tick(&mut engine), FrameOutcome::Skipped(SkipReason::Idle));
    assert_eq!(engine.submissions(), 3);
}

struct ClearAfterFrame;

impl engine_render::FrameHooks for ClearAfterFrame {
    fn stages(&mut self) -> engine_render::FrameStages {
        engine_render::FrameStages::NONE.with(engine_render::FrameStage::AfterFrame)
    }

    fn encode_stage(
        &mut self,
        _: engine_render::FrameStage,
        context: &mut engine_render::FrameContext<'_>,
    ) -> Result<(), String> {
        use engine_render::ext::{ColorAttachment, RenderPassDesc};

        let pass = context.encoder.render_pass(&RenderPassDesc {
            label: Some("final output clear before stream copy"),
            color: &[Some(ColorAttachment {
                view: context.output_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil: None,
        });
        assert!(pass.is_recording());
        Ok(())
    }
}

#[test]
fn streamed_copy_runs_after_the_last_hook_command_buffer() {
    let Some(mut engine) = common::engine(WIDTH, HEIGHT) else {
        return;
    };
    let hub = StreamHub::new(Budget::new(scene::limits()), scene::stream_limits()).unwrap();
    let buffer = install(&mut engine, &hub, Budget::new(scene::limits()));
    open(&hub, pack_data());
    engine
        .bind_stream_buffer(engine.scene().scoped(buffer), page(0))
        .unwrap();
    let start = Instant::now();
    while engine.streaming_stats().unwrap().ready_buffers == 0 {
        engine.service_streaming(8, PAGE_SIZE);
        assert!(start.elapsed() < WAIT);
        std::thread::park_timeout(Duration::from_millis(5));
    }
    engine.set_hooks(Box::new(ClearAfterFrame));
    let image = engine.render_to_image(WIDTH, HEIGHT).unwrap();
    assert_eq!(center(&image).unwrap(), [255, 255, 255, 255]);
    assert_eq!(engine.streaming_stats().unwrap().resident_buffers, 1);
    assert_eq!(engine.submissions(), 1);
    assert!(engine.take_errors().is_empty());
}
