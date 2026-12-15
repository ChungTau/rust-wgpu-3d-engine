//! GPU tests of GPU timing: the engine's main-pass time, and the renderer's timestamps written
//! into a caller's buffer.

mod common;

use std::time::Duration;

use common::*;
use engine_render::prelude::*;
use engine_render::{NoHooks, RenderSettings};

fn timed_engine(gpu_timing: bool) -> Option<Engine> {
    timed_engine_with(gpu_timing, RenderSettings::default())
}

fn timed_engine_with(gpu_timing: bool, render: RenderSettings) -> Option<Engine> {
    let gpu = GpuConfig {
        timestamp_queries: true,
        ..GpuConfig::default()
    };
    let config = EngineConfig {
        headless_size: (256, 256),
        gpu_timing,
        render,
        ..EngineConfig::default()
    };
    engine_from(&gpu, config)
}

fn populate(engine: &mut Engine) {
    let scene = engine.scene_mut();
    let mesh = scene
        .add_mesh(engine_core::primitives::uv_sphere(0.5, 32, 16))
        .expect("mesh");
    let material = scene
        .add_material(Material::lit(Color::rgb(0.8, 0.4, 0.2)))
        .expect("material");
    for i in 0..64 {
        let (x, y) = ((i % 8) as f32 - 3.5, (i / 8) as f32 - 3.5);
        scene.add_node(
            Node::new(mesh, material)
                .with_transform(Mat4::from_translation(Vec3::new(x, y, -10.0))),
        );
    }
}

/// Renders up to `frames` frames, waiting for the GPU after each, and returns every frame's
/// reading.
fn readings(engine: &mut Engine, frames: usize) -> Vec<Option<Duration>> {
    let target = OffscreenTarget::new(
        engine.device(),
        256,
        256,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .expect("target");
    (0..frames)
        .map(|_| {
            let stats = engine.render_to(&target).expect("render");
            engine.context().wait_idle().expect("wait");
            stats.gpu_main_pass_time
        })
        .collect()
}

#[test]
fn the_engine_reports_its_main_pass_gpu_time() {
    let Some(mut engine) = timed_engine(true) else {
        return;
    };
    populate(&mut engine);
    let supported = engine.context().capabilities().timestamp_queries;
    let readings = readings(&mut engine, 12);
    if !supported {
        eprintln!("SKIPPED timing (the device has no TIMESTAMP_QUERY)");
        assert!(readings.iter().all(Option::is_none), "{readings:?}");
        return;
    }
    // The first frame has no reading yet: readings arrive after the frame that wrote them.
    assert_eq!(readings[0], None);
    let measured: Vec<Duration> = readings.iter().flatten().copied().collect();
    assert!(measured.len() >= 8, "{readings:?}");
    for time in &measured {
        assert!(
            *time > Duration::ZERO && *time < Duration::from_secs(1),
            "{readings:?}"
        );
    }
    println!(
        "main pass GPU time, 64 spheres at 256x256: {:?}",
        measured.last()
    );

    // Device recovery starts a new timer, which measures again.
    engine.recover_device().expect("recover");
    let again = self::readings(&mut engine, 6);
    assert!(again.iter().flatten().count() >= 3, "{again:?}");
}

#[test]
fn the_timed_span_starts_at_the_depth_prepass() {
    let render = RenderSettings {
        depth_prepass: true,
        ..RenderSettings::default()
    };
    let Some(mut engine) = timed_engine_with(true, render) else {
        return;
    };
    populate(&mut engine);
    if !engine.context().capabilities().timestamp_queries {
        eprintln!("SKIPPED timing (the device has no TIMESTAMP_QUERY)");
        return;
    }
    let readings = readings(&mut engine, 8);
    assert!(engine.take_errors().is_empty());
    let measured: Vec<Duration> = readings.iter().flatten().copied().collect();
    assert!(measured.len() >= 5, "{readings:?}");
    assert!(
        measured
            .iter()
            .all(|t| *t > Duration::ZERO && *t < Duration::from_secs(1)),
        "{readings:?}"
    );
}

#[test]
fn timing_is_off_by_default() {
    let Some(mut engine) = timed_engine(false) else {
        return;
    };
    populate(&mut engine);
    assert!(readings(&mut engine, 4).iter().all(Option::is_none));
}

#[test]
fn the_renderer_writes_timestamps_into_the_callers_queries() {
    let Some(engine) = timed_engine(false) else {
        return;
    };
    let device = engine.device().clone();
    let queue = engine.queue().clone();
    let supported = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    if !supported {
        eprintln!("SKIPPED timestamps (the device has no TIMESTAMP_QUERY)");
    }
    let mut renderer = Renderer::new(&device, RenderSettings::default());
    let mut scene = Scene::new();
    let mesh = scene
        .add_mesh(engine_core::primitives::cube(1.0))
        .expect("mesh");
    let material = scene
        .add_material(Material::lit(Color::WHITE))
        .expect("material");
    scene.add_node(Node::new(mesh, material));
    let target =
        OffscreenTarget::new(&device, 64, 64, wgpu::TextureFormat::Rgba8UnormSrgb).expect("target");
    let mut uploads = UploadQueue::new();
    let mut encode = |renderer: &mut Renderer| {
        let encoded = renderer
            .encode(
                &device,
                &mut scene,
                &target.frame_target(),
                &mut NoHooks,
                &mut uploads,
            )
            .expect("encode");
        uploads.flush(&queue);
        queue.submit([encoded.commands]);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        encoded.stats
    };
    if !supported {
        // Nothing to write into: no query set can be made; the request is refused.
        assert_eq!(encode(&mut renderer).gpu_main_pass_time, None);
        return;
    }
    let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("test timestamps"),
        ty: wgpu::QueryType::Timestamp,
        count: 4,
    });
    // Two frames: the first into queries 2 and 3, the second (not timed) leaves them alone.
    assert!(renderer.write_main_pass_timestamps(&queries, 2));
    let stats = encode(&mut renderer);
    assert_eq!(
        stats.gpu_main_pass_time, None,
        "the renderer never reads them"
    );
    let first = resolve(&device, &queue, &queries);
    encode(&mut renderer);
    let again = resolve(&device, &queue, &queries);
    assert_eq!(first, again, "an untimed frame writes no timestamps");
    let (start, end) = (first[2], first[3]);
    assert!(end > start && start > 0, "{first:?}");
    let nanos = (end - start) as f64 * f64::from(queue.get_timestamp_period());
    assert!(nanos > 0.0 && nanos < 1e9, "{nanos} ns");
}

/// The four timestamps of `queries`, resolved and read back after all submitted work.
fn resolve(device: &wgpu::Device, queue: &wgpu::Queue, queries: &wgpu::QuerySet) -> [u64; 4] {
    let resolved = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 32,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 32,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.resolve_query_set(queries, 0..4, &resolved, 0);
    encoder.copy_buffer_to_buffer(&resolved, 0, &readback, 0, 32);
    queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |result| result.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let view = readback.slice(..).get_mapped_range().expect("mapped");
    std::array::from_fn(|i| u64::from_le_bytes(view[i * 8..i * 8 + 8].try_into().expect("8 bytes")))
}
