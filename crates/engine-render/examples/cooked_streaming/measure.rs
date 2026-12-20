//! Stable-view timing isolated from source and image diagnostics.

use std::sync::mpsc;
use std::time::{Duration, Instant};

use engine_render::{Engine, FrameOutcome, RenderStats, wgpu};

use crate::Result;
use crate::playback::{Player, wait_until};

const DEADLINE: Duration = Duration::from_secs(12);
const WARMUP: u32 = 192;

pub(crate) fn run(player: &mut Player, frames: u32) -> Result<()> {
    let timing_start = Instant::now();
    for _ in 0..WARMUP {
        next_frame(&mut player.engine, timing_start, None)?;
    }
    wait_gpu(player.engine.device())?;
    let queries = player
        .engine
        .device()
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY)
        .then(|| {
            player
                .engine
                .device()
                .create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("cooked playback main pass"),
                    ty: wgpu::QueryType::Timestamp,
                    count: frames * 2,
                })
        });
    let initial_bytes = player
        .engine
        .texture_stats()
        .ok_or("missing stream stats")?
        .submitted_bytes;
    let mut timings = Vec::with_capacity(frames as usize);
    for index in 0..frames {
        timings.push(next_frame(
            &mut player.engine,
            timing_start,
            queries.as_ref().map(|queries| (queries, index)),
        )?);
    }
    let complete = Instant::now();
    wait_gpu(player.engine.device())?;
    println!(
        "timing_batch\tsamples={frames}\twarmup={WARMUP}\tgpu_method={}\tfence_wait_ns={}\tresolve=diagnostic",
        if queries.is_some() {
            "native-timestamps"
        } else {
            "unavailable-cpu-wall-only"
        },
        complete.elapsed().as_nanos()
    );
    let gpu = queries
        .map(|queries| read_gpu(&player.engine, queries, frames))
        .transpose()?;
    for (index, (stats, cpu)) in timings.into_iter().enumerate() {
        let gpu = gpu
            .as_ref()
            .map_or_else(|| String::from("NA"), |values| values[index].to_string());
        println!(
            "timing\tindex={index}\tcpu_ns={}\tencode_ns={}\tsubmit_ns={}\tgpu_main_ns={gpu}\tstaged_all={}",
            cpu.as_nanos(),
            stats.encode_time.as_nanos(),
            stats.submit_time.as_nanos(),
            stats.upload_bytes
        );
    }
    if player
        .engine
        .texture_stats()
        .ok_or("missing stream stats")?
        .submitted_bytes
        != initial_bytes
    {
        return Err("settled measurement unexpectedly uploaded cooked textures".into());
    }
    Ok(())
}

fn next_frame(
    engine: &mut Engine,
    start: Instant,
    query: Option<(&wgpu::QuerySet, u32)>,
) -> Result<(RenderStats, Duration)> {
    let deadline = Instant::now() + DEADLINE;
    engine.request_frame();
    loop {
        if let Some((queries, index)) = query
            && !engine
                .renderer_mut()
                .write_main_pass_timestamps(queries, index * 2)
        {
            return Err("the renderer refused supported timestamp instrumentation".into());
        }
        let sample = Instant::now();
        if let FrameOutcome::Rendered(stats) = engine.render_frame(start.elapsed())? {
            return Ok((stats, sample.elapsed()));
        }
        wait_until(engine, deadline, "measured frame")?;
    }
}

fn wait_gpu(device: &wgpu::Device) -> Result<()> {
    device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: Some(DEADLINE),
    })?;
    Ok(())
}

fn read_gpu(engine: &Engine, queries: wgpu::QuerySet, frames: u32) -> Result<Vec<u64>> {
    let device = engine.device();
    let queue = engine.queue();
    let bytes = u64::from(frames) * 16;
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cooked playback timestamp buffer"),
            size: bytes,
            usage,
            mapped_at_creation: false,
        })
    };
    let resolved = buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
    let readback = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
    let mut commands = device.create_command_encoder(&Default::default());
    commands.resolve_query_set(&queries, 0..frames * 2, &resolved, 0);
    commands.copy_buffer_to_buffer(&resolved, 0, &readback, 0, bytes);
    let submission = queue
        .submit([commands.finish()])
        .ok_or("timestamp resolve not submitted")?;
    let (send, recv) = mpsc::sync_channel(1);
    readback.map_async(wgpu::MapMode::Read, .., move |result| {
        let _ = send.send(result);
    });
    device.poll(wgpu::PollType::Wait {
        submission_index: Some(submission),
        timeout: Some(DEADLINE),
    })?;
    recv.try_recv()??;
    let mapped = readback.slice(..).get_mapped_range()?;
    let period = f64::from(queue.get_timestamp_period());
    let mut previous_end = 0;
    mapped
        .as_chunks::<16>()
        .0
        .iter()
        .enumerate()
        .map(|(index, pair)| {
            let start = u64::from_le_bytes(pair[..8].try_into()?);
            let end = u64::from_le_bytes(pair[8..].try_into()?);
            if start == 0 || end <= start || start < previous_end {
                return Err(
                    format!("invalid native timestamp pair {index}: {start}..{end}").into(),
                );
            }
            previous_end = end;
            Ok(((end - start) as f64 * period).round() as u64)
        })
        .collect()
}
