//! `cargo run --release -p engine-examples --bin benchmark [-- OPTIONS]`
//!
//! Headless measurements of the engine on the local GPU. Frame metrics are
//! the median of M samples taken after N warm-up frames; nothing is
//! hard-coded, every number is measured on this machine when the tool
//! runs. Prints a Markdown table (and, with `--json PATH`, writes JSON).

mod scenes;

use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use engine_core::ImageData;
use engine_render::{
    Engine, EngineConfig, FrameOutcome, GpuConfig, RenderMode, RenderSettings, RenderStats,
    ResourceCounts, Scene, TextureOptions, ToneMapping, wgpu,
};
use examples_common::mem::{format_mib, resident_set_size};
use examples_common::{Args, ExampleError, Size};

const USAGE: &str = "\
Usage: benchmark [OPTIONS]

  --warmup N             warm-up frames before sampling (default 20)
  --samples M            samples per frame metric (default 150)
  --cold-samples K       samples of initialisation / first frame (default 10)
  --frames F             frames per continuous-throughput run (default 600)
  --size WxH             render target size (default 1920x1080)
  --msaa S               requested MSAA sample count (default 4)
  --json PATH            also write the results as JSON";

/// Benchmark parameters.
#[derive(Clone, Copy, Debug)]
struct Config {
    warmup: u32,
    samples: u32,
    cold_samples: u32,
    frames: u32,
    size: Size,
    msaa: u32,
}

/// One result row.
#[derive(Clone, Debug)]
struct Row {
    name: String,
    unit: &'static str,
    median: f64,
    min: f64,
    max: f64,
    samples: usize,
    note: String,
}

impl Row {
    /// A row from duration samples, in milliseconds.
    fn ms(name: &str, samples: &[Duration], note: impl Into<String>) -> Self {
        let values: Vec<f64> = samples.iter().map(|d| d.as_secs_f64() * 1e3).collect();
        Self::values(name, "ms", &values, note)
    }

    fn values(name: &str, unit: &'static str, values: &[f64], note: impl Into<String>) -> Self {
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        let n = sorted.len();
        let median = match n {
            0 => f64::NAN,
            _ if n % 2 == 1 => sorted[n / 2],
            _ => (sorted[n / 2 - 1] + sorted[n / 2]) * 0.5,
        };
        Self {
            name: name.to_owned(),
            unit,
            median,
            min: sorted.first().copied().unwrap_or(f64::NAN),
            max: sorted.last().copied().unwrap_or(f64::NAN),
            samples: n,
            note: note.into(),
        }
    }
}

/// A headless engine in continuous mode, rendering one frame per call and
/// waiting for it. Its frame statistics time the encode and the
/// flush + submit separately.
struct Bench {
    engine: Engine,
    clock: Instant,
}

/// Timings of one frame.
#[derive(Clone, Copy, Debug)]
struct FrameTiming {
    /// `Renderer::encode` (CPU: sync resources, build and record draws),
    /// from `RenderStats::encode_time`.
    encode: Duration,
    /// Submit and wait (wall time): `UploadQueue::flush` + `Queue::submit`
    /// (`RenderStats::submit_time`) + a blocking `Device::poll(Wait)`.
    submit_and_wait: Duration,
    stats: RenderStats,
}

impl Bench {
    /// Instance + adapter + device + engine (renderer and offscreen
    /// target); returns the time of all of it.
    fn new(config: &Config) -> Result<(Self, Duration), ExampleError> {
        Self::with_timing(config, false)
    }

    /// As [`Bench::new`]; with `gpu_timing`, frames also report their main
    /// pass's GPU time.
    fn with_timing(config: &Config, gpu_timing: bool) -> Result<(Self, Duration), ExampleError> {
        let started = Instant::now();
        let engine = headless_engine_timed(config, RenderMode::Continuous, gpu_timing)?;
        let init = started.elapsed();
        Ok((
            Self {
                engine,
                clock: Instant::now(),
            },
            init,
        ))
    }

    fn scene(&mut self) -> &mut Scene {
        self.engine.scene_mut()
    }

    /// Encodes, flushes, submits and waits for one frame.
    fn frame(&mut self) -> Result<FrameTiming, ExampleError> {
        let outcome = self.engine.render_frame(self.clock.elapsed())?;
        let FrameOutcome::Rendered(stats) = outcome else {
            return Err(format!("no frame rendered: {outcome:?}").into());
        };
        let started = Instant::now();
        self.engine.context().wait_idle()?;
        let wait = started.elapsed();
        let errors = self.engine.take_errors();
        if let Some(error) = errors.first() {
            return Err(format!("render error: {error}").into());
        }
        Ok(FrameTiming {
            encode: stats.encode_time,
            submit_and_wait: stats.submit_time + wait,
            stats,
        })
    }

    /// `warmup` frames, then `samples` timed frames.
    fn sample(&mut self, warmup: u32, samples: u32) -> Result<Vec<FrameTiming>, ExampleError> {
        for _ in 0..warmup {
            self.frame()?;
        }
        (0..samples).map(|_| self.frame()).collect()
    }
}

fn steady_state(
    config: &Config,
    label: &str,
    build: fn(&mut Scene) -> Result<(), ExampleError>,
    animate: bool,
    rows: &mut Vec<Row>,
) -> Result<RenderStats, ExampleError> {
    steady_state_with(config, label, build, animate, |_| {}, rows)
}

/// As [`steady_state`], with the render settings changed by `adjust`.
fn steady_state_with(
    config: &Config,
    label: &str,
    build: fn(&mut Scene) -> Result<(), ExampleError>,
    animate: bool,
    adjust: fn(&mut RenderSettings),
    rows: &mut Vec<Row>,
) -> Result<RenderStats, ExampleError> {
    let (mut bench, _) = Bench::with_timing(config, true)?;
    let mut settings = bench.engine.renderer().settings();
    adjust(&mut settings);
    bench.engine.renderer_mut().set_settings(settings);
    build(bench.scene())?;
    let nodes: Vec<_> = bench.scene().nodes().map(|(h, _)| h).collect();
    let mut timings = Vec::new();
    for i in 0..config.warmup + config.samples {
        if animate {
            // Not timed: the transform updates themselves.
            let t = i as f32 * 0.016;
            for (n, &node) in nodes.iter().enumerate() {
                bench
                    .scene()
                    .set_node_transform(node, scenes::node_transform(n, t))?;
            }
        }
        let timing = bench.frame()?;
        if i >= config.warmup {
            timings.push(timing);
        }
    }
    let stats = timings.last().map(|t| t.stats).unwrap_or_default();
    let encode: Vec<Duration> = timings.iter().map(|t| t.encode).collect();
    let submit_and_wait: Vec<Duration> = timings.iter().map(|t| t.submit_and_wait).collect();
    let note = format!(
        "{} draw calls, {} instances, {} triangles, {} nodes culled",
        stats.draw_calls, stats.instances, stats.triangles, stats.nodes_culled
    );
    rows.push(Row::ms(
        &format!("Steady-state frame encode, {label}"),
        &encode,
        format!("`Renderer::encode` (CPU, `RenderStats::encode_time`); {note}"),
    ));
    rows.push(Row::ms(
        &format!("Submit and wait (wall time), {label}"),
        &submit_and_wait,
        "`RenderStats::submit_time` (flush + submit) + a blocking `poll(Wait)`",
    ));
    let gpu: Vec<Duration> = timings
        .iter()
        .filter_map(|t| t.stats.gpu_main_pass_time)
        .collect();
    if !gpu.is_empty() {
        rows.push(Row::ms(
            &format!("Main pass GPU time, {label}"),
            &gpu,
            "GPU timestamps at the start and end of the main pass \
             (`RenderStats::gpu_main_pass_time`, read back a few frames late)",
        ));
    }
    Ok(stats)
}

fn cold_start(config: &Config, rows: &mut Vec<Row>) -> Result<(), ExampleError> {
    let mut init = Vec::new();
    let mut build = Vec::new();
    let mut first = Vec::new();
    let mut pipelines = 0;
    for _ in 0..config.cold_samples {
        let (mut bench, init_time) = Bench::new(config)?;
        init.push(init_time);
        let started = Instant::now();
        scenes::nodes(bench.scene())?;
        build.push(started.elapsed());
        let timing = bench.frame()?;
        first.push(timing.encode + timing.submit_and_wait);
        pipelines = timing.stats.pipelines_created;
    }
    rows.push(Row::ms(
        "Engine initialisation, repeated",
        &init,
        "`Engine::new_headless` (instance + adapter + device + renderer + offscreen target)",
    ));
    rows.push(Row::ms(
        "Scene creation, 1 000 nodes (CPU)",
        &build,
        "meshes, materials and nodes added to a `Scene`",
    ));
    rows.push(Row::ms(
        "First frame, 1 000 nodes",
        &first,
        format!(
            "encode + flush + submit + wait; includes uploads and {pipelines} pipeline creation(s)"
        ),
    ));
    Ok(())
}

fn uploads(config: &Config, rows: &mut Vec<Row>) -> Result<(), ExampleError> {
    let (mut bench, _) = Bench::new(config)?;
    scenes::single(bench.scene())?;
    bench.sample(config.warmup, 1)?;

    let mesh = scenes::big_mesh();
    let vertices = mesh.vertex_count;
    let mut mesh_times = Vec::new();
    for _ in 0..config.samples {
        let data = mesh.clone();
        let started = Instant::now();
        let (handles, node) = scenes::add_shown(bench.scene(), data, None)?;
        bench.frame()?;
        mesh_times.push(started.elapsed());
        scenes::remove_shown(bench.scene(), handles, node)?;
        bench.frame()?;
    }
    rows.push(Row::ms(
        &format!(
            "Upload: {}k-vertex mesh → first frame using it",
            vertices / 1000
        ),
        &mesh_times,
        "`add_mesh` + encode + flush + submit + wait",
    ));

    let image: ImageData = scenes::big_texture()?;
    let mut cpu_times = Vec::new();
    let mut gpu_times = Vec::new();
    let mut mips = 0;
    for _ in 0..config.samples {
        let data = image.clone();
        let started = Instant::now();
        let texture = bench.scene().add_texture(data, TextureOptions::default())?;
        cpu_times.push(started.elapsed());
        mips = bench
            .scene()
            .texture_info(texture)
            .map_or(0, |i| i.mip_level_count);
        let started = Instant::now();
        let (handles, node) = scenes::add_shown(
            bench.scene(),
            engine_core::primitives::cube(1.0),
            Some(texture),
        )?;
        bench.frame()?;
        gpu_times.push(started.elapsed());
        scenes::remove_shown(bench.scene(), handles, node)?;
        bench.scene().remove_texture(texture)?;
        bench.frame()?;
    }
    rows.push(Row::ms(
        "Upload: 1024² texture, CPU mip chain",
        &cpu_times,
        format!("`add_texture` with {mips} mip levels generated on the CPU"),
    ));
    rows.push(Row::ms(
        "Upload: 1024² texture → first frame using it",
        &gpu_times,
        "texture + mips staged, encode + flush + submit + wait",
    ));
    Ok(())
}

fn resize(config: &Config, rows: &mut Vec<Row>) -> Result<(), ExampleError> {
    let (mut bench, _) = Bench::new(config)?;
    scenes::single(bench.scene())?;
    bench.sample(config.warmup, 1)?;
    let sizes = [
        (config.size.width, config.size.height),
        (
            (config.size.width * 3 / 4).max(1),
            (config.size.height * 3 / 4).max(1),
        ),
    ];
    let mut resize_times = Vec::new();
    let mut frame_times = Vec::new();
    for i in 0..config.samples as usize {
        let (w, h) = sizes[(i + 1) % 2];
        let started = Instant::now();
        bench.engine.resize(w, h)?;
        resize_times.push(started.elapsed());
        let timing = bench.frame()?;
        frame_times.push(started.elapsed());
        let _ = timing;
    }
    let note = format!(
        "alternating {}x{} ↔ {}x{}",
        sizes[0].0, sizes[0].1, sizes[1].0, sizes[1].1
    );
    rows.push(Row::ms(
        "Offscreen target resize",
        &resize_times,
        format!("`Engine::resize` (offscreen target re-creation); {note}"),
    ));
    rows.push(Row::ms(
        "Offscreen resize + next frame",
        &frame_times,
        "includes MSAA/depth attachment re-allocation, 1 node",
    ));
    Ok(())
}

fn headless_engine(config: &Config, mode: RenderMode) -> Result<Engine, ExampleError> {
    headless_engine_timed(config, mode, false)
}

/// A headless engine; with `gpu_timing`, it also measures its main pass on the GPU (where the
/// device has timestamp queries).
fn headless_engine_timed(
    config: &Config,
    mode: RenderMode,
    gpu_timing: bool,
) -> Result<Engine, ExampleError> {
    let engine_config = EngineConfig {
        mode,
        headless_size: (config.size.width, config.size.height),
        render: RenderSettings {
            sample_count: config.msaa,
            ..RenderSettings::default()
        },
        gpu_timing,
        ..EngineConfig::default()
    };
    let gpu = GpuConfig {
        timestamp_queries: gpu_timing,
        // Order-independent transparency needs passthrough shaders.
        passthrough_shaders: cfg!(feature = "experimental-metal"),
        ..GpuConfig::default()
    };
    Ok(Engine::new_headless(&gpu, engine_config)?)
}

fn throughput(
    config: &Config,
    label: &str,
    build: fn(&mut Scene) -> Result<(), ExampleError>,
    animate: bool,
    rows: &mut Vec<Row>,
) -> Result<(), ExampleError> {
    let mut engine = headless_engine(config, RenderMode::Continuous)?;
    build(engine.scene_mut())?;
    let nodes: Vec<_> = engine.scene().nodes().map(|(h, _)| h).collect();
    let mut runs = Vec::new();
    let clock = Instant::now();
    let frame = |engine: &mut Engine, index: u32| -> Result<bool, ExampleError> {
        if animate {
            let t = index as f32 * 0.016;
            for (i, &node) in nodes.iter().enumerate() {
                engine
                    .scene_mut()
                    .set_node_transform(node, scenes::node_transform(i, t))?;
            }
        }
        // A headless engine polls the device after each submission itself.
        let outcome = engine.render_frame(clock.elapsed())?;
        Ok(matches!(outcome, FrameOutcome::Rendered(_)))
    };
    for i in 0..config.warmup {
        frame(&mut engine, i)?;
    }
    engine.context().wait_idle()?;
    for _ in 0..3 {
        let started = Instant::now();
        let mut rendered = 0u32;
        for i in 0..config.frames {
            rendered += u32::from(frame(&mut engine, i)?);
        }
        engine.context().wait_idle()?;
        runs.push(f64::from(rendered) / started.elapsed().as_secs_f64());
    }
    let what = if animate {
        "every node transform updated each frame"
    } else {
        "static scene"
    };
    rows.push(Row::values(
        &format!("Continuous rendering throughput, {label}"),
        "frames/s",
        &runs,
        format!(
            "`Engine::render_frame` in `RenderMode::Continuous`, {} frames per run, {what}; \
             median of 3 runs",
            config.frames
        ),
    ));
    Ok(())
}

fn idle(config: &Config, rows: &mut Vec<Row>) -> Result<(), ExampleError> {
    let mut engine = headless_engine(config, RenderMode::OnDemand)?;
    scenes::nodes(engine.scene_mut())?;
    let clock = Instant::now();
    engine.render_frame(clock.elapsed())?;
    engine.context().wait_idle()?;
    let before = engine.submissions();
    let mut runs = Vec::new();
    for _ in 0..3 {
        let started = Instant::now();
        let mut ticks = 0u64;
        while started.elapsed() < Duration::from_millis(300) {
            for _ in 0..1000 {
                engine.render_frame(clock.elapsed())?;
            }
            ticks += 1000;
        }
        runs.push(ticks as f64 / started.elapsed().as_secs_f64());
    }
    let submitted = engine.submissions() - before;
    if submitted != 0 {
        return Err(format!("idle ticks submitted {submitted} frames").into());
    }
    rows.push(Row::values(
        "On-demand idle ticks, 1 000 nodes",
        "ticks/s",
        &runs,
        format!("`render_frame` on an unchanged scene; {submitted} submissions; median of 3 runs"),
    ));
    Ok(())
}

/// Resident set size and GPU object counts.
struct Memory {
    points: Vec<(&'static str, Option<u64>)>,
    counts: ResourceCounts,
    /// Creation time of this first engine of the process.
    first_init: Duration,
    adapter: wgpu::AdapterInfo,
    sample_count: u32,
}

fn memory(config: &Config, start_rss: Option<u64>) -> Result<Memory, ExampleError> {
    let mut points = vec![("process start", start_rss)];
    let started = Instant::now();
    let mut engine = headless_engine(config, RenderMode::OnDemand)?;
    let first_init = started.elapsed();
    points.push(("after engine initialisation", resident_set_size()));
    scenes::nodes(engine.scene_mut())?;
    scenes::instances(engine.scene_mut())?;
    let texture = scenes::big_texture()?;
    let texture = engine
        .scene_mut()
        .add_texture(texture, TextureOptions::default())?;
    scenes::add_shown(engine.scene_mut(), scenes::big_mesh(), Some(texture))?;
    points.push((
        "after scene creation (1 000 nodes, 10 000 instances, 100k-vertex mesh, 1024² texture)",
        resident_set_size(),
    ));
    engine.render_frame(Duration::ZERO)?;
    engine.context().wait_idle()?;
    points.push((
        "after the first frame (GPU resources realised)",
        resident_set_size(),
    ));
    Ok(Memory {
        points,
        counts: engine.renderer().resource_counts(),
        first_init,
        adapter: engine.context().adapter_info(),
        sample_count: engine.sample_count(),
    })
}

fn os_description() -> String {
    let version = if cfg!(target_os = "macos") {
        std::process::Command::new("sw_vers")
            .arg("-productVersion")
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| format!(" {}", s.trim()))
            .unwrap_or_default()
    } else {
        std::fs::read_to_string("/etc/os-release")
            .ok()
            .and_then(|text| {
                text.lines()
                    .find_map(|l| l.strip_prefix("PRETTY_NAME="))
                    .map(|v| format!(" ({})", v.trim_matches('"')))
            })
            .unwrap_or_default()
    };
    format!(
        "{}{version} {}",
        std::env::consts::OS,
        std::env::consts::ARCH
    )
}

fn json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_number(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.6}")
    } else {
        "null".to_owned()
    }
}

fn run() -> Result<(), ExampleError> {
    let start_rss = resident_set_size();
    let mut args = Args::from_env();
    if args.flag("--help") | args.flag("-h") {
        println!("{USAGE}");
        return Ok(());
    }
    let config = Config {
        warmup: args.value("--warmup")?.unwrap_or(20),
        samples: args.value::<u32>("--samples")?.unwrap_or(150).max(1),
        cold_samples: args.value::<u32>("--cold-samples")?.unwrap_or(10).max(1),
        frames: args.value::<u32>("--frames")?.unwrap_or(600).max(1),
        size: args.value("--size")?.unwrap_or(Size::new(1920, 1080)),
        msaa: args.value("--msaa")?.unwrap_or(4),
    };
    let json: Option<PathBuf> = args.value("--json")?;
    args.finish()?;

    let release = !cfg!(debug_assertions);
    if !release {
        eprintln!(
            "\n!!! WARNING: this is a DEBUG build. Timings are not representative.\n\
             !!! Run `cargo run --release -p engine-examples --bin benchmark`.\n"
        );
    }

    // Memory first, while the heap is still fresh; this is also the
    // process's first engine.
    eprintln!("[benchmark] memory…");
    let memory = memory(&config, start_rss)?;
    let info = memory.adapter.clone();
    let samples_in_use = memory.sample_count;
    let os = os_description();
    let profile = if release { "release" } else { "debug" };

    let mut rows = vec![Row::ms(
        "Engine initialisation, first in process",
        &[memory.first_init],
        "`Engine::new_headless`: instance + adapter + device + renderer + offscreen target",
    )];
    eprintln!("[benchmark] cold start ({} samples)…", config.cold_samples);
    cold_start(&config, &mut rows)?;
    eprintln!("[benchmark] steady state…");
    steady_state(
        &config,
        "1 000 static nodes",
        scenes::nodes,
        false,
        &mut rows,
    )?;
    steady_state(
        &config,
        "1 000 moving nodes",
        scenes::nodes,
        true,
        &mut rows,
    )?;
    steady_state(
        &config,
        "10 000 instances",
        scenes::instances,
        false,
        &mut rows,
    )?;
    steady_state(
        &config,
        "4 096 nodes, 512 materials",
        scenes::materials,
        false,
        &mut rows,
    )?;
    steady_state_with(
        &config,
        "8 192-node field, culling on",
        scenes::field,
        false,
        |_| {},
        &mut rows,
    )?;
    steady_state_with(
        &config,
        "8 192-node field, culling off",
        scenes::field,
        false,
        |s| s.frustum_culling = false,
        &mut rows,
    )?;
    steady_state_with(
        &config,
        "1 000 static nodes, HDR + ACES",
        scenes::nodes,
        false,
        |s| s.tone_mapping = ToneMapping::Aces,
        &mut rows,
    )?;
    steady_state_with(
        &config,
        "1 000 static nodes, HDR + ACES + bloom",
        scenes::bloom_nodes,
        false,
        |s| s.tone_mapping = ToneMapping::Aces,
        &mut rows,
    )?;
    steady_state(
        &config,
        "1 000 static nodes, PBR",
        scenes::pbr_nodes,
        false,
        &mut rows,
    )?;
    steady_state(
        &config,
        "1 000 static nodes, PBR, 16 point lights",
        scenes::pbr_lit_nodes,
        false,
        &mut rows,
    )?;
    steady_state_with(
        &config,
        "1 000 static nodes, PBR, 16 point lights, depth prepass",
        scenes::pbr_lit_nodes,
        false,
        |s| s.depth_prepass = true,
        &mut rows,
    )?;
    steady_state_with(
        &config,
        "1 000 static nodes, PBR, 16 point lights, tiled lighting",
        scenes::pbr_lit_nodes,
        false,
        |s| s.tiled_lighting = true,
        &mut rows,
    )?;
    steady_state_with(
        &config,
        "1 000 static nodes, PBR, 256 point lights, tiled lighting",
        scenes::pbr_many_lit_nodes,
        false,
        |s| s.tiled_lighting = true,
        &mut rows,
    )?;
    steady_state(
        &config,
        "1 000 static translucent nodes, PBR, sorted",
        scenes::pbr_translucent_nodes,
        false,
        &mut rows,
    )?;
    #[cfg(feature = "experimental-metal")]
    steady_state_with(
        &config,
        "1 000 static translucent nodes, PBR, order-independent transparency",
        scenes::pbr_translucent_nodes,
        false,
        |s| s.order_independent_transparency = true,
        &mut rows,
    )?;
    steady_state(
        &config,
        "1 000 static nodes, PBR, ambient occlusion",
        scenes::pbr_occluded_nodes,
        false,
        &mut rows,
    )?;
    steady_state(
        &config,
        "1 000 static spheres of 9 024 triangles, PBR",
        scenes::pbr_dense_spheres,
        false,
        &mut rows,
    )?;
    steady_state(
        &config,
        "1 000 static spheres of 9 024 triangles, PBR, 3 levels of detail",
        scenes::pbr_lod_spheres,
        false,
        &mut rows,
    )?;
    steady_state(
        &config,
        "1 000 static spheres of 9 024 triangles behind a wall, PBR",
        scenes::pbr_walled_spheres,
        false,
        &mut rows,
    )?;
    steady_state_with(
        &config,
        "1 000 static spheres of 9 024 triangles behind a wall, PBR, occlusion culling",
        scenes::pbr_walled_spheres,
        false,
        |s| s.occlusion_culling = true,
        &mut rows,
    )?;
    steady_state_with(
        &config,
        "1 000 static nodes, PBR, occlusion culling",
        scenes::pbr_nodes,
        false,
        |s| s.occlusion_culling = true,
        &mut rows,
    )?;
    steady_state_with(
        &config,
        "1 000 static nodes, PBR, 2048 shadow map, 3 cascades",
        scenes::pbr_nodes,
        false,
        |s| s.shadow_map_size = 2048,
        &mut rows,
    )?;
    steady_state_with(
        &config,
        "1 000 static nodes, PBR, 6 shadowed local lights (16 layers of 1024)",
        scenes::pbr_shadowed_lights_nodes,
        false,
        |s| s.local_shadow_map_size = 1024,
        &mut rows,
    )?;
    steady_state(
        &config,
        "1 000 static nodes, PBR, image-based lighting and skybox",
        scenes::pbr_sky_nodes,
        false,
        &mut rows,
    )?;
    let gpu_timed = rows
        .iter()
        .any(|row| row.name.starts_with("Main pass GPU time"));
    eprintln!("[benchmark] uploads…");
    uploads(&config, &mut rows)?;
    eprintln!("[benchmark] resize…");
    resize(&config, &mut rows)?;
    eprintln!("[benchmark] throughput…");
    throughput(&config, "1 000 nodes", scenes::nodes, true, &mut rows)?;
    throughput(
        &config,
        "10 000 instances",
        scenes::instances,
        false,
        &mut rows,
    )?;
    eprintln!("[benchmark] on-demand idle…");
    idle(&config, &mut rows)?;

    // Markdown.
    let mut md = String::new();
    let _ = writeln!(md, "### Benchmark results (this machine)\n");
    let _ = writeln!(md, "| | |\n|---|---|");
    let _ = writeln!(md, "| Adapter | {} |", info.name);
    let _ = writeln!(md, "| Backend | {:?} |", info.backend);
    let _ = writeln!(md, "| Device type | {:?} |", info.device_type);
    let _ = writeln!(md, "| OS | {os} |");
    let _ = writeln!(md, "| Resolution | {} |", config.size);
    let _ = writeln!(md, "| MSAA sample count | {samples_in_use} |");
    let _ = writeln!(md, "| Build profile | {profile} |");
    let _ = writeln!(
        md,
        "| GPU timestamps | {} |",
        if gpu_timed {
            "available"
        } else {
            "unavailable (no `TIMESTAMP_QUERY`): no GPU time rows"
        }
    );
    let _ = writeln!(
        md,
        "| Sampling | median of {} samples after {} warm-up frames ({} for cold-start rows) |\n",
        config.samples, config.warmup, config.cold_samples
    );
    let _ = writeln!(md, "| Measurement | Median | Min | Max | Samples | Notes |");
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---|");
    for row in &rows {
        let precision = if row.unit == "ms" { 3 } else { 0 };
        let _ = writeln!(
            md,
            "| {} | {:.p$} {} | {:.p$} | {:.p$} | {} | {} |",
            row.name,
            row.median,
            row.unit,
            row.min,
            row.max,
            row.samples,
            row.note,
            p = precision
        );
    }
    let _ = writeln!(
        md,
        "\n| Memory (process resident set size) | RSS |\n|---|---:|"
    );
    for (label, rss) in &memory.points {
        let value = rss.map_or_else(|| "n/a".to_owned(), format_mib);
        let _ = writeln!(md, "| {label} | {value} |");
    }
    let c = memory.counts;
    let _ = writeln!(
        md,
        "\nRenderer `resource_counts()` after the first frame: meshes {}, textures {}, \
         buffers {}, shaders {}, materials {}, pipelines {}, samplers {}, mirror slots {}.",
        c.meshes,
        c.textures,
        c.buffers,
        c.shaders,
        c.materials,
        c.pipelines,
        c.samplers,
        c.mirror_slots
    );
    if !release {
        let _ = writeln!(md, "\n**WARNING: debug build — not representative.**");
    }
    println!("{md}");

    if let Some(path) = json {
        let mut out = String::from("{\n");
        let _ = writeln!(out, "  \"label\": \"this machine\",");
        let _ = writeln!(out, "  \"adapter\": {},", json_string(&info.name));
        let _ = writeln!(
            out,
            "  \"backend\": {},",
            json_string(&format!("{:?}", info.backend))
        );
        let _ = writeln!(
            out,
            "  \"device_type\": {},",
            json_string(&format!("{:?}", info.device_type))
        );
        let _ = writeln!(out, "  \"os\": {},", json_string(&os));
        let _ = writeln!(
            out,
            "  \"resolution\": [{}, {}],",
            config.size.width, config.size.height
        );
        let _ = writeln!(out, "  \"sample_count\": {samples_in_use},");
        let _ = writeln!(out, "  \"profile\": {},", json_string(profile));
        let _ = writeln!(out, "  \"warmup\": {},", config.warmup);
        let _ = writeln!(out, "  \"samples\": {},", config.samples);
        let _ = writeln!(out, "  \"cold_samples\": {},", config.cold_samples);
        out.push_str("  \"results\": [\n");
        for (i, row) in rows.iter().enumerate() {
            let _ = write!(
                out,
                "    {{\"name\": {}, \"unit\": {}, \"median\": {}, \"min\": {}, \"max\": {}, \
                 \"samples\": {}, \"note\": {}}}",
                json_string(&row.name),
                json_string(row.unit),
                json_number(row.median),
                json_number(row.min),
                json_number(row.max),
                row.samples,
                json_string(&row.note)
            );
            out.push_str(if i + 1 < rows.len() { ",\n" } else { "\n" });
        }
        out.push_str("  ],\n  \"memory_rss_bytes\": [\n");
        for (i, (label, rss)) in memory.points.iter().enumerate() {
            let value = rss.map_or_else(|| "null".to_owned(), |v| v.to_string());
            let _ = write!(
                out,
                "    {{\"point\": {}, \"bytes\": {value}}}",
                json_string(label)
            );
            out.push_str(if i + 1 < memory.points.len() {
                ",\n"
            } else {
                "\n"
            });
        }
        let _ = writeln!(
            out,
            "  ],\n  \"resource_counts\": {{\"meshes\": {}, \"textures\": {}, \"buffers\": {}, \
             \"shaders\": {}, \"materials\": {}, \"pipelines\": {}, \"samplers\": {}, \
             \"mirror_slots\": {}}}\n}}",
            c.meshes,
            c.textures,
            c.buffers,
            c.shaders,
            c.materials,
            c.pipelines,
            c.samplers,
            c.mirror_slots
        );
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, out)?;
        eprintln!("[benchmark] wrote {}", path.display());
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[benchmark] FAILED: {e}");
            ExitCode::FAILURE
        }
    }
}
