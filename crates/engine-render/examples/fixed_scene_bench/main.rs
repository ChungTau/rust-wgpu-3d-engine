//! Deterministic offscreen renderer benchmark. Run with `--help` for the workload options.

mod allocations;
mod gpu;
mod scene;

use std::io::{self, Write};
use std::time::{Duration, Instant};

use engine_render::prelude::*;
use engine_render::{
    ForwardLightingMode, ForwardLightingReport, NoHooks, RenderFeatures, ResourceCounts,
    UploadStats, wgpu,
};

use allocations::{Requests, Scope};
use gpu::{MainPassQueries, OcclusionCounts};
use scene::Workload;

#[global_allocator]
static ALLOCATOR: allocations::CountingAllocator = allocations::CountingAllocator;

type BenchResult<T> = Result<T, Box<dyn std::error::Error>>;
const GPU_DEADLINE: Duration = Duration::from_secs(30);
const MAX_SAMPLES: u32 = wgpu::QUERY_SET_MAX_QUERIES / 2;
const SOURCE: Option<&str> = option_env!("W3D_SOURCE_FINGERPRINT");

const USAGE: &str = "Usage: fixed_scene_bench [options]
  --scene empty|nodes|materials|instances|batches|lights|occlusion|shadows  Default: empty
  --count N       Nodes, materials, instances, batches, or light candidates
                  Defaults: 0 empty, 10000 nodes/materials/instances/occlusion, 24 batches,
                  64 lights, 16 shadows. Lights/shadows allow 0–4096 candidates.
  --visible N     For materials, draw only N resident materials; for nodes, put
                  only N inside the frustum (default: all)
  --dirty PCT     0, 1, 10 or 100 for nodes/materials/instances (default: 0,
                  rounded up). With --churn, applies to the chosen group.
  --churn drawn|unused
                  For materials, remove and recreate the dirty subset of the group
  --staggered     Materials only: rotate the unused subset of sparse 1% or 10% edits
  --reveal        Materials only: edit all twice at the end of warmup, reveal the
                  unused materials in a separate frame, then measure --dirty edits
  --moving-camera Alternate between two camera positions (default: static)
  --tiled         Raise the light selection cap from 16 to 256
  --light-grid world|view-cpu|view-gpu|exhaustive
                  Select light culling and report its actual path per frame.
                  Raw renderer GPU mode dispatches without submission acknowledgment.
  --perspective-lights
                  Use perspective for the lights/shadows camera. Required to
                  exercise view clusters in this workload.
  --depth-prepass Enable the renderer's depth prepass
  --wide-lights   Increase light range to exercise heavy overlap
  --pbr           Use PBR shading for lights/shadows scenes
  --occlusion     Enable GPU occlusion culling
  --occlusion-visibility almost-all-visible|heavily-hidden
  --occlusion-batches single|short
                  For --scene occlusion --occlusion with count 1000, 10000 or
                  100000 and both dimensions >= 96. Opt into the targeted
                  layout with either option (defaults: almost-all-visible,
                  single). Short batches contain up to 32 instances.
  --occlusion-counts
                  Capture one extra frame's GPU counts after measurement.
                  Requires --scene occlusion --occlusion. Run separately
                  from --gpu-timing and --allocations.
  --shadows       Enable a 256×256 directional shadow map
  --local-shadows Enable a 128×128 local shadow map and spot casters
  --shadow-receiver all-lit|half|back-facing
                  For --scene shadows with directional and/or local shadows.
                  Changes the fraction of receiver normals facing the lights.
                  Supports 0–16 lights (at least one with --local-shadows).
  --allocations   Count Rust allocations/reallocations separately for edits and encode
  --gpu-timing    Request hardware timestamps for the main-pass span
  --size WxH      Offscreen resolution (default: 96x96)
  --msaa N        Request 1 or 4 samples per pixel (default: 1)
  --warmup N      First N frames excluded (default: 192, minimum: 1)
  --samples N     Measured frames (default: 128, range: 128–2048)
  --help          Show this message

Prints one JSON object with raw frames, nanosecond timings and pixel checksums.
Use a release build with W3D_SOURCE_FINGERPRINT set to a source SHA-256 for comparisons.
Set W3D_UNLIT_TABLE=off for the legacy Unlit material control.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SceneKind {
    Empty,
    Nodes,
    Materials,
    Instances,
    Batches,
    Lights,
    Occlusion,
    Shadows,
}

impl SceneKind {
    fn name(self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::Nodes => "nodes",
            Self::Materials => "materials",
            Self::Instances => "instances",
            Self::Batches => "batches",
            Self::Lights => "lights",
            Self::Occlusion => "occlusion",
            Self::Shadows => "shadows",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Churn {
    Drawn,
    Unused,
}

impl Churn {
    fn name(self) -> &'static str {
        match self {
            Self::Drawn => "drawn",
            Self::Unused => "unused",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum OcclusionVisibility {
    #[default]
    AlmostAllVisible,
    HeavilyHidden,
}

impl OcclusionVisibility {
    fn name(self) -> &'static str {
        match self {
            Self::AlmostAllVisible => "almost-all-visible",
            Self::HeavilyHidden => "heavily-hidden",
        }
    }

    fn matches(self, counts: OcclusionCounts) -> bool {
        match self {
            Self::AlmostAllVisible => {
                counts.main < counts.tested && counts.main * 100 >= counts.tested * 90
            }
            Self::HeavilyHidden => {
                counts.main * 100 >= counts.tested && counts.main * 100 <= counts.tested * 15
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum OcclusionBatches {
    #[default]
    Single,
    Short,
}

impl OcclusionBatches {
    fn name(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Short => "short",
        }
    }

    fn batch_size(self, count: u32) -> u32 {
        match self {
            Self::Single => count,
            Self::Short => 32,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShadowReceiver {
    AllLit,
    Half,
    BackFacing,
}

impl ShadowReceiver {
    fn name(self) -> &'static str {
        match self {
            Self::AllLit => "all-lit",
            Self::Half => "half",
            Self::BackFacing => "back-facing",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Config {
    scene: SceneKind,
    count: u32,
    visible: Option<u32>,
    dirty: u32,
    churn: Option<Churn>,
    staggered: bool,
    reveal: bool,
    moving_camera: bool,
    tiled: bool,
    light_grid: Option<ForwardLightingMode>,
    perspective_lights: bool,
    depth_prepass: bool,
    wide_lights: bool,
    pbr: bool,
    occlusion: bool,
    occlusion_visibility: Option<OcclusionVisibility>,
    occlusion_batches: Option<OcclusionBatches>,
    occlusion_counts: bool,
    shadows: bool,
    local_shadows: bool,
    shadow_receiver: Option<ShadowReceiver>,
    allocations: bool,
    gpu_timing: bool,
    width: u32,
    height: u32,
    msaa: u32,
    warmup: u32,
    samples: u32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            scene: SceneKind::Empty,
            count: 0,
            visible: None,
            dirty: 0,
            churn: None,
            staggered: false,
            reveal: false,
            moving_camera: false,
            tiled: false,
            light_grid: None,
            perspective_lights: false,
            depth_prepass: false,
            wide_lights: false,
            pbr: false,
            occlusion: false,
            occlusion_visibility: None,
            occlusion_batches: None,
            occlusion_counts: false,
            shadows: false,
            local_shadows: false,
            shadow_receiver: None,
            allocations: false,
            gpu_timing: false,
            width: 96,
            height: 96,
            msaa: 1,
            warmup: 192,
            samples: 128,
        }
    }
}

impl Config {
    fn parse(mut args: impl Iterator<Item = String>) -> BenchResult<Option<Self>> {
        let mut config = Self::default();
        let mut count = None;
        while let Some(arg) = args.next() {
            let mut value = || {
                args.next()
                    .ok_or_else(|| format!("missing value for {arg}"))
            };
            match arg.as_str() {
                "--help" | "-h" => return Ok(None),
                "--scene" => {
                    config.scene = match value()?.as_str() {
                        "empty" => SceneKind::Empty,
                        "nodes" => SceneKind::Nodes,
                        "materials" => SceneKind::Materials,
                        "instances" => SceneKind::Instances,
                        "batches" => SceneKind::Batches,
                        "lights" => SceneKind::Lights,
                        "occlusion" => SceneKind::Occlusion,
                        "shadows" => SceneKind::Shadows,
                        name => return Err(format!("unknown scene {name}").into()),
                    };
                }
                "--count" => count = Some(value()?.parse()?),
                "--visible" => config.visible = Some(value()?.parse()?),
                "--dirty" => config.dirty = value()?.parse()?,
                "--churn" => {
                    config.churn = Some(match value()?.as_str() {
                        "drawn" => Churn::Drawn,
                        "unused" => Churn::Unused,
                        _ => return Err("--churn must be drawn or unused".into()),
                    });
                }
                "--moving-camera" => config.moving_camera = true,
                "--staggered" => config.staggered = true,
                "--reveal" => config.reveal = true,
                "--tiled" => config.tiled = true,
                "--light-grid" => {
                    config.light_grid = Some(match value()?.as_str() {
                        "world" => ForwardLightingMode::WorldGrid,
                        "view-cpu" => ForwardLightingMode::ViewCpu,
                        "view-gpu" => ForwardLightingMode::ViewGpu,
                        "exhaustive" => ForwardLightingMode::Exhaustive,
                        _ => return Err("invalid --light-grid mode".into()),
                    });
                }
                "--perspective-lights" => config.perspective_lights = true,
                "--depth-prepass" => config.depth_prepass = true,
                "--wide-lights" => config.wide_lights = true,
                "--pbr" => config.pbr = true,
                "--occlusion" => config.occlusion = true,
                "--occlusion-visibility" if config.occlusion_visibility.is_none() => {
                    config.occlusion_visibility = Some(match value()?.as_str() {
                        "almost-all-visible" => OcclusionVisibility::AlmostAllVisible,
                        "heavily-hidden" => OcclusionVisibility::HeavilyHidden,
                        _ => return Err("invalid --occlusion-visibility".into()),
                    });
                }
                "--occlusion-batches" if config.occlusion_batches.is_none() => {
                    config.occlusion_batches = Some(match value()?.as_str() {
                        "single" => OcclusionBatches::Single,
                        "short" => OcclusionBatches::Short,
                        _ => return Err("invalid --occlusion-batches".into()),
                    });
                }
                "--occlusion-counts" if !config.occlusion_counts => config.occlusion_counts = true,
                "--shadows" => config.shadows = true,
                "--local-shadows" => config.local_shadows = true,
                "--shadow-receiver" if config.shadow_receiver.is_none() => {
                    config.shadow_receiver = Some(match value()?.as_str() {
                        "all-lit" => ShadowReceiver::AllLit,
                        "half" => ShadowReceiver::Half,
                        "back-facing" => ShadowReceiver::BackFacing,
                        _ => return Err("invalid --shadow-receiver".into()),
                    });
                }
                "--occlusion-visibility"
                | "--occlusion-batches"
                | "--occlusion-counts"
                | "--shadow-receiver" => return Err(format!("repeated option {arg}").into()),
                "--allocations" => config.allocations = true,
                "--gpu-timing" => config.gpu_timing = true,
                "--size" => {
                    let size = value()?;
                    let (width, height) = size.split_once('x').ok_or("expected --size WxH")?;
                    config.width = width.parse()?;
                    config.height = height.parse()?;
                }
                "--msaa" => config.msaa = value()?.parse()?,
                "--warmup" => config.warmup = value()?.parse()?,
                "--samples" => config.samples = value()?.parse()?,
                _ => return Err(format!("unknown option {arg}").into()),
            }
        }
        let (default, allowed) = match config.scene {
            SceneKind::Empty => (0, 0..=0),
            SceneKind::Nodes
            | SceneKind::Materials
            | SceneKind::Instances
            | SceneKind::Occlusion => (10_000, 1..=100_000),
            SceneKind::Batches => (24, 1..=10_000),
            SceneKind::Lights => (64, 0..=4096),
            SceneKind::Shadows => (16, 0..=4096),
        };
        config.count = count.unwrap_or(default);
        if !allowed.contains(&config.count) {
            return Err(format!("count for {} must be {allowed:?}", config.scene.name()).into());
        }
        if let Some(visible) = config.visible
            && (!matches!(config.scene, SceneKind::Nodes | SceneKind::Materials)
                || visible > config.count)
        {
            return Err("--visible requires nodes or materials and must be at most --count".into());
        }
        if !matches!(config.dirty, 0 | 1 | 10 | 100) {
            return Err("--dirty must be 0, 1, 10 or 100".into());
        }
        if config.dirty != 0
            && !matches!(
                config.scene,
                SceneKind::Nodes | SceneKind::Materials | SceneKind::Instances
            )
        {
            return Err("dirty edits require the nodes, materials or instances scene".into());
        }
        if config.churn.is_some()
            && (config.scene != SceneKind::Materials || config.edits_per_frame() == 0)
        {
            return Err(
                "--churn requires materials, a nonempty group and a nonzero --dirty".into(),
            );
        }
        if config.staggered || config.reveal {
            config.validate_material_stress()?;
        }
        if (config.pbr
            || config.local_shadows
            || config.tiled
            || config.wide_lights
            || config.light_grid.is_some()
            || config.perspective_lights)
            && !matches!(config.scene, SceneKind::Lights | SceneKind::Shadows)
        {
            return Err("light and PBR options require the lights or shadows scene".into());
        }
        if !(1..=4096).contains(&config.width) || !(1..=4096).contains(&config.height) {
            return Err("width and height must be in 1..=4096".into());
        }
        if !matches!(config.msaa, 1 | 4) {
            return Err("--msaa must be 1 or 4".into());
        }
        if !(128..=MAX_SAMPLES).contains(&config.samples) || !(1..=10_000).contains(&config.warmup)
        {
            return Err(
                format!("warmup must be in 1..=10000 and samples in 128..={MAX_SAMPLES}").into(),
            );
        }
        config.validate_targeted_workloads()?;
        Ok(Some(config))
    }

    fn validate_targeted_workloads(self) -> BenchResult<()> {
        let targeted_occlusion = self.occlusion_layout().is_some();
        if (targeted_occlusion || self.occlusion_counts)
            && (self.scene != SceneKind::Occlusion || !self.occlusion)
        {
            return Err("occlusion workload controls require --scene occlusion --occlusion".into());
        }
        if targeted_occlusion
            && (!matches!(self.count, 1_000 | 10_000 | 100_000) || self.width.min(self.height) < 96)
        {
            return Err(
                "targeted occlusion requires count 1000, 10000 or 100000 and both dimensions >= 96"
                    .into(),
            );
        }
        if self.occlusion_counts && (self.gpu_timing || self.allocations) {
            return Err(
                "--occlusion-counts must run separately from --gpu-timing and --allocations".into(),
            );
        }
        if self.shadow_receiver.is_some()
            && (self.scene != SceneKind::Shadows
                || !(self.shadows || self.local_shadows)
                || self.wide_lights
                || !(u32::from(self.local_shadows)..=16).contains(&self.count))
        {
            return Err("--shadow-receiver requires --scene shadows with --shadows and/or --local-shadows, 0–16 lights (1–16 for local shadows) and no --wide-lights".into());
        }
        Ok(())
    }

    fn occlusion_layout(self) -> Option<(OcclusionVisibility, OcclusionBatches)> {
        (self.occlusion_visibility.is_some() || self.occlusion_batches.is_some()).then(|| {
            (
                self.occlusion_visibility.unwrap_or_default(),
                self.occlusion_batches.unwrap_or_default(),
            )
        })
    }

    fn validate_targeted_frame(self, stats: RenderStats) -> BenchResult<()> {
        if let Some((_, batches)) = self.occlusion_layout() {
            let draws = self.count.div_ceil(batches.batch_size(self.count)) + 1;
            if stats.occlusion_culled_draws != draws
                || stats.draw_calls != draws
                || stats.occlusion_tested_instances != self.count + 1
                || stats.instances != self.count + 1
            {
                return Err(format!(
                    "expected {draws} occlusion draws for {} instances, got {stats:?}",
                    self.count + 1
                )
                .into());
            }
        }
        if self.shadow_receiver.is_some()
            && (stats.instances != 5
                || (stats.shadow_draw_calls != 0) != self.shadows
                || (stats.local_shadow_draw_calls != 0) != self.local_shadows
                || stats.shadow_casters != if self.shadows { 4 } else { 0 }
                || stats.local_shadow_casters != if self.local_shadows { 4 } else { 0 }
                || stats.local_shadow_lights != if self.local_shadows { self.count } else { 0 })
        {
            return Err(format!("targeted shadow receiver or casters missing: {stats:?}").into());
        }
        Ok(())
    }

    fn validate_material_stress(self) -> BenchResult<()> {
        if self.scene != SceneKind::Materials
            || self.churn.is_some()
            || self.visible_count() == 0
            || self.visible_count() == self.count
        {
            return Err(
                "--staggered and --reveal require drawn and unused materials without churn".into(),
            );
        }
        if self.staggered
            && (self.reveal
                || !matches!(self.dirty, 1 | 10)
                || !(2..=self.count - self.visible_count()).contains(&self.edits_per_frame()))
        {
            return Err(
                "--staggered requires 1% or 10% edits and room to rotate the unused subset".into(),
            );
        }
        if self.reveal && (self.warmup < 3 || self.moving_camera) {
            return Err("--reveal requires at least 3 warmup frames and a static camera".into());
        }
        Ok(())
    }

    fn visible_count(self) -> u32 {
        self.visible.unwrap_or(self.count)
    }

    fn edited_range(self) -> std::ops::Range<u32> {
        match self.churn {
            Some(Churn::Drawn) => 0..self.visible_count(),
            Some(Churn::Unused) => self.visible_count()..self.count,
            None => 0..self.count,
        }
    }

    fn edits_per_frame(self) -> u32 {
        let range = self.edited_range();
        ((range.end - range.start) * self.dirty).div_ceil(100)
    }

    fn first_sample(self) -> u32 {
        self.warmup + u32::from(self.reveal)
    }

    fn settings(self) -> RenderSettings {
        RenderSettings {
            sample_count: self.msaa,
            tiled_lighting: self.tiled,
            depth_prepass: self.depth_prepass,
            occlusion_culling: self.occlusion,
            shadow_map_size: if self.shadows { 256 } else { 0 },
            local_shadow_map_size: if self.local_shadows { 128 } else { 0 },
            ..RenderSettings::default()
        }
    }

    fn scene_json(self) -> String {
        // Keep the legacy JSON byte layout when none of the new controls is used.
        let mut scene = format!(
            concat!(
                "{{\"replay\":1,\"name\":\"{}\",\"count\":{},\"dirty_percent\":{},",
                "\"edits_per_frame\":{},\"moving_camera\":{},\"tiled\":{},\"wide_lights\":{},",
                "\"pbr\":{},\"occlusion\":{},\"shadows\":{},\"local_shadows\":{},",
                "\"width\":{},\"height\":{},\"target_format\":\"rgba8unorm-srgb\",\"msaa\":{}"
            ),
            self.scene.name(),
            self.count,
            self.dirty,
            self.edits_per_frame(),
            self.moving_camera,
            self.tiled,
            self.wide_lights,
            self.pbr,
            self.occlusion,
            self.shadows,
            self.local_shadows,
            self.width,
            self.height,
            self.msaa,
        );
        if let Some(mode) = self.light_grid {
            scene.push_str(&format!(",\"light_grid\":\"{mode:?}\""));
        }
        if self.perspective_lights {
            scene.push_str(",\"perspective_lights\":true");
        }
        if self.depth_prepass {
            scene.push_str(",\"depth_prepass\":true");
        }
        if let Some(visible) = self.visible {
            scene.push_str(&format!(",\"visible\":{visible}"));
        }
        if let Some(churn) = self.churn {
            scene.push_str(&format!(",\"churn\":\"{}\"", churn.name()));
        }
        if self.staggered {
            scene.push_str(",\"staggered\":true");
        }
        if self.reveal {
            scene.push_str(",\"reveal\":true");
        }
        if let Some((visibility, batches)) = self.occlusion_layout() {
            scene.push_str(&format!(
                ",\"occlusion_visibility\":\"{}\",\"occlusion_batches\":\"{}\"",
                visibility.name(),
                batches.name(),
            ));
        }
        if let Some(receiver) = self.shadow_receiver {
            scene.push_str(&format!(",\"shadow_receiver\":\"{}\"", receiver.name()));
        }
        scene.push('}');
        scene
    }
}

#[derive(Clone, Copy)]
struct Frame {
    setter_encode_ns: u64,
    encode_ns: u64,
    flush_submit_wait_ns: u64,
    stats: RenderStats,
    lighting: Option<ForwardLightingReport>,
    uploads: UploadStats,
    setter_allocations: Option<Requests>,
    scratch_growth: u64,
    allocations: Option<Requests>,
}

struct Reveal {
    seed_frames: [Frame; 2],
    frame: Frame,
    checksum: u64,
}

fn run(config: Config, mut out: impl Write) -> BenchResult<()> {
    let context = GpuContext::new_headless(&GpuConfig {
        timestamp_queries: config.gpu_timing,
        ..GpuConfig::default()
    })?;
    let device = context.device();
    let mut workload = Workload::new(config)?;
    let mut renderer = Renderer::new(device, config.settings());
    if let Some(mode) = config.light_grid {
        renderer.set_forward_lighting_mode(mode);
    }
    let unlit_table = std::env::var_os("W3D_UNLIT_TABLE").as_deref() != Some("off".as_ref());
    renderer.set_unlit_material_table(unlit_table);
    let mut uploads = UploadQueue::new();
    let target = OffscreenTarget::new(
        device,
        config.width,
        config.height,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )?;
    let target_view = target.frame_target();
    let queries = context
        .capabilities()
        .timestamp_queries
        .then(|| MainPassQueries::new(device, config.samples));
    if config.allocations {
        allocations::enable();
    }
    let mut frames = Vec::with_capacity(config.samples as usize);
    let mut seed_frames = [None; 2];
    let mut reveal = None;
    let first_sample = config.first_sample();
    for index in 0..first_sample + config.samples {
        let revealing = config.reveal && index == config.warmup;
        if let Some(queries) = queries.as_ref().filter(|_| !revealing) {
            // Warmups reuse pair zero; measured frame zero overwrites its last value.
            queries.record(&mut renderer, index.saturating_sub(first_sample))?;
        }
        let setter_scope = config.allocations.then(Scope::start);
        let outer = Instant::now();
        if revealing {
            workload.reveal()?;
        } else {
            workload.edit(index)?;
        }
        let setter_allocations = setter_scope.map(Scope::finish);
        let scope = config.allocations.then(Scope::start);
        let scratch_before = renderer.scratch_growth_events();
        let encode = Instant::now();
        let encoded = renderer.encode(
            device,
            &mut workload.scene,
            &target_view,
            &mut NoHooks,
            &mut uploads,
        );
        let end = Instant::now();
        let allocations = scope.map(Scope::finish);
        let encoded = encoded?;
        let submit = Instant::now();
        let uploads = submit_and_wait(&context, &mut uploads, encoded.commands)?;
        let submit_ns = nanos(submit.elapsed());
        check_errors(&context, &mut renderer, index, encoded.stats.nodes_skipped)?;
        let frame = Frame {
            setter_encode_ns: nanos(end.duration_since(outer)),
            encode_ns: nanos(end.duration_since(encode)),
            flush_submit_wait_ns: submit_ns,
            stats: encoded.stats,
            lighting: config
                .light_grid
                .and_then(|_| renderer.forward_lighting_report()),
            uploads,
            setter_allocations,
            scratch_growth: renderer.scratch_growth_events() - scratch_before,
            allocations,
        };
        if index >= first_sample {
            frames.push(frame);
        } else if revealing {
            reveal = Some(Reveal {
                seed_frames: seed_frames.map(|seed| seed.expect("two seeded warmup frames")),
                frame,
                checksum: checksum(&context, &target)?,
            });
        } else if config.reveal && index >= config.warmup - 2 {
            seed_frames[(index + 2 - config.warmup) as usize] = Some(frame);
        }
    }

    if config.occlusion_layout().is_some() || config.shadow_receiver.is_some() {
        for frame in &frames {
            config.validate_targeted_frame(frame.stats)?;
        }
    }
    let resources = renderer.resource_counts();
    let timestamps = queries.map(|queries| queries.read(&context)).transpose()?;
    let image_checksum = checksum(&context, &target)?;
    let occlusion_counts = if config.occlusion_counts {
        // Repeat the last pose after the sample window. The diagnostic copy
        // and mapping never add work to a timing or allocation comparison.
        let buffer = OcclusionCounts::request(device, &mut renderer);
        let encoded = renderer.encode(
            device,
            &mut workload.scene,
            &target_view,
            &mut NoHooks,
            &mut uploads,
        )?;
        submit_and_wait(&context, &mut uploads, encoded.commands)?;
        check_errors(
            &context,
            &mut renderer,
            first_sample + config.samples,
            encoded.stats.nodes_skipped,
        )?;
        let counts = OcclusionCounts::read(device, buffer)?;
        if !counts.valid(encoded.stats.occlusion_tested_instances)
            || config
                .occlusion_layout()
                .is_some_and(|(visibility, _)| !visibility.matches(counts))
        {
            return Err(format!("unexpected GPU occlusion counts: {counts:?}").into());
        }
        if checksum(&context, &target)? != image_checksum {
            return Err("occlusion diagnostics changed the image at the measured pose".into());
        }
        Some(counts)
    } else {
        None
    };
    let replay_checksum = if config.edits_per_frame() != 0 || config.moving_camera {
        // Validate the next replay state outside the CPU, allocation and GPU sample window.
        let index = first_sample + config.samples;
        workload.edit(index)?;
        let encoded = renderer.encode(
            device,
            &mut workload.scene,
            &target_view,
            &mut NoHooks,
            &mut uploads,
        )?;
        submit_and_wait(&context, &mut uploads, encoded.commands)?;
        check_errors(&context, &mut renderer, index, encoded.stats.nodes_skipped)?;
        Some(checksum(&context, &target)?)
    } else {
        None
    };

    let effective = renderer
        .effective_features()
        .ok_or("no effective features")?;
    for (requested, feature) in [
        (config.occlusion, RenderFeatures::OCCLUSION_CULLING),
        (config.tiled, RenderFeatures::TILED_LIGHTING),
    ] {
        if requested && !effective.effective().contains(feature) {
            return Err(format!(
                "requested feature {feature:?} unavailable: {:?}",
                effective.status(feature)
            )
            .into());
        }
    }
    let report = Report {
        config,
        unlit_table,
        adapter: context.adapter_info(),
        effective_features: effective.pack(),
        image_checksum,
        replay_checksum,
        reveal,
        resources,
        occlusion_counts,
        timestamps: timestamps.as_deref(),
        frames: &frames,
    };
    report.write(&mut out)?;
    out.flush()?;
    Ok(())
}

fn submit_and_wait(
    context: &GpuContext,
    uploads: &mut UploadQueue,
    commands: wgpu::CommandBuffer,
) -> BenchResult<UploadStats> {
    let queue = context.queue();
    let stats = uploads.flush(queue);
    queue.submit([commands]).ok_or("frame submit failed")?;
    if !context.wait_idle_timeout(GPU_DEADLINE)? {
        return Err("timed out waiting for the GPU frame".into());
    }
    Ok(stats)
}

fn check_errors(
    context: &GpuContext,
    renderer: &mut Renderer,
    index: u32,
    skipped: u32,
) -> BenchResult<()> {
    let scene_errors = renderer.take_errors();
    let gpu_errors = context.errors().take();
    if !scene_errors.is_empty()
        || !gpu_errors.is_empty()
        || context.is_device_lost()
        || skipped != 0
    {
        return Err(format!(
            "frame {index} skipped {skipped} nodes; renderer errors: {scene_errors:?}; GPU errors: {gpu_errors:?}"
        ).into());
    }
    Ok(())
}

fn checksum(context: &GpuContext, target: &OffscreenTarget) -> BenchResult<u64> {
    let device = context.device();
    let image = target
        .begin_read_pixels(device, context.queue())?
        .wait(device, GPU_DEADLINE)?
        .ok_or("timed out reading final image")?;
    let gpu_errors = context.errors().take();
    if !gpu_errors.is_empty() || context.is_device_lost() {
        return Err(format!("readback errors: {gpu_errors:?}").into());
    }
    Ok(fnv1a(&image.pixels))
}

struct Report<'a> {
    config: Config,
    unlit_table: bool,
    adapter: wgpu::AdapterInfo,
    effective_features: u64,
    image_checksum: u64,
    replay_checksum: Option<u64>,
    reveal: Option<Reveal>,
    resources: ResourceCounts,
    occlusion_counts: Option<OcclusionCounts>,
    timestamps: Option<&'a [u64]>,
    frames: &'a [Frame],
}

impl Report<'_> {
    fn write(&self, mut out: impl Write) -> BenchResult<()> {
        let Self {
            config,
            unlit_table,
            adapter,
            effective_features,
            image_checksum,
            replay_checksum,
            reveal,
            resources,
            occlusion_counts,
            timestamps,
            frames,
        } = self;
        let timestamp_status = match (config.gpu_timing, timestamps) {
            (_, Some(_)) => "measured",
            (true, None) => "unsupported",
            (false, None) => "disabled",
        };
        let scene = config.scene_json();
        writeln!(out, "{{\"schema\":1,")?;
        writeln!(
            out,
            "\"source_fingerprint\":{},\"release\":{},\"unlit_table_requested\":{},",
            nullable(SOURCE.map(quoted)),
            !cfg!(debug_assertions),
            unlit_table
        )?;
        writeln!(
            out,
            "\"scene\":{scene},\"scene_fingerprint\":\"fnv1a64:{:016x}\",",
            fnv1a(scene.as_bytes())
        )?;
        writeln!(
            out,
            "\"final_rgba8_checksum\":\"fnv1a64:{image_checksum:016x}\","
        )?;
        writeln!(
            out,
            "\"next_rgba8_checksum\":{},",
            nullable(replay_checksum.map(|sum| format!("\"fnv1a64:{sum:016x}\""))),
        )?;
        writeln!(
            out,
            concat!(
                "\"adapter\":{{\"backend\":\"{:?}\",\"name\":{},\"driver\":{},\"driver_info\":{},",
                "\"device\":{},\"vendor\":{},\"device_pci_bus_id\":{}}},"
            ),
            adapter.backend,
            quoted(&adapter.name),
            quoted(&adapter.driver),
            quoted(&adapter.driver_info),
            adapter.device,
            adapter.vendor,
            quoted(&adapter.device_pci_bus_id),
        )?;
        writeln!(
            out,
            "\"effective_features\":{effective_features},\"effective_msaa\":{},",
            frames[0].stats.sample_count
        )?;
        writeln!(
            out,
            "\"warmup\":{},\"samples\":{},\"timestamp_status\":\"{timestamp_status}\",",
            config.warmup,
            frames.len()
        )?;
        writeln!(
            out,
            "\"final_gpu_resources\":{{\"materials\":{},\"mirror_slots\":{}}},",
            resources.materials, resources.mirror_slots,
        )?;
        writeln!(
            out,
            "\"allocation_scope\":{},",
            nullable(
                config
                    .allocations
                    .then(|| quoted("encode-thread Rust allocator including wgpu"))
            )
        )?;
        if let Some(OcclusionCounts {
            tested,
            first,
            second,
            main,
        }) = occlusion_counts
        {
            writeln!(
                out,
                "\"occlusion_diagnostics\":{{\"tested\":{tested},\"first\":{first},\"second\":{second},\"main\":{main}}},",
            )?;
        }
        if let Some(reveal) = reveal {
            writeln!(
                out,
                "\"reveal\":{{\"rgba8_checksum\":\"fnv1a64:{:016x}\",\"seed_frames\":[",
                reveal.checksum,
            )?;
            for (index, frame) in reveal.seed_frames.iter().enumerate() {
                frame.write(
                    &mut out,
                    config.warmup as usize - 2 + index,
                    "null",
                    *config,
                )?;
                if index == 0 {
                    writeln!(out, ",")?;
                }
            }
            writeln!(out, "],\"frame\":")?;
            reveal
                .frame
                .write(&mut out, config.warmup as usize, "null", *config)?;
            writeln!(out, "}},")?;
        }
        let span = |samples: Vec<u64>| quantiles(samples);
        let setter = span(frames.iter().map(|frame| frame.setter_encode_ns).collect());
        let encode = span(frames.iter().map(|frame| frame.encode_ns).collect());
        let submit = span(
            frames
                .iter()
                .map(|frame| frame.flush_submit_wait_ns)
                .collect(),
        );
        let gpu = nullable(timestamps.map(|values| span(values.to_vec()).json()));
        writeln!(
            out,
            "\"summary\":{{\"setter_encode_ns\":{},\"encode_ns\":{},\"flush_submit_wait_ns\":{},\"gpu_main_pass_ns\":{gpu}}},",
            setter.json(),
            encode.json(),
            submit.json(),
        )?;
        writeln!(out, "\"frames\":[")?;
        for (index, frame) in frames.iter().enumerate() {
            if index != 0 {
                writeln!(out, ",")?;
            }
            let gpu = nullable(timestamps.map(|values| values[index].to_string()));
            frame.write(
                &mut out,
                index + config.first_sample() as usize,
                &gpu,
                *config,
            )?;
        }
        writeln!(out, "\n]}}")?;
        Ok(())
    }
}

impl Frame {
    fn write(
        self,
        mut out: impl Write,
        ordinal: usize,
        gpu: &str,
        config: Config,
    ) -> io::Result<()> {
        let stats = self.stats;
        let allocation = allocation_json(self.allocations);
        let setter_allocation = allocation_json(self.setter_allocations);
        write!(
            out,
            concat!(
                "{{\"ordinal\":{},\"setter_encode_ns\":{},\"encode_ns\":{},\"flush_submit_wait_ns\":{},",
                "\"gpu_main_pass_ns\":{},\"allocations\":{},\"upload_bytes\":{},\"draw_calls\":{},",
                "\"instances\":{},\"nodes_culled\":{},\"local_lights\":{},\"local_lights_dropped\":{},",
                "\"light_tiles\":{},\"shadow_draw_calls\":{},\"local_shadow_draw_calls\":{},",
                "\"occlusion_tested_instances\":{},\"pipelines_created\":{},\"parity\":{},",
                "\"setter_allocations\":{},\"nodes_drawn\":{},\"flushed_upload_bytes\":{},",
                "\"flushed_buffer_writes\":{},\"flushed_texture_writes\":{}"
            ),
            ordinal,
            self.setter_encode_ns,
            self.encode_ns,
            self.flush_submit_wait_ns,
            gpu,
            allocation,
            stats.upload_bytes,
            stats.draw_calls,
            stats.instances,
            stats.nodes_culled,
            stats.local_lights,
            stats.local_lights_dropped,
            stats.light_tiles,
            stats.shadow_draw_calls,
            stats.local_shadow_draw_calls,
            stats.occlusion_tested_instances,
            stats.pipelines_created,
            ordinal % 2,
            setter_allocation,
            stats.nodes_drawn,
            self.uploads.bytes,
            self.uploads.buffer_writes,
            self.uploads.texture_writes,
        )?;
        if config.allocations {
            write!(out, ",\"engine_scratch_growth\":{}", self.scratch_growth)?;
        }
        if config.occlusion_layout().is_some() || config.occlusion_counts {
            write!(
                out,
                ",\"occlusion_culled_draws\":{}",
                stats.occlusion_culled_draws
            )?;
        }
        if config.shadow_receiver.is_some() {
            write!(
                out,
                ",\"shadow_casters\":{},\"local_shadow_casters\":{},\"local_shadow_lights\":{}",
                stats.shadow_casters, stats.local_shadow_casters, stats.local_shadow_lights,
            )?;
        }
        if let Some(lighting) = self.lighting {
            let fallback = nullable(lighting.fallback.map(|reason| format!("\"{reason:?}\"")));
            write!(
                out,
                concat!(
                    ",\"lighting\":{{\"requested\":\"{:?}\",\"effective\":\"{:?}\",\"fallback\":{},",
                    "\"input\":{},\"selected\":{},\"excluded_by_cap\":{},\"frustum_culled\":{},",
                    "\"view_cells\":{},\"view_memberships\":{},\"view_mask_bytes\":{},",
                    "\"view_upload_bytes\":{},\"view_bounds_rebuilt\":{},\"view_dispatches\":{}}}"
                ),
                lighting.requested,
                lighting.effective,
                fallback,
                lighting.input_lights,
                lighting.selected_lights,
                lighting.excluded_by_cap,
                lighting.frustum_culled,
                lighting.view_cells,
                lighting.view_memberships,
                lighting.view_mask_bytes,
                lighting.view_upload_bytes,
                lighting.view_bounds_rebuilt,
                lighting.view_dispatches,
            )?;
        }
        write!(out, "}}")
    }
}

fn allocation_json(requests: Option<Requests>) -> String {
    nullable(requests.map(|counts| {
        format!(
            "{{\"alloc\":{},\"realloc\":{},\"requested_bytes\":{}}}",
            counts.alloc, counts.realloc, counts.bytes
        )
    }))
}

struct Quantiles {
    p50: u64,
    p95: u64,
}

impl Quantiles {
    fn json(&self) -> String {
        format!("{{\"p50\":{},\"p95\":{}}}", self.p50, self.p95)
    }
}

fn quantiles(mut values: Vec<u64>) -> Quantiles {
    values.sort_unstable();
    Quantiles {
        p50: values[(values.len() * 50).div_ceil(100) - 1],
        p95: values[(values.len() * 95).div_ceil(100) - 1],
    }
}

fn nullable(value: Option<String>) -> String {
    value.unwrap_or_else(|| "null".into())
}

fn quoted(input: &str) -> String {
    use std::fmt::Write as _;
    let mut json = String::from("\"");
    for ch in input.chars() {
        match ch {
            '"' => json.push_str("\\\""),
            '\\' => json.push_str("\\\\"),
            '\u{0}'..='\u{1f}' => {
                write!(json, "\\u{:04x}", u32::from(ch)).expect("String formatting")
            }
            ch => json.push(ch),
        }
    }
    json.push('"');
    json
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}

fn nanos(value: Duration) -> u64 {
    value
        .as_nanos()
        .try_into()
        .expect("single frame fits in u64 nanoseconds")
}

fn main() -> BenchResult<()> {
    let Some(config) = Config::parse(std::env::args().skip(1))? else {
        println!("{USAGE}");
        return Ok(());
    };
    run(config, io::BufWriter::new(io::stdout().lock()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn targeted_workloads_reject_ambiguous_or_inactive_options() {
        let parse = |args: &str| Config::parse(args.split_whitespace().map(str::to_owned));
        for invalid in [
            "--scene occlusion --occlusion-batches single",
            "--scene nodes --occlusion --occlusion-visibility heavily-hidden",
            "--scene occlusion --occlusion --occlusion-visibility",
            "--scene occlusion --occlusion --occlusion-visibility full",
            "--scene occlusion --occlusion --occlusion-batches medium",
            "--scene occlusion --occlusion --occlusion-batches single --occlusion-batches short",
            "--scene occlusion --occlusion --occlusion-batches short --count 1234",
            "--scene occlusion --occlusion --occlusion-batches short --size 96x48",
            "--scene occlusion --occlusion --occlusion-counts --gpu-timing",
            "--scene occlusion --occlusion --occlusion-counts --allocations",
            "--scene occlusion --occlusion-counts",
            "--scene shadows --shadow-receiver half",
            "--scene lights --shadows --shadow-receiver half",
            "--scene shadows --local-shadows --shadow-receiver half --count 0",
            "--scene shadows --local-shadows --shadow-receiver half --count 17",
            "--scene shadows --shadows --shadow-receiver half --wide-lights",
        ] {
            assert!(parse(invalid).is_err(), "{invalid}");
        }
        assert!(parse("--scene shadows --shadows --shadow-receiver half --count 0").is_ok());
        assert!(
            parse("--scene shadows --local-shadows --shadow-receiver back-facing --pbr").is_ok()
        );
    }

    #[test]
    fn targeted_workload_fingerprint_uses_resolved_geometry() {
        let config = |args: &str| {
            Config::parse(args.split_whitespace().map(str::to_owned))
                .unwrap()
                .unwrap()
        };
        let legacy = config("--scene occlusion --occlusion");
        let default = config("--scene occlusion --occlusion --occlusion-batches single");
        let measured = config(
            "--scene occlusion --occlusion-visibility almost-all-visible --occlusion --gpu-timing",
        );
        let diagnostic =
            config("--scene occlusion --occlusion --occlusion-batches single --occlusion-counts");
        assert_ne!(legacy.scene_json(), default.scene_json());
        assert_eq!(default.scene_json(), measured.scene_json());
        assert_eq!(default.scene_json(), diagnostic.scene_json());
        let hidden = config("--scene occlusion --occlusion --occlusion-visibility heavily-hidden");
        assert_ne!(default.scene_json(), hidden.scene_json());
        let half = config("--scene shadows --shadows --shadow-receiver half");
        let lit = config("--scene shadows --shadows --shadow-receiver all-lit");
        assert_ne!(half.scene_json(), lit.scene_json());
    }

    #[test]
    fn validates_sample_counts_and_scene_option_compatibility() {
        let parse = |s: &str| Config::parse(s.split_whitespace().map(str::to_owned));
        assert!(parse("--samples 127").is_err());
        assert!(parse("--samples 2049").is_err());
        assert!(parse("--scene lights --dirty 10").is_err());
        assert!(parse("--scene nodes --count 0").is_err());
        assert!(parse("--scene batches --local-shadows").is_err());
        let config = parse("--scene materials --count 10000 --dirty 1")
            .unwrap()
            .unwrap();
        assert_eq!(config.edits_per_frame(), 100);
    }

    #[test]
    fn validates_visibility_churn_and_instance_controls() {
        let parse = |s: &str| Config::parse(s.split_whitespace().map(str::to_owned));
        for invalid in [
            "--scene materials --count 10 --visible 11",
            "--scene instances --visible 1",
            "--scene materials --visible 4 --churn unknown --dirty 1",
            "--scene materials --visible 4 --churn drawn",
            "--scene materials --visible 0 --churn drawn --dirty 1",
            "--scene materials --churn unused --dirty 1",
            "--scene nodes --churn drawn --dirty 1",
        ] {
            assert!(parse(invalid).is_err(), "{invalid}");
        }
        let config = |args: &str| parse(args).unwrap().unwrap();
        assert_eq!(config("--scene instances").count, 10_000);
        for (dirty, edits) in [(0, 0), (1, 100), (10, 1_000), (100, 10_000)] {
            let args = format!("--scene materials --visible 24 --dirty {dirty}");
            assert_eq!(config(&args).edits_per_frame(), edits);
        }
        let churn = config("--scene materials --visible 24 --churn drawn --dirty 10");
        assert_eq!(churn.edits_per_frame(), 3);
        let churn = config("--scene materials --visible 24 --churn unused --dirty 100");
        assert_eq!(churn.edits_per_frame(), 9_976);
    }

    #[test]
    fn legacy_scene_fingerprint_input_stays_byte_identical() {
        let config = Config::parse(
            "--scene materials --count 10000 --dirty 1 --moving-camera --size 192x96"
                .split_whitespace()
                .map(str::to_owned),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            config.scene_json(),
            concat!(
                r#"{"replay":1,"name":"materials","count":10000,"dirty_percent":1,"edits_per_frame":100,"#,
                r#""moving_camera":true,"tiled":false,"wide_lights":false,"pbr":false,"occlusion":false,"#,
                r#""shadows":false,"local_shadows":false,"width":192,"height":96,"target_format":"rgba8unorm-srgb","msaa":1}"#,
            ),
        );
    }

    #[test]
    fn validates_staggered_and_reveal_windows() {
        let parse = |args: &str| Config::parse(args.split_whitespace().map(str::to_owned));
        for invalid in [
            "--scene nodes --visible 24 --dirty 1 --staggered",
            "--scene materials --visible 24 --dirty 100 --staggered",
            "--scene materials --visible 24 --dirty 1 --staggered --churn unused",
            "--scene materials --visible 24 --dirty 1 --staggered --reveal",
            "--scene materials --count 100 --visible 90 --dirty 1 --staggered",
            "--scene materials --visible 9999 --dirty 1 --staggered",
            "--scene materials --visible 24 --reveal --moving-camera",
            "--scene materials --visible 24 --reveal --warmup 2",
            "--scene materials --reveal",
        ] {
            assert!(parse(invalid).is_err(), "{invalid}");
        }
        let staggered = parse("--scene materials --visible 24 --dirty 10 --staggered")
            .unwrap()
            .unwrap();
        assert_eq!(staggered.first_sample(), 192);
        assert!(staggered.scene_json().contains("\"staggered\":true"));
        let reveal = parse("--scene materials --visible 24 --reveal --warmup 3")
            .unwrap()
            .unwrap();
        assert_eq!(
            (reveal.warmup, reveal.first_sample(), reveal.samples),
            (3, 4, 128)
        );
        assert!(reveal.scene_json().contains("\"reveal\":true"));
    }

    #[test]
    fn replay_alternates_changes_and_keeps_static_state_stable() {
        let config = Config::parse(
            "--scene nodes --count 101 --dirty 1 --moving-camera"
                .split_whitespace()
                .map(str::to_owned),
        )
        .unwrap()
        .unwrap();
        assert_eq!(config.edits_per_frame(), 2);
        let mut workload = Workload::new(config).unwrap();
        let start = *workload.scene.camera();
        let before: Vec<_> = workload.scene.nodes().map(|(_, n)| n.transform).collect();
        workload.edit(0).unwrap();
        assert_ne!(*workload.scene.camera(), start);
        let changed: Vec<_> = workload
            .scene
            .nodes()
            .zip(&before)
            .enumerate()
            .filter_map(|(slot, ((_, n), before))| (n.transform != *before).then_some(slot))
            .collect();
        assert_eq!(changed, [0, 50]);
        workload.edit(1).unwrap();
        assert_eq!(*workload.scene.camera(), start);
        assert!(
            workload
                .scene
                .nodes()
                .zip(before)
                .all(|((_, n), before)| n.transform == before)
        );
    }
}
