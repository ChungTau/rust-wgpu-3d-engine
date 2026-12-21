use std::path::PathBuf;

use engine_core::math::Vec3;
use engine_render::streaming::cluster::{
    ClusterFeedback, ClusterMode, ClusterOptions, ClusterReason,
};

use crate::{Result, playback::Limits};

pub const HELP: &str = "cluster_streaming PACK
    [--mode direct|oracle|indirect|auto] [--feedback cpu|desktop] [--compact] [--gpu-timing]
    [--require-effective direct|oracle|indirect] [--require-feedback desktop]
    [--expect-fallback limit|threshold|ineligible|incompatible] [--require-all-cluster]
    [--source file|memory|slow] [--geometry auto|ordinary|paged]
    [--trace fixed-near|fixed-far|near-far|move|churn] [--height WORLD] [--far-height WORLD]
    [--center X,Y,Z] [--lod-bias FLOAT] [--size WIDTHxHEIGHT] [--expect-cut any|roots|leaves]
    [--placements COUNT] [--reject-percent 0..99] [--offscreen grouped|interleaved]
    [--allocations] [--frames 0..4096] [--warmup 0..4096] [--out NEW_PNG_DIRECTORY]
    [--cpu-mib 128] [--gpu-mib 128] [--upload-mib 16] [--slots 1024] [--uses 512]
    [--max-cluster-slots 65536] [--max-requests 4096] [--cluster-mib 16] [--min-cluster-slots 256]

Default is the unchanged direct path and CPU demand. Desktop feedback success
requires an accepted GPU observation. Use W3D_GEOMETRY_SLABS=1 with --compact.
Use --expect-fallback for intentional
refusals. The timed batch excludes PNG capture and source tracing output.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trace {
    FixedNear,
    FixedFar,
    NearFar,
    Move,
    Churn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    File,
    Memory,
    Slow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Geometry {
    Auto,
    Ordinary,
    Paged,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cut {
    Any,
    Roots,
    Leaves,
}

pub struct Options {
    pub path: PathBuf,
    pub source: SourceKind,
    pub geometry: Geometry,
    pub cut: Cut,
    pub trace: Trace,
    pub size: (u32, u32),
    pub height: Option<f32>,
    pub far_height: Option<f32>,
    pub center: Option<Vec3>,
    pub bias: f32,
    pub frames: u32,
    pub warmup: u32,
    pub out: Option<PathBuf>,
    pub placements: Option<u32>,
    pub reject: u32,
    pub interleaved: bool,
    pub limits: Limits,
    pub cluster: ClusterOptions,
    pub gpu_timing: bool,
    pub allocations: bool,
    pub require: Option<ClusterMode>,
    pub require_all: bool,
    pub require_feedback: bool,
    pub fallback: Option<ClusterReason>,
}

fn mode(value: &str) -> Result<ClusterMode> {
    match value {
        "direct" => Ok(ClusterMode::Direct),
        "oracle" => Ok(ClusterMode::CpuOracle),
        "indirect" => Ok(ClusterMode::Indirect),
        "auto" => Ok(ClusterMode::Auto),
        _ => Err(format!("unknown cluster mode {value}").into()),
    }
}

fn mib(value: &str) -> Result<u64> {
    u64::checked_mul(value.parse()?, 1 << 20)
        .filter(|&bytes| bytes > 0)
        .ok_or_else(|| "set a positive MiB value within u64".into())
}

impl Options {
    pub fn parse(mut args: impl Iterator<Item = String>) -> Result<Self> {
        let path = args.next().ok_or(HELP)?.into();
        let defaults = ClusterOptions::default();
        let mut mode_requested = defaults.mode();
        let mut feedback = defaults.feedback();
        let (mut slots, mut requests, mut bytes) = (
            defaults.max_slots(),
            defaults.max_requests(),
            defaults.max_bytes(),
        );
        let mut min_slots = defaults.min_slots();
        let mut compact = false;
        let mut opt = Self {
            path,
            source: SourceKind::File,
            geometry: Geometry::Auto,
            cut: Cut::Any,
            trace: Trace::FixedNear,
            size: (640, 480),
            height: None,
            far_height: None,
            center: None,
            bias: 1.0,
            frames: 0,
            warmup: 192,
            out: None,
            placements: None,
            reject: 0,
            interleaved: false,
            limits: Limits::default(),
            cluster: defaults,
            gpu_timing: false,
            allocations: false,
            require: None,
            require_all: false,
            require_feedback: false,
            fallback: None,
        };
        while let Some(flag) = args.next() {
            if flag == "--require-all-cluster" {
                opt.require_all = true;
                continue;
            }
            if flag == "--compact" {
                compact = true;
                continue;
            }
            if flag == "--allocations" {
                opt.allocations = true;
                continue;
            }
            if flag == "--gpu-timing" {
                opt.gpu_timing = true;
                continue;
            }
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {flag}"))?;
            match (flag.as_str(), value.as_str()) {
                ("--mode", value) => mode_requested = mode(value)?,
                ("--require-effective", value) => opt.require = Some(mode(value)?),
                ("--expect-fallback", "limit") => opt.fallback = Some(ClusterReason::Limit),
                ("--expect-fallback", "threshold") => {
                    opt.fallback = Some(ClusterReason::BelowThreshold)
                }
                ("--expect-fallback", "ineligible") => {
                    opt.fallback = Some(ClusterReason::NoEligibleBatches)
                }
                ("--expect-fallback", "incompatible") => {
                    opt.fallback = Some(ClusterReason::IncompatibleFrame)
                }
                ("--feedback", "cpu") => feedback = ClusterFeedback::Cpu,
                ("--feedback", "desktop") => feedback = ClusterFeedback::Desktop,
                ("--require-feedback", "desktop") => opt.require_feedback = true,
                ("--source", "file") => opt.source = SourceKind::File,
                ("--source", "memory") => opt.source = SourceKind::Memory,
                ("--source", "slow") => opt.source = SourceKind::Slow,
                ("--geometry", "auto") => opt.geometry = Geometry::Auto,
                ("--geometry", "ordinary") => opt.geometry = Geometry::Ordinary,
                ("--geometry", "paged") => opt.geometry = Geometry::Paged,
                ("--expect-cut", "any") => opt.cut = Cut::Any,
                ("--expect-cut", "roots") => opt.cut = Cut::Roots,
                ("--expect-cut", "leaves") => opt.cut = Cut::Leaves,
                ("--trace", "fixed-near") => opt.trace = Trace::FixedNear,
                ("--trace", "fixed-far") => opt.trace = Trace::FixedFar,
                ("--trace", "near-far") => opt.trace = Trace::NearFar,
                ("--trace", "move") => opt.trace = Trace::Move,
                ("--trace", "churn") => opt.trace = Trace::Churn,
                ("--offscreen", "grouped") => opt.interleaved = false,
                ("--offscreen", "interleaved") => opt.interleaved = true,
                ("--size", value) => {
                    let (width, height) =
                        value.split_once('x').ok_or("set size as WIDTHxHEIGHT")?;
                    opt.size = (width.parse()?, height.parse()?);
                }
                ("--center", value) => {
                    let axes = value
                        .split(',')
                        .map(str::parse::<f32>)
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    let [x, y, z] = axes[..] else {
                        return Err("set center as X,Y,Z".into());
                    };
                    opt.center = Some(Vec3::new(x, y, z));
                }
                ("--height", value) => opt.height = Some(value.parse()?),
                ("--far-height", value) => opt.far_height = Some(value.parse()?),
                ("--lod-bias", value) => opt.bias = value.parse()?,
                ("--frames", value) => opt.frames = value.parse()?,
                ("--warmup", value) => opt.warmup = value.parse()?,
                ("--out", _) => opt.out = Some(value.into()),
                ("--placements", value) => opt.placements = Some(value.parse()?),
                ("--reject-percent", value) => opt.reject = value.parse()?,
                ("--cpu-mib", value) => opt.limits.cpu_bytes = mib(value)?,
                ("--gpu-mib", value) => opt.limits.gpu_bytes = mib(value)?,
                ("--upload-mib", value) => opt.limits.upload_bytes = mib(value)?,
                ("--slots", value) => opt.limits.slots = value.parse()?,
                ("--uses", value) => opt.limits.uses = value.parse()?,
                ("--max-cluster-slots", value) => slots = value.parse()?,
                ("--max-requests", value) => requests = value.parse()?,
                ("--cluster-mib", value) => bytes = mib(value)?,
                ("--min-cluster-slots", value) => min_slots = value.parse()?,
                _ => return Err(format!("unknown option or value {flag} {value}").into()),
            }
        }
        if opt.size.0 == 0
            || opt.size.1 == 0
            || opt.frames > 4096
            || opt.warmup > 4096
            || !opt.bias.is_finite()
            || opt.bias < 0.0
            || [opt.height, opt.far_height]
                .into_iter()
                .flatten()
                .any(|x| !x.is_finite() || x <= 0.0)
            || opt.center.is_some_and(|x: Vec3| !x.is_finite())
        {
            return Err("invalid image size, frame count, framing or LOD bias".into());
        }
        if opt.placements.is_some_and(|x| !(1..=65536).contains(&x))
            || opt.reject > 99
            || opt.reject != 0 && opt.placements.is_none()
            || opt.trace == Trace::Churn && opt.placements.is_none()
        {
            return Err(
                "rejection and churn require 1–65536 keyed placements per source node".into(),
            );
        }
        if opt.require == Some(ClusterMode::Auto)
            || opt.require_feedback && feedback != ClusterFeedback::Desktop
            || opt.fallback.is_some() && opt.require.is_some_and(|m| m != ClusterMode::Direct)
        {
            return Err("conflicting require-effective, fallback, or feedback controls".into());
        }
        opt.cluster = ClusterOptions::new(mode_requested)
            .with_feedback(feedback)
            .with_slab_compaction(compact)
            .with_limits(slots, requests, bytes)?
            .with_min_slots(min_slots);
        Ok(opt)
    }
}
