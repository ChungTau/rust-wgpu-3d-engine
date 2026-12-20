use std::path::PathBuf;

use engine_render::streaming::cluster::ClusterMode;
use engine_render::visibility::{VisibilityMode, VisibilityReason};

use crate::{Result, playback::Limits};

pub const HELP: &str = "visibility_streaming fixture NEW_PACK
visibility_streaming PACK
    [--mode disabled|forward|visibility] [--input direct|oracle|indirect]
    [--require-effective disabled|forward|visibility] [--require-input direct|oracle|indirect]
    [--expect-fallback frame|clipping|material|layout|proof|limit|budget|no-cut]
    [--source file|memory|slow] [--scene low|overdraw] [--layers 1..512]
    [--size WIDTHxHEIGHT] [--height WORLD] [--samples 1|4]
    [--expect-mip 0..31|selected] [--expect-pages N]
    [--frames 0..4096] [--warmup 0..4096] [--gpu-timing] [--out NEW_DIRECTORY]
    [--cpu-mib 128] [--gpu-mib 128] [--upload-mib 16] [--slots 1024] [--uses 512]

Generate the shared two-material, two-page PBR pack with the fixture command.
The upload retains optional position evidence only when visibility is requested.
Use an explicit required mode or expected fallback to turn the run into a check.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    File,
    Memory,
    Slow,
}

pub struct Options {
    pub path: PathBuf,
    pub mode: VisibilityMode,
    pub input: ClusterMode,
    pub required: Option<VisibilityMode>,
    pub required_input: Option<ClusterMode>,
    pub fallback: Option<VisibilityReason>,
    pub source: SourceKind,
    pub layers: u32,
    pub size: (u32, u32),
    pub height: f32,
    pub samples: u32,
    pub mip: Option<u32>,
    pub pages: Option<u32>,
    pub frames: u32,
    pub warmup: u32,
    pub gpu_timing: bool,
    pub out: Option<PathBuf>,
    pub limits: Limits,
}

impl Options {
    pub fn parse(path: PathBuf, mut args: impl Iterator<Item = String>) -> Result<Self> {
        let mut opt = Self {
            path,
            mode: VisibilityMode::Disabled,
            input: ClusterMode::Direct,
            required: None,
            required_input: None,
            fallback: None,
            source: SourceKind::File,
            layers: 1,
            size: (96, 72),
            height: 2.5,
            samples: 1,
            mip: Some(0),
            pages: None,
            frames: 0,
            warmup: 192,
            gpu_timing: false,
            out: None,
            limits: Limits::default(),
        };
        let mut scene_layers = 1;
        let mut override_layers = None;
        while let Some(flag) = args.next() {
            if flag == "--gpu-timing" {
                opt.gpu_timing = true;
                continue;
            }
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {flag}"))?;
            match (flag.as_str(), value.as_str()) {
                ("--mode", value) => opt.mode = mode(value)?,
                ("--input", value) => opt.input = input(value)?,
                ("--require-effective", value) => opt.required = Some(mode(value)?),
                ("--require-input", value) => opt.required_input = Some(input(value)?),
                ("--expect-fallback", value) => opt.fallback = Some(fallback(value)?),
                ("--source", "file") => opt.source = SourceKind::File,
                ("--source", "memory") => opt.source = SourceKind::Memory,
                ("--source", "slow") => opt.source = SourceKind::Slow,
                ("--scene", "low") => scene_layers = 1,
                ("--scene", "overdraw") => scene_layers = 64,
                ("--layers", value) => override_layers = Some(value.parse()?),
                ("--height", value) => opt.height = value.parse()?,
                ("--samples", value) => opt.samples = value.parse()?,
                ("--expect-mip", "selected") => opt.mip = None,
                ("--expect-mip", value) => opt.mip = Some(value.parse()?),
                ("--expect-pages", value) => opt.pages = Some(value.parse()?),
                ("--frames", value) => opt.frames = value.parse()?,
                ("--warmup", value) => opt.warmup = value.parse()?,
                ("--out", _) => opt.out = Some(value.into()),
                ("--cpu-mib", value) => opt.limits.cpu_bytes = mib(value)?,
                ("--gpu-mib", value) => opt.limits.gpu_bytes = mib(value)?,
                ("--upload-mib", value) => opt.limits.upload_bytes = mib(value)?,
                ("--slots", value) => opt.limits.slots = value.parse()?,
                ("--uses", value) => opt.limits.uses = value.parse()?,
                ("--size", value) => {
                    let (width, height) =
                        value.split_once('x').ok_or("set size as WIDTHxHEIGHT")?;
                    opt.size = (width.parse()?, height.parse()?);
                }
                _ => return Err(format!("unknown option or value {flag} {value}").into()),
            }
        }
        opt.layers = override_layers.unwrap_or(scene_layers);
        if !(1..=512).contains(&opt.layers)
            || !matches!(opt.samples, 1 | 4)
            || opt.size.0 == 0
            || opt.size.1 == 0
            || !opt.height.is_finite()
            || opt.height <= 0.0
            || opt.frames > 4096
            || opt.warmup > 4096
            || opt.mip.is_some_and(|mip| mip > 31)
            || opt.pages == Some(0)
        {
            return Err("invalid dimensions, layers, samples, mip, pages or frame count".into());
        }
        if opt.fallback.is_some()
            && (opt.mode != VisibilityMode::Visibility
                || opt
                    .required
                    .is_some_and(|mode| mode != VisibilityMode::Forward))
        {
            return Err("fallback requires a visibility request and a forward result".into());
        }
        Ok(opt)
    }
}

fn mode(value: &str) -> Result<VisibilityMode> {
    match value {
        "disabled" => Ok(VisibilityMode::Disabled),
        "forward" => Ok(VisibilityMode::Forward),
        "visibility" => Ok(VisibilityMode::Visibility),
        _ => Err(format!("unknown color mode {value}").into()),
    }
}

fn input(value: &str) -> Result<ClusterMode> {
    match value {
        "direct" => Ok(ClusterMode::Direct),
        "oracle" => Ok(ClusterMode::CpuOracle),
        "indirect" => Ok(ClusterMode::Indirect),
        _ => Err(format!("unknown draw input {value}").into()),
    }
}

fn fallback(value: &str) -> Result<VisibilityReason> {
    match value {
        "frame" => Ok(VisibilityReason::UnsupportedFrame),
        "clipping" => Ok(VisibilityReason::Clipping),
        "material" => Ok(VisibilityReason::UnsupportedMaterial),
        "layout" => Ok(VisibilityReason::Layout),
        "proof" => Ok(VisibilityReason::MissingProof),
        "limit" => Ok(VisibilityReason::Limit),
        "budget" => Ok(VisibilityReason::Budget),
        "no-cut" => Ok(VisibilityReason::NoCut),
        _ => Err(format!("unknown fallback reason {value}").into()),
    }
}

fn mib(value: &str) -> Result<u64> {
    u64::checked_mul(value.parse()?, 1 << 20)
        .filter(|&bytes| bytes > 0)
        .ok_or_else(|| "set a positive MiB value within u64".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_conflicting_requirements_and_invalid_controls() {
        for args in [
            &["--mode", "forward", "--expect-fallback", "frame"][..],
            &[
                "--mode",
                "visibility",
                "--require-effective",
                "visibility",
                "--expect-fallback",
                "frame",
            ],
            &["--require-input", "auto"],
            &["--size", "0x72"],
            &["--height", "NaN"],
            &["--samples", "2"],
            &["--layers", "513"],
            &["--expect-mip", "32"],
            &["--frames", "4097"],
        ] {
            assert!(
                Options::parse(
                    "shared.pack".into(),
                    args.iter().copied().map(str::to_owned)
                )
                .is_err(),
                "{args:?}"
            );
        }
    }

    #[test]
    fn optional_gpu_timing_flag_does_not_consume_a_following_option() {
        let options = Options::parse(
            "shared.pack".into(),
            ["--gpu-timing", "--input", "indirect"]
                .into_iter()
                .map(str::to_owned),
        )
        .unwrap();
        assert!(options.gpu_timing);
        assert_eq!(options.input, ClusterMode::Indirect);
    }
}
