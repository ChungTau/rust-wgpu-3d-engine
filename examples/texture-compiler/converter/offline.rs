use std::{
    fs,
    io::{self, BufWriter, Write},
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use engine_render::streaming::{codec::TextureFormat, ktx2};

use super::{
    check_size, exr, fail,
    process::{self, PrivateDir},
    recipe::{Recipe, Spec},
    reserve, samples,
};
use crate::contract::{
    Audit, ChildFootprint, ChildStage, Encoded, Failure, Fault, Level, Outcome, PixelKind, Pixels,
};

const LEVEL_DEADLINE: Duration = Duration::from_secs(60);
const MAX_INVOCATIONS: u32 = 16_384;
const MAX_STAGE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_CHILD_FOOTPRINT: u64 = 512 * 1024 * 1024;
const RECORDED_DIAGNOSTIC_BYTES: usize = 1024;
// Uncached xcrun lookup can start xcodebuild, which writes its own support files.
const DISCOVERY_FILE_LIMIT: u64 = 1024 * 1024;
const VERSION_FILE_LIMIT: u64 = 64 * 1024;
const PROCESS_WORK_BYTES: u64 = 256 * 1024;
const PNG_WORK_BYTES: u64 = 2 * 1024 * 1024;

pub(super) struct Offline {
    tool: Option<Tool>,
    unavailable: Option<(Fault, String)>,
    invocations: u32,
}

#[derive(Clone)]
struct Tool {
    program: PathBuf,
    version: String,
}

impl Offline {
    pub(super) fn new() -> Self {
        Self {
            tool: None,
            unavailable: None,
            invocations: 0,
        }
    }

    pub(super) fn required_work(
        format: TextureFormat,
        size: [u32; 2],
        input: PixelKind,
        limits: ktx2::Limits,
    ) -> Outcome<u64> {
        let recipe = Recipe::for_format(format)?;
        Ok(Plan::new(&recipe, format, size, input, limits)?.work_bytes)
    }

    pub(super) fn encode(&mut self, level: Level<'_>, audit: &mut dyn Audit) -> Outcome<Encoded> {
        let recipe = Recipe::for_format(level.format)?;
        let count = recipe.validate_pixels(level)?;
        let Plan {
            compressed,
            decoded,
            stage_bytes,
            work_bytes,
        } = Plan::new(
            &recipe,
            level.format,
            level.size,
            level.pixels.kind(),
            level.ktx,
        )?;
        if work_bytes > level.work_bytes {
            return Err(fail(
                Fault::Limit,
                "converter staging or decode working bytes",
            ));
        }

        let deadline = Instant::now() + LEVEL_DEADLINE;
        let footprint = level
            .work_bytes
            .saturating_sub(compressed.payload)
            .saturating_sub(PROCESS_WORK_BYTES)
            .min(MAX_CHILD_FOOTPRINT);
        let tool = self.tool(audit, deadline, footprint)?;
        let dir = PrivateDir::new()?;
        if level.wrap[0] != level.wrap[1] {
            audit.record(
                "converter_wrap_approximation",
                &[
                    (
                        "requested",
                        &format!("{:?}/{:?}", level.wrap[0], level.wrap[1]),
                    ),
                    ("encoded", "Clamp"),
                ],
            )?;
        }
        write_stage(&dir, &recipe, level, stage_bytes)?;
        let context = RunContext {
            dir: &dir,
            deadline,
            footprint,
            size: Some(level.size),
            version: &tool.version,
        };

        self.invoke(
            audit,
            &context,
            Invocation {
                stage: "encode",
                program: &tool.program,
                args: recipe.encode_args(level),
                output: Some(("level.ktx2", compressed.max_file)),
            },
        )?;
        let blocks = {
            let container = dir.read_ktx("level.ktx2", &compressed)?;
            let bytes = compressed.blocks(&container)?;
            let mut blocks = reserve(bytes.len())?;
            blocks.extend_from_slice(bytes);
            blocks
        };
        self.invoke(
            audit,
            &context,
            Invocation {
                stage: "decode",
                program: &tool.program,
                args: recipe.decode_args(),
                output: Some(("decoded.ktx2", decoded.max_file)),
            },
        )?;
        let bytes = dir.read_ktx("decoded.ktx2", &decoded)?;
        let pixels = decoded.blocks(&bytes)?;
        let reference = samples(
            pixels,
            count,
            recipe.decoded.type_size() as usize,
            recipe.reference_channels(),
            Fault::InvalidOutput,
        )?;
        Ok(Encoded { blocks, reference })
    }

    fn tool(&mut self, audit: &mut dyn Audit, deadline: Instant, footprint: u64) -> Outcome<Tool> {
        if let Some((kind, detail)) = &self.unavailable {
            return Err(fail(*kind, detail.clone()));
        }
        if let Some(tool) = &self.tool {
            return Ok(tool.clone());
        }
        match self.discover(audit, deadline, footprint) {
            Ok(tool) => {
                self.tool = Some(tool.clone());
                Ok(tool)
            }
            Err(error) if error.kind == Fault::MissingTool => {
                audit.record("tool", &[("status", "missing"), ("detail", &error.detail)])?;
                self.unavailable = Some((error.kind, error.detail.clone()));
                Err(error)
            }
            Err(error) => Err(error),
        }
    }

    fn discover(
        &mut self,
        audit: &mut dyn Audit,
        deadline: Instant,
        footprint: u64,
    ) -> Outcome<Tool> {
        let dir = PrivateDir::new()?;
        let context = RunContext {
            dir: &dir,
            deadline,
            footprint,
            size: None,
            version: "",
        };
        let found = self
            .invoke(
                audit,
                &context,
                Invocation {
                    stage: "discovery",
                    program: Path::new("/usr/bin/xcrun"),
                    args: vec!["--find".into(), "TextureConverter".into()],
                    output: None,
                },
            )
            .map_err(missing_on_exit)?;
        let path = std::str::from_utf8(&found)
            .map_err(|_| fail(Fault::MissingTool, "xcrun did not return a UTF-8 tool path"))?
            .trim();
        let program = trusted_tool(path)?;
        let version = self.invoke(
            audit,
            &context,
            Invocation {
                stage: "version",
                program: &program,
                args: vec!["--version".into()],
                output: None,
            },
        )?;
        let version = std::str::from_utf8(&version)
            .map_err(|_| fail(Fault::MissingTool, "TextureConverter version was not UTF-8"))?
            .trim();
        if version.len() > 128
            || !version.starts_with("TextureConverter ")
            || !version
                .bytes()
                .all(|byte| byte.is_ascii_graphic() || byte == b' ')
        {
            return Err(fail(
                Fault::MissingTool,
                "unexpected TextureConverter version line",
            ));
        }
        audit.record(
            "tool",
            &[
                ("status", "available"),
                ("path", &program.to_string_lossy()),
                ("version", version),
            ],
        )?;
        Ok(Tool {
            program,
            version: version.to_owned(),
        })
    }

    fn invoke(
        &mut self,
        audit: &mut dyn Audit,
        context: &RunContext<'_>,
        call: Invocation<'_>,
    ) -> Outcome<Vec<u8>> {
        if self.invocations >= MAX_INVOCATIONS {
            return Err(fail(Fault::Limit, "offline tool invocation limit reached"));
        }
        self.invocations += 1;
        let file_limit = match call.output {
            Some((_, limit)) => limit,
            None if call.stage == "discovery" => DISCOVERY_FILE_LIMIT,
            None => VERSION_FILE_LIMIT,
        };
        let run = process::run(
            call.program,
            &call.args,
            context.dir,
            file_limit,
            context.footprint,
            context.deadline,
        );
        let status = run
            .status
            .map_or_else(|| "unavailable".to_owned(), |status| status.to_string());
        let dimensions = context.size.map_or_else(
            || "n/a".to_owned(),
            |[width, height]| format!("{width}x{height}"),
        );
        let output_len = call
            .output
            .and_then(|(name, _)| context.dir.output_len(name));
        let output_len = output_len.map_or_else(|| "unavailable".to_owned(), |len| len.to_string());
        let stdout = digest(&run.stdout);
        let stderr = digest(&run.stderr);
        let child_pressure = run
            .footprint_excess
            .as_ref()
            .and_then(|excess| classify_pressure(call.stage, context.size, excess));
        let outcome = if child_pressure.is_some() {
            "ChildFootprint".to_owned()
        } else {
            run.result
                .as_ref()
                .err()
                .map_or_else(|| "ok".into(), |error| format!("{:?}", error.kind))
        };
        audit.record(
            "invocation",
            &[
                ("number", &self.invocations.to_string()),
                ("stage", call.stage),
                ("path", &call.program.to_string_lossy()),
                ("version", context.version),
                ("args", &call.args.join(" ")),
                ("dimensions", &dimensions),
                ("output_bytes", &output_len),
                ("exit_status", &status),
                ("result", &outcome),
                ("stdout_bytes", &run.stdout.len().to_string()),
                ("stderr_bytes", &run.stderr.len().to_string()),
                ("stdout", &stdout),
                ("stderr", &stderr),
            ],
        )?;
        if let Some(excess) = run.footprint_excess {
            audit.record(
                "converter_pressure",
                &[
                    ("number", &self.invocations.to_string()),
                    ("stage", call.stage),
                    ("dimensions", &dimensions),
                    ("allowance_bytes", &excess.allowance.to_string()),
                    ("sampled_bytes", &excess.sampled.to_string()),
                ],
            )?;
        }
        run.result.map_err(|mut error| {
            let detail = if stderr.trim().is_empty() {
                stdout.trim()
            } else {
                stderr.trim()
            };
            error.detail = format!(
                "{}: {} ({})",
                call.stage,
                error.detail,
                digest(detail.as_bytes())
            );
            if let Some(excess) = child_pressure {
                error.kind = Fault::ChildFootprint(excess);
                error.detail = format!(
                    "{}: sampled child footprint {} B exceeds {} B allowance at {}",
                    call.stage, excess.sampled, excess.allowance, dimensions
                );
            }
            if error.kind == Fault::Timeout {
                self.unavailable = Some((error.kind, error.detail.clone()));
            }
            error
        })?;
        Ok(run.stdout)
    }
}

pub(super) fn classify_pressure(
    stage: &str,
    size: Option<[u32; 2]>,
    excess: &process::FootprintExcess,
) -> Option<ChildFootprint> {
    let stage = match stage {
        "encode" => ChildStage::Encode,
        "decode" => ChildStage::Decode,
        _ => return None,
    };
    Some(ChildFootprint {
        stage,
        size: size?,
        sampled: excess.sampled,
        allowance: excess.allowance,
    })
}

struct Plan {
    compressed: Spec,
    decoded: Spec,
    stage_bytes: u64,
    work_bytes: u64,
}

impl Plan {
    fn new(
        recipe: &Recipe,
        format: TextureFormat,
        size: [u32; 2],
        input: PixelKind,
        limits: ktx2::Limits,
    ) -> Outcome<Self> {
        let count = check_size(size, limits)? as u64;
        let compressed = Spec::new(format, size, limits)?;
        let decoded = Spec::new(recipe.decoded, size, limits)?;
        let arithmetic = || fail(Fault::Limit, "converter work estimate arithmetic");
        let reference_bytes = count.checked_mul(16).ok_or_else(arithmetic)?;
        let (stage_bytes, stage_work) = match input {
            PixelKind::Rgba8 => (
                count.checked_mul(8).and_then(|n| n.checked_add(64 * 1024)),
                PNG_WORK_BYTES + 12 * u64::from(size[0]),
            ),
            PixelKind::Float => (
                reference_bytes.checked_add(16 * u64::from(size[1]) + 512),
                16 * 1024,
            ),
        };
        let stage_bytes = stage_bytes
            .filter(|&bytes| bytes <= MAX_STAGE_BYTES)
            .ok_or_else(|| fail(Fault::Limit, "converter private staging byte limit"))?;
        let decode_work = decoded
            .max_file
            .checked_add(reference_bytes)
            .ok_or_else(arithmetic)?;
        let work_bytes = stage_work
            .max(PROCESS_WORK_BYTES)
            .max(decode_work)
            .max(compressed.max_file)
            .checked_add(compressed.payload)
            .ok_or_else(arithmetic)?;
        Ok(Self {
            compressed,
            decoded,
            stage_bytes,
            work_bytes,
        })
    }
}

struct RunContext<'a> {
    dir: &'a PrivateDir,
    deadline: Instant,
    footprint: u64,
    size: Option<[u32; 2]>,
    version: &'a str,
}

struct Invocation<'a> {
    stage: &'static str,
    program: &'a Path,
    args: Vec<String>,
    output: Option<(&'static str, u64)>,
}

fn digest(bytes: &[u8]) -> std::borrow::Cow<'_, str> {
    String::from_utf8_lossy(&bytes[..bytes.len().min(RECORDED_DIAGNOSTIC_BYTES)])
}

fn missing_on_exit(error: Failure) -> Failure {
    if error.kind == Fault::Process {
        fail(Fault::MissingTool, error.detail)
    } else {
        error
    }
}

fn trusted_tool(path: &str) -> Outcome<PathBuf> {
    let suffix = "/Contents/Developer/usr/bin/TextureConverter";
    let trusted = || {
        fail(
            Fault::MissingTool,
            "xcrun did not select a trusted system Xcode TextureConverter",
        )
    };
    let app = path
        .strip_prefix("/Applications/")
        .and_then(|path| path.strip_suffix(suffix))
        .ok_or_else(trusted)?;
    if !app.starts_with("Xcode")
        || !app.ends_with(".app")
        || app.contains('/')
        || app.contains('\n')
    {
        return Err(trusted());
    }
    let path = Path::new(path);
    let actual = path.canonicalize().map_err(|_| trusted())?;
    if actual != path {
        return Err(trusted());
    }
    for (i, entry) in path.ancestors().enumerate() {
        if entry == Path::new("/Applications") {
            return Ok(actual);
        }
        let meta = fs::symlink_metadata(entry).map_err(|_| trusted())?;
        if meta.uid() != 0
            || meta.mode() & 0o022 != 0
            || (i == 0 && (!meta.is_file() || meta.mode() & 0o111 == 0))
            || (i != 0 && !meta.is_dir())
        {
            return Err(trusted());
        }
    }
    Err(trusted())
}

fn write_stage(dir: &PrivateDir, recipe: &Recipe, level: Level<'_>, cap: u64) -> Outcome<()> {
    let file = dir.create(recipe.stage_name())?;
    let mut out = BufWriter::with_capacity(
        8192,
        Capped {
            out: file,
            remaining: cap,
        },
    );
    let io = |error| fail(Fault::Io, format!("write private converter input: {error}"));
    match level.pixels {
        Pixels::Rgba8(bytes) => {
            let png_error =
                |error| fail(Fault::Io, format!("write private converter PNG: {error}"));
            let mut encoder = png::Encoder::new(&mut out, level.size[0], level.size[1]);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            if level.format.is_srgb() {
                encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
            }
            let mut png = encoder.write_header().map_err(png_error)?;
            let mut stream = png.stream_writer_with_size(8192).map_err(png_error)?;
            stream.write_all(bytes).map_err(io)?;
            stream.finish().map_err(png_error)?;
            png.finish().map_err(png_error)?;
        }
        Pixels::Float(pixels) => {
            exr::write(&mut out, level.size, pixels, recipe.stage_alpha()).map_err(io)?
        }
    }
    out.flush().map_err(io)
}

struct Capped<W> {
    out: W,
    remaining: u64,
}

impl<W: Write> Write for Capped<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.len() as u64 > self.remaining {
            return Err(io::Error::other(
                "converter input exceeds private staging limit",
            ));
        }
        let bytes = self.out.write(buf)?;
        self.remaining -= bytes as u64;
        Ok(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct IgnoreAudit;

    impl Audit for IgnoreAudit {
        fn record(&mut self, _: &'static str, _: &[(&str, &str)]) -> Outcome<()> {
            Ok(())
        }
    }

    #[test]
    fn discovery_allows_bounded_xcodebuild_support_files() {
        for (stage, kib, expected) in [
            ("discovery", 512, Ok(())),
            ("discovery", 1025, Err(Fault::Limit)),
            ("version", 512, Err(Fault::Limit)),
        ] {
            let dir = PrivateDir::new().unwrap();
            let context = RunContext {
                dir: &dir,
                deadline: Instant::now() + Duration::from_secs(5),
                footprint: MAX_CHILD_FOOTPRINT,
                size: None,
                version: "",
            };
            let result = Offline::new().invoke(
                &mut IgnoreAudit,
                &context,
                Invocation {
                    stage,
                    program: Path::new("/bin/dd"),
                    args: vec![
                        "if=/dev/zero".into(),
                        "of=lookup-support".into(),
                        "bs=1024".into(),
                        format!("count={kib}"),
                    ],
                    output: None,
                },
            );
            assert_eq!(result.map(|_| ()).map_err(|error| error.kind), expected);
        }
    }
}
