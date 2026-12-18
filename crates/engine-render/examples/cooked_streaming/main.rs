//! Play a cooked R6 pack headlessly using the public Engine and streaming host.
//!
//! Pass the pack path, asset ID and revision reported by texture-compiler inspect.
//! Use `--help` for the source, camera and measurement options.

mod fixture;
mod measure;
mod playback;
mod trace;

use std::error::Error;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use engine_core::ImageData;
use engine_render::streaming::codec::TextureFormat;
use engine_render::streaming::manifest::AssetKey;
use engine_render::streaming::texture::ResidentInfo;
use engine_render::streaming::{FileSource, MemorySource, Source, SourceId};
use engine_render::wgpu::Features;

use playback::{CameraPath, Player};
use trace::{ObservedSource, ReadLog};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const HELP: &str = "cooked_streaming --pack PATH --asset HEX --revision HEX
    [--source file|memory|slow] [--mode auto|raw|astc|bc|etc2|astc-hdr]
    [--path camera|fixed] [--require-format VK_ID] [--output FILE.png]
    [--frames 0..256] [--first-near]
cooked_streaming --write-fixture PATH

The camera path renders far, near, far, near and prints the first-near checkpoint.
The fixed path holds the near framing from the start. --first-near stops the camera
path at the first near checkpoint. --frames defaults to 128, after 192 warmup frames.
File uses positional reads. Memory loads the pack once. Slow adds 2 ms to each
positional memory read. Output consists of tagged tab-separated records.";

#[derive(Clone, Copy, Debug)]
enum Mode {
    Auto,
    Raw,
    Astc,
    Bc,
    Etc2,
    AstcHdr,
}

impl Mode {
    fn features(self) -> Features {
        match self {
            Self::Auto => {
                Features::TEXTURE_COMPRESSION_ASTC
                    | Features::TEXTURE_COMPRESSION_ASTC_HDR
                    | Features::TEXTURE_COMPRESSION_BC
                    | Features::TEXTURE_COMPRESSION_ETC2
                    | Features::FLOAT32_FILTERABLE
            }
            Self::Raw => Features::empty(),
            Self::Astc => Features::TEXTURE_COMPRESSION_ASTC,
            Self::Bc => Features::TEXTURE_COMPRESSION_BC,
            Self::Etc2 => Features::TEXTURE_COMPRESSION_ETC2,
            Self::AstcHdr => Features::TEXTURE_COMPRESSION_ASTC_HDR,
        }
    }
}

struct Options {
    pack: PathBuf,
    asset: AssetKey,
    source: String,
    mode: Mode,
    path: CameraPath,
    required: Option<TextureFormat>,
    output: Option<PathBuf>,
    frames: u32,
    first_near: bool,
}

fn options(args: impl IntoIterator<Item = String>) -> Result<Options> {
    let mut args = args.into_iter();
    let (mut pack, mut asset, mut revision, mut required, mut output) =
        (None, None, None, None, None);
    let mut source = String::from("file");
    let mut mode = Mode::Auto;
    let mut path = CameraPath::Camera;
    let mut frames = 128;
    let mut first_near = false;
    let hex = |s: &str| u64::from_str_radix(s.strip_prefix("0x").unwrap_or(s), 16);
    while let Some(flag) = args.next() {
        if flag == "--first-near" {
            first_near = true;
            continue;
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--pack" => pack = Some(value.into()),
            "--asset" => asset = Some(hex(&value)?),
            "--revision" => revision = Some(hex(&value)?),
            "--source" if matches!(value.as_str(), "file" | "memory" | "slow") => source = value,
            "--mode" => {
                mode = match value.as_str() {
                    "auto" => Mode::Auto,
                    "raw" => Mode::Raw,
                    "astc" => Mode::Astc,
                    "bc" => Mode::Bc,
                    "etc2" => Mode::Etc2,
                    "astc-hdr" => Mode::AstcHdr,
                    _ => return Err(format!("unknown device mode {value}").into()),
                };
            }
            "--path" => {
                path = match value.as_str() {
                    "camera" => CameraPath::Camera,
                    "fixed" => CameraPath::Fixed,
                    _ => return Err(format!("unknown camera path {value}").into()),
                };
            }
            "--require-format" => {
                required =
                    Some(TextureFormat::from_vk_format(value.parse()?).ok_or("unknown VkFormat")?);
            }
            "--output" => output = Some(value.into()),
            "--frames" => frames = value.parse()?,
            _ => return Err(format!("invalid option {flag} {value}").into()),
        }
    }
    if frames > 256 {
        return Err("--frames must be in 0..=256".into());
    }
    Ok(Options {
        pack: pack.ok_or("missing --pack")?,
        asset: AssetKey {
            asset: asset.ok_or("missing --asset")?,
            revision: revision.ok_or("missing --revision")?,
        },
        source,
        mode,
        path,
        required,
        output,
        frames,
        first_near,
    })
}

struct Slow(MemorySource);

impl Source for Slow {
    fn id(&self) -> SourceId {
        self.0.id()
    }

    fn len(&self) -> u64 {
        self.0.len()
    }

    fn external_bytes(&self) -> u64 {
        self.0.external_bytes()
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        std::thread::sleep(Duration::from_millis(2));
        self.0.read_exact_at(offset, dst)
    }
}

fn source(options: &Options) -> Result<(Arc<dyn Source>, ReadLog)> {
    fn observe(source: impl Source) -> (Arc<dyn Source>, ReadLog) {
        let (source, log) = ObservedSource::new(source);
        (Arc::new(source), log)
    }
    let id = SourceId {
        namespace: options.asset.asset,
        version: options.asset.revision,
    };
    Ok(match options.source.as_str() {
        "file" => observe(FileSource::open(id, &options.pack)?),
        "memory" => observe(MemorySource::new(id, std::fs::read(&options.pack)?.into())),
        "slow" => observe(Slow(MemorySource::new(
            id,
            std::fs::read(&options.pack)?.into(),
        ))),
        _ => unreachable!("validated source option"),
    })
}

fn check_formats(
    mode: Mode,
    required: Option<TextureFormat>,
    residents: &[ResidentInfo],
) -> Result<()> {
    let mut formats = residents.iter().filter_map(|info| {
        info.image
            .as_ref()
            .filter(|image| image.visible_use)
            .map(|image| image.encoding.format)
    });
    if matches!(mode, Mode::Raw) && formats.clone().any(TextureFormat::is_compressed) {
        return Err("forced raw device rendered compressed residency".into());
    }
    if required.is_some_and(|format| !formats.any(|got| got == format)) {
        return Err(format!("required resident format {required:?} unavailable").into());
    }
    Ok(())
}

fn save(image: &ImageData, path: &Path) -> Result<()> {
    let mut encoder = png::Encoder::new(
        std::io::BufWriter::new(std::fs::File::create(path)?),
        image.width,
        image.height,
    );
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    encoder.write_header()?.write_image_data(&image.pixels)?;
    Ok(())
}

fn main() -> Result<()> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    match arguments.as_slice() {
        [] => return Err(HELP.into()),
        [flag] if flag == "--help" || flag == "-h" => {
            println!("{HELP}");
            return Ok(());
        }
        [flag, path] if flag == "--write-fixture" => {
            fixture::write_pack(path)?;
            println!(
                "fixture\tasset={:016x}\trevision={:016x}\tsource={:016x}:{}",
                fixture::ASSET.asset,
                fixture::ASSET.revision,
                fixture::SOURCE.namespace,
                fixture::SOURCE.version
            );
            return Ok(());
        }
        _ => {}
    }
    let options = options(arguments)?;
    let setup = Instant::now();
    let (source, log) = source(&options)?;
    println!(
        "run\tsource={}\tsource_len={}\tsource_setup_ns={}\tmode={:?}\tpath={:?}\tasset={:016x}\trevision={:016x}",
        options.source,
        source.len(),
        setup.elapsed().as_nanos(),
        options.mode,
        options.path,
        options.asset.asset,
        options.asset.revision
    );
    let mut player = Player::new(source, log, options.asset, options.mode.features())?;
    player.replay(options.path, options.first_near)?;
    check_formats(options.mode, options.required, &player.residents())?;
    player.idle("settled")?;
    if options.frames > 0 {
        measure::run(&mut player, options.frames)?;
    }
    let image = player.capture("final")?;
    if let Some(path) = options.output {
        save(&image, &path)?;
    }
    player.unload()
}
