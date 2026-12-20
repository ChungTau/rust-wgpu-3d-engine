//! Play a cooked geometry pack headlessly using the public Engine API.

#[path = "../cooked_streaming/measure.rs"]
mod measure;
mod oracle;
mod playback;
#[path = "../cooked_streaming/trace.rs"]
mod trace;

use std::error::Error;
use std::hash::{DefaultHasher, Hasher};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use engine_core::math::Vec3;
use engine_core::{Camera, ImageData};
use engine_render::streaming::geometry::{GeometryIndex, GeometryLimits, INDEX_PAYLOAD};
use engine_render::streaming::manifest::{AssetKey, AssetManifest, MANIFEST_KIND};
use engine_render::streaming::{FileSource, MemorySource, Pack, PackLimits, Source, SourceId};
use engine_render::wgpu::Features;

use playback::{Limits, Player};
use trace::{ObservedSource, ReadLog};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const HELP: &str = "geometry_streaming PACK [--source file|memory|slow]
    [--mode auto|paged|legacy] [--textures raw|native] [--trace near-far|fixed-near|fixed-far]
    [--size WIDTHxHEIGHT] [--height WORLD_UNITS] [--center X,Y,Z]
    [--lod-bias FLOAT] [--frames 0..256]
    [--out PNG_DIRECTORY] [--expect any|roots|leaves]
    [--cpu-mib 128] [--gpu-mib 128] [--upload-mib 16] [--slots 1024] [--uses 512]

The reference file probe discovers a single asset and its metadata outside the
host timing window. The worker logs its own positional reads. Use --center to replay the same camera target. Memory loads the
pack once. Slow uses a custom memory source with a 2 ms delay per read.
Fixed traces support 192 warmups and the requested sample count. Use the
printed height with a corresponding legacy pack to match the framing.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Auto,
    Paged,
    Legacy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum View {
    NearFar,
    FixedNear,
    FixedFar,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Expect {
    Any,
    Roots,
    Leaves,
}

struct Options {
    path: PathBuf,
    source: String,
    mode: Mode,
    native: bool,
    view: View,
    size: (u32, u32),
    height: Option<f32>,
    center: Option<Vec3>,
    lod_bias: Option<f32>,
    frames: u32,
    out: Option<PathBuf>,
    expect: Expect,
    limits: Limits,
}

fn options(mut args: impl Iterator<Item = String>) -> Result<Options> {
    let path = args.next().ok_or(HELP)?;
    let mut opt = Options {
        path: path.into(),
        source: "file".into(),
        mode: Mode::Auto,
        native: false,
        view: View::NearFar,
        size: (640, 480),
        height: None,
        center: None,
        lod_bias: None,
        frames: 0,
        out: None,
        expect: Expect::Any,
        limits: Limits::default(),
    };
    fn mib(value: &str) -> Result<u64> {
        u64::checked_mul(value.parse()?, 1 << 20)
            .filter(|&n| n > 0)
            .ok_or("invalid MiB budget".into())
    }
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match (flag.as_str(), value.as_str()) {
            ("--source", "file" | "memory" | "slow") => opt.source = value,
            ("--mode", "auto") => opt.mode = Mode::Auto,
            ("--mode", "paged") => opt.mode = Mode::Paged,
            ("--mode", "legacy") => opt.mode = Mode::Legacy,
            ("--textures", "raw") => opt.native = false,
            ("--textures", "native") => opt.native = true,
            ("--trace", "near-far") => opt.view = View::NearFar,
            ("--trace", "fixed-near") => opt.view = View::FixedNear,
            ("--trace", "fixed-far") => opt.view = View::FixedFar,
            ("--expect", "any") => opt.expect = Expect::Any,
            ("--expect", "roots") => opt.expect = Expect::Roots,
            ("--expect", "leaves") => opt.expect = Expect::Leaves,
            ("--size", size) => {
                let (width, height) = size.split_once('x').ok_or("set --size as WIDTHxHEIGHT")?;
                opt.size = (width.parse()?, height.parse()?);
            }
            ("--height", height) => opt.height = Some(height.parse()?),
            ("--center", xyz) => {
                let axes = xyz
                    .split(',')
                    .map(str::parse::<f32>)
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let [x, y, z] = axes[..] else {
                    return Err("set --center as X,Y,Z".into());
                };
                opt.center = Some(Vec3::new(x, y, z));
            }
            ("--lod-bias", bias) => opt.lod_bias = Some(bias.parse()?),
            ("--frames", frames) => opt.frames = frames.parse()?,
            ("--out", _) => opt.out = Some(value.into()),
            ("--cpu-mib", bytes) => opt.limits.cpu_bytes = mib(bytes)?,
            ("--gpu-mib", bytes) => opt.limits.gpu_bytes = mib(bytes)?,
            ("--upload-mib", bytes) => opt.limits.upload_bytes = mib(bytes)?,
            ("--slots", n) => opt.limits.slots = n.parse()?,
            ("--uses", n) => opt.limits.uses = n.parse()?,
            _ => return Err(format!("unknown option {flag} {value}").into()),
        }
    }
    if opt.size.0 == 0
        || opt.size.1 == 0
        || opt.frames > 256
        || opt.center.is_some_and(|center| !center.is_finite())
        || opt.lod_bias.is_some_and(|b| !b.is_finite() || b <= 0.0)
        || opt.height.is_some_and(|h| !h.is_finite() || h <= 0.0)
        || (opt.view == View::NearFar && (opt.frames != 0 || opt.height.is_some()))
    {
        return Err("provide a positive extent and height, and use fixed traces for sampling or explicit height".into());
    }
    Ok(opt)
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

fn source(opt: &Options, id: SourceId) -> Result<(Arc<dyn Source>, ReadLog)> {
    fn observe(source: impl Source) -> (Arc<dyn Source>, ReadLog) {
        let (source, log) = ObservedSource::new(source);
        (Arc::new(source), log)
    }
    Ok(match opt.source.as_str() {
        "file" => observe(FileSource::open(id, &opt.path)?),
        "memory" => observe(MemorySource::new(id, std::fs::read(&opt.path)?.into())),
        "slow" => observe(Slow(MemorySource::new(
            id,
            std::fs::read(&opt.path)?.into(),
        ))),
        _ => unreachable!("validated source"),
    })
}

fn inspect(path: &Path, id: SourceId) -> Result<(AssetKey, Option<GeometryIndex>)> {
    let probe = Instant::now();
    let (observed, log) = ObservedSource::new(FileSource::open(id, path)?);
    let pack = Pack::open(Arc::new(observed), PackLimits::default())?;
    let mut manifests = pack
        .entries()
        .iter()
        .filter(|entry| entry.key.kind == MANIFEST_KIND && entry.key.part == 0);
    let entry = manifests.next().ok_or("pack contains no asset manifest")?;
    if manifests.next().is_some() {
        return Err("pack contains more than one asset manifest".into());
    }
    let key = AssetKey {
        asset: entry.key.asset,
        revision: entry.key.revision,
    };
    let limits = GeometryLimits::default();
    let manifest = AssetManifest::read(&pack, key, limits.manifest)?;
    let reference = manifest.geometry.ok_or("pack has no geometry")?;
    let entry = pack
        .entry(reference.page_key(key))
        .ok_or("missing geometry entry")?;
    let index = (entry.payload == INDEX_PAYLOAD)
        .then(|| GeometryIndex::read(&pack, key, reference, limits))
        .transpose()?;
    let reads = log.snapshot();
    let bytes = reads
        .iter()
        .map(|read| read.range.end - read.range.start)
        .sum::<u64>();
    println!(
        "probe\treads={}\tbytes={bytes}\tns={}",
        reads.len(),
        probe.elapsed().as_nanos()
    );
    Ok((key, index))
}

fn save(image: &ImageData, path: &Path) -> Result<()> {
    let mut png = png::Encoder::new(
        std::io::BufWriter::new(std::fs::File::create(path)?),
        image.width,
        image.height,
    );
    png.set_color(png::ColorType::Rgba);
    png.set_depth(png::BitDepth::Eight);
    png.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    png.write_header()?.write_image_data(&image.pixels)?;
    Ok(())
}

fn check_cut(player: &Player, index: Option<&GeometryIndex>, expect: Expect) -> Result<()> {
    let reported = player.geometry();
    let Some(index) = index else {
        if reported.is_empty() && expect == Expect::Any {
            return Ok(());
        }
        return Err("legacy packs cannot report a paged cut".into());
    };
    if reported.len() != index.meshes().len()
        || reported
            .iter()
            .any(|mesh| mesh.active_pages == 0 || mesh.triangles == 0)
    {
        return Err(format!("no complete paged cut: {reported:?}").into());
    }
    for mesh in reported {
        if expect == Expect::Any {
            continue;
        }
        let select = |id, node: &engine_render::streaming::geometry::GeometryNode| match expect {
            Expect::Roots => index.roots(mesh.mesh).unwrap().contains(&id),
            Expect::Leaves => node.children.is_empty(),
            Expect::Any => unreachable!(),
        };
        let parts = index
            .nodes()
            .iter()
            .enumerate()
            .filter(|&(id, node)| node.mesh == mesh.mesh && select(id as u32, node))
            .flat_map(|(_, node)| node.parts.clone())
            .collect::<Vec<_>>();
        let triangles = parts
            .iter()
            .map(|&part| u64::from(index.pages()[part as usize - 1].index_count / 3))
            .sum::<u64>();
        if mesh.active_pages as usize != parts.len() || mesh.triangles != triangles {
            return Err(format!("expected {expect:?} with {} pages and {triangles} triangles for mesh {}, found {mesh:?}", parts.len(), mesh.mesh).into());
        }
    }
    Ok(())
}

fn view_heights(
    index: Option<&GeometryIndex>,
    size: (u32, u32),
    framing: f32,
    bias: Option<f32>,
) -> [(f32, f32); 4] {
    let mut root_error = 0.0_f64;
    let mut root_appearance = 0.0_f64;
    let mut branch_error = f64::INFINITY;
    let mut branch_appearance = f64::INFINITY;
    if let Some(index) = index {
        let projection = Camera::orthographic(1.0, 0.1, 10.0)
            .projection
            .matrix(size.0 as f32 / size.1 as f32);
        for (id, demand) in oracle::demand_sizes(index)
            .into_iter()
            .enumerate()
            .filter(|(_, size)| *size > 0.0)
        {
            let node = &index.nodes()[id];
            let pixels = index
                .primitives()
                .iter()
                .filter(|p| p.mesh == node.mesh)
                .map(|p| {
                    oracle::projected_size(
                        node,
                        demand,
                        p.transform,
                        projection,
                        [size.0, size.1],
                        None,
                        1.0,
                    )
                })
                .fold(0.0_f64, f64::max);
            let (root_max, branch_min) = if node.error > 0.0 {
                (&mut root_error, &mut branch_error)
            } else {
                (&mut root_appearance, &mut branch_appearance)
            };
            if pixels > 0.0 {
                *branch_min = branch_min.min(pixels);
            }
            if index
                .roots(node.mesh)
                .is_some_and(|roots| roots.contains(&(id as u32)))
            {
                *root_max = root_max.max(pixels);
            }
        }
    }

    let root_size = if root_error > 0.0 {
        root_error
    } else {
        root_appearance
    };
    let smallest = branch_error.min(branch_appearance);
    let near_bias = bias.unwrap_or(((3.25 * f64::from(framing) / smallest) as f32).max(1.0));
    let root_pixels = root_size * f64::from(near_bias);
    let far = (framing * 8.0).max((root_error * f64::from(near_bias) / 0.5) as f32);
    let band = if root_error > 0.0 || bias.is_some() {
        if root_pixels > 0.0 {
            root_pixels as f32
        } else {
            framing * 3.0
        }
    } else {
        framing * 5.0
    };
    let reference_bias = |height: f32, target: f64| {
        // A silhouette-sized planar patch becomes subpixel before its projected
        // appearance size crosses the far threshold. Keep the framed geometry
        // visible on an automatic trace and lower that view's explicit LOD bias.
        if bias.is_none() && root_appearance > 0.0 {
            near_bias.min((target * f64::from(height) / root_appearance) as f32)
        } else {
            near_bias
        }
    };
    let band_a = band / 1.65;
    let band_b = band / 1.35;
    [
        (framing, near_bias),
        (far, reference_bias(far, 0.5)),
        (band_a, reference_bias(band_a, 1.65)),
        (band_b, reference_bias(band_b, 1.35)),
    ]
}

fn image_evidence(image: &ImageData, phase: &str) -> Result<()> {
    let mut hasher = DefaultHasher::new();
    hasher.write(&image.pixels);
    let clear = playback::CLEAR.to_srgb_u8();
    let foreground = image
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|pixel| {
            pixel
                .iter()
                .zip(clear)
                .any(|(&value, clear)| value.abs_diff(clear) > 1)
        })
        .count();
    println!(
        "pixels\tphase={phase}\twidth={}\theight={}\tforeground={}\tpixel_hash={:016x}",
        image.width,
        image.height,
        foreground,
        hasher.finish(),
    );
    if foreground == 0 {
        return Err(format!("phase {phase} captured only the clear color").into());
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    if args
        .peek()
        .is_some_and(|arg| arg == "--help" || arg == "-h")
    {
        println!("{HELP}");
        return Ok(());
    }
    let opt = options(args)?;
    let id = SourceId {
        namespace: 8,
        version: 1,
    };
    let (key, index) = inspect(&opt.path, id)?;
    let effective = if index.is_some() {
        Mode::Paged
    } else {
        Mode::Legacy
    };
    if opt.mode != Mode::Auto && opt.mode != effective {
        return Err(format!("requested {:?} geometry, pack uses {effective:?}", opt.mode).into());
    }

    let source_setup = Instant::now();
    let (source, log) = source(&opt, id)?;
    println!(
        "run\tsource={}\tsource_bytes={}\tsetup_ns={}\trequested={:?}\teffective={effective:?}\twidth={}\theight={}\tasset={:016x}\trevision={:016x}",
        opt.source,
        source.len(),
        source_setup.elapsed().as_nanos(),
        opt.mode,
        opt.size.0,
        opt.size.1,
        key.asset,
        key.revision,
    );
    println!(
        "limits\tcpu={}\tgpu={}\tupload={}\tslots={}\tuses={}",
        opt.limits.cpu_bytes,
        opt.limits.gpu_bytes,
        opt.limits.upload_bytes,
        opt.limits.slots,
        opt.limits.uses,
    );
    let features = if opt.native {
        Features::TEXTURE_COMPRESSION_ASTC
            | Features::TEXTURE_COMPRESSION_ASTC_HDR
            | Features::TEXTURE_COMPRESSION_BC
            | Features::TEXTURE_COMPRESSION_ETC2
            | Features::FLOAT32_FILTERABLE
    } else {
        Features::empty()
    };
    let mut player = Player::open(source, log, key, &opt.limits, opt.size, features)?;
    if let Some(out) = &opt.out {
        std::fs::create_dir_all(out)?;
    }
    let extent = player.bounds.size();
    let framing = extent
        .y
        .max(extent.x * opt.size.1 as f32 / opt.size.0 as f32)
        .max(0.01)
        * 1.08;
    let [near, far, band_a, band_b] = view_heights(index.as_ref(), opt.size, framing, opt.lod_bias);
    let with_height = |(height, bias)| (opt.height.unwrap_or(height), bias);
    let phases: &[(&str, (f32, f32))] = match opt.view {
        View::FixedNear => &[("fixed-near", with_height(near))],
        View::FixedFar => &[("fixed-far", with_height(far))],
        View::NearFar => &[
            ("first-far", far),
            ("first-near", near),
            ("band-a", band_a),
            ("band-b", band_b),
            ("return-far", far),
            ("return-near", near),
        ],
    };
    for &(phase, (height, bias)) in phases {
        player.engine.scene_mut().set_lod_bias(bias);
        let center = opt.center.unwrap_or_else(|| player.bounds.center());
        let camera = player.camera(height, center);
        println!(
            "view\tphase={phase}\tortho_height={height}\tlod_bias={bias}\tcenter={},{},{}",
            center.x, center.y, center.z
        );
        player.set_camera(camera);
        player.drain(phase)?;
        check_cut(&player, index.as_ref(), Expect::Any)?;
        let image = player.capture()?;
        image_evidence(&image, phase)?;
        if let Some(out) = &opt.out {
            save(&image, &out.join(format!("{phase}.png")))?;
        }
    }
    check_cut(&player, index.as_ref(), opt.expect)?;
    let mut compressed = false;
    for &texture in player.instance.textures() {
        if let Some(info) = player.engine.resident_info(texture)
            && let Some(image) = info.image.filter(|image| image.visible_use)
        {
            let format = image.encoding.format;
            compressed |= format.is_compressed();
            println!(
                "texture\tindex={}\tvk={}\tformat={format:?}\tbase={}\tlevels={}\tfallback={}",
                info.logical_index,
                format.vk_format(),
                image.source_base,
                image.mip_count,
                info.fallback,
            );
        }
    }
    if compressed != opt.native {
        return Err("visible texture residency did not match the requested raw/native path".into());
    }

    player.check_idle()?;
    if opt.frames > 0 {
        let geometry_uploads = player.engine.geometry_stats().map(|s| s.submitted_bytes);
        measure::run(&mut player, opt.frames)?;
        if geometry_uploads != player.engine.geometry_stats().map(|s| s.submitted_bytes) {
            return Err("settled timing unexpectedly uploaded geometry".into());
        }
    }
    player.unload()
}
