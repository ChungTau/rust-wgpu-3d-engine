//! Compare accepted ordinary, page direct, CPU oracle, and indexed indirect work.

#[path = "../fixed_scene_bench/allocations.rs"]
mod allocations;
mod cli;
mod evidence;
mod input;
#[path = "../geometry_streaming/playback.rs"]
mod playback;
#[path = "../cooked_streaming/trace.rs"]
mod trace;
mod workload;

use std::error::Error;
use std::path::Path;
use std::time::Instant;

use engine_core::ImageData;
use engine_render::streaming::geometry::{GeometryIndex, GeometryNode};
use engine_render::wgpu::{Backend, Features};

use cli::{Cut, Geometry, Options};
use evidence::Evidence;
use playback::Player;
use workload::Workload;

pub(crate) type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[global_allocator]
static ALLOCATOR: allocations::CountingAllocator = allocations::CountingAllocator;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    if args
        .peek()
        .is_some_and(|arg| arg == "-h" || arg == "--help")
    {
        println!("{}", cli::HELP);
        return Ok(());
    }
    let opt = Options::parse(args)?;
    if opt.allocations {
        allocations::enable();
    }
    let (key, index) = input::inspect(&opt.path)?;
    let kind = if index.is_some() {
        Geometry::Paged
    } else {
        Geometry::Ordinary
    };
    if opt.geometry != Geometry::Auto && kind != opt.geometry {
        return Err(format!("requested {:?} geometry, pack uses {kind:?}", opt.geometry).into());
    }
    if let Some(out) = &opt.out {
        std::fs::create_dir(out)?;
    }
    let start = Instant::now();
    let (source, log) = input::source(&opt.path, opt.source, opt.limits.cpu_bytes)?;
    println!(
        "run\tsource={:?}\tsource_bytes={}\tsetup_ns={}\tgeometry={kind:?}\tmode={:?}\tfeedback={:?}\tcompaction={}\tgpu_timing={}\twidth={}\theight={}\tasset={:016x}\trevision={:016x}",
        opt.source,
        source.len(),
        start.elapsed().as_nanos(),
        opt.cluster.mode(),
        opt.cluster.feedback(),
        opt.cluster.slab_compaction(),
        opt.gpu_timing,
        opt.size.0,
        opt.size.1,
        key.asset,
        key.revision,
    );
    println!(
        "limits\tcpu={}\tgpu={}\tupload={}\tslots={}\tuses={}\tcluster_slots={}\trequests={}\tcluster_bytes={}\tauto_min={}",
        opt.limits.cpu_bytes,
        opt.limits.gpu_bytes,
        opt.limits.upload_bytes,
        opt.limits.slots,
        opt.limits.uses,
        opt.cluster.max_slots(),
        opt.cluster.max_requests(),
        opt.cluster.max_bytes(),
        opt.cluster.min_slots(),
    );
    let features = if opt.gpu_timing {
        Features::TIMESTAMP_QUERY
    } else {
        Features::empty()
    };
    let mut player = Player::open(source, log, key, &opt.limits, opt.size, features)?;
    if cfg!(target_os = "macos")
        && std::env::var("W3D_REQUIRE_GPU").as_deref() == Ok("1")
        && player.engine.context().adapter_info().backend != Backend::Metal
    {
        return Err("verification on macOS requires the Metal backend".into());
    }
    let device = player.engine.device();
    println!(
        "capabilities\tfeatures={:?}\tdownlevel={:?}\tmax_storage={}",
        device.features(),
        player
            .engine
            .context()
            .adapter()
            .get_downlevel_capabilities()
            .flags,
        device.limits().max_storage_buffer_binding_size
    );
    player.engine.set_cluster_options(opt.cluster)?;
    player.engine.scene_mut().set_lod_bias(opt.bias);

    let mut work = Workload::new(&player, &opt)?;
    work.populate(&mut player, 0)?;
    let mut evidence = Evidence::default();
    for (step, (phase, height, offset)) in work.phases(opt.trace).into_iter().enumerate() {
        if opt.trace == cli::Trace::Churn && step != 0 {
            work.populate(&mut player, step as u32)?;
        }
        work.view(&mut player, height, offset);
        println!(
            "view\tphase={phase}\theight={height}\tlod_bias={}\tpan_step={offset}",
            opt.bias
        );
        evidence.drain(&mut player, phase)?;
        if evidence.visible() {
            let image = player.capture()?;
            capture(phase, &image, opt.out.as_deref())?;
        }
    }
    evidence.validate(&opt)?;
    check_cut(&player, index.as_ref(), opt.cut)?;
    player.check_idle()?;
    evidence.observe(&player, "settled");
    if opt.frames != 0 {
        evidence.measure(&mut player, &mut work, &opt)?;
    }
    if opt.require_feedback && !evidence.desktop_observed() {
        return Err("desktop feedback produced no accepted GPU observation".into());
    }
    if !player.engine.take_errors().is_empty() {
        return Err("engine reported errors".into());
    }
    player.unload()
}

fn check_cut(player: &Player, index: Option<&GeometryIndex>, cut: Cut) -> Result<()> {
    if cut == Cut::Any {
        return Ok(());
    }
    let index = index.ok_or("a root or leaf assertion requires paged geometry")?;
    let mut counts = vec![(0_u32, 0_u64); index.meshes().len()];
    let accumulate = |counts: &mut [(u32, u64)], node: &GeometryNode| {
        let row = &mut counts[node.mesh as usize];
        row.0 += node.parts.len() as u32;
        row.1 += node
            .parts
            .clone()
            .map(|p| u64::from(index.pages()[p as usize - 1].index_count / 3))
            .sum::<u64>();
    };
    if cut == Cut::Roots {
        for id in (0..index.meshes().len())
            .flat_map(|mesh| index.roots(mesh as u32).into_iter().flatten())
        {
            accumulate(&mut counts, &index.nodes()[id as usize]);
        }
    } else {
        for node in index.nodes().iter().filter(|node| node.children.is_empty()) {
            accumulate(&mut counts, node);
        }
    }
    let actual = player.geometry();
    if actual.len() != counts.len()
        || actual.iter().any(|row| {
            row.missing_pages != 0
                || row.fallback.is_some()
                || (row.active_pages, row.triangles) != counts[row.mesh as usize]
        })
    {
        return Err(format!("expected {cut:?} cut {counts:?}, got {actual:?}").into());
    }
    Ok(())
}

fn capture(phase: &str, image: &ImageData, out: Option<&Path>) -> Result<()> {
    let hash = image
        .pixels
        .iter()
        .fold(0xcbf29ce484222325_u64, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
        });
    println!(
        "pixels\tphase={phase}\twidth={}\theight={}\trgba_fnv1a64={hash:016x}",
        image.width, image.height
    );
    if let Some(out) = out {
        let file = std::fs::File::create(out.join(format!("{phase}.png")))?;
        let mut encoder =
            png::Encoder::new(std::io::BufWriter::new(file), image.width, image.height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        encoder.write_header()?.write_image_data(&image.pixels)?;
    }
    Ok(())
}
