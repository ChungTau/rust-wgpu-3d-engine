//! Exercise accepted forward and visibility-buffer draws on the same streamed PBR geometry.

mod cli;
mod evidence;
mod fixture;
#[path = "../cluster_streaming/input.rs"]
mod input;
#[path = "../geometry_streaming/playback.rs"]
mod playback;
#[path = "../cooked_streaming/trace.rs"]
mod trace;

use std::error::Error;
use std::path::{Path, PathBuf};
use std::time::Instant;

use engine_core::ImageData;
use engine_core::math::{Mat4, Vec3};
use engine_render::streaming::cluster::ClusterOptions;
use engine_render::wgpu::{Backend, Features};
use engine_render::{InstanceTransform, RenderSettings};

use cli::Options;
use playback::Player;

pub(crate) type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let Some(command) = args.next() else {
        return Err(cli::HELP.into());
    };
    if command == "--help" || command == "-h" {
        println!("{}", cli::HELP);
        return Ok(());
    }
    if command == "fixture" {
        let path = args
            .next()
            .ok_or("fixture requires a destination pack path")?;
        if args.next().is_some() {
            return Err("fixture takes exactly one destination path".into());
        }
        return fixture::write(Path::new(&path));
    }
    let opt = Options::parse(PathBuf::from(command), args)?;
    let (key, index) = input::inspect(&opt.path)?;
    let start = Instant::now();
    let (source, log) = input::source(&opt.path, opt.source, opt.limits.cpu_bytes)?;
    if let Some(out) = &opt.out {
        std::fs::create_dir(out)?;
    }
    println!(
        "run\tsource={:?}\tsource_bytes={}\tsetup_ns={}\tmode={:?}\tinput={:?}\twidth={}\theight={}\trequested_samples={}\tortho_height={}\tasset={:016x}\trevision={:016x}",
        opt.source,
        source.len(),
        start.elapsed().as_nanos(),
        opt.mode,
        opt.input,
        opt.size.0,
        opt.size.1,
        opt.samples,
        opt.height,
        key.asset,
        key.revision
    );
    let features = if opt.gpu_timing {
        Features::TIMESTAMP_QUERY
    } else {
        Features::empty()
    };
    let mut player = Player::open(source, log, key, &opt.limits, opt.size, features)?;
    println!(
        "profiling\tgpu_main_lagged_requested={}\tgpu_main_lagged_enabled={}",
        opt.gpu_timing,
        opt.gpu_timing
            && player
                .engine
                .device()
                .features()
                .contains(Features::TIMESTAMP_QUERY)
    );

    if cfg!(target_os = "macos")
        && std::env::var("W3D_REQUIRE_GPU").as_deref() == Ok("1")
        && player.engine.context().adapter_info().backend != Backend::Metal
    {
        return Err("verification on macOS requires the Metal backend".into());
    }
    player.engine.renderer_mut().set_settings(RenderSettings {
        sample_count: opt.samples,
        ..RenderSettings::default()
    });
    player.engine.set_visibility_mode(opt.mode)?;
    player
        .engine
        .set_cluster_options(ClusterOptions::new(opt.input))?;
    set_placements(&mut player, opt.layers)?;
    let camera = player.camera(opt.height, player.bounds.center());
    player.set_camera(camera);

    player.drain("cold")?;
    let stable = evidence::Stable::capture(&player, &opt, index.as_ref())?;
    let accepted = evidence::accepted(&player.engine, &opt)?;
    stable.check_frame(accepted)?;
    accepted.report("settled")?;
    stable.report();
    let image = player.capture()?;
    save(&image, opt.out.as_deref())?;
    player.check_idle()?;
    if opt.frames > 0 {
        evidence::measure(&mut player, &opt, &stable)?;
    }
    let errors = player.engine.take_errors();
    if !errors.is_empty() {
        return Err(format!("engine reported errors: {errors:?}").into());
    }
    player.unload()
}

fn set_placements(player: &mut Player, layers: u32) -> Result<()> {
    let nodes = player.instance.nodes().len();
    if nodes == 0 || (nodes as u64) * u64::from(layers) > 4096 {
        return Err("requested scene exceeds the 4096-placement playback ceiling".into());
    }
    for (index, &node) in player.instance.nodes().iter().enumerate() {
        let handle = player.engine.scene().resolve(node)?;
        // Increasing Z makes each succeeding layer nearer to the front camera.
        // Every layer covers the same pixels without changing the material.
        let mut instances: Vec<_> = (0..layers)
            .map(|layer| {
                let model =
                    Mat4::from_translation(Vec3::Z * (layer as f32 * (0.125 / layers as f32)));
                (u64::from(layer) + 1, InstanceTransform::new(model))
            })
            .collect();
        if index == 0 {
            instances.push((
                u64::from(layers) + 1,
                InstanceTransform::new(Mat4::from_translation(Vec3::X * 8.0)),
            ));
        }
        player
            .engine
            .scene_mut()
            .set_node_keyed_instances(handle, instances)?;
    }
    println!("workload\tnodes={nodes}\tcoincident_layers={layers}\toffscreen_controls=1");
    Ok(())
}

fn save(image: &ImageData, out: Option<&Path>) -> Result<()> {
    let first = image.pixels.get(..4).ok_or("empty capture")?;
    let mut colored = 0;
    let mut sentinel = 0;
    for pixel in image.pixels.as_chunks::<4>().0 {
        colored += u32::from(
            pixel.as_slice() != first && (pixel[0] > 30 || pixel[1] > 30 || pixel[2] > 30),
        );
        sentinel += u32::from(pixel == &[255, 0, 255, 255]);
    }
    if colored == 0 || sentinel != 0 {
        return Err(format!(
            "capture has {colored} useful colored pixels and {sentinel} fault sentinels"
        )
        .into());
    }
    let hash = image
        .pixels
        .iter()
        .fold(0xcbf29ce484222325_u64, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
        });
    println!(
        "pixels\twidth={}\theight={}\tcolored={colored}\tfault_sentinels={sentinel}\trgba_fnv1a64={hash:016x}",
        image.width, image.height
    );
    if let Some(out) = out {
        std::fs::write(out.join("color.rgba"), &image.pixels)?;
        let file = std::fs::File::create(out.join("color.png"))?;
        let mut encoder =
            png::Encoder::new(std::io::BufWriter::new(file), image.width, image.height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        encoder.write_header()?.write_image_data(&image.pixels)?;
    }
    Ok(())
}
