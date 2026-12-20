//! `cargo run -p engine-examples --bin offscreen-rendering [-- --out PATH] [--size WxH]`
//!
//! Renders a small scene without any window (`Engine::new_headless`) and
//! writes it to a PNG (default `out/offscreen.png`). Exits non-zero on
//! failure.

mod scene;

use std::path::PathBuf;
use std::process::ExitCode;

use engine_render::{Engine, EngineConfig, GpuConfig};
use examples_common::{Args, ExampleError, Size, write_png};

const USAGE: &str = "\
Usage: offscreen-rendering [--out PATH] [--size WxH]

  --out PATH      output PNG (default out/offscreen.png; --screenshot is an alias)
  --size WxH      image size in pixels (default 960x640)";

fn run() -> Result<(), ExampleError> {
    let mut args = Args::from_env();
    if args.flag("--help") | args.flag("-h") {
        println!("{USAGE}");
        return Ok(());
    }
    let out: Option<PathBuf> = args.value("--out")?;
    let alias: Option<PathBuf> = args.value("--screenshot")?;
    let size: Size = args.value("--size")?.unwrap_or(Size::new(960, 640));
    args.finish()?;
    let path = out
        .or(alias)
        .unwrap_or_else(|| PathBuf::from("out/offscreen.png"));

    // No window and no surface: the engine renders into an offscreen
    // texture.
    let config = EngineConfig {
        headless_size: (size.width, size.height),
        ..EngineConfig::default()
    };
    let mut engine = Engine::new_headless(&GpuConfig::default(), config)?;
    scene::build_scene(engine.scene_mut())?;
    let image = engine.render_to_image(size.width, size.height)?;
    let errors = engine.take_errors();
    if let Some(error) = errors.first() {
        return Err(format!("{} render error(s), first: {error}", errors.len()).into());
    }
    write_png(&path, &image)?;

    let adapter = engine.context().adapter_info();
    println!(
        "[offscreen-rendering] wrote {} ({}x{}, {:?}) on {} ({:?}, {:?})",
        path.display(),
        image.width,
        image.height,
        image.format,
        adapter.name,
        adapter.backend,
        adapter.device_type
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[offscreen-rendering] FAILED: {e}");
            ExitCode::FAILURE
        }
    }
}
