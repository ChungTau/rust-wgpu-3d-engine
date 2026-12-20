//! Shared helpers for the GPU integration tests.
//!
//! Every GPU test obtains its engine or context through [`engine`] /
//! [`context`]. Without a GPU adapter they print `SKIPPED (no GPU adapter)`
//! and the test returns early, unless `W3D_REQUIRE_GPU=1` is set, in which
//! case the test fails.

#![allow(dead_code)]

use std::path::PathBuf;

use engine_render::prelude::*;
use engine_render::{GpuError, RenderMode};

/// Whether a missing adapter must fail the test.
fn gpu_required() -> bool {
    std::env::var("W3D_REQUIRE_GPU").is_ok_and(|v| v == "1")
}

fn skip_or_fail(error: &dyn std::fmt::Display) {
    if gpu_required() {
        panic!("W3D_REQUIRE_GPU=1 but no GPU is available: {error}");
    }
    eprintln!("SKIPPED (no GPU adapter): {error}");
}

fn is_missing_gpu(error: &RenderError) -> bool {
    matches!(
        error,
        RenderError::Gpu(GpuError::NoAdapter(_) | GpuError::RequestDevice(_))
    )
}

/// A headless, on-demand engine of `width`×`height` with the given render
/// settings, or `None` (test skipped) without a GPU.
pub fn engine_with(width: u32, height: u32, render: RenderSettings) -> Option<Engine> {
    let config = EngineConfig {
        render,
        mode: RenderMode::OnDemand,
        headless_size: (width, height),
        ..EngineConfig::default()
    };
    match Engine::new_headless(&GpuConfig::default(), config) {
        Ok(engine) => Some(engine),
        Err(e) if is_missing_gpu(&e) => {
            skip_or_fail(&e);
            None
        }
        Err(e) => panic!("engine creation failed: {e}"),
    }
}

/// A headless engine made with `gpu` and `config`, or `None` (test skipped)
/// without a GPU.
pub fn engine_from(gpu: &GpuConfig, config: EngineConfig) -> Option<Engine> {
    match Engine::new_headless(gpu, config) {
        Ok(engine) => Some(engine),
        Err(e) if is_missing_gpu(&e) => {
            skip_or_fail(&e);
            None
        }
        Err(e) => panic!("engine creation failed: {e}"),
    }
}

/// A headless engine with default settings (4× MSAA, depth).
pub fn engine(width: u32, height: u32) -> Option<Engine> {
    engine_with(width, height, RenderSettings::default())
}

/// A bare GPU context, or `None` (test skipped) without a GPU.
pub fn context() -> Option<GpuContext> {
    match GpuContext::new_headless(&GpuConfig::default()) {
        Ok(context) => Some(context),
        Err(e @ (GpuError::NoAdapter(_) | GpuError::RequestDevice(_))) => {
            skip_or_fail(&e);
            None
        }
        Err(e) => panic!("context creation failed: {e}"),
    }
}

/// A camera at `(0, 0, 3)` looking at the origin.
pub fn front_camera() -> Camera {
    Camera::default().looking_at(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y)
}

/// An orthographic camera at `(0, 0, 5)` looking at the origin, showing
/// world units -1..1 vertically.
pub fn ortho_camera() -> Camera {
    Camera::orthographic(2.0, 0.1, 100.0).looking_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y)
}

/// Renders the scene of `engine` to a new image of its headless size.
pub fn render(engine: &mut Engine) -> ImageData {
    let (w, h) = engine.size();
    engine.render_to_image(w, h).expect("render_to_image")
}

/// Pixel at (x, y).
pub fn px(image: &ImageData, x: u32, y: u32) -> [u8; 4] {
    image.get_pixel(x, y).expect("pixel in range")
}

/// Whether the RGB of `pixel` is within `tolerance` of `rgb`.
pub fn near(pixel: [u8; 4], rgb: [u8; 3], tolerance: u8) -> bool {
    pixel
        .iter()
        .zip(rgb)
        .all(|(a, b)| a.abs_diff(b) <= tolerance)
}

/// Asserts the pixel at (x, y) is within `tolerance` of `rgb`.
#[track_caller]
pub fn assert_px(image: &ImageData, x: u32, y: u32, rgb: [u8; 3], tolerance: u8) {
    let p = px(image, x, y);
    assert!(
        near(p, rgb, tolerance),
        "pixel ({x}, {y}) = {p:?}, expected ~{rgb:?}"
    );
}

/// Mean luminance-ish brightness (average of RGB) of a pixel.
pub fn brightness(p: [u8; 4]) -> f32 {
    (f32::from(p[0]) + f32::from(p[1]) + f32::from(p[2])) / 3.0
}

/// Number of pixels matching `pred`.
pub fn count(image: &ImageData, pred: impl Fn([u8; 4]) -> bool) -> usize {
    image
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| pred([p[0], p[1], p[2], p[3]]))
        .count()
}

/// Number of 4-connected components of pixels matching `pred`.
pub fn components(image: &ImageData, pred: impl Fn([u8; 4]) -> bool) -> usize {
    let (w, h) = (image.width as usize, image.height as usize);
    let mask: Vec<bool> = image
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| pred([p[0], p[1], p[2], p[3]]))
        .collect();
    let mut seen = vec![false; w * h];
    let mut n = 0;
    for start in 0..w * h {
        if !mask[start] || seen[start] {
            continue;
        }
        n += 1;
        let mut stack = vec![start];
        seen[start] = true;
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            let mut visit = |j: usize| {
                if mask[j] && !seen[j] {
                    seen[j] = true;
                    stack.push(j);
                }
            };
            if x > 0 {
                visit(i - 1);
            }
            if x + 1 < w {
                visit(i + 1);
            }
            if y > 0 {
                visit(i - w);
            }
            if y + 1 < h {
                visit(i + w);
            }
        }
    }
    n
}

/// Screen position of a world point for an image of `width`×`height`.
pub fn project(camera: &Camera, point: Vec3, width: u32, height: u32) -> (u32, u32) {
    let viewport = Viewport::new(0.0, 0.0, width as f32, height as f32);
    let s = camera
        .world_to_screen(point, &viewport)
        .expect("point in front of the camera");
    (s.x as u32, s.y as u32)
}

/// Writes `image` to `target/test-output/<name>.png` and returns the path.
pub fn save_png(name: &str, image: &ImageData) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/test-output");
    std::fs::create_dir_all(&dir).expect("create test-output directory");
    let path = dir.join(format!("{name}.png"));
    let file = std::fs::File::create(&path).expect("create png");
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), image.width, image.height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    if image.format == PixelFormat::Rgba8UnormSrgb {
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    }
    let mut writer = encoder.write_header().expect("png header");
    writer.write_image_data(&image.pixels).expect("png data");
    path
}
