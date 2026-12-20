//! Helpers for the example-scene tests.
//!
//! Without a GPU adapter the tests print `SKIPPED (no GPU adapter)` and
//! return early, unless `W3D_REQUIRE_GPU=1` is set, in which case they
//! fail.

use std::path::PathBuf;

use engine_core::ImageData;
use engine_render::{GpuError, RenderError};
use examples_common::{Example, ExampleError, HeadlessExample, Options, style, write_png};

fn gpu_required() -> bool {
    std::env::var("W3D_REQUIRE_GPU").is_ok_and(|v| v == "1")
}

fn is_missing_gpu(error: &ExampleError) -> bool {
    matches!(
        error.downcast_ref::<RenderError>(),
        Some(RenderError::Gpu(
            GpuError::NoAdapter(_) | GpuError::RequestDevice(_)
        ))
    )
}

/// Handles an engine creation error: `None` (skip) without a GPU, panic
/// otherwise.
pub fn skip_or_panic<T>(result: Result<T, ExampleError>) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(e) if is_missing_gpu(&e) => {
            assert!(
                !gpu_required(),
                "W3D_REQUIRE_GPU=1 but no GPU is available: {e}"
            );
            eprintln!("SKIPPED (no GPU adapter): {e}");
            None
        }
        Err(e) => panic!("example setup failed: {e}"),
    }
}

/// Example `E` on a `width`×`height` headless engine, or `None` (skipped).
pub fn headless<E: Example>(width: u32, height: u32) -> Option<HeadlessExample<E>> {
    skip_or_panic(HeadlessExample::new(&Options::default(), width, height))
}

/// Renders at `time`, panicking on errors.
pub fn render_at<E: Example>(h: &mut HeadlessExample<E>, time: f32) -> ImageData {
    h.render_at(time).expect("render")
}

/// Renders without advancing time, panicking on errors.
pub fn render<E: Example>(h: &mut HeadlessExample<E>) -> ImageData {
    h.render().expect("render")
}

/// Pixels as `[r, g, b, a]`.
pub fn pixels(image: &ImageData) -> impl Iterator<Item = [u8; 4]> + '_ {
    image
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| [p[0], p[1], p[2], p[3]])
}

/// The background colour as stored in an sRGB image.
pub fn background() -> [u8; 4] {
    style::background().to_srgb_u8()
}

/// Whether `p` differs from the background by more than 12 in any channel.
pub fn is_foreground(p: [u8; 4]) -> bool {
    let bg = background();
    (0..3).any(|i| p[i].abs_diff(bg[i]) > 12)
}

/// Fraction of pixels matching `pred`.
pub fn fraction(image: &ImageData, pred: impl Fn([u8; 4]) -> bool) -> f32 {
    let total = (image.width * image.height) as f32;
    pixels(image).filter(|&p| pred(p)).count() as f32 / total
}

/// Fraction of non-background pixels.
pub fn coverage(image: &ImageData) -> f32 {
    fraction(image, is_foreground)
}

/// Saturation proxy: max channel minus min channel.
pub fn chroma(p: [u8; 4]) -> u8 {
    let max = p[0].max(p[1]).max(p[2]);
    let min = p[0].min(p[1]).min(p[2]);
    max - min
}

/// Number of pixels whose RGB differs by more than `tolerance` in any
/// channel.
pub fn diff_count(a: &ImageData, b: &ImageData, tolerance: u8) -> usize {
    assert_eq!((a.width, a.height), (b.width, b.height));
    pixels(a)
        .zip(pixels(b))
        .filter(|(p, q)| (0..3).any(|i| p[i].abs_diff(q[i]) > tolerance))
        .count()
}

/// Bounding box `(min_x, min_y, max_x, max_y)` of pixels matching `pred`.
pub fn bbox(image: &ImageData, pred: impl Fn([u8; 4]) -> bool) -> Option<(u32, u32, u32, u32)> {
    let mut out: Option<(u32, u32, u32, u32)> = None;
    for (i, p) in pixels(image).enumerate() {
        if pred(p) {
            let (x, y) = (i as u32 % image.width, i as u32 / image.width);
            out = Some(match out {
                None => (x, y, x, y),
                Some((a, b, c, d)) => (a.min(x), b.min(y), c.max(x), d.max(y)),
            });
        }
    }
    out
}

/// Mean brightness (average of RGB, 0..255) of the pixels in a rectangle.
pub fn mean_brightness(image: &ImageData, x0: u32, y0: u32, x1: u32, y1: u32) -> f32 {
    let mut sum = 0.0;
    let mut n = 0.0;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = image.get_pixel(x, y).expect("pixel");
            sum += (f32::from(p[0]) + f32::from(p[1]) + f32::from(p[2])) / 3.0;
            n += 1.0;
        }
    }
    sum / n
}

/// Saves `image` under `target/test-output/examples/<name>.png` for
/// inspection.
pub fn save(name: &str, image: &ImageData) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../target/test-output/examples")
        .join(format!("{name}.png"));
    write_png(&path, image).expect("write png");
}
