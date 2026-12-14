//! Writing [`ImageData`] to PNG files.

use std::fs::File;
use std::io::{self, BufWriter};
use std::path::Path;

use engine_core::{ImageData, PixelFormat};

fn other(message: impl std::fmt::Display) -> io::Error {
    io::Error::other(message.to_string())
}

/// Writes an RGBA8 image as a PNG (creating parent directories). sRGB
/// images get an `sRGB` chunk so viewers display them correctly.
pub fn write_png(path: &Path, image: &ImageData) -> io::Result<()> {
    if !image.format.is_rgba8() {
        return Err(other(format!(
            "cannot write {:?} images as PNG",
            image.format
        )));
    }
    image.validate().map_err(other)?;
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(path)?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), image.width, image.height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::High);
    if image.format == PixelFormat::Rgba8UnormSrgb {
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    }
    let mut writer = encoder.write_header().map_err(other)?;
    writer.write_image_data(&image.pixels).map_err(other)?;
    writer.finish().map_err(other)
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::Color;

    #[test]
    fn writes_a_readable_png() {
        let dir = std::env::temp_dir().join(format!("engine-examples-png-{}", std::process::id()));
        let path = dir.join("nested/check.png");
        let image = ImageData::checkerboard(8, 4, 2, Color::RED, Color::BLUE).unwrap();
        write_png(&path, &image).unwrap();
        let decoder = png::Decoder::new(io::BufReader::new(File::open(&path).unwrap()));
        let reader = decoder.read_info().unwrap();
        assert_eq!(reader.info().width, 8);
        assert_eq!(reader.info().height, 4);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
