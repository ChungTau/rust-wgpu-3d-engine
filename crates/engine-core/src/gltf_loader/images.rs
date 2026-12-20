use crate::asset::{AlphaMode, AssetError, MaterialDesc};
use crate::color::{Color, linear_to_srgb, unorm_to_u8};
use crate::image::{ImageData, PixelFormat};

use super::GltfResourceLimits;
use super::buffers::{data_uri, decoded_uri_len};

/// Where each glTF image ended up in [`crate::asset::ModelData::images`], in sRGB and linear order.
type ImageRemap = Vec<[Option<usize>; 2]>;

/// The textures of a material and whether each holds colour (sRGB).
fn material_textures<'a>(
    material: &gltf::Material<'a>,
) -> [(Option<gltf::texture::Texture<'a>>, bool); 4] {
    let pbr = material.pbr_metallic_roughness();
    [
        (pbr.base_color_texture().map(|i| i.texture()), true),
        (pbr.metallic_roughness_texture().map(|i| i.texture()), false),
        (material.normal_texture().map(|i| i.texture()), false),
        (material.occlusion_texture().map(|i| i.texture()), false),
    ]
}

/// Decodes the images used by materials: colour textures to
/// `Rgba8UnormSrgb`, data textures (metallic-roughness, normal, occlusion)
/// to `Rgba8Unorm`.
pub(super) fn load_images(
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    limits: &GltfResourceLimits,
) -> Result<(Vec<ImageData>, ImageRemap), AssetError> {
    let mut remap: ImageRemap = vec![[None; 2]; document.images().len()];
    let mut same_pixels = vec![false; document.images().len()];
    let mut images = Vec::<ImageData>::new();
    let mut budget = ImageBudget {
        limits,
        retained: 0,
    };
    for material in document.materials() {
        for (texture, srgb) in material_textures(&material) {
            let Some(texture) = texture else {
                continue;
            };
            let image = texture.source();
            let index = image.index();
            let slot = usize::from(!srgb);
            if remap[index][slot].is_some() {
                continue;
            }
            let output = if let Some(other) = remap[index][1 - slot].filter(|_| same_pixels[index])
            {
                let other = &images[other];
                budget.add(other.width, other.height)?;
                let mut output = other.clone();
                output.format = pixel_format(srgb);
                output
            } else {
                let source = image.source();
                let base = match source {
                    gltf::image::Source::View { .. } => None,
                    gltf::image::Source::Uri { uri, .. } if data_uri(uri).is_some() => {
                        // The importer requires a base path for data URIs.
                        Some(std::path::Path::new("."))
                    }
                    gltf::image::Source::Uri { uri, .. } => {
                        return Err(AssetError::ExternalReference(uri.to_owned()));
                    }
                };
                let parse_error = |error| AssetError::Parse(format!("image {index}: {error}"));
                let admitted = if budget.has_limits() {
                    let probe = ImageProbe::new(&source, buffers).map_err(parse_error)?;
                    Some(budget.admit(&probe, &parse_error)?)
                } else {
                    None
                };
                let decoded = gltf::image::Data::from_source(source, base, buffers)
                    .map_err(|error| parse_error(error.to_string()))?;
                let dimensions = (decoded.width, decoded.height);
                if let Some(expected) = admitted {
                    if dimensions != expected {
                        return Err(parse_error(
                            "decoded dimensions differ from the header".into(),
                        ));
                    }
                } else {
                    budget.add(decoded.width, decoded.height)?;
                }
                same_pixels[index] = !matches!(
                    decoded.format,
                    gltf::image::Format::R32G32B32FLOAT | gltf::image::Format::R32G32B32A32FLOAT
                );
                convert_image(decoded, srgb)?
            };
            remap[index][slot] = Some(images.len());
            images.push(output);
        }
    }
    Ok((images, remap))
}

struct ImageBudget<'a> {
    limits: &'a GltfResourceLimits,
    retained: u64,
}

impl ImageBudget<'_> {
    fn has_limits(&self) -> bool {
        self.limits.max_image_width < u32::MAX
            || self.limits.max_image_height < u32::MAX
            || self.limits.max_image_bytes < u64::MAX
            || self.limits.max_image_transient_bytes < u64::MAX
    }

    fn add(&mut self, width: u32, height: u32) -> Result<(), AssetError> {
        check_image_bound(
            Some(u64::from(width)),
            u64::from(self.limits.max_image_width),
            "max_image_width",
        )?;
        check_image_bound(
            Some(u64::from(height)),
            u64::from(self.limits.max_image_height),
            "max_image_height",
        )?;
        let size = image_bytes(width, height, 4)?;
        self.retained = check_image_bound(
            self.retained.checked_add(size as u64),
            self.limits.max_image_bytes,
            "max_image_bytes",
        )?;
        Ok(())
    }

    fn admit(
        &mut self,
        probe: &ImageProbe<'_>,
        parse_error: &impl Fn(String) -> AssetError,
    ) -> Result<(u32, u32), AssetError> {
        let encoded = check_image_bound(
            (probe.data.len() as u64).checked_mul(probe.encoded_copies),
            self.limits.max_image_transient_bytes,
            "max_image_transient_bytes",
        )?;
        let (width, height, native_pixel_size) = probe
            .dimensions()
            .filter(|&(width, height, _)| width != 0 && height != 0)
            .ok_or_else(|| parse_error("invalid or truncated image header".into()))?;
        self.add(width, height)?;
        let native = image_bytes(width, height, native_pixel_size)?;
        check_image_bound(
            encoded.checked_add(native as u64),
            self.limits.max_image_transient_bytes,
            "max_image_transient_bytes",
        )?;
        Ok((width, height))
    }
}

pub(super) fn check_image_bound(
    total: Option<u64>,
    limit: u64,
    name: &str,
) -> Result<u64, AssetError> {
    total.filter(|&bytes| bytes <= limit).ok_or_else(|| {
        AssetError::Unsupported(format!(
            "decoded images exceed the limit of {limit} (GltfResourceLimits::{name})"
        ))
    })
}

pub(super) fn image_bytes(width: u32, height: u32, pixel_size: usize) -> Result<usize, AssetError> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|count| count.checked_mul(pixel_size))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| {
            AssetError::Unsupported(format!(
                "image {width}x{height} exceeds the platform's pixel buffer capacity"
            ))
        })
}

struct ImageProbe<'a> {
    data: Encoded<'a>,
    jpeg: bool,
    encoded_copies: u64,
}

impl<'a> ImageProbe<'a> {
    fn new(
        source: &gltf::image::Source<'a>,
        buffers: &'a [gltf::buffer::Data],
    ) -> Result<Self, String> {
        let (data, mime, uri_copy) = match source {
            gltf::image::Source::View { view, mime_type } => {
                let start = view.offset();
                let data = &buffers[view.buffer().index()].0[start..start + view.length()];
                (Encoded::Raw(data), *mime_type, 0)
            }
            gltf::image::Source::Uri { uri, mime_type } => {
                let (media_type, payload) = data_uri(uri).expect("external URIs were rejected");
                let mime = media_type.or(*mime_type).ok_or("missing image MIME type")?;
                let len = decoded_uri_len(payload).ok_or("invalid image data URI length")?;
                (Encoded::Base64(payload.as_bytes(), len), mime, 1)
            }
        };
        let jpeg = match mime {
            "image/jpeg" => true,
            "image/png" => false,
            _ => return Err("unsupported image encoding".into()),
        };
        // The JPEG decoder reads the compressed slice into its own Vec.
        let encoded_copies = uri_copy + u64::from(jpeg);
        Ok(Self {
            data,
            jpeg,
            encoded_copies,
        })
    }

    fn dimensions(&self) -> Option<(u32, u32, usize)> {
        if self.jpeg {
            jpeg_dimensions(&self.data)
        } else {
            png_dimensions(&self.data)
        }
    }
}

/// Provides random access to a few header bytes without allocating a second
/// copy of a base64 data URI. The importer validates the entire stream.
pub(super) enum Encoded<'a> {
    Raw(&'a [u8]),
    Base64(&'a [u8], usize),
}

impl Encoded<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Raw(bytes) => bytes.len(),
            Self::Base64(_, len) => *len,
        }
    }

    fn get(&self, index: usize) -> Option<u8> {
        if index >= self.len() {
            return None;
        }
        match self {
            Self::Raw(bytes) => bytes.get(index).copied(),
            Self::Base64(bytes, _) => {
                let offset = index / 3 * 4 + index % 3;
                let high = base64_digit(*bytes.get(offset)?)?;
                let low = base64_digit(*bytes.get(offset + 1)?)?;
                let shift = 2 * (index % 3 + 1);
                Some(high << shift | low >> (6 - shift))
            }
        }
    }

    fn read<const N: usize>(&self, start: usize) -> Option<[u8; N]> {
        let mut bytes = [0; N];
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = self.get(start.checked_add(i)?)?;
        }
        Some(bytes)
    }
}

fn base64_digit(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

pub(super) fn png_dimensions(data: &Encoded<'_>) -> Option<(u32, u32, usize)> {
    if data.read::<16>(0)? != *b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" || data.len() < 33 {
        return None;
    }
    let width = u32::from_be_bytes(data.read(16)?);
    let height = u32::from_be_bytes(data.read(20)?);
    // EXPAND can add alpha via transparency and expand palette entries.
    // Four channels cover all of the locked decoder's PNG output formats.
    let pixel_size = match data.get(24)? {
        1 | 2 | 4 | 8 => 4,
        16 => 8,
        _ => return None,
    };
    Some((width, height, pixel_size))
}

pub(super) fn jpeg_dimensions(data: &Encoded<'_>) -> Option<(u32, u32, usize)> {
    if data.read::<2>(0)? != [0xff, 0xd8] {
        return None;
    }
    let mut offset = 2;
    loop {
        if data.get(offset)? != 0xff {
            return None;
        }
        while data.get(offset)? == 0xff {
            offset += 1;
        }
        let marker = data.get(offset)?;
        offset += 1;
        match marker {
            0x01 | 0xd0..=0xd7 => continue,
            0x00 | 0xd8..=0xda => return None,
            _ => {}
        }
        let length = u16::from_be_bytes(data.read(offset)?) as usize;
        if length < 2 || length > data.len() - offset {
            return None;
        }
        if matches!(marker, 0xc0..=0xc2) {
            if length < 8 || data.get(offset + 2)? != 8 {
                return None;
            }
            let height = u16::from_be_bytes(data.read(offset + 3)?);
            let width = u16::from_be_bytes(data.read(offset + 5)?);
            // The locked decoder produces at most four 8-bit channels.
            return Some((u32::from(width), u32::from(height), 4));
        }
        offset += length;
    }
}

fn pixel_format(srgb: bool) -> PixelFormat {
    if srgb {
        PixelFormat::Rgba8UnormSrgb
    } else {
        PixelFormat::Rgba8Unorm
    }
}

/// Converts a decoded glTF image to `Rgba8UnormSrgb` (`srgb`, colour) or
/// `Rgba8Unorm` (data).
fn convert_image(data: gltf::image::Data, srgb: bool) -> Result<ImageData, AssetError> {
    use gltf::image::Format;

    #[derive(Clone, Copy)]
    enum Component {
        U8,
        U16,
        F32,
    }
    if data.format == Format::R8G8B8A8 {
        return Ok(ImageData::new(
            data.width,
            data.height,
            pixel_format(srgb),
            data.pixels,
        )?);
    }
    let (channels, component) = match data.format {
        Format::R8 => (1, Component::U8),
        Format::R8G8 => (2, Component::U8),
        Format::R8G8B8 => (3, Component::U8),
        Format::R8G8B8A8 => (4, Component::U8),
        Format::R16 => (1, Component::U16),
        Format::R16G16 => (2, Component::U16),
        Format::R16G16B16 => (3, Component::U16),
        Format::R16G16B16A16 => (4, Component::U16),
        Format::R32G32B32FLOAT => (3, Component::F32),
        Format::R32G32B32A32FLOAT => (4, Component::F32),
    };
    let component_size = match component {
        Component::U8 => 1,
        Component::U16 => 2,
        Component::F32 => 4,
    };
    let pixel_size = channels * component_size;
    let expected = image_bytes(data.width, data.height, pixel_size)?;
    if data.pixels.len() != expected {
        return Err(AssetError::Parse(format!(
            "decoded image has {} bytes, expected {expected}",
            data.pixels.len()
        )));
    }

    let mut pixels = Vec::with_capacity(image_bytes(data.width, data.height, 4)?);
    for px in data.pixels.chunks_exact(pixel_size) {
        // `is_color` selects sRGB encoding for float colour data; 8/16-bit
        // data is stored as it is meant to be read (sRGB-encoded colour in
        // PNG/JPEG, raw values for data textures).
        let read = |i: usize, is_color: bool| -> u8 {
            let is_color = is_color && srgb;
            let at = i * component_size;
            match component {
                Component::U8 => px[at],
                Component::U16 => (u16::from_ne_bytes([px[at], px[at + 1]]) >> 8) as u8,
                Component::F32 => {
                    let v = f32::from_ne_bytes([px[at], px[at + 1], px[at + 2], px[at + 3]]);
                    unorm_to_u8(if is_color { linear_to_srgb(v) } else { v })
                }
            }
        };
        let rgba = match channels {
            1 => {
                let l = read(0, true);
                [l, l, l, 255]
            }
            2 => {
                let l = read(0, true);
                [l, l, l, read(1, false)]
            }
            3 => [read(0, true), read(1, true), read(2, true), 255],
            _ => [read(0, true), read(1, true), read(2, true), read(3, false)],
        };
        pixels.extend_from_slice(&rgba);
    }
    Ok(ImageData::new(
        data.width,
        data.height,
        pixel_format(srgb),
        pixels,
    )?)
}

pub(super) fn convert_material(
    material: &gltf::Material<'_>,
    image_remap: &ImageRemap,
) -> MaterialDesc {
    let [
        base_color_texture,
        metallic_roughness_texture,
        normal_texture,
        occlusion_texture,
    ] = material_textures(material).map(|(texture, srgb)| {
        texture.and_then(|t| {
            image_remap
                .get(t.source().index())
                .and_then(|slots| slots[usize::from(!srgb)])
        })
    });
    MaterialDesc {
        base_color_texture,
        metallic_roughness_texture,
        normal_texture,
        occlusion_texture,
        ..material_factors(material)
    }
}

pub(super) fn material_factors(material: &gltf::Material<'_>) -> MaterialDesc {
    let pbr = material.pbr_metallic_roughness();
    let alpha_mode = match material.alpha_mode() {
        gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
        gltf::material::AlphaMode::Mask => AlphaMode::Mask(material.alpha_cutoff().unwrap_or(0.5)),
        gltf::material::AlphaMode::Blend => AlphaMode::Blend,
    };
    let [er, eg, eb] = material.emissive_factor();
    MaterialDesc {
        name: material.name().map(str::to_owned),
        // glTF base colour and emissive factors are linear.
        base_color: Color::from_array(pbr.base_color_factor()),
        base_color_texture: None,
        double_sided: material.double_sided(),
        alpha_mode,
        metallic: pbr.metallic_factor(),
        roughness: pbr.roughness_factor(),
        metallic_roughness_texture: None,
        normal_texture: None,
        normal_scale: material.normal_texture().map_or(1.0, |n| n.scale()),
        occlusion_texture: None,
        occlusion_strength: material.occlusion_texture().map_or(1.0, |o| o.strength()),
        emissive: Color::rgb(er, eg, eb),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gltf::image::{Data, Format};

    #[test]
    fn sixteen_bit_conversion_preserves_alpha_and_color_values() {
        let data = || Data {
            pixels: bytemuck::cast_slice(&[0x12ffu16, 0x3456, 0xfedc, 0x8090]).to_vec(),
            format: Format::R16G16B16A16,
            width: 1,
            height: 1,
        };
        let srgb = convert_image(data(), true).unwrap();
        let linear = convert_image(data(), false).unwrap();
        assert_eq!(srgb.pixels, [0x12, 0x34, 0xfe, 0x80]);
        assert_eq!(linear.pixels, srgb.pixels);
        assert_eq!(srgb.format, PixelFormat::Rgba8UnormSrgb);
        assert_eq!(linear.format, PixelFormat::Rgba8Unorm);
    }

    #[test]
    fn float_conversion_encodes_srgb_only_for_color_channels() {
        let data = || Data {
            pixels: bytemuck::cast_slice(&[0.25f32, 0.25, 0.25, 0.5]).to_vec(),
            format: Format::R32G32B32A32FLOAT,
            width: 1,
            height: 1,
        };
        assert_eq!(
            convert_image(data(), true).unwrap().pixels,
            [137, 137, 137, 128]
        );
        assert_eq!(
            convert_image(data(), false).unwrap().pixels,
            [64, 64, 64, 128]
        );
    }
}
