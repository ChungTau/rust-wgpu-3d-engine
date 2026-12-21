//! Small deterministic cooked scene shared by the desktop and Apple playback tests.

use std::error::Error;
use std::path::Path;
use std::sync::Arc;

use engine_core::math::{Mat4, Vec3};
use engine_core::{AlphaMode, Color, Indices, MeshData, ModelData, ModelPrimitive, StandardVertex};
use engine_render::streaming::codec::{Decode, Sampling, TextureEncoding, TextureFormat as F};
use engine_render::streaming::ktx2;
use engine_render::streaming::manifest::{
    AssetKey, AssetManifest, CookedTexture, Geometry, Limits, MagFilter, Material,
    MaterialBindings, MinFilter, Sampler, SourcePrecision, TextureBinding, TextureRole,
    TextureVariant, Transfer, WrapMode,
};
use engine_render::streaming::{PackLimits, PackWriter, SourceId};

pub const ASSET: AssetKey = AssetKey {
    asset: 0x5237,
    revision: 1,
};
pub const SOURCE: SourceId = SourceId {
    namespace: 0x5237,
    version: 1,
};

const SIDE: u32 = 240;
const TAIL_BASE: u32 = 2;

pub fn write_pack(path: impl AsRef<Path>) -> Result<(), Box<dyn Error>> {
    write_pack_with_dimensions(path, [SIDE; 2])
}

pub fn write_pack_with_dimensions(
    path: impl AsRef<Path>,
    dimensions: [u32; 2],
) -> Result<(), Box<dyn Error>> {
    let limits = Limits::default();
    let (model, materials) = scene()?;
    let (reference, geometry) = Geometry::from_model(&model, limits)?.encode_page(ASSET, limits)?;
    let mut manifest = AssetManifest {
        key: ASSET,
        geometry: Some(reference),
        materials,
        textures: Vec::new(),
    };
    let mut blobs = Vec::new();
    for (index, role) in [
        TextureRole::BaseColor,
        TextureRole::Orm,
        TextureRole::Normal,
        TextureRole::Emissive,
        TextureRole::BaseColor,
    ]
    .into_iter()
    .enumerate()
    {
        let (formats, decode) = match index {
            0 | 3 => (
                [
                    F::Astc6x6UnormSrgb,
                    F::Bc7RgbaUnormSrgb,
                    F::Etc2Rgb8UnormSrgb,
                    F::Rgba8UnormSrgb,
                ],
                [Decode::Direct; 4],
            ),
            1 => (
                [
                    F::Astc5x5Unorm,
                    F::Bc7RgbaUnorm,
                    F::Etc2Rgb8Unorm,
                    F::Rgba8Unorm,
                ],
                [Decode::Direct; 4],
            ),
            2 => (
                [
                    F::Astc4x4Unorm,
                    F::Bc5RgUnorm,
                    F::EacRg11Unorm,
                    F::Rgba8Unorm,
                ],
                [
                    Decode::NormalXyzUnorm,
                    Decode::NormalXyUnorm,
                    Decode::NormalXyUnorm,
                    Decode::NormalXyzUnorm,
                ],
            ),
            4 => (
                [
                    F::Astc4x4UnormSrgb,
                    F::Bc7RgbaUnormSrgb,
                    F::Etc2Rgba8UnormSrgb,
                    F::Rgba8UnormSrgb,
                ],
                [Decode::Direct; 4],
            ),
            _ => unreachable!(),
        };
        let mut variants = Vec::with_capacity(formats.len());
        for (choice, (format, decode)) in formats.into_iter().zip(decode).enumerate() {
            let key = ASSET.variant((index * formats.len() + choice + 1) as u32);
            let mip_data = chain(index, format, dimensions);
            let levels: Vec<_> = mip_data.iter().map(Vec::as_slice).collect();
            let limits = ktx2::Limits::default();
            let blob = ktx2::write(format, dimensions[0], dimensions[1], &levels, limits)?;
            let pages = ktx2::File::parse(&blob, limits)?.pack_pages(key)?;
            variants.push(TextureVariant {
                key,
                encoding: TextureEncoding::native(format, decode, Sampling::Filtering),
                blob_len: blob.len() as u64,
                base_dimensions: dimensions,
                tail_base: TAIL_BASE,
            });
            blobs.push((blob, pages));
        }
        manifest.textures.push(CookedTexture {
            name: Some(["opaque", "orm", "normal", "emissive", "mask"][index].into()),
            role,
            transfer: if formats[0].is_srgb() {
                Transfer::Srgb
            } else {
                Transfer::Linear
            },
            source_precision: SourcePrecision::Unorm(8),
            source_dimensions: dimensions,
            target_dimensions: dimensions,
            has_alpha: index == 4,
            alpha_cutoff: (index == 4).then_some(0.4),
            exact_height: false,
            signed_hdr: false,
            environment_sh: None,
            fallback: variants.pop().unwrap(),
            preferred: variants,
        });
    }
    let manifest = manifest.encode_page(limits)?;
    let mut writer = PackWriter::new(PackLimits::default());
    manifest.push_to(&mut writer)?;
    geometry.push_to(&mut writer)?;
    for (blob, pages) in &blobs {
        writer.push_blob(blob, pages)?;
    }
    writer.finish(path)?;
    Ok(())
}

fn scene() -> Result<(ModelData, Vec<Material>), Box<dyn Error>> {
    let normal = [0.0, 0.0, 1.0];
    let white = [1.0; 4];
    let tint = [0.45, 0.8, 0.25, 0.25];
    let mesh = Arc::new(MeshData::from_standard_vertices(
        vec![
            StandardVertex::new([-0.48, -0.48, 0.0], normal, [-0.25, 1.25], white),
            StandardVertex::new([0.48, -0.48, 0.0], normal, [1.75, 1.25], tint),
            StandardVertex::new([0.48, 0.48, 0.0], normal, [1.75, 0.25], tint),
            StandardVertex::new([-0.48, 0.48, 0.0], normal, [-0.25, 0.25], white),
        ],
        Some(Indices::U16(vec![0, 1, 2, 0, 2, 3])),
    )?);
    let sampler = Sampler {
        mag_filter: Some(MagFilter::Nearest),
        min_filter: Some(MinFilter::NearestMipmapNearest),
        wrap_s: WrapMode::Repeat,
        wrap_t: WrapMode::ClampToEdge,
    };
    let binding = |texture| {
        Some(TextureBinding {
            texture,
            tex_coord: 0,
            sampler,
        })
    };
    let materials: Vec<_> = [0, 1]
        .map(|index| {
            let masked = index == 1;
            Material {
                source_index: Some(index),
                factors: engine_core::MaterialDesc {
                    name: Some(if masked { "masked" } else { "opaque" }.into()),
                    base_color: if masked {
                        Color::new(0.9, 0.75, 0.6, 0.8)
                    } else {
                        Color::WHITE
                    },
                    alpha_mode: if masked {
                        AlphaMode::Mask(0.4)
                    } else {
                        AlphaMode::Opaque
                    },
                    metallic: 0.6,
                    roughness: 0.7,
                    normal_scale: 0.9,
                    occlusion_strength: 0.75,
                    emissive: Color::rgb(0.13, 0.08, 0.04),
                    ..Default::default()
                },
                bindings: MaterialBindings {
                    base_color: binding(if masked { 4 } else { 0 }),
                    metallic_roughness: binding(1),
                    normal: binding(2),
                    occlusion: Some(TextureBinding {
                        texture: 1,
                        tex_coord: 0,
                        sampler: Sampler {
                            wrap_s: WrapMode::MirroredRepeat,
                            ..sampler
                        },
                    }),
                    emissive: binding(3),
                },
            }
        })
        .into();
    let primitives = [(-0.62, 0.05, 0), (0.62, 0.05, 1), (0.0, -0.98, 0)]
        .map(|(x, y, material)| ModelPrimitive {
            mesh: Arc::clone(&mesh),
            material: Some(material),
            transform: Mat4::from_translation(Vec3::new(x, y, 0.0)),
            name: None,
        })
        .into();
    let model = ModelData {
        primitives,
        materials: materials
            .iter()
            .map(|material| material.factors.clone())
            .collect(),
        images: Vec::new(),
    };
    Ok((model, materials))
}

// Each quadrant has its own colour, and its phase changes at every mip.
// The ETC2 palette uses individual-mode colours with table 0, selector 0
// (+2 after 4-bit expansion). The same odd endpoints are exact in BC7 mode 6.
fn rgba(role: usize, quadrant: u32, level: u32) -> [u8; 4] {
    let phase = ((quadrant + level) % 4) as usize;
    match role {
        0 => [
            [53, 121, 223, 255],
            [223, 19, 87, 255],
            [87, 189, 53, 255],
            [155, 53, 121, 255],
        ][phase],
        1 => [
            [53, 121, 189, 255],
            [189, 53, 19, 255],
            [121, 155, 87, 255],
            [87, 223, 121, 255],
        ][phase],
        2 => [
            [121, 155, 252, 255],
            [155, 121, 252, 255],
            [121, 87, 248, 255],
            [87, 121, 248, 255],
        ][phase],
        3 => [
            [19, 53, 87, 255],
            [87, 53, 19, 255],
            [53, 87, 19, 255],
            [87, 19, 53, 255],
        ][phase],
        4 => [
            [223, 121, 53, 255],
            [53, 223, 121, 17],
            [121, 53, 223, 17],
            [121, 223, 53, 255],
        ][phase],
        _ => unreachable!(),
    }
}

fn chain(role: usize, format: F, dimensions: [u32; 2]) -> Vec<Vec<u8>> {
    let (block_width, block_height) = format.block_dimensions();
    (0..dimensions[0].max(dimensions[1]).ilog2() + 1)
        .map(|level| {
            let [width, height] = dimensions.map(|dim| (dim >> level).max(1));
            let (cols, rows) = (width.div_ceil(block_width), height.div_ceil(block_height));
            let mut bytes = Vec::with_capacity((cols * rows * format.block_bytes()) as usize);
            for row in 0..rows {
                for col in 0..cols {
                    let x = col * block_width;
                    let y = row * block_height;
                    let quadrant =
                        u32::from(x >= width.div_ceil(2)) + 2 * u32::from(y >= height.div_ceil(2));
                    push_texel(&mut bytes, format, rgba(role, quadrant, level));
                }
            }
            bytes
        })
        .collect()
}

fn push_texel(out: &mut Vec<u8>, format: F, rgba: [u8; 4]) {
    let [r, g, b, a] = rgba;
    match format {
        F::Astc4x4Unorm | F::Astc4x4UnormSrgb | F::Astc5x5Unorm | F::Astc6x6UnormSrgb => {
            out.extend([0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
            for channel in rgba {
                out.extend([channel; 2]);
            }
        }
        F::Bc7RgbaUnorm | F::Bc7RgbaUnormSrgb => {
            let mut block = 0x40_u128;
            for (i, channel) in rgba.into_iter().enumerate() {
                block |= (u128::from(channel >> 1) * 129) << (7 + 14 * i);
            }
            block |= 3 << 63;
            out.extend(block.to_le_bytes());
        }
        F::Bc5RgUnorm | F::EacRg11Unorm => {
            out.extend([r, 0, 0, 0, 0, 0, 0, 0, g, 0, 0, 0, 0, 0, 0, 0]);
        }
        F::Etc2Rgb8Unorm | F::Etc2Rgb8UnormSrgb | F::Etc2Rgba8UnormSrgb => {
            if format == F::Etc2Rgba8UnormSrgb {
                out.extend([a, 0, 0, 0, 0, 0, 0, 0]);
            }
            out.extend([r - 2, g - 2, b - 2, 0, 0, 0, 0, 0]);
        }
        F::Rgba8Unorm | F::Rgba8UnormSrgb => out.extend(rgba),
        _ => unreachable!(),
    }
}
