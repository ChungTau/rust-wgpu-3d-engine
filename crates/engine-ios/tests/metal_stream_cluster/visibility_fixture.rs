//! The two-page shared-texture R10 fixture, rebuilt without local test artifacts.

use std::sync::Arc;

use engine_core::math::{Mat4, Vec2, Vec3};
use engine_core::{Color, MaterialDesc, ModelData, ModelPrimitive, primitives};
use engine_render::streaming::codec::{Decode, Sampling, TextureEncoding, TextureFormat};
use engine_render::streaming::geometry::{GeometryCompiler, GeometryLimits};
use engine_render::streaming::ktx2;
use engine_render::streaming::manifest::{
    AssetKey, AssetManifest, CookedTexture, Material, MaterialBindings, Sampler, SourcePrecision,
    TextureBinding, TextureRole, TextureVariant, Transfer,
};
use engine_render::streaming::{PackLimits, PackWriter, SourceId};

pub(super) const KEY: AssetKey = AssetKey {
    asset: 0x5239,
    revision: 17,
};
pub(super) const SOURCE: SourceId = SourceId {
    namespace: 0x6341,
    version: 9,
};

fn mip(level: u32) -> Vec<u8> {
    let side = 32 >> level;
    let mut bytes = Vec::with_capacity((side * side * 4) as usize);
    for y in 0..side {
        for x in 0..side {
            let color = if level != 0 {
                [117, 141, 97, 255]
            } else if (x / 4 + y / 4) % 2 == 0 {
                [222, 50, 99, 255]
            } else {
                [26, 164, 235, 255]
            };
            bytes.extend_from_slice(&color);
        }
    }
    bytes
}

pub(super) fn pack() -> Arc<[u8]> {
    let mesh = Arc::new(primitives::quad(Vec2::splat(0.95)));
    let model = ModelData {
        primitives: [-0.62, 0.62]
            .into_iter()
            .enumerate()
            .map(|(i, x)| ModelPrimitive {
                mesh: mesh.clone(),
                material: Some(i),
                transform: Mat4::from_translation(Vec3::X * x),
                name: Some(format!("shared material placement {i}")),
            })
            .collect(),
        materials: [
            MaterialDesc {
                base_color: Color::rgb(0.92, 0.22, 0.32),
                roughness: 0.26,
                metallic: 0.05,
                ..Default::default()
            },
            MaterialDesc {
                base_color: Color::rgb(0.22, 0.72, 0.85),
                roughness: 0.80,
                metallic: 0.20,
                ..Default::default()
            },
        ]
        .into(),
        ..Default::default()
    };
    let mut limits = GeometryLimits::default();
    limits.max_page_bytes = 330;
    let geometry = GeometryCompiler::compile(KEY, &model, &[], limits).unwrap();
    let format = TextureFormat::Rgba8UnormSrgb;
    let variant = KEY.variant(3);
    let levels: Vec<_> = (0..6).map(mip).collect();
    let slices: Vec<_> = levels.iter().map(Vec::as_slice).collect();
    let bytes = ktx2::write(format, 32, 32, &slices, limits.manifest.ktx2).unwrap();
    let pages = ktx2::File::parse(&bytes, limits.manifest.ktx2)
        .unwrap()
        .pack_pages(variant)
        .unwrap();
    let manifest = AssetManifest {
        key: KEY,
        geometry: Some(geometry.reference()),
        materials: model
            .materials
            .into_iter()
            .enumerate()
            .map(|(i, factors)| Material {
                source_index: Some(i as u32),
                factors,
                bindings: MaterialBindings {
                    base_color: Some(TextureBinding {
                        texture: 0,
                        tex_coord: 0,
                        sampler: Sampler::default(),
                    }),
                    ..Default::default()
                },
            })
            .collect(),
        textures: vec![CookedTexture {
            name: None,
            role: TextureRole::BaseColor,
            transfer: Transfer::Srgb,
            source_precision: SourcePrecision::Unorm(8),
            source_dimensions: [32; 2],
            target_dimensions: [32; 2],
            has_alpha: false,
            alpha_cutoff: None,
            exact_height: false,
            signed_hdr: false,
            environment_sh: None,
            fallback: TextureVariant {
                key: variant,
                encoding: TextureEncoding::native(format, Decode::Direct, Sampling::Filtering),
                blob_len: bytes.len() as u64,
                base_dimensions: [32; 2],
                tail_base: 1,
            },
            preferred: vec![],
        }],
    };
    let mut writer = PackWriter::new(PackLimits::default());
    let encoded = manifest.encode_page(limits.manifest).unwrap();
    encoded.push_to(&mut writer).unwrap();
    geometry.append_to(&mut writer).unwrap();
    writer.push_blob(&bytes, &pages).unwrap();
    let path = std::env::temp_dir().join(format!("w3d-ios-r10-shared-{}", std::process::id()));
    writer.finish(&path).unwrap();
    let backing = std::fs::read(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    backing.into()
}
