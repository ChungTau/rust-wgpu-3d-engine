//! Deterministic shared PBR input. The desktop oracle builds its own equivalent pack.

use std::{path::Path, sync::Arc};

use engine_core::math::{Mat4, Vec2, Vec3};
use engine_core::{Color, MaterialDesc, ModelData, ModelPrimitive, primitives};
use engine_render::streaming::codec::{Decode, Sampling, TextureEncoding, TextureFormat};
use engine_render::streaming::geometry::{GeometryCompiler, GeometryLimits};
use engine_render::streaming::manifest::{
    AssetKey, AssetManifest, CookedTexture, Material, MaterialBindings, Sampler, SourcePrecision,
    TextureBinding, TextureRole, TextureVariant, Transfer,
};
use engine_render::streaming::{PackLimits, PackWriter, ktx2};

use crate::Result;

const KEY: AssetKey = AssetKey {
    asset: 0x5239,
    revision: 17,
};

pub fn write(path: &Path) -> Result<()> {
    let mesh = Arc::new(primitives::quad(Vec2::splat(0.95)));
    let model = ModelData {
        primitives: [-0.62, 0.62]
            .into_iter()
            .enumerate()
            .map(|(index, x)| ModelPrimitive {
                mesh: mesh.clone(),
                material: Some(index),
                transform: Mat4::from_translation(Vec3::X * x),
                name: Some(format!("shared material placement {index}")),
            })
            .collect(),
        materials: vec![
            MaterialDesc {
                base_color: Color::rgb(0.92, 0.22, 0.32),
                roughness: 0.26,
                metallic: 0.05,
                ..MaterialDesc::default()
            },
            MaterialDesc {
                base_color: Color::rgb(0.22, 0.72, 0.85),
                roughness: 0.80,
                metallic: 0.20,
                ..MaterialDesc::default()
            },
        ],
        ..ModelData::default()
    };
    let mut limits = GeometryLimits::default();
    limits.max_page_bytes = 330;
    let geometry = GeometryCompiler::compile(KEY, &model, &[], limits)?;
    let format = TextureFormat::Rgba8UnormSrgb;
    let variant = KEY.variant(3);
    let levels: Vec<_> = (0..6).map(mip).collect();
    let mip_data: Vec<_> = levels.iter().map(Vec::as_slice).collect();
    let blob = ktx2::write(format, 32, 32, &mip_data, limits.manifest.ktx2)?;
    let pages = ktx2::File::parse(&blob, limits.manifest.ktx2)?.pack_pages(variant)?;
    let manifest = AssetManifest {
        key: KEY,
        geometry: Some(geometry.reference()),
        materials: model
            .materials
            .into_iter()
            .enumerate()
            .map(|(index, factors)| Material {
                source_index: Some(index as u32),
                factors,
                bindings: MaterialBindings {
                    base_color: Some(TextureBinding {
                        texture: 0,
                        tex_coord: 0,
                        sampler: Sampler::default(),
                    }),
                    ..MaterialBindings::default()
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
                blob_len: blob.len() as u64,
                base_dimensions: [32; 2],
                tail_base: 1,
            },
            preferred: Vec::new(),
        }],
    };
    let mut writer = PackWriter::new(PackLimits::default());
    let encoded = manifest.encode_page(limits.manifest)?;
    encoded.push_to(&mut writer)?;
    geometry.append_to(&mut writer)?;
    writer.push_blob(&blob, &pages)?;
    let staging = Staging::near(path)?;
    writer.finish(staging.pack())?;
    std::fs::hard_link(staging.pack(), path)?;
    println!(
        "fixture\tpath={}\tpages=2\tmaterials=2\ttextures=1",
        path.display()
    );
    Ok(())
}

fn mip(level: u32) -> Vec<u8> {
    let side = 32 >> level;
    let mut pixels = Vec::with_capacity((side * side * 4) as usize);
    for y in 0..side {
        for x in 0..side {
            let rgba = if level != 0 {
                [117, 141, 97, 255]
            } else if (x / 4 + y / 4) % 2 == 0 {
                [222, 50, 99, 255]
            } else {
                [26, 164, 235, 255]
            };
            pixels.extend_from_slice(&rgba);
        }
    }
    pixels
}

struct Staging(std::path::PathBuf);

impl Staging {
    fn near(path: &Path) -> Result<Self> {
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let temporary = parent.join(format!(
            ".visibility-fixture-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir(&temporary)?;
        Ok(Self(temporary))
    }

    fn pack(&self) -> std::path::PathBuf {
        self.0.join("asset.pack")
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(self.pack());
        let _ = std::fs::remove_dir(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_preserves_an_existing_caller_file() {
        let directory =
            Staging::near(&std::env::temp_dir().join("visibility-unit-fixture")).unwrap();
        let path = directory.pack();
        let original = b"caller data, not a fixture";
        std::fs::write(&path, original).unwrap();
        let error = write(&path).unwrap_err();
        assert_eq!(
            error.downcast_ref::<std::io::Error>().unwrap().kind(),
            std::io::ErrorKind::AlreadyExists
        );
        assert_eq!(std::fs::read(path).unwrap(), original);
    }
}
