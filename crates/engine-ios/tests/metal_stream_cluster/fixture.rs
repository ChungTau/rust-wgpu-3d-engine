use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use engine_core::math::Mat4;
use engine_core::mesh::StandardVertex;
use engine_core::{Indices, MaterialDesc, MeshData, ModelData, ModelPrimitive};
use engine_render::streaming::codec::{Decode, Sampling, TextureEncoding, TextureFormat};
use engine_render::streaming::geometry::{
    AuthoredLevel, GeometryCompiler, GeometryLimits, MeshSplits,
};
use engine_render::streaming::ktx2;
use engine_render::streaming::manifest::{
    AssetKey, AssetManifest, CookedTexture, GEOMETRY_KIND, Material, MaterialBindings, Sampler,
    SourcePrecision, TextureBinding, TextureRole, TextureVariant, Transfer,
};
use engine_render::streaming::{MemorySource, Pack, PackLimits, PackWriter, SourceId};

pub(super) const ASSET: AssetKey = AssetKey {
    asset: 32,
    revision: 1,
};
pub(super) const FIRST: SourceId = SourceId {
    namespace: 428,
    version: 1,
};

fn model(positions: &[[f32; 5]], indices: Vec<u32>) -> ModelData {
    let vertices = positions
        .iter()
        .map(|&[x, y, z, u, v]| StandardVertex::new([x, y, z], [0.0, 0.0, 1.0], [u, v], [1.0; 4]))
        .collect();
    let mesh = MeshData::from_standard_vertices(vertices, Some(Indices::U32(indices))).unwrap();
    ModelData {
        primitives: vec![ModelPrimitive {
            mesh: Arc::new(mesh),
            material: Some(0),
            transform: Mat4::IDENTITY,
            name: None,
        }],
        materials: vec![MaterialDesc {
            metallic: 0.12,
            roughness: 0.4,
            ..MaterialDesc::default()
        }],
        ..ModelData::default()
    }
}

pub(super) fn pack(swap: bool) -> (Arc<[u8]>, (u64, u64)) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let positions = [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [4.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 4.0, 0.0, 0.0, 1.0],
        [1.0, 1.0, 0.6, 0.35, 0.35],
    ];
    let parent = model(&positions[..3], vec![0, 1, 2]);
    let fine = model(&positions, vec![0, 1, 3, 1, 2, 3, 2, 0, 3]);
    let mut limits = GeometryLimits::default();
    limits.max_page_bytes = 330;
    let compiled = GeometryCompiler::compile(
        ASSET,
        &fine,
        &[AuthoredLevel {
            model: &parent,
            splits: &[MeshSplits {
                mesh: 0,
                children: vec![vec![0, 1, 2]],
            }],
        }],
        limits,
    )
    .unwrap();
    let format = TextureFormat::Rgba8UnormSrgb;
    let variant = ASSET.variant(0);
    let mut rgba = [
        236, 39, 65, 255, 70, 215, 110, 255, 18, 81, 240, 255, 218, 186, 45, 255,
    ];
    if swap {
        for p in rgba.as_chunks_mut::<4>().0 {
            p.swap(0, 2);
        }
    }
    let mip = [132, 125, 128, 255];
    let blob = ktx2::write(format, 2, 2, &[&rgba, &mip], limits.manifest.ktx2).unwrap();
    let pages = ktx2::File::parse(&blob, limits.manifest.ktx2)
        .unwrap()
        .pack_pages(variant)
        .unwrap();
    let manifest = AssetManifest {
        key: ASSET,
        geometry: Some(compiled.reference()),
        materials: vec![Material {
            source_index: Some(0),
            factors: fine.materials[0].clone(),
            bindings: MaterialBindings {
                base_color: Some(TextureBinding {
                    texture: 0,
                    tex_coord: 0,
                    sampler: Sampler::default(),
                }),
                ..MaterialBindings::default()
            },
        }],
        textures: vec![CookedTexture {
            name: Some("R9 Metal base color".into()),
            role: TextureRole::BaseColor,
            transfer: Transfer::Srgb,
            source_precision: SourcePrecision::Unorm(8),
            source_dimensions: [2; 2],
            target_dimensions: [2; 2],
            has_alpha: false,
            alpha_cutoff: None,
            exact_height: false,
            signed_hdr: false,
            environment_sh: None,
            preferred: Vec::new(),
            fallback: TextureVariant {
                key: variant,
                encoding: TextureEncoding::native(format, Decode::Direct, Sampling::Filtering),
                blob_len: blob.len() as u64,
                base_dimensions: [2; 2],
                tail_base: 0,
            },
        }],
    };
    let mut writer = PackWriter::new(PackLimits::default());
    let manifest_page = manifest.encode_page(limits.manifest).unwrap();
    manifest_page.push_to(&mut writer).unwrap();
    compiled.append_to(&mut writer).unwrap();
    writer.push_blob(&blob, &pages).unwrap();
    let path = std::env::temp_dir().join(format!(
        "w3d-ios-clusters-{}-{}.pack",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    writer.finish(&path).unwrap();
    let bytes: Arc<[u8]> = std::fs::read(&path).unwrap().into();
    std::fs::remove_file(path).unwrap();
    let pack = Pack::open(
        Arc::new(MemorySource::new(FIRST, bytes.clone())),
        PackLimits::default(),
    )
    .unwrap();
    let last = pack
        .entries()
        .iter()
        .filter(|entry| entry.key.kind == GEOMETRY_KIND)
        .max_by_key(|entry| entry.key.part)
        .unwrap();
    assert!(last.key.part >= 3);
    (bytes, (last.offset, last.stored))
}
