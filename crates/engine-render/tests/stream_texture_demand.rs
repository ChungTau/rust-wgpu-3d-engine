//! CPU-side evidence for native scene fixtures and observed positional reads.

#[path = "stream_texture_demand/directory.rs"]
mod directory;
#[path = "../examples/cooked_streaming/fixture.rs"]
mod fixture;
#[path = "../examples/cooked_streaming/trace.rs"]
mod trace;

use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use engine_core::{AlphaMode, StandardVertex};
use engine_render::streaming::codec::TextureFormat;
use engine_render::streaming::ktx2::{self, PackedTexture};
use engine_render::streaming::manifest::{AssetManifest, Limits, TextureRole, WrapMode};
use engine_render::streaming::{
    FileSource, MemorySource, Pack, PackError, PackLimits, Source, SourceId,
};
use fixture::{ASSET, SOURCE};
use trace::{ObservedSource, Read, ReadLog};

struct FixtureFile(PathBuf);

impl FixtureFile {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!(
            "w3d-r7-fixture-{}-{}.pack",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fixture::write_pack(&path).unwrap();
        Self(path)
    }
}

impl Drop for FixtureFile {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).unwrap();
    }
}

fn observed_pack(source: impl Source) -> (Pack, ReadLog) {
    let (source, log) = ObservedSource::new(source);
    let pack = Pack::open(Arc::new(source), PackLimits::default()).unwrap();
    (pack, log)
}

fn success(offset: u64, bytes: u64) -> Read {
    Read {
        source: SOURCE,
        range: offset..offset + bytes,
        result: Ok(()),
    }
}

#[test]
fn fixture_has_all_pbr_bindings_and_reuses_one_mesh_across_three_placements() {
    let file = FixtureFile::new();
    let (pack, log) = observed_pack(FileSource::open(SOURCE, &file.0).unwrap());
    let limits = Limits::default();
    let manifest = AssetManifest::read(&pack, ASSET, limits).unwrap();
    assert_eq!(manifest.key, ASSET);
    assert_eq!(manifest.materials.len(), 2);
    assert_eq!(
        manifest
            .textures
            .iter()
            .map(|texture| texture.role)
            .collect::<Vec<_>>(),
        [
            TextureRole::BaseColor,
            TextureRole::Orm,
            TextureRole::Normal,
            TextureRole::Emissive,
            TextureRole::BaseColor
        ]
    );

    for (index, material) in manifest.materials.iter().enumerate() {
        let bindings = material.bindings;
        let [base, mr, normal, ao, emissive] = [
            bindings.base_color,
            bindings.metallic_roughness,
            bindings.normal,
            bindings.occlusion,
            bindings.emissive,
        ]
        .map(Option::unwrap);
        assert_eq!(
            [
                base.texture,
                mr.texture,
                normal.texture,
                ao.texture,
                emissive.texture
            ],
            [4 * index as u32, 1, 2, 1, 3]
        );
        for binding in [base, mr, normal, ao, emissive] {
            assert_eq!(binding.tex_coord, 0);
            assert_eq!(binding.sampler.wrap_t, WrapMode::ClampToEdge);
        }
        assert_eq!(mr.sampler.wrap_s, WrapMode::Repeat);
        assert_eq!(ao.sampler.wrap_s, WrapMode::MirroredRepeat);
        assert_eq!(material.factors.occlusion_strength, 0.75);
    }
    assert_eq!(manifest.materials[0].factors.alpha_mode, AlphaMode::Opaque);
    assert_eq!(
        manifest.materials[1].factors.alpha_mode,
        AlphaMode::Mask(0.4)
    );
    assert_eq!(manifest.materials[1].factors.base_color.a, 0.8);
    assert!(manifest.textures[4].has_alpha);
    assert_eq!(manifest.textures[4].alpha_cutoff, Some(0.4));

    let geometry_ref = manifest.geometry.unwrap();
    let geometry = geometry_ref.read(&pack, ASSET, limits).unwrap();
    assert_eq!(geometry.meshes().len(), 1);
    let model = geometry.to_model(&manifest, limits).unwrap();
    assert_eq!(model.primitives.len(), 3);
    assert!(model.images.is_empty());
    assert_eq!(
        model
            .primitives
            .iter()
            .map(|p| p.material)
            .collect::<Vec<_>>(),
        [Some(0), Some(1), Some(0)]
    );
    for pair in model.primitives.windows(2) {
        assert!(Arc::ptr_eq(&pair[0].mesh, &pair[1].mesh));
        assert_ne!(pair[0].transform, pair[1].transform);
    }
    let vertices: Vec<StandardVertex> = model.primitives[0]
        .mesh
        .vertex_data
        .as_chunks::<{ std::mem::size_of::<StandardVertex>() }>()
        .0
        .iter()
        .map(|bytes| bytemuck::pod_read_unaligned(bytes))
        .collect();
    assert_eq!(vertices.len(), 4);
    assert_eq!(vertices[0].uv, [-0.25, 1.25]);
    assert_eq!(vertices[2].uv, [1.75, 0.25]);
    assert_eq!(vertices[0].color, [1.0; 4]);
    assert_eq!(vertices[2].color, [0.45, 0.8, 0.25, 0.25]);

    let manifest_entry = pack.entry(ASSET.manifest_key()).unwrap();
    let geometry_entry = pack.entry(geometry_ref.page_key(ASSET)).unwrap();
    assert_eq!(pack.entries().len(), 182);
    assert_eq!(
        log.snapshot(),
        [
            success(0, 64),
            success(64, 182 * 80),
            success(manifest_entry.offset, manifest_entry.stored),
            success(geometry_entry.offset, geometry_entry.stored),
        ]
    );
}

#[test]
fn each_native_or_raw_variant_is_seekable_and_reads_only_its_requested_mips() {
    let fixture_file = FixtureFile::new();
    let bytes: Arc<[u8]> = std::fs::read(&fixture_file.0).unwrap().into();
    let (pack, log) = observed_pack(MemorySource::new(SOURCE, bytes.clone()));
    let manifest = AssetManifest::read(&pack, ASSET, Limits::default()).unwrap();
    let expected_formats = [
        [166, 146, 148, 43],
        [161, 145, 147, 37],
        [157, 141, 155, 37],
        [166, 146, 148, 43],
        [158, 146, 152, 43],
    ];
    let expected_tail_bytes = [
        [2_240, 4_976, 2_488, 19_136],
        [3_120, 4_976, 2_488, 19_136],
        [4_976, 4_976, 4_976, 19_136],
        [2_240, 4_976, 2_488, 19_136],
        [4_976, 4_976, 4_976, 19_136],
    ];
    let mut next_read = log.snapshot().len();
    for (index, texture) in manifest.textures.iter().enumerate() {
        for (choice, variant) in texture.candidates().enumerate() {
            assert_eq!(variant.key.variant, (index * 4 + choice + 1) as u32);
            assert_eq!(variant.encoding.payload, expected_formats[index][choice]);
            assert_eq!(variant.base_dimensions, [240; 2]);
            assert_eq!(variant.tail_base, 2);
            let limits = ktx2::Limits::default();
            variant
                .preflight(limits, |key| pack.entry(key).copied())
                .unwrap();
            assert_eq!(log.snapshot().len(), next_read);
            let packed = PackedTexture::open(
                &pack,
                variant.key,
                variant.encoding,
                variant.blob_len,
                limits,
            )
            .unwrap();
            variant.check_packed(&packed).unwrap();
            let prefix = pack.entry(variant.key.prefix_key()).unwrap();
            let metadata = packed.metadata();
            assert_eq!(metadata.levels().len(), 8);
            let mut expected_reads = vec![success(prefix.offset, prefix.stored)];
            let mut tail_bytes = 0;
            // Request only the tail, in coarsest-first order, from the same source.
            for level in (2..8).rev() {
                let entry = packed.mip_entry(level).unwrap();
                assert_eq!(entry.key, variant.key.mip_key(level as u32));
                let side = 240 >> level;
                let layout = metadata.levels()[level].layout;
                assert_eq!((layout.width, layout.height), (side, side));
                let mut page = vec![0; entry.stored as usize];
                pack.read_into(entry.key, &mut page).unwrap();
                assert_eq!(
                    page.as_slice(),
                    &bytes[entry.offset as usize..(entry.offset + entry.stored) as usize]
                );
                expected_reads.push(success(entry.offset, entry.stored));
                tail_bytes += entry.stored;
            }
            assert_eq!(
                tail_bytes, expected_tail_bytes[index][choice],
                "texture {index}, choice {choice}"
            );
            assert_eq!(log.snapshot()[next_read..], expected_reads);
            next_read += expected_reads.len();
        }
    }
}

struct ShortMip {
    memory: MemorySource,
    offset: u64,
}

impl Source for ShortMip {
    fn id(&self) -> SourceId {
        self.memory.id()
    }
    fn len(&self) -> u64 {
        self.memory.len()
    }
    fn external_bytes(&self) -> u64 {
        self.memory.external_bytes()
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        if offset == self.offset {
            let (head, _) = dst.split_at_mut(dst.len() - 1);
            self.memory.read_exact_at(offset, head)?;
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        self.memory.read_exact_at(offset, dst)
    }
}

#[test]
fn short_and_damaged_mips_do_not_prevent_reading_an_adjacent_healthy_page() {
    let file = FixtureFile::new();
    let mut bytes = std::fs::read(&file.0).unwrap();
    let (original, _) = observed_pack(MemorySource::new(SOURCE, bytes.clone().into()));
    let mip = ASSET.variant(1).mip_key(2);
    let adjacent = ASSET.variant(1).mip_key(3);
    let damaged = *original.entry(mip).unwrap();
    let healthy = *original.entry(adjacent).unwrap();
    let (pack, log) = observed_pack(ShortMip {
        memory: MemorySource::new(SOURCE, bytes.clone().into()),
        offset: damaged.offset,
    });
    let mut dst = vec![0; damaged.stored as usize];
    assert!(
        matches!(pack.read_into(mip, &mut dst), Err(PackError::ShortRead(error)) if error.kind() == io::ErrorKind::UnexpectedEof)
    );
    pack.read_into(adjacent, &mut vec![0; healthy.stored as usize])
        .unwrap();
    assert_eq!(
        log.snapshot()[2..],
        [
            Read {
                result: Err(io::ErrorKind::UnexpectedEof),
                ..success(damaged.offset, damaged.stored)
            },
            success(healthy.offset, healthy.stored),
        ]
    );

    bytes[damaged.offset as usize] ^= 0x80;
    let (pack, log) = observed_pack(MemorySource::new(SOURCE, bytes.into()));
    assert!(
        matches!(pack.read_into(mip, &mut dst), Err(PackError::PayloadChecksum(key)) if key == mip)
    );
    pack.read_into(adjacent, &mut vec![0; healthy.stored as usize])
        .unwrap();
    assert_eq!(
        log.snapshot()[2..],
        [
            success(damaged.offset, damaged.stored),
            success(healthy.offset, healthy.stored),
        ]
    );
}

#[test]
fn tight_blocks_cover_minimum_odd_and_four_k_texture_boundaries() {
    for (width, height, block, native_base, format) in [
        (1, 1, 1, true, TextureFormat::R8Unorm),
        (1, 257, 4, false, TextureFormat::Bc4RUnorm),
        (5, 3, 4, false, TextureFormat::Bc4RUnorm),
        (25, 15, 5, true, TextureFormat::Astc5x5Unorm),
        (30, 18, 6, true, TextureFormat::Astc6x6Unorm),
        (1001, 513, 4, false, TextureFormat::Bc4RUnorm),
        (1024, 1024, 8, true, TextureFormat::Astc8x8Unorm),
        (4096, 4096, 8, true, TextureFormat::Astc8x8Unorm),
    ] {
        let levels = u32::max(width, height).ilog2() + 1;
        let template: &[u8] = match format {
            TextureFormat::R8Unorm => &[0x10],
            TextureFormat::Bc4RUnorm => &[0x10, 0, 0, 0, 0, 0, 0, 0],
            _ => &[
                0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x10, 0x10, 0x20, 0x20, 0x30, 0x30,
                0xff, 0xff,
            ],
        };
        let mips: Vec<_> = (0..levels)
            .map(|level| {
                let w = (width >> level).max(1);
                let h = (height >> level).max(1);
                let columns = w.div_ceil(block);
                let rows = h.div_ceil(block);
                template.repeat((columns * rows) as usize)
            })
            .collect();
        let data: Vec<_> = mips.iter().map(Vec::as_slice).collect();
        let limits = ktx2::Limits::default();
        let blob = ktx2::write(format, width, height, &data, limits).unwrap();
        assert!(blob.len() < 6 * 1024 * 1024);
        let parsed = ktx2::File::parse(&blob, limits).unwrap();
        assert_eq!(parsed.metadata().can_be_gpu_base(0), native_base);
        assert_eq!(parsed.metadata().levels().len(), levels as usize);
        for (level, mip) in parsed.metadata().levels().iter().enumerate() {
            let w = (width >> level).max(1);
            let h = (height >> level).max(1);
            let physical_w = w.next_multiple_of(block);
            let physical_h = h.next_multiple_of(block);
            assert_eq!((mip.layout.width, mip.layout.height), (w, h));
            assert_eq!(
                (mip.layout.copy_width, mip.layout.copy_height),
                (physical_w, physical_h)
            );
            assert_eq!(
                mip.layout.bytes_per_row,
                physical_w / block * template.len() as u32
            );
            assert_eq!(parsed.level_bytes(level).unwrap(), data[level]);
            assert_eq!(
                parsed.metadata().can_be_gpu_base(level),
                w == physical_w && h == physical_h
            );
        }
    }
}
