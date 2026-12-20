//! Cooked asset wire, admission, native capability fallback and Kind 5 geometry.

use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use engine_core::math::{Mat4, Vec3};
use engine_core::{
    AlphaMode, Color, ImageData, Indices, MaterialDesc, MeshData, ModelData, ModelPrimitive,
    VertexAttribute, VertexFormat, VertexSemantic, primitives,
};
use engine_render::streaming::codec::{
    Decode, EncodingError, Sampling, TextureEncoding, TextureFormat,
};
use engine_render::streaming::ktx2::{self, PackedTexture};
use engine_render::streaming::manifest::{
    AssetKey, AssetManifest, CookedTexture, Error, Geometry, GeometryRef, GpuCaps, Limits,
    MagFilter, Material, MaterialBindings, MinFilter, Sampler, SourcePrecision, TextureBinding,
    TextureRole, TextureVariant, Transfer, VariantError, WrapMode,
};
use engine_render::streaming::{
    Budget, Consumer, Cost, Event, Key, Pack, PackLimits, PackWriter, PageLease, PageSpec,
    Priority, ResourceKey, Source, SourceId, StreamHub, StreamLimits, TargetStamp,
};

const ASSET: AssetKey = AssetKey {
    asset: 17,
    revision: 43,
};
const SOURCE: SourceId = SourceId {
    namespace: 79,
    version: 2,
};

fn variant(id: u32, format: TextureFormat, decode: Decode, sampling: Sampling) -> TextureVariant {
    TextureVariant {
        key: ASSET.variant(id),
        encoding: TextureEncoding::native(format, decode, sampling),
        blob_len: 512,
        base_dimensions: [24, 12],
        tail_base: 1,
    }
}

fn color(id: u32, role: TextureRole) -> CookedTexture {
    CookedTexture {
        name: None,
        role,
        transfer: Transfer::Srgb,
        source_precision: SourcePrecision::Unorm(8),
        source_dimensions: [25, 13],
        target_dimensions: [25, 13],
        has_alpha: true,
        alpha_cutoff: None,
        exact_height: false,
        signed_hdr: false,
        environment_sh: None,
        preferred: Vec::new(),
        fallback: variant(
            id,
            TextureFormat::Rgba8UnormSrgb,
            Decode::Direct,
            Sampling::Filtering,
        ),
    }
}

fn standalone(texture: CookedTexture) -> AssetManifest {
    AssetManifest {
        key: ASSET,
        geometry: None,
        materials: Vec::new(),
        textures: vec![texture],
    }
}

#[test]
fn independent_v1_fixture_and_bounded_manifest_decoding() {
    // V1 wire bytes independent of the encoder: fixed header, one logical color,
    // one opaque-free raw variant and no geometry or material table.
    let mut texture = color(7, TextureRole::BaseColor);
    texture.fallback.tail_base = 0;
    let manifest = standalone(texture);
    let fixture = [
        b'W', b'3', b'D', b'M', b'A', b'N', b'0', b'1', 1, 0, 0, 0, 17, 0, 0, 0, 0, 0, 0, 0, 43, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 255, 255, 255, 255, 0, 1, 0, 8, 25, 0, 0, 0,
        13, 0, 0, 0, 25, 0, 0, 0, 13, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 1, 0, 1, 0,
        43, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 24, 0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0,
    ];
    let limits = Limits::default();
    assert_eq!(manifest.encode(limits).unwrap(), fixture);
    assert_eq!(AssetManifest::decode(&fixture, limits).unwrap(), manifest);
    for len in 0..fixture.len() {
        assert!(
            AssetManifest::decode(&fixture[..len], limits).is_err(),
            "length {len}"
        );
    }
    let mut trailing = fixture.to_vec();
    trailing.push(0);
    assert!(matches!(
        AssetManifest::decode(&trailing, limits),
        Err(Error::Invalid("trailing page bytes"))
    ));
    let mut input = fixture;
    input[33..37].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        AssetManifest::decode(&input, limits),
        Err(Error::Limit("logical textures"))
    ));
    assert!(matches!(
        AssetManifest::decode(
            &input,
            Limits {
                max_textures: u32::MAX,
                ..limits
            }
        ),
        Err(Error::Invalid("record count exceeds page bytes"))
    ));
    let mut input = fixture;
    input[66..70].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        AssetManifest::decode(&input, limits),
        Err(Error::Limit("texture variants"))
    ));
    let mut input = fixture;
    input[37..41].copy_from_slice(&(limits.max_label_bytes + 1).to_le_bytes());
    assert!(matches!(
        AssetManifest::decode(&input, limits),
        Err(Error::Limit("label bytes"))
    ));
    for (source, target) in [(45, 53), (49, 57)] {
        let mut input = fixture;
        input[source..source + 4].copy_from_slice(&1u32.to_le_bytes());
        input[target..target + 4].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            AssetManifest::decode(&input, limits),
            Err(Error::Variant(
                _,
                VariantError::Invalid("base exceeds logical target")
            ))
        ));
    }
    let mut input = fixture;
    input[8] = 2;
    assert!(matches!(
        AssetManifest::decode(&input, limits),
        Err(Error::Version(2))
    ));
}

#[test]
fn logical_and_native_extents_are_checked_per_axis() {
    let limits = Limits::default();
    let texture = color(0, TextureRole::BaseColor);
    let features = wgpu::Features::TEXTURE_COMPRESSION_ASTC;
    let caps = GpuCaps {
        adapter_features: features,
        device_features: features,
        max_texture_dimension_2d: 16_384,
    };
    let format_features = |format: wgpu::TextureFormat| format.guaranteed_format_features(features);
    let mut manifest = standalone(texture.clone());
    // A 24×12 native base for a 25×13 target remains valid, as in the V1 fixture.
    manifest.validate(limits).unwrap();
    for axis in 0..2 {
        let mut invalid = texture.clone();
        // The base still fits the original source on both axes.
        invalid.target_dimensions[axis] += 1;
        assert!(matches!(
            invalid.native_candidate(&invalid.fallback, caps, format_features),
            Err(VariantError::Invalid("source or target image dimensions"))
        ));
        assert!(standalone(invalid).encode(limits).is_err());

        manifest.textures[0].target_dimensions[axis] = texture.fallback.base_dimensions[axis] - 1;
        assert!(matches!(
            manifest.preflight(limits, |_| panic!(
                "invalid metadata must fail before directory lookup"
            )),
            Err(Error::Variant(
                _,
                VariantError::Invalid("base exceeds logical target")
            ))
        ));
        manifest.textures[0].target_dimensions = texture.target_dimensions;
    }

    let mut texture = texture;
    let mut preferred = variant(
        1,
        TextureFormat::Astc6x6UnormSrgb,
        Decode::Direct,
        Sampling::Filtering,
    );
    preferred.base_dimensions = [36, 12];
    texture.preferred.push(preferred);
    assert!(matches!(
        standalone(texture.clone()).encode(limits),
        Err(Error::Variant(key, VariantError::Invalid("base exceeds logical target"))) if key == preferred.key
    ));
    let mut rejected = Vec::new();
    let selected = texture
        .select_native(caps, format_features, |variant, _| {
            rejected.push(variant.key)
        })
        .unwrap();
    assert_eq!(selected.variant.key, texture.fallback.key);
    assert_eq!(rejected, [preferred.key]);

    texture.preferred[0].encoding.codec = 87;
    let opaque = standalone(texture);
    assert_eq!(
        AssetManifest::decode(&opaque.encode(limits).unwrap(), limits).unwrap(),
        opaque
    );
}

#[test]
fn unknown_codec_survives_and_device_caps_select_native_or_raw() {
    let mut texture = color(0, TextureRole::BaseColor);
    let mut neural = texture.fallback;
    neural.key = ASSET.variant(1);
    neural.encoding.codec = 90;
    neural.encoding.payload = 903;
    neural.encoding.decode = 740;
    neural.encoding.sampling = 410;
    texture.preferred.push(neural);
    texture.preferred.push(variant(
        2,
        TextureFormat::Astc6x6UnormSrgb,
        Decode::Direct,
        Sampling::Filtering,
    ));
    let manifest = standalone(texture);
    let limits = Limits::default();
    let bytes = manifest.encode(limits).unwrap();
    let decoded = AssetManifest::decode(&bytes, limits).unwrap();
    assert_eq!(decoded, manifest);
    let texture = &decoded.textures[0];
    let astc = wgpu::Features::TEXTURE_COMPRESSION_ASTC;
    for (device_features, id) in [(astc, 2), (wgpu::Features::empty(), 0)] {
        let caps = GpuCaps {
            adapter_features: astc,
            device_features,
            max_texture_dimension_2d: 16_384,
        };
        let mut rejected = Vec::new();
        let selected = texture
            .select_native(
                caps,
                |format| format.guaranteed_format_features(device_features),
                |variant, reason| rejected.push((variant.key.variant, reason)),
            )
            .unwrap();
        assert_eq!(selected.variant.key, ASSET.variant(id));
        assert!(matches!(
            rejected.first(),
            Some((1, VariantError::Encoding(EncodingError::Codec(90))))
        ));
        assert_eq!(rejected.len(), if id == 0 { 2 } else { 1 });
    }
    let mut invalid = decoded;
    invalid.textures[0].fallback.encoding.codec = 90;
    assert!(matches!(
        invalid.validate(limits),
        Err(Error::Variant(
            _,
            VariantError::Encoding(EncodingError::Codec(90))
        ))
    ));
}

#[test]
fn texture_semantics_reject_incompatible_transfer_decode_tail_and_precision() {
    let limits = Limits::default();
    let mut icon = color(0, TextureRole::BaseColor);
    icon.preferred.push(variant(
        1,
        TextureFormat::Etc2Rgb8UnormSrgb,
        Decode::Direct,
        Sampling::Filtering,
    ));
    assert!(matches!(
        standalone(icon.clone()).validate(limits),
        Err(Error::Variant(
            _,
            VariantError::Invalid("role, channels or decode")
        ))
    ));
    icon.preferred.clear();
    icon.fallback.encoding.payload = TextureFormat::Rgba8Unorm.vk_format();
    assert!(matches!(
        standalone(icon.clone()).validate(limits),
        Err(Error::Variant(_, VariantError::Invalid("transfer")))
    ));
    let mut base = color(0, TextureRole::BaseColor);
    let mut unaligned = variant(
        1,
        TextureFormat::Astc6x6UnormSrgb,
        Decode::Direct,
        Sampling::Filtering,
    );
    unaligned.tail_base = 2;
    base.preferred.push(unaligned);
    assert!(matches!(
        standalone(base).validate(limits),
        Err(Error::Variant(
            _,
            VariantError::Invalid("unaligned physical mip base")
        ))
    ));

    let mut height = CookedTexture {
        role: TextureRole::Displacement,
        transfer: Transfer::Linear,
        has_alpha: false,
        source_precision: SourcePrecision::Unorm(16),
        source_dimensions: [24, 12],
        target_dimensions: [24, 12],
        exact_height: true,
        fallback: variant(
            0,
            TextureFormat::Rg8Unorm,
            Decode::HeightU16Rg8,
            Sampling::TexelLoad,
        ),
        ..color(0, TextureRole::BaseColor)
    };
    let manifest = standalone(height.clone());
    assert_eq!(
        AssetManifest::decode(&manifest.encode(limits).unwrap(), limits).unwrap(),
        manifest
    );
    for (target, base) in [([23, 12], [24, 12]), ([24, 12], [23, 12])] {
        let mut invalid = height.clone();
        invalid.target_dimensions = target;
        invalid.fallback.base_dimensions = base;
        let caps = GpuCaps {
            adapter_features: wgpu::Features::empty(),
            device_features: wgpu::Features::empty(),
            max_texture_dimension_2d: 16_384,
        };
        assert!(matches!(
            invalid.native_candidate(&invalid.fallback, caps, |format| {
                format.guaranteed_format_features(wgpu::Features::empty())
            }),
            Err(VariantError::Invalid(
                "exact height precision or dimensions"
            ))
        ));
    }
    height.fallback.encoding.sampling = Sampling::Filtering as u16;
    assert!(matches!(
        standalone(height).validate(limits),
        Err(Error::Variant(
            _,
            VariantError::Encoding(EncodingError::Contract)
        ))
    ));

    let mut hdr = CookedTexture {
        role: TextureRole::EnvironmentHdr,
        transfer: Transfer::Linear,
        has_alpha: false,
        source_precision: SourcePrecision::Float(32),
        signed_hdr: true,
        environment_sh: Some([[-0.1, 3.0, 10.0]; 9]),
        fallback: variant(
            0,
            TextureFormat::Rgba32Float,
            Decode::Direct,
            Sampling::TexelLoad,
        ),
        preferred: vec![TextureVariant {
            tail_base: 0,
            ..variant(
                1,
                TextureFormat::Bc6hRgbFloat,
                Decode::Direct,
                Sampling::Filtering,
            )
        }],
        ..color(0, TextureRole::BaseColor)
    };
    let manifest = standalone(hdr.clone());
    assert_eq!(
        AssetManifest::decode(&manifest.encode(limits).unwrap(), limits).unwrap(),
        manifest
    );
    hdr.preferred[0].encoding.payload = TextureFormat::Bc6hRgbUfloat.vk_format();
    assert!(standalone(hdr).validate(limits).is_err());
}

#[test]
fn material_uv_role_and_identity_references_are_checked() {
    let limits = Limits::default();
    let scene = scene_model();
    let geometry = Geometry::from_model(&scene, limits).unwrap();
    let (reference, _) = geometry.encode_page(ASSET, limits).unwrap();
    let mut manifest = scene_manifest(&scene, reference);
    manifest.validate(limits).unwrap();

    let mut invalid = manifest.clone();
    invalid.materials[0]
        .bindings
        .normal
        .as_mut()
        .unwrap()
        .texture = 99;
    assert!(matches!(
        invalid.validate(limits),
        Err(Error::Invalid("material texture reference"))
    ));
    let mut invalid = manifest.clone();
    invalid.materials[0]
        .bindings
        .occlusion
        .as_mut()
        .unwrap()
        .texture = 2;
    assert!(matches!(
        invalid.validate(limits),
        Err(Error::Invalid("material texture role or coordinate set"))
    ));
    let mut invalid = manifest.clone();
    invalid.materials[0]
        .bindings
        .base_color
        .as_mut()
        .unwrap()
        .tex_coord = 1;
    assert!(invalid.validate(limits).is_err());
    let mut invalid = manifest.clone();
    invalid.textures[3].fallback.key = invalid.textures[2].fallback.key;
    assert!(matches!(
        invalid.validate(limits),
        Err(Error::Invalid("duplicate or foreign texture variant key"))
    ));
    let mut invalid = manifest.clone();
    invalid.textures[0].fallback.key.revision += 1;
    assert!(matches!(
        invalid.validate(limits),
        Err(Error::Invalid("duplicate or foreign texture variant key"))
    ));
    let mut invalid = manifest.clone();
    invalid.materials[0].factors.occlusion_texture = Some(0);
    assert!(matches!(
        invalid.validate(limits),
        Err(Error::Invalid("material image index in factors"))
    ));
    manifest.textures[0].fallback.encoding.sampling = Sampling::NonFiltering as u16;
    assert!(matches!(
        manifest.validate(limits),
        Err(Error::Invalid(
            "material filtering conflicts with texture sampling"
        ))
    ));
}

#[test]
fn geometry_and_material_tables_round_trip_through_independent_pack_pages() {
    let limits = Limits::default();
    let source = scene_model();
    let geometry = Geometry::from_model(&source, limits).unwrap();
    assert_eq!(geometry.meshes().len(), 1);
    assert!(Arc::ptr_eq(
        &source.primitives[0].mesh,
        &geometry.meshes()[0]
    ));
    let (reference, geometry_page) = geometry.encode_page(ASSET, limits).unwrap();
    let manifest = scene_manifest(&source, reference);
    let manifest_page = manifest.encode_page(limits).unwrap();
    let file = TempFile::new();
    let mut writer = PackWriter::new(PackLimits::default());
    manifest_page.push_to(&mut writer).unwrap();
    geometry_page.push_to(&mut writer).unwrap();
    writer.finish(&file.0).unwrap();
    let source_bytes = Arc::new(Probe::new(fs::read(&file.0).unwrap()));
    let pack = Pack::open(source_bytes.clone(), PackLimits::default()).unwrap();
    assert_eq!(source_bytes.reads.lock().unwrap().len(), 2);

    let decoded = AssetManifest::read(&pack, ASSET, limits).unwrap();
    assert_eq!(decoded, manifest);
    assert!(matches!(
        decoded.preflight(limits, |key| pack.entry(key).copied()),
        Err(Error::Variant(..))
    ));
    assert_eq!(source_bytes.reads.lock().unwrap().len(), 3);
    let unpacked = reference.read(&pack, ASSET, limits).unwrap();
    assert_eq!(source_bytes.reads.lock().unwrap().len(), 4);
    assert_eq!(
        unpacked.encode(ASSET, 0, limits).unwrap(),
        geometry_page.bytes()
    );
    let model = unpacked.to_model(&decoded, limits).unwrap();
    assert!(model.images.is_empty());
    assert!(Arc::ptr_eq(
        &model.primitives[0].mesh,
        &model.primitives[1].mesh
    ));
    assert!(!Arc::ptr_eq(
        &source.primitives[0].mesh,
        &model.primitives[0].mesh
    ));
    assert_eq!(model.primitives, source.primitives);
    assert_eq!(model.materials, source.materials);
    assert!(model.validate().is_ok());
    assert!(
        reference
            .read(
                &pack,
                AssetKey {
                    revision: ASSET.revision + 1,
                    ..ASSET
                },
                limits
            )
            .is_err()
    );
    assert!(
        unpacked
            .to_model(
                &AssetManifest {
                    key: AssetKey {
                        revision: ASSET.revision + 1,
                        ..ASSET
                    },
                    textures: Vec::new(),
                    materials: Vec::new(),
                    ..decoded.clone()
                },
                limits
            )
            .is_err()
    );
}

#[test]
fn corrupted_geometry_dimensions_indices_placements_and_references_are_bounded() {
    let limits = Limits::default();
    let source = scene_model();
    let geometry = Geometry::from_model(&source, limits).unwrap();
    let (reference, page) = geometry.encode_page(ASSET, limits).unwrap();
    let fixture = page.bytes();
    let mut bad = fixture.to_vec();
    bad[32..36].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        Geometry::decode(&bad, ASSET, 0, limits),
        Err(Error::Limit("geometry meshes"))
    ));
    let mut bad = fixture.to_vec();
    bad[43..47].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(Geometry::decode(&bad, ASSET, 0, limits).is_err());
    assert!(Geometry::decode(fixture, ASSET, 1, limits).is_err());
    assert!(
        Geometry::decode(
            fixture,
            ASSET,
            0,
            Limits {
                max_geometry_bytes: reference.bytes - 1,
                ..limits
            }
        )
        .is_err()
    );
    let vertex_end = 51 + source.primitives[0].mesh.vertex_data.len();
    let primitive_offset = vertex_end
        + source.primitives[0]
            .mesh
            .indices
            .as_ref()
            .unwrap()
            .as_bytes()
            .len();
    let mut bad = fixture.to_vec();
    bad[vertex_end..vertex_end + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        Geometry::decode(&bad, ASSET, 0, limits),
        Err(Error::Mesh(_))
    ));
    let mut bad = fixture.to_vec();
    bad[primitive_offset..primitive_offset + 4].copy_from_slice(&1u32.to_le_bytes());
    assert!(matches!(
        Geometry::decode(&bad, ASSET, 0, limits),
        Err(Error::Invalid("primitive mesh reference"))
    ));
    let mut bad = fixture.to_vec();
    bad[primitive_offset + 9..primitive_offset + 13].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(matches!(
        Geometry::decode(&bad, ASSET, 0, limits),
        Err(Error::Invalid("primitive affine transform"))
    ));
    let mut bad = fixture.to_vec();
    bad[primitive_offset + 5..primitive_offset + 9].copy_from_slice(&99u32.to_le_bytes());
    let geometry = Geometry::decode(&bad, ASSET, 0, limits).unwrap();
    assert!(matches!(
        geometry.to_model(&scene_manifest(&source, reference), limits),
        Err(Error::Invalid("primitive material reference"))
    ));
}

#[test]
fn preflight_checks_variant_directory_without_payload_and_t2_binds_exact_identity() {
    let limits = Limits::default();
    let mut texture = color(0, TextureRole::BaseColor);
    let mut astc = variant(
        1,
        TextureFormat::Astc6x6UnormSrgb,
        Decode::Direct,
        Sampling::Filtering,
    );
    let raw_bytes = complete_ktx(&mut texture.fallback);
    let astc_bytes = complete_ktx(&mut astc);
    let mut future = astc;
    future.key = ASSET.variant(2);
    future.encoding.version = 99;
    texture.preferred.extend([future, astc]);
    let manifest = standalone(texture);
    let page = manifest.encode_page(limits).unwrap();
    let raw = manifest.textures[0].fallback;
    let raw_pages = ktx2::File::parse(&raw_bytes, limits.ktx2)
        .unwrap()
        .pack_pages(raw.key)
        .unwrap();
    let astc_pages = ktx2::File::parse(&astc_bytes, limits.ktx2)
        .unwrap()
        .pack_pages(astc.key)
        .unwrap();
    let path = TempFile::new();
    let mut writer = PackWriter::new(PackLimits::default());
    page.push_to(&mut writer).unwrap();
    writer.push_blob(&raw_bytes, &raw_pages).unwrap();
    writer.push_blob(&astc_bytes, &astc_pages).unwrap();
    writer.finish(&path.0).unwrap();
    let source = Arc::new(Probe::new(fs::read(&path.0).unwrap()));
    let pack = Pack::open(source.clone(), PackLimits::default()).unwrap();
    manifest
        .preflight(limits, |key| pack.entry(key).copied())
        .unwrap();
    assert_eq!(source.reads.lock().unwrap().len(), 2);
    let parent = pack.parent(astc.key.mip_key(0)).unwrap();
    assert_eq!(pack.entries()[parent as usize].key, astc.key.mip_key(1));
    let failed = astc.preflight(limits.ktx2, |key| {
        let mut entry = *pack.entry(key)?;
        if key == astc.key.mip_key(1) {
            entry.offset = u64::MAX;
        }
        Some(entry)
    });
    assert!(matches!(failed, Err(VariantError::Directory(key)) if key == astc.key.mip_key(1)));
    let failed = astc.preflight(limits.ktx2, |key| {
        if key == astc.key.mip_key(1) {
            return pack.entry(raw.key.mip_key(1)).copied();
        }
        pack.entry(key).copied()
    });
    assert!(failed.is_err());
    assert!(
        TextureVariant {
            blob_len: astc.blob_len + 1,
            ..astc
        }
        .preflight(limits.ktx2, |key| pack.entry(key).copied())
        .is_err()
    );
    let packed =
        PackedTexture::open(&pack, astc.key, astc.encoding, astc.blob_len, limits.ktx2).unwrap();
    astc.check_packed(&packed).unwrap();
    assert_eq!(source.reads.lock().unwrap().len(), 3);
    assert!(
        TextureVariant {
            key: ASSET.variant(90),
            ..astc
        }
        .check_packed(&packed)
        .is_err()
    );
}

#[test]
fn typed_leases_authenticate_source_page_identity_and_declared_length() {
    let limits = Limits::default();
    let source_model = scene_model();
    let (geometry, geometry_page) = Geometry::from_model(&source_model, limits)
        .unwrap()
        .encode_page(ASSET, limits)
        .unwrap();
    let manifest = scene_manifest(&source_model, geometry);
    let manifest_page = manifest.encode_page(limits).unwrap();
    let path = TempFile::new();
    let mut writer = PackWriter::new(PackLimits::default());
    manifest_page.push_to(&mut writer).unwrap();
    geometry_page.push_to(&mut writer).unwrap();
    // This page under a foreign address is authenticated by R6 but fails typed identity.
    let foreign = AssetKey {
        revision: ASSET.revision + 1,
        ..ASSET
    };
    let foreign_pages = [PageSpec {
        key: foreign.manifest_key(),
        ..*manifest_page.spec()
    }];
    writer
        .push_blob(manifest_page.bytes(), &foreign_pages)
        .unwrap();

    let inconsistent = AssetKey {
        revision: ASSET.revision + 2,
        ..ASSET
    };
    let mut metadata = standalone(color(7, TextureRole::BaseColor));
    metadata.key = inconsistent;
    metadata.textures[0].fallback.key = inconsistent.variant(7);
    let metadata = metadata.encode_page(limits).unwrap();
    let mut bytes = metadata.bytes().to_vec();
    // The physical base stays unchanged while logical source and target shrink.
    bytes[45..49].copy_from_slice(&1u32.to_le_bytes());
    bytes[53..57].copy_from_slice(&1u32.to_le_bytes());
    let inconsistent_spec = [*metadata.spec()];
    writer.push_blob(&bytes, &inconsistent_spec).unwrap();
    writer.finish(&path.0).unwrap();
    let source = Arc::new(Probe::new(fs::read(&path.0).unwrap()));
    let hub = StreamHub::new(
        Budget::new(Cost {
            cpu: 32 * 1024 * 1024,
            slots: 1_024,
            ..Cost::default()
        }),
        StreamLimits::default(),
    )
    .unwrap();
    let (sender, wake) = mpsc::channel();
    let consumer = hub
        .subscribe(Arc::new(move || {
            let _ = sender.send(());
        }))
        .unwrap();
    hub.open(source.clone(), PackLimits::default()).unwrap();
    assert!(matches!(
        receive(&consumer, &wake),
        Event::Open { result: Ok(()), .. }
    ));
    let manifest_lease = request(&consumer, &wake, ASSET.manifest_key());
    let lookup = |key| consumer.entry(key);
    let bad_extent = |result| {
        matches!(
            result,
            Err(Error::Variant(key, VariantError::Invalid("base exceeds logical target")))
                if key == inconsistent.variant(7)
        )
    };
    let invalid_lease = request(&consumer, &wake, inconsistent.manifest_key());
    assert!(bad_extent(AssetManifest::from_lease(
        SOURCE,
        inconsistent,
        limits,
        &invalid_lease,
        lookup
    )));
    let pack = Pack::open(source, PackLimits::default()).unwrap();
    assert!(bad_extent(AssetManifest::read(&pack, inconsistent, limits)));
    assert_eq!(
        AssetManifest::from_lease(SOURCE, ASSET, limits, &manifest_lease, lookup).unwrap(),
        manifest
    );
    assert!(
        AssetManifest::from_lease(
            SourceId {
                version: SOURCE.version + 1,
                ..SOURCE
            },
            ASSET,
            limits,
            &manifest_lease,
            lookup
        )
        .is_err()
    );
    assert!(
        geometry
            .from_lease(SOURCE, ASSET, limits, &manifest_lease, lookup)
            .is_err()
    );
    let geometry_lease = request(&consumer, &wake, geometry.page_key(ASSET));
    assert!(
        geometry
            .from_lease(SOURCE, ASSET, limits, &geometry_lease, lookup)
            .is_ok()
    );
    let geometry_length_lie = GeometryRef {
        bytes: geometry.bytes + 1,
        ..geometry
    };
    assert!(
        geometry_length_lie
            .from_lease(SOURCE, ASSET, limits, &geometry_lease, lookup)
            .is_err()
    );
    let foreign_lease = request(&consumer, &wake, foreign.manifest_key());
    assert!(
        matches!(AssetManifest::from_lease(SOURCE, foreign, limits, &foreign_lease, lookup), Err(Error::Directory(key)) if key == foreign.manifest_key())
    );
}

fn scene_model() -> ModelData {
    let primitive = primitives::triangle();
    let mut layout = primitive.layout.clone();
    let tangent = VertexSemantic::Tangent;
    layout.attributes.push(VertexAttribute {
        semantic: tangent,
        format: VertexFormat::Float32x4,
        offset: layout.stride,
        shader_location: tangent.standard_location().unwrap(),
    });
    layout.stride += 16;
    let mut vertices = Vec::new();
    for vertex in primitive.vertex_data.as_chunks::<48>().0 {
        vertices.extend_from_slice(vertex);
        for value in [1.0f32, 0.0, 0.0, -1.0] {
            vertices.extend_from_slice(&value.to_ne_bytes());
        }
    }
    let mesh = Arc::new(
        MeshData::new(
            layout,
            vertices,
            Some(Indices::U32(vec![0, 1, 2])),
            primitive.topology,
        )
        .unwrap(),
    );
    ModelData {
        primitives: vec![
            ModelPrimitive {
                mesh: Arc::clone(&mesh),
                material: Some(0),
                transform: Mat4::IDENTITY,
                name: Some("mask 🦋".to_owned()),
            },
            ModelPrimitive {
                mesh,
                material: Some(1),
                transform: Mat4::from_translation(Vec3::X * 3.0),
                name: None,
            },
        ],
        materials: vec![
            MaterialDesc {
                name: Some("Foliage".to_owned()),
                base_color: Color::new(0.25, 0.5, 0.75, 0.8),
                alpha_mode: AlphaMode::Mask(0.63),
                double_sided: true,
                metallic: 0.4,
                roughness: 0.7,
                normal_scale: 0.33,
                occlusion_strength: 0.71,
                emissive: Color::rgb(0.3, 0.8, 0.9),
                ..MaterialDesc::default()
            },
            MaterialDesc {
                metallic: 1.0,
                roughness: 1.0,
                ..MaterialDesc::default()
            },
        ],
        images: vec![ImageData::solid(Color::GREEN, 3, 3).unwrap()],
    }
}

fn scene_manifest(source: &ModelData, geometry: GeometryRef) -> AssetManifest {
    let binding = |texture| {
        Some(TextureBinding {
            texture,
            tex_coord: 0,
            sampler: Sampler {
                mag_filter: Some(MagFilter::Linear),
                min_filter: Some(MinFilter::LinearMipmapNearest),
                wrap_s: WrapMode::MirroredRepeat,
                wrap_t: WrapMode::ClampToEdge,
            },
        })
    };
    let mut cutout = color(1, TextureRole::BaseColor);
    cutout.alpha_cutoff = Some(0.63);
    let numeric = |id, role, decode| CookedTexture {
        role,
        has_alpha: false,
        transfer: Transfer::Linear,
        fallback: variant(id, TextureFormat::Rgba8Unorm, decode, Sampling::Filtering),
        ..color(id, TextureRole::BaseColor)
    };
    AssetManifest {
        key: ASSET,
        geometry: Some(geometry),
        materials: vec![
            Material {
                source_index: Some(0),
                factors: source.materials[0].clone(),
                bindings: MaterialBindings {
                    base_color: binding(0),
                    metallic_roughness: binding(1),
                    normal: binding(2),
                    occlusion: binding(1),
                    emissive: binding(3),
                },
            },
            Material {
                source_index: None,
                factors: source.materials[1].clone(),
                bindings: MaterialBindings::default(),
            },
        ],
        textures: vec![
            cutout,
            numeric(2, TextureRole::Orm, Decode::Direct),
            numeric(3, TextureRole::Normal, Decode::NormalXyzUnorm),
            color(4, TextureRole::Emissive),
        ],
    }
}

fn complete_ktx(variant: &mut TextureVariant) -> Vec<u8> {
    let [width, height] = variant.base_dimensions;
    let levels = u32::BITS - width.max(height).leading_zeros();
    let format = variant.encoding.validate_native().unwrap().format;
    let data: Vec<_> = (0..levels)
        .map(|level| {
            let layout = format
                .block_layout((width >> level).max(1), (height >> level).max(1))
                .unwrap();
            vec![level as u8; layout.bytes as usize]
        })
        .collect();
    let payloads: Vec<_> = data.iter().map(Vec::as_slice).collect();
    let bytes = ktx2::write(format, width, height, &payloads, ktx2::Limits::default()).unwrap();
    variant.blob_len = bytes.len() as u64;
    bytes
}

struct TempFile(PathBuf);

impl TempFile {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(std::env::temp_dir().join(format!(
            "w3d-manifest-{}-{}.w3d",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )))
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

struct Probe {
    bytes: Vec<u8>,
    reads: Mutex<Vec<(u64, usize)>>,
}

impl Probe {
    fn new(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            reads: Mutex::new(Vec::new()),
        }
    }
}

impl Source for Probe {
    fn id(&self) -> SourceId {
        SOURCE
    }
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        self.reads.lock().unwrap().push((offset, dst.len()));
        let from = usize::try_from(offset).unwrap();
        let bytes = self
            .bytes
            .get(from..from + dst.len())
            .ok_or(io::ErrorKind::UnexpectedEof)?;
        dst.copy_from_slice(bytes);
        Ok(())
    }
}

fn receive(consumer: &Consumer, wake: &mpsc::Receiver<()>) -> Event {
    loop {
        let mut event = None;
        consumer.drain(1, u64::MAX, |next| event = Some(next));
        if let Some(event) = event {
            return event;
        }
        wake.recv_timeout(Duration::from_secs(10)).unwrap();
    }
}

fn request(consumer: &Consumer, wake: &mpsc::Receiver<()>, key: Key) -> PageLease {
    let resource = ResourceKey {
        source: SOURCE,
        key,
    };
    let target = TargetStamp {
        scene_id: 1,
        slot: 2,
        generation: 3,
        logical_revision: 4,
        device_generation: 5,
        request_epoch: 6,
    };
    let id = consumer.request(resource, target, Priority::ROOT).unwrap();
    match receive(consumer, wake) {
        Event::Page {
            request,
            key,
            result: Ok(lease),
            ..
        } if (request, key) == (id, resource) => lease,
        other => panic!("unexpected event {other:?}"),
    }
}
