//! Public offline glTF discovery and geometry-only loading tests.

#![cfg(feature = "gltf")]

use engine_core::asset::{AlphaMode, AssetError, ModelLoader};
use engine_core::gltf_loader::{
    GltfDecodedImageFormat, GltfDiscoveryLimits, GltfExternalKind, GltfExternalRequest,
    GltfImageMime, GltfImageSource, GltfMagFilter, GltfMinFilter, GltfTextureRole, GltfWrapMode,
    decode_gltf_image, probe_gltf_image,
};
use engine_core::{GltfLimits, GltfLoader, GltfResourceLimits, VertexSemantic};

const COLOR_PNG: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0xf4, 0x22, 0x7f,
    0x8a, 0x00, 0x00, 0x00, 0x0e, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xcf, 0xc0, 0x00,
    0x42, 0x0d, 0x00, 0x0f, 0x7a, 0x03, 0x7e, 0x77, 0xe9, 0x7f, 0x97, 0x00, 0x00, 0x00, 0x00, 0x49,
    0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];
const HEIGHT_PNG: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x10, 0x00, 0x00, 0x00, 0x00, 0x81, 0xd9, 0xfc,
    0x15, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x10, 0x32, 0x59, 0x7d,
    0x16, 0x00, 0x03, 0x0c, 0x01, 0xbf, 0x6e, 0xb9, 0xc6, 0x5d, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
    0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];
const PALETTE_PNG: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x01, 0x03, 0x00, 0x00, 0x00, 0xce, 0xec, 0xed,
    0xc9, 0x00, 0x00, 0x00, 0x06, 0x50, 0x4c, 0x54, 0x45, 0xff, 0x00, 0x00, 0x00, 0x00, 0xff, 0x6c,
    0xa1, 0xfd, 0x8e, 0x00, 0x00, 0x00, 0x02, 0x74, 0x52, 0x4e, 0x53, 0xff, 0x80, 0x08, 0x0f, 0xb3,
    0x6a, 0x00, 0x00, 0x00, 0x0a, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x70, 0x00, 0x00, 0x00,
    0x42, 0x00, 0x41, 0x29, 0x37, 0xf4, 0xef, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae,
    0x42, 0x60, 0x82,
];
const GRAY_JPEG: &[u8] = &[
    0xff, 0xd8, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0xff, 0xc0, 0x00, 0x0b, 0x08, 0x00, 0x01, 0x00, 0x02,
    0x01, 0x01, 0x11, 0x00, 0xff, 0xc4, 0x00, 0x26, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x01, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xda, 0x00, 0x08,
    0x01, 0x01, 0x00, 0x00, 0x3f, 0x00, 0x3f, 0xff, 0xd9,
];

const HEIGHT_URI: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAABEAAAAACB2fwVAAAADUlEQVR4nGMQMll9FgADDAG/brnGXQAAAABJRU5ErkJggg==";

const SOURCE_PBR: &str = r#"{
    "name":"paint",
    "pbrMetallicRoughness":{
        "baseColorFactor":[0.8,0.6,0.4,0.75],
        "metallicFactor":0.9,"roughnessFactor":0.2,
        "baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":0}
    },
    "normalTexture":{"index":0,"scale":0.25},
    "occlusionTexture":{"index":1,"strength":0.6},
    "emissiveTexture":{"index":0},"emissiveFactor":[0.2,0.5,0.7],
    "alphaMode":"MASK","alphaCutoff":0.3,"doubleSided":true
}"#;

fn triangle_bytes() -> Vec<u8> {
    [
        0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
    ]
    .into_iter()
    .flat_map(f32::to_le_bytes)
    .collect()
}

fn source_document(
    buffers: &str,
    extra_views: &str,
    images: &str,
    material: &str,
    attrs: &str,
) -> Vec<u8> {
    format!(
        r#"{{
            "asset":{{"version":"2.0"}},
            "scene":0,"scenes":[{{"nodes":[0]}}],
            "nodes":[{{"mesh":0,"translation":[2,3,0]}}],
            "meshes":[{{"name":"triangle","primitives":[
               {{"attributes":{attrs},"material":0}},{{"attributes":{attrs}}}
            ]}}],
            "buffers":{buffers},
            "bufferViews":[
              {{"buffer":0,"byteOffset":0,"byteLength":36}},
              {{"buffer":0,"byteOffset":36,"byteLength":24}}{extra_views}
            ],
            "accessors":[
              {{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}},
              {{"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"}}
            ],
            "images":{images},
            "samplers":[{{"magFilter":9728,"minFilter":9987,"wrapS":33071,"wrapT":33648}}],
            "textures":[{{"source":0,"sampler":0}},{{"source":0}}],
            "materials":[{material}]
        }}"#
    )
    .into_bytes()
}

fn external_document(images: &str, material: &str) -> Vec<u8> {
    source_document(
        r#"[{"byteLength":60,"uri":"geometry.bin"}]"#,
        "",
        images,
        material,
        r#"{"POSITION":0,"TEXCOORD_0":1}"#,
    )
}

fn glb(mut json: Vec<u8>, mut bin: Vec<u8>) -> Vec<u8> {
    while !json.len().is_multiple_of(4) {
        json.push(b' ');
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let mut bytes = b"glTF".to_vec();
    bytes.extend_from_slice(&2u32.to_le_bytes());
    bytes.extend_from_slice(&((28 + json.len() + bin.len()) as u32).to_le_bytes());
    bytes.extend_from_slice(&(json.len() as u32).to_le_bytes());
    bytes.extend_from_slice(b"JSON");
    bytes.extend_from_slice(&json);
    bytes.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    bytes.extend_from_slice(b"BIN\0");
    bytes.extend_from_slice(&bin);
    bytes
}

fn triangle_glb(image: &[u8]) -> Vec<u8> {
    let extra = format!(
        r#",{{"buffer":0,"byteOffset":60,"byteLength":{}}}"#,
        image.len()
    );
    let mut bin = triangle_bytes();
    bin.extend_from_slice(image);
    let buffers = format!(r#"[{{"byteLength":{}}}]"#, bin.len());
    let json = source_document(
        &buffers,
        &extra,
        r#"[{"bufferView":2,"mimeType":"image/png"}]"#,
        SOURCE_PBR,
        r#"{"POSITION":0,"TEXCOORD_0":1}"#,
    );
    glb(json, bin)
}

fn load_local(request: GltfExternalRequest<'_>) -> Result<Vec<u8>, AssetError> {
    match request.kind {
        GltfExternalKind::Buffer => {
            assert_eq!(request.path, "geometry.bin");
            Ok(triangle_bytes())
        }
        GltfExternalKind::Image => Ok(COLOR_PNG.to_vec()),
    }
}

#[test]
fn document_budget_rejects_nested_records_before_typed_parse() {
    // Each balanced primitive lacks the attributes needed by the typed parser.
    // Admission must return the budget error before attempting that parse.
    let records = "{}, ".repeat(1_025);
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"meshes":[{{"primitives":[{}{{}}]}}]}}"#,
        records
    );
    let mut limits = GltfDiscoveryLimits::default();
    limits.resources.max_document_bytes = Some(128 << 10);
    let error = GltfLoader
        .discover(json.as_bytes(), &limits, |_| panic!("resolver called"))
        .unwrap_err();
    assert!(matches!(
        error,
        AssetError::Unsupported(message) if message.contains("GltfResourceLimits::max_document_bytes")
    ));
}

#[test]
fn discovers_all_roles_factors_sampler_and_explicit_geometry_ids() {
    let data = external_document(
        r#"[{"name":"shared","uri":"maps/wood%20grain%2520.png"},{"uri":"unused.webp"}]"#,
        SOURCE_PBR,
    );
    let mut resolved = Vec::new();
    let limits = GltfDiscoveryLimits::default();
    let discovered = GltfLoader::new()
        .discover(&data, &limits, |request| {
            resolved.push((request.kind, request.path.to_owned()));
            load_local(request)
        })
        .unwrap();
    assert_eq!(
        resolved,
        [
            (GltfExternalKind::Buffer, "geometry.bin".into()),
            (GltfExternalKind::Image, "maps/wood grain%20.png".into()),
        ]
    );
    assert_eq!(discovered.materials.len(), 2);
    let paint = &discovered.materials[0];
    assert_eq!(paint.source_index, Some(0));
    assert_eq!(paint.material.name.as_deref(), Some("paint"));
    assert_eq!(paint.material.base_color.a, 0.75);
    assert_eq!(paint.material.alpha_mode, AlphaMode::Mask(0.3));
    assert!(paint.material.double_sided);
    assert_eq!(paint.material.metallic, 0.9);
    assert_eq!(paint.material.roughness, 0.2);
    assert_eq!(paint.material.normal_scale, 0.25);
    assert_eq!(paint.material.occlusion_strength, 0.6);
    assert_eq!(paint.material.emissive.b, 0.7);

    use GltfTextureRole::*;
    assert_eq!(
        paint
            .textures
            .iter()
            .map(|binding| binding.role)
            .collect::<Vec<_>>(),
        [BaseColor, MetallicRoughness, Normal, Occlusion, Emissive]
    );
    for binding in &paint.textures {
        assert_eq!(
            binding.role.is_srgb(),
            matches!(binding.role, BaseColor | Emissive)
        );
        assert_eq!(binding.image_index, 0);
        assert_eq!(binding.tex_coord, 0);
        if binding.role == Occlusion {
            assert_eq!(binding.texture_index, 1);
            assert_eq!(binding.sampler.index, None);
            assert_eq!(binding.sampler.min_filter, None);
            assert_eq!(binding.sampler.mag_filter, None);
            assert_eq!(binding.sampler.wrap_s, GltfWrapMode::Repeat);
            assert_eq!(binding.sampler.wrap_t, GltfWrapMode::Repeat);
        } else {
            assert_eq!(binding.texture_index, 0);
            assert_eq!(binding.sampler.index, Some(0));
            assert_eq!(binding.sampler.mag_filter, Some(GltfMagFilter::Nearest));
            assert_eq!(
                binding.sampler.min_filter,
                Some(GltfMinFilter::LinearMipmapLinear)
            );
            assert_eq!(binding.sampler.wrap_s, GltfWrapMode::ClampToEdge);
            assert_eq!(binding.sampler.wrap_t, GltfWrapMode::MirroredRepeat);
        }
    }
    let image = discovered.images[0].as_ref().unwrap();
    assert_eq!(image.name.as_deref(), Some("shared"));
    assert_eq!(image.info.mime_type, GltfImageMime::Png);
    assert_eq!(
        (
            image.info.width,
            image.info.height,
            image.info.bits_per_sample
        ),
        (2, 1, 8)
    );
    assert!(image.info.has_alpha);
    assert_eq!(image.encoded_len, COLOR_PNG.len());
    assert_eq!(discovered.image_bytes(0), Some(COLOR_PNG));
    assert!(discovered.images[1].is_none());
    assert_eq!(discovered.image_bytes(1), None);
    assert_eq!(discovered.image_bytes(999), None);
    assert!(discovered.decode_image(1, &limits.resources).is_err());

    let geometry = discovered.load_geometry(&GltfLimits::DEFAULT).unwrap();
    assert_eq!(discovered.materials[1].source_index, None);
    assert_eq!(geometry.materials[1].metallic, 1.0);
    assert_eq!(geometry.primitives[0].material, Some(0));
    assert_eq!(geometry.primitives[1].material, Some(1));
    assert_eq!(
        geometry.primitives[0].transform.w_axis.to_array(),
        [2., 3., 0., 1.]
    );
    assert_eq!(
        geometry.primitives[0]
            .mesh
            .read_attribute::<[f32; 3]>(VertexSemantic::Normal)
            .unwrap()
            .collect::<Vec<_>>(),
        vec![[0., 0., 1.]; 3]
    );
    assert!(
        geometry.primitives[0]
            .mesh
            .read_attribute::<[f32; 4]>(VertexSemantic::Tangent)
            .is_ok()
    );
    assert!(geometry.images.is_empty());
    assert_eq!(geometry.materials[0].base_color_texture, None);
    assert!(geometry.validate().is_ok());
}

#[test]
fn preserves_data_uri_length_and_native_sixteen_bit_pixels() {
    let data = external_document(&format!(r#"[{{"uri":"{HEIGHT_URI}"}}]"#), SOURCE_PBR);
    let limits = GltfDiscoveryLimits::default();
    let source = GltfLoader::new()
        .discover(&data, &limits, |request| {
            assert_eq!(request.kind, GltfExternalKind::Buffer);
            load_local(request)
        })
        .unwrap();
    let image = source.images[0].as_ref().unwrap();
    assert_eq!(image.source, GltfImageSource::DataUri);
    assert_eq!(image.info.bits_per_sample, 16);
    assert!(!image.info.has_alpha);
    assert_eq!(source.image_bytes(0), Some(HEIGHT_PNG));
    let decoded = source.decode_image(0, &limits.resources).unwrap();
    assert_eq!(decoded.format, GltfDecodedImageFormat::R16);
    assert_eq!(
        decoded.pixels,
        [0x1234u16, 0xabcd].map(u16::to_ne_bytes).concat()
    );
}

#[test]
fn glb_image_is_a_borrowed_checked_source_range() {
    let bytes = triangle_glb(COLOR_PNG);
    let limits = GltfDiscoveryLimits::default();
    let source = GltfLoader::new()
        .discover(&bytes, &limits, |_| {
            panic!("embedded GLB called external resolver")
        })
        .unwrap();
    let image = source.images[0].as_ref().unwrap();
    assert_eq!(
        image.source,
        GltfImageSource::BufferView {
            buffer: 0,
            offset: 60,
            length: COLOR_PNG.len()
        }
    );
    let encoded = source.image_bytes(0).unwrap();
    let index = bytes
        .windows(COLOR_PNG.len())
        .position(|window| window == COLOR_PNG)
        .unwrap();
    assert_eq!(encoded, COLOR_PNG);
    assert_eq!(encoded.as_ptr(), bytes[index..].as_ptr());
}

#[test]
fn probes_palette_transparency_and_decodes_jpeg_without_mime_hint() {
    let limits = GltfDiscoveryLimits::default();
    let palette = probe_gltf_image(PALETTE_PNG, &limits.resources).unwrap();
    assert_eq!(palette.bits_per_sample, 1);
    assert!(palette.has_alpha);
    let decoded = decode_gltf_image(PALETTE_PNG, &limits.resources).unwrap();
    assert_eq!(decoded.format, GltfDecodedImageFormat::R8G8B8A8);
    assert_eq!(decoded.pixels, [255, 0, 0, 255, 0, 0, 255, 128]);

    let data = external_document(r#"[{"uri":"no-file-extension"}]"#, SOURCE_PBR);
    let source = GltfLoader::new()
        .discover(&data, &limits, |request| match request.kind {
            GltfExternalKind::Buffer => load_local(request),
            GltfExternalKind::Image => Ok(GRAY_JPEG.to_vec()),
        })
        .unwrap();
    let jpeg = source.images[0].as_ref().unwrap().info;
    assert_eq!(jpeg.mime_type.as_str(), "image/jpeg");
    assert_eq!(
        (
            jpeg.width,
            jpeg.height,
            jpeg.bits_per_sample,
            jpeg.has_alpha
        ),
        (2, 1, 8, false)
    );
    let decoded = source.decode_image(0, &limits.resources).unwrap();
    let channels = match decoded.format {
        GltfDecodedImageFormat::R8 => 1,
        GltfDecodedImageFormat::R8G8B8 => 3,
        other => panic!("unexpected grayscale JPEG decode {other:?}"),
    };
    assert_eq!(decoded.pixels, vec![128; 2 * channels]);
}

#[test]
fn geometry_only_skips_image_uris_and_unused_buffers_even_when_images_fail() {
    let data = source_document(
        r#"[{"byteLength":60,"uri":"geometry.bin"},{"byteLength":4,"uri":"image.bin"}]"#,
        r#",{"buffer":1,"byteLength":4}"#,
        r#"[{"bufferView":2,"mimeType":"image/png"}]"#,
        SOURCE_PBR,
        r#"{"POSITION":0,"TEXCOORD_0":1}"#,
    );
    let mut resources = GltfResourceLimits::UNLIMITED;
    resources.max_buffer_bytes = 60;
    resources.max_image_width = 0;
    resources.max_image_transient_bytes = 0;
    let loader = GltfLoader::new();
    assert_eq!(
        loader
            .load_geometry_only(&data, &GltfLimits::DEFAULT, &resources, load_local)
            .unwrap()
            .primitives
            .len(),
        2
    );
    let embedded = triangle_glb(b"corrupt PNG");
    assert!(
        loader
            .load_geometry_only(
                &embedded,
                &GltfLimits::DEFAULT,
                &GltfResourceLimits::UNLIMITED,
                |_| panic!("no external data")
            )
            .is_ok()
    );
    assert!(
        loader
            .discover(&embedded, &GltfDiscoveryLimits::default(), |_| panic!(
                "no external data"
            ))
            .is_err()
    );

    let external = external_document(r#"[{"uri":"unavailable.png"}]"#, SOURCE_PBR);
    assert!(
        loader
            .load_geometry_only(&external, &GltfLimits::DEFAULT, &resources, load_local)
            .is_ok()
    );
}

#[test]
fn default_loader_still_rejects_external_images_and_buffers() {
    let loader = GltfLoader::new();
    let external = external_document(r#"[{"uri":"image.png"}]"#, SOURCE_PBR);
    assert!(
        matches!(loader.load(&external), Err(AssetError::ExternalReference(path)) if path == "geometry.bin")
    );

    let json = source_document(
        r#"[{"byteLength":60}]"#,
        "",
        r#"[{"uri":"image.png"}]"#,
        SOURCE_PBR,
        r#"{"POSITION":0,"TEXCOORD_0":1}"#,
    );
    let image_only_external = glb(json, triangle_bytes());
    assert!(
        matches!(loader.load(&image_only_external), Err(AssetError::ExternalReference(path)) if path == "image.png")
    );
}

#[test]
fn rejects_unsafe_external_paths_before_the_source_resolver() {
    for uri in [
        "/foo",
        "//host/image",
        "https://host/image",
        "x:/disk.png",
        "./image.png",
        "images/../image.png",
        "images//file.png",
        "images/.",
        "images/%2e%2E/file.png",
        "images/%5cfoo.png",
        "images/%2Ffoo.png",
        "images/foo%00.png",
        "images/foo%7F.png",
        "images/foo?mode=1",
        "images/foo#part",
        "images/foo%3fmode",
        "images/foo%23part",
        "images/foo%ff",
        "images/foo%2",
        "images/foo%Q1",
        "images/",
    ] {
        let data = external_document(&format!(r#"[{{"uri":"{uri}"}}]"#), SOURCE_PBR);
        let result = GltfLoader::new().discover(&data, &GltfDiscoveryLimits::default(), |req| {
            assert_eq!(
                req.kind,
                GltfExternalKind::Buffer,
                "unsafe image URI reached resolver: {uri}"
            );
            load_local(req)
        });
        assert!(
            matches!(result, Err(AssetError::Unsupported(_))),
            "{uri}: {result:?}"
        );
    }
}

#[test]
fn reports_uv_sets_texture_transforms_required_extensions_and_missing_uvs() {
    for (material, expected) in [
        (
            r#"{"emissiveTexture":{"index":0,"texCoord":1}}"#,
            "TEXCOORD_1",
        ),
        (
            r#"{"normalTexture":{"index":0,"extensions":{"KHR_texture_transform":{"offset":[1,0]}}}}"#,
            "texture transform",
        ),
    ] {
        let data = external_document(r#"[{"uri":"image.png"}]"#, material);
        let err = GltfLoader::new()
            .discover(&data, &GltfDiscoveryLimits::default(), |_| {
                panic!("invalid material")
            })
            .unwrap_err();
        assert!(matches!(err, AssetError::Unsupported(msg) if msg.contains(expected)));
    }

    let data = external_document(r#"[{"uri":"image.png"}]"#, SOURCE_PBR);
    let data = String::from_utf8(data).unwrap().replace(
        r#""scene":0"#,
        r#""extensionsRequired":["EXT_example"],"scene":0"#,
    );
    let result =
        GltfLoader::new().discover(data.as_bytes(), &GltfDiscoveryLimits::default(), |_| {
            panic!("unsupported extension")
        });
    assert!(matches!(result, Err(AssetError::Unsupported(msg)) if msg.contains("EXT_example")));

    let without_uv = source_document(
        r#"[{"byteLength":60,"uri":"geometry.bin"}]"#,
        "",
        r#"[{"uri":"image.png"}]"#,
        SOURCE_PBR,
        r#"{"POSITION":0}"#,
    );
    let err = GltfLoader::new()
        .load_geometry_only(
            &without_uv,
            &GltfLimits::DEFAULT,
            &GltfResourceLimits::UNLIMITED,
            |_| panic!("missing UV"),
        )
        .unwrap_err();
    assert!(matches!(err, AssetError::Parse(msg) if msg.contains("no TEXCOORD_0")));
}

#[test]
fn rejects_bad_image_source_shapes_ranges_and_mime_mismatches() {
    for images in [
        r#"[{}]"#,
        r#"[{"bufferView":0}]"#,
        r#"[{"bufferView":0,"uri":"x.png","mimeType":"image/png"}]"#,
        r#"[{"bufferView":200,"mimeType":"image/png"}]"#,
    ] {
        let data = external_document(images, SOURCE_PBR);
        assert!(matches!(
            GltfLoader::new().discover(&data, &GltfDiscoveryLimits::default(), |_| panic!(
                "malformed source must fail first"
            )),
            Err(AssetError::Parse(_))
        ));
    }
    let out_of_range = source_document(
        r#"[{"byteLength":60,"uri":"geometry.bin"}]"#,
        r#",{"buffer":0,"byteOffset":59,"byteLength":2}"#,
        r#"[{"bufferView":2,"mimeType":"image/png"}]"#,
        SOURCE_PBR,
        r#"{"POSITION":0,"TEXCOORD_0":1}"#,
    );
    assert!(matches!(
        GltfLoader::new().discover(&out_of_range, &GltfDiscoveryLimits::default(), |_| panic!("out-of-range view")),
        Err(AssetError::Parse(msg)) if msg.contains("outside buffer")
    ));

    let wrong_mime = external_document(r#"[{"uri":"x.png","mimeType":"image/jpeg"}]"#, SOURCE_PBR);
    assert!(matches!(
        GltfLoader::new().discover(&wrong_mime, &GltfDiscoveryLimits::default(), load_local),
        Err(AssetError::Unsupported(msg)) if msg.contains("declares MIME")
    ));
    let bad_data = external_document(
        &format!(r#"[{{"uri":"{HEIGHT_URI};base64,AAAA"}}]"#),
        SOURCE_PBR,
    );
    assert!(matches!(
        GltfLoader::new().discover(&bad_data, &GltfDiscoveryLimits::default(), load_local),
        Err(AssetError::Parse(msg)) if msg.contains("data URI")
    ));
}

#[test]
fn enforces_bounds_before_resolution_decode_or_geometry_expansion() {
    let bytes = external_document(r#"[{"uri":"image.png"}]"#, SOURCE_PBR);
    let loader = GltfLoader::new();
    let mut limits = GltfDiscoveryLimits::default();
    limits.resources.max_input_bytes = bytes.len() as u64 - 1;
    assert!(matches!(
        loader.discover(&bytes, &limits, |_| panic!("input exceeds budget")),
        Err(AssetError::Unsupported(msg)) if msg.contains("max_input_bytes")
    ));
    limits.resources.max_input_bytes += 1;
    limits.resources.max_buffer_bytes = 59;
    assert!(matches!(
        loader.discover(&bytes, &limits, |_| panic!("buffer exceeds budget")),
        Err(AssetError::Unsupported(msg)) if msg.contains("max_buffer_bytes")
    ));

    limits.resources.max_buffer_bytes = 60;
    limits.max_encoded_image_bytes = COLOR_PNG.len() as u64 - 1;
    assert!(matches!(
        loader.discover(&bytes, &limits, |request| {
            if request.kind == GltfExternalKind::Image {
                assert_eq!(request.max_bytes, COLOR_PNG.len() as u64 - 1);
            }
            load_local(request)
        }),
        Err(AssetError::Unsupported(msg)) if msg.contains("requested bound")
    ));
    limits.max_encoded_image_bytes += 1;
    limits.resources.max_image_width = 1;
    assert!(matches!(
        loader.discover(&bytes, &limits, load_local),
        Err(AssetError::Unsupported(msg)) if msg.contains("max_image_width")
    ));
    limits.resources.max_image_width = 2;
    limits.resources.max_image_bytes = 7;
    assert!(matches!(
        loader.discover(&bytes, &limits, load_local),
        Err(AssetError::Unsupported(msg)) if msg.contains("max_image_bytes")
    ));
    limits.resources.max_image_bytes = 8;
    limits.max_texture_uses = 4;
    assert!(matches!(
        loader.discover(&bytes, &limits, |_| panic!("uses exceed budget")),
        Err(AssetError::Unsupported(msg)) if msg.contains("texture uses")
    ));
    limits.max_texture_uses += 1;
    let result = loader.discover(&bytes, &limits, load_local).unwrap();
    assert!(matches!(
        result.load_geometry(&GltfLimits::DEFAULT.with_max_primitives(1)),
        Err(AssetError::Unsupported(msg)) if msg.contains("primitives")
    ));
    limits.resources.max_image_transient_bytes = COLOR_PNG.len() as u64 + 7;
    assert!(matches!(
        result.decode_image(0, &limits.resources),
        Err(AssetError::Unsupported(msg)) if msg.contains("max_image_transient_bytes")
    ));

    let two_sources = external_document(
        r#"[{"uri":"base.png"},{"uri":"occlusion.png"}]"#,
        SOURCE_PBR,
    );
    let two_sources = String::from_utf8(two_sources)
        .unwrap()
        .replace(r#"{"source":0}],"#, r#"{"source":1}],"#);
    let mut limits = GltfDiscoveryLimits::default();
    limits.max_encoded_image_bytes = (2 * COLOR_PNG.len() - 1) as u64;
    assert!(matches!(
        loader.discover(two_sources.as_bytes(), &limits, load_local),
        Err(AssetError::Unsupported(msg)) if msg.contains("requested bound")
    ));
    limits.max_encoded_image_bytes += 1;
    limits.resources.max_image_bytes = 15;
    assert!(matches!(
        loader.discover(two_sources.as_bytes(), &limits, load_local),
        Err(AssetError::Unsupported(msg)) if msg.contains("max_image_bytes")
    ));
    limits.resources.max_image_bytes += 1;
    assert!(
        loader
            .discover(two_sources.as_bytes(), &limits, load_local)
            .is_ok()
    );
}

#[test]
fn probe_admits_header_without_decoding_and_decode_rejects_corrupted_pixels() {
    let mut corrupt = COLOR_PNG.to_vec();
    let payload_start = corrupt
        .windows(4)
        .position(|token| token == b"IDAT")
        .unwrap()
        + 4;
    corrupt[payload_start] ^= 0xff;
    let limits = GltfResourceLimits::UNLIMITED;
    assert!(probe_gltf_image(&corrupt, &limits).is_ok());
    assert!(matches!(
        decode_gltf_image(&corrupt, &limits),
        Err(AssetError::Parse(_))
    ));
    let truncated = &COLOR_PNG[..COLOR_PNG.len() - 25];
    assert!(probe_gltf_image(truncated, &limits).is_err());
}

#[test]
fn rejects_glb_chunks_out_of_order_or_left_outside_admitted_ranges() {
    let mut reordered = triangle_glb(COLOR_PNG);
    reordered[16..20].copy_from_slice(b"BIN\0");
    let mut extra_data = triangle_glb(COLOR_PNG);
    extra_data.extend_from_slice(b"extra");
    let mut extra_chunk = triangle_glb(COLOR_PNG);
    extra_chunk.extend_from_slice(b"\0\0\0\0BIN\0");
    let length = extra_chunk.len() as u32;
    extra_chunk[8..12].copy_from_slice(&length.to_le_bytes());

    for malformed in [reordered, extra_data, extra_chunk] {
        assert!(matches!(
            GltfLoader::new().discover(&malformed, &GltfDiscoveryLimits::default(), |_| panic!(
                "malformed GLB"
            )),
            Err(AssetError::Parse(_))
        ));
    }
}

#[test]
fn geometry_only_rejects_out_of_order_sparse_indices() {
    let document = br#"{
        "asset":{"version":"2.0"},"nodes":[{"mesh":0}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
        "buffers":[{"uri":"sparse.bin","byteLength":28}],
        "bufferViews":[{"buffer":0,"byteLength":2},{"buffer":0,"byteOffset":4,"byteLength":24}],
        "accessors":[{"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0],
         "sparse":{"count":2,"indices":{"bufferView":0,"componentType":5121},
         "values":{"bufferView":1}}}]
    }"#;
    let err = GltfLoader::new()
        .load_geometry_only(
            document,
            &GltfLimits::DEFAULT,
            &GltfResourceLimits::UNLIMITED,
            |request| {
                assert_eq!(request.path, "sparse.bin");
                let mut bin = vec![0; 28];
                bin[0] = 1;
                Ok(bin)
            },
        )
        .unwrap_err();
    assert!(matches!(err, AssetError::Parse(msg) if msg.contains("strictly increasing")));
}

#[test]
fn document_budget_and_opt_out_apply_to_all_loader_paths() {
    let json = external_document(r#"[{"uri":"color.png"}]"#, r#"{}"#);
    let mut limits = GltfDiscoveryLimits::default();
    let discovery = GltfLoader.discover(&json, &limits, load_local).unwrap();
    let charge = discovery.document_charge_bytes().unwrap();

    for cap in [0, charge - 1] {
        limits.resources.max_document_bytes = Some(cap);
        let should_reject = |error| {
            assert!(matches!(
                error,
                AssetError::Unsupported(message) if message.contains("GltfResourceLimits::max_document_bytes")
            ));
        };
        should_reject(
            GltfLoader
                .discover(&json, &limits, reject_resolve)
                .unwrap_err(),
        );
        should_reject(
            GltfLoader
                .load_geometry_only(
                    &json,
                    &GltfLimits::DEFAULT,
                    &limits.resources,
                    reject_resolve,
                )
                .unwrap_err(),
        );
        should_reject(
            GltfLoader
                .load_with_resource_limits(&json, &GltfLimits::DEFAULT, &limits.resources)
                .unwrap_err(),
        );
    }

    for (cap, expected) in [(Some(charge), Some(charge)), (Some(u64::MAX), None)] {
        limits.resources.max_document_bytes = cap;
        let discovered = GltfLoader.discover(&json, &limits, load_local).unwrap();
        assert_eq!(discovered.document_charge_bytes(), expected);
        assert_eq!(
            discovered
                .load_geometry(&GltfLimits::DEFAULT)
                .unwrap()
                .primitives
                .len(),
            2
        );
    }

    limits.resources = GltfResourceLimits::UNLIMITED;
    limits.resources.max_buffer_bytes = 60;
    assert_eq!(
        GltfLoader
            .discover(&json, &limits, load_local)
            .unwrap()
            .document_charge_bytes(),
        None
    );
    limits.resources.max_document_bytes = Some(charge);
    assert_eq!(
        GltfLoader
            .discover(&json, &limits, load_local)
            .unwrap()
            .document_charge_bytes(),
        Some(charge)
    );
}

fn reject_resolve(_: GltfExternalRequest<'_>) -> Result<Vec<u8>, AssetError> {
    panic!("resolver called")
}

#[test]
fn document_charge_excludes_bin_and_input_length_still_counts_it() {
    let json = br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":4}]}"#;
    let small = glb(json.to_vec(), vec![0; 4]);
    // A longer valid chunk needs a different declared length. Both JSON
    // slices have the same tokens, string spans and byte length.
    let json = br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":8}]}"#;
    let large = glb(json.to_vec(), vec![0; 8]);
    let mut limits = GltfDiscoveryLimits::default();
    let charge = GltfLoader
        .discover(&small, &limits, reject_resolve)
        .unwrap()
        .document_charge_bytes();
    assert_eq!(
        GltfLoader
            .discover(&large, &limits, reject_resolve)
            .unwrap()
            .document_charge_bytes(),
        charge
    );
    assert!(charge.is_some());

    limits.resources.max_input_bytes = small.len() as u64;
    GltfLoader
        .discover(&small, &limits, reject_resolve)
        .unwrap();
    limits.resources.max_document_bytes = Some(0);
    let error = GltfLoader
        .discover(&large, &limits, reject_resolve)
        .unwrap_err();
    assert!(
        matches!(error, AssetError::Unsupported(message) if message.contains("max_input_bytes"))
    );
}

#[test]
fn bounded_validation_preserves_parse_errors_and_quoted_labels() {
    let base = external_document(r#"[{"uri":"color.png"}]"#, r#"{}"#);
    let base = std::str::from_utf8(&base).unwrap();
    let label = r#""asset": {"version":"2.0","generator":"$serde_json::private::RawValue" }"#;
    let valid = base
        .replace(r#""asset":{"version":"2.0"}"#, label)
        .replace(r#""name":"triangle""#, r#""name":"雪, ]:{ \"]} \\\\ end""#)
        .replace(r#""nodes""#, r#""n\u006fdes""#);
    let admitted = GltfLoader
        .discover(
            valid.as_bytes(),
            &GltfDiscoveryLimits::default(),
            load_local,
        )
        .unwrap();
    assert_eq!(
        admitted
            .load_geometry(&GltfLimits::DEFAULT)
            .unwrap()
            .primitives[0]
            .name
            .as_deref(),
        Some(r#"雪, ]:{ "]} \\ end"#)
    );

    let primitive = r#"{"attributes":{"POSITION":0,"TEXCOORD_0":1}}"#;
    let repeated = format!("{}{primitive}", format!("{primitive},").repeat(1023));
    let generic = format!(
        r#"[{{"complex": [{{"label":"x"}},null,true],"other":[{}0]}}]"#,
        "0,".repeat(2048)
    );
    let document = base.replacen(primitive, &repeated, 1);
    assert_ne!(document, base);
    let bounds = document.replace(r#""min":[0,0,0]"#, &format!(r#""min":{generic}"#));
    let children = base.replace(
        r#""translation":[2,3,0]"#,
        &format!(r#""children":[{}999]"#, "999,".repeat(8192)),
    );
    for (bytes, expected) in [
        (bounds, "POSITION accessor min must be three numbers"),
        (children, "glTF validation failed"),
        (
            base.replace(r#""POSITION":0,"#, ""),
            "glTF validation failed",
        ),
        (
            base.replace(r#""POSITION":0"#, r#""POSITION":999"#),
            "POSITION accessor 999 is out of bounds",
        ),
        (
            base.replace(r#""min":[0,0,0],"#, ""),
            "glTF validation failed",
        ),
        (
            base.replace(
                r#""min":[0,0,0]"#,
                r#""min":{"$serde_json::private::RawValue":"[]"}"#,
            ),
            "reserved serde_json object key",
        ),
        (
            base.replace(
                r#""min":[0,0,0]"#,
                r#""min":{"\u0024serde_json::private::RawValue":"[]"}"#,
            ),
            "reserved serde_json object key",
        ),
    ] {
        let error = GltfLoader
            .discover(
                bytes.as_bytes(),
                &GltfDiscoveryLimits::default(),
                reject_resolve,
            )
            .unwrap_err();
        assert!(
            matches!(error, AssetError::Parse(message) if message.contains(expected) && message.len() < 256),
            "{expected}"
        );
    }
}

#[test]
fn static_geometry_admission_preserves_legacy_loading_and_rejects_discarded_source_data() {
    let input =
        String::from_utf8(external_document(r#"[{"uri":"color.png"}]"#, SOURCE_PBR)).unwrap();
    let discover = |input: &str| {
        let document = GltfLoader
            .discover(
                input.as_bytes(),
                &GltfDiscoveryLimits::default(),
                load_local,
            )
            .unwrap();
        assert_eq!(
            document
                .load_geometry(&GltfLimits::DEFAULT)
                .unwrap()
                .primitives
                .len(),
            2
        );
        document.validate_static_geometry()
    };
    discover(&input).unwrap();
    for (candidate, expected) in [
        (
            input.replace(r#""mesh":0"#, r#""mesh":0,"skin":0"#)
                .replace(r#""scene":0"#, r#""skins":[{"joints":[0]}],"scene":0"#),
            "skinned",
        ),
        (
            input.replace(r#""scene":0"#, r#""animations":[{"channels":[{"sampler":0,"target":{"node":0,"path":"translation"}}],"samplers":[{"input":2,"output":0}]}],"scene":0"#)
                .replace(r#""bufferView":1,"componentType":5126,"count":3,"type":"VEC2"}"#, r#""bufferView":1,"componentType":5126,"count":3,"type":"VEC2"},{"bufferView":1,"componentType":5126,"count":3,"type":"SCALAR"}"#),
            "animated",
        ),
        (
            input.replace(r#""material":0}"#, r#""material":0,"mode":6}"#),
            "triangle lists",
        ),
        (
            input.replace(r#""material":0}"#, r#""material":0,"targets":[{"POSITION":0}]}"#),
            "morph targets",
        ),
        (
            input.replace(r#""TEXCOORD_0":1}"#, r#""TEXCOORD_0":1,"TEXCOORD_1":1}"#),
            "vertex attribute",
        ),
    ] {
        assert!(matches!(discover(&candidate), Err(AssetError::Unsupported(message)) if message.contains(expected)), "{expected}");
    }
}
