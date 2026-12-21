use std::sync::Arc;
use std::time::Duration;

use engine_core::math::{Mat4, Vec2, Vec3};
use engine_core::{LocalLight, primitives};

use engine_core::{
    AlphaMode, AmbientLight, Camera, Color, DirectionalLight, ImageData, Indices, MaterialDesc,
    MeshData, ModelData, PixelFormat, StandardVertex, VertexAttribute, VertexFormat,
    VertexSemantic,
};
use engine_render::streaming::codec::{Decode, Sampling, TextureEncoding, TextureFormat};
use engine_render::streaming::geometry::{
    AuthoredLevel, GeometryIndex, GeometryLimits, GeometryPage, MeshSplits,
};
use engine_render::streaming::ktx2;
use engine_render::streaming::manifest::{
    AssetManifest, CookedTexture, Sampler, SourcePrecision, TextureBinding, TextureRole,
    TextureVariant, Transfer,
};
use engine_render::streaming::{FileSource, PageSpec};
use engine_render::{
    Engine, FrameOutcome, Material, Node, RenderSettings, ShadowSettings, TextureOptions, wgpu,
};

use super::{
    ASSET, Cooked, Limits, SIZE, SOURCE, camera, content_read_windows, content_reads, exact_image,
    fixture, playback, player,
};

#[derive(Clone, Copy, Debug)]
enum Channel {
    Color,
    Mask,
    Uv,
    Normal,
    TangentDirection,
    TangentSign,
}

impl Channel {
    fn texture(self) -> Option<Texture> {
        match self {
            Self::Uv => Some(Texture {
                format: TextureFormat::Rgba8UnormSrgb,
                role: TextureRole::BaseColor,
                size: 2,
                rgba: vec![
                    192, 55, 40, 255, 45, 129, 152, 255, 87, 169, 37, 255, 46, 45, 162, 255,
                ],
            }),
            Self::TangentDirection | Self::TangentSign => Some(Texture {
                format: TextureFormat::Rgba8Unorm,
                role: TextureRole::Normal,
                size: 1,
                rgba: vec![147, 213, 220, 255],
            }),
            _ => None,
        }
    }
}

struct Texture {
    format: TextureFormat,
    role: TextureRole,
    size: u32,
    rgba: Vec<u8>,
}

impl Texture {
    fn cook(&self, manifest: &mut AssetManifest) -> (Vec<u8>, Vec<PageSpec<'static>>) {
        let format = self.format;
        let key = ASSET.variant(1);
        let decode = if self.role == TextureRole::Normal {
            Decode::NormalXyzUnorm
        } else {
            Decode::Direct
        };
        let levels = [self.rgba.as_slice(), &[112, 112, 112, 255]];
        let count = if self.size == 1 { 1 } else { 2 };
        let limits = ktx2::Limits::default();
        let blob = ktx2::write(format, self.size, self.size, &levels[..count], limits).unwrap();
        let pages = ktx2::File::parse(&blob, limits)
            .unwrap()
            .pack_pages(key)
            .unwrap();
        manifest.textures.push(CookedTexture {
            name: Some("appearance control".into()),
            role: self.role,
            transfer: if format.is_srgb() {
                Transfer::Srgb
            } else {
                Transfer::Linear
            },
            source_precision: SourcePrecision::Unorm(8),
            source_dimensions: [self.size; 2],
            target_dimensions: [self.size; 2],
            has_alpha: self
                .rgba
                .as_chunks::<4>()
                .0
                .iter()
                .any(|texel| texel[3] != 255),
            alpha_cutoff: None,
            exact_height: false,
            signed_hdr: false,
            environment_sh: None,
            fallback: TextureVariant {
                key,
                encoding: TextureEncoding::native(format, decode, Sampling::Filtering),
                blob_len: blob.len() as u64,
                base_dimensions: [self.size; 2],
                tail_base: 0,
            },
            preferred: vec![],
        });
        let binding = Some(TextureBinding {
            texture: 0,
            tex_coord: 0,
            sampler: Sampler::default(),
        });
        match self.role {
            TextureRole::BaseColor => manifest.materials[0].bindings.base_color = binding,
            TextureRole::Normal => manifest.materials[0].bindings.normal = binding,
            _ => unreachable!(),
        }
        (blob, pages)
    }

    fn reference(&self, engine: &mut Engine) -> engine_render::TextureHandle {
        let format = if self.format.is_srgb() {
            PixelFormat::Rgba8UnormSrgb
        } else {
            PixelFormat::Rgba8Unorm
        };
        let image = ImageData::new(self.size, self.size, format, self.rgba.clone()).unwrap();
        engine
            .scene_mut()
            .add_texture(image, TextureOptions::default())
            .unwrap()
    }
}

fn flat_model(channel: Channel, split: bool) -> ModelData {
    let positions = [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [-0.375, -0.375, 0.0],
    ];
    let count = if split { 4 } else { 3 };
    let mut tangents = [[1.0_f32, 0.0, 0.0, 1.0]; 4];
    let vertices = positions[..count]
        .iter()
        .enumerate()
        .map(|(i, &position)| {
            let mut uv = [position[0] * 0.5 + 0.5, position[1] * 0.5 + 0.5];
            let mut normal = [0.0, 0.0, 1.0];
            let mut rgba = [0.61, 0.72, 0.46, 1.0];
            if i == 3 {
                match channel {
                    Channel::Color => rgba = [0.91, 0.13, 0.80, 1.0],
                    Channel::Mask => rgba[3] = 0.0,
                    Channel::Uv => uv = [0.89, 0.90],
                    Channel::Normal => normal = [0.75, 0.0, 0.6614378],
                    Channel::TangentDirection => tangents[i] = [0.0, 1.0, 0.0, 1.0],
                    Channel::TangentSign => tangents[i][3] = -1.0,
                }
            }
            StandardVertex::new(position, normal, uv, rgba)
        })
        .collect();
    let indices = if split {
        vec![0, 1, 3, 1, 2, 3, 2, 0, 3]
    } else {
        vec![0, 1, 2]
    };
    let mut mesh = MeshData::from_standard_vertices(vertices, Some(Indices::U16(indices))).unwrap();
    if matches!(channel, Channel::TangentDirection | Channel::TangentSign) {
        let mut data = Vec::new();
        for (record, tangent) in mesh.vertex_data.as_chunks::<48>().0.iter().zip(tangents) {
            data.extend_from_slice(record);
            for value in tangent {
                data.extend_from_slice(&value.to_ne_bytes());
            }
        }
        mesh.vertex_data = data;
        mesh.layout.stride = 64;
        mesh.layout.attributes.push(VertexAttribute {
            semantic: VertexSemantic::Tangent,
            format: VertexFormat::Float32x4,
            offset: 48,
            shader_location: 4,
        });
    }
    let mut model = fixture::model(Arc::new(mesh));
    model.primitives[0].material = Some(0);
    model.materials.push(MaterialDesc {
        metallic: 0.0,
        roughness: 0.72,
        normal_scale: 1.0,
        alpha_mode: if matches!(channel, Channel::Mask) {
            AlphaMode::Mask(0.57)
        } else {
            AlphaMode::Opaque
        },
        ..MaterialDesc::default()
    });
    model
}

fn light(engine: &mut Engine) {
    let scene = engine.scene_mut();
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.05));
    scene.set_directional(DirectionalLight::new(
        Vec3::new(-0.35, -0.65, -1.0),
        Color::WHITE,
        0.95,
    ));
}

fn reference(model: &ModelData, camera: Camera, texture: Option<&Texture>) -> ImageData {
    let mut engine = playback::make_engine(SIZE, wgpu::Features::empty()).unwrap();
    playback::illuminate(&mut engine);
    light(&mut engine);
    let mut textures = [None; 4];
    if let Some(texture) = texture {
        let slot = if texture.role == TextureRole::Normal {
            2
        } else {
            0
        };
        textures[slot] = Some(texture.reference(&mut engine));
    }
    let scene = engine.scene_mut();
    let material = scene
        .add_material(Material::from_desc_with_textures(
            &model.materials[0],
            textures,
        ))
        .unwrap();
    let mesh = scene.add_mesh((*model.primitives[0].mesh).clone()).unwrap();
    scene.add_node(Node::new(mesh, material));
    scene.set_camera(camera);
    let FrameOutcome::Rendered(stats) = engine.render_frame(Duration::ZERO).unwrap() else {
        panic!("reference failed to render");
    };
    assert!(stats.triangles > 0);
    engine.read_headless_pixels().unwrap()
}

fn packed_records(
    pack: &engine_render::streaming::Pack,
    index: &GeometryIndex,
    part: u32,
    source: &MeshData,
) {
    let page = GeometryPage::read(pack, index, part).unwrap();
    let remap = page.source_vertices().to_vec();
    let triangle_remap = page.source_triangles().to_vec();
    let (upload, _) = page.into_upload();
    let stride = source.layout.stride as usize;
    let vertex_bytes = stride * remap.len();
    for (&id, uploaded) in remap
        .iter()
        .zip(upload[..vertex_bytes].chunks_exact(stride))
    {
        let start = id as usize * stride;
        let record = &source.vertex_data[start..start + stride];
        for (orig, packed) in record
            .as_chunks::<4>()
            .0
            .iter()
            .zip(uploaded.as_chunks::<4>().0)
        {
            assert_eq!(u32::from_ne_bytes(*orig), u32::from_le_bytes(*packed));
        }
    }
    let source_triangles = source.triangles().collect::<Vec<_>>();
    for (&id, uploaded) in triangle_remap
        .iter()
        .zip(upload[vertex_bytes..].as_chunks::<12>().0)
    {
        let indices = uploaded.as_chunks::<4>().0;
        let triangle: [u32; 3] =
            std::array::from_fn(|i| remap[u32::from_le_bytes(indices[i]) as usize]);
        assert_eq!(triangle, source_triangles[id as usize]);
    }
}

#[test]
fn flat_texture_color_normal_tangent_and_mask_splits_reach_exact_source_pixels() {
    for channel in [
        Channel::Color,
        Channel::Mask,
        Channel::Uv,
        Channel::Normal,
        Channel::TangentDirection,
        Channel::TangentSign,
    ] {
        let coarse = flat_model(channel, false);
        let fine = flat_model(channel, true);
        let texture = channel.texture();
        let mut limits = GeometryLimits::default();
        limits.max_page_bytes = 390;
        let cooked = Cooked::write_with(
            &fine,
            &[AuthoredLevel {
                model: &coarse,
                splits: &[MeshSplits {
                    mesh: 0,
                    children: vec![vec![0, 1, 2]],
                }],
            }],
            limits,
            |manifest| texture.as_ref().map(|texture| texture.cook(manifest)),
        );
        let pack = cooked.open_file();
        let manifest = AssetManifest::read(&pack, ASSET, limits.manifest).unwrap();
        let index = GeometryIndex::read(&pack, ASSET, manifest.geometry.unwrap(), limits).unwrap();
        assert!(
            index.nodes().iter().all(|node| node.error == 0.0),
            "{channel:?}"
        );
        assert_eq!(index.pages().len(), 4, "{channel:?}");
        let ranges = index
            .pages()
            .iter()
            .enumerate()
            .map(|(i, part)| {
                let source = if i == 0 { &coarse } else { &fine };
                packed_records(&pack, &index, i as u32 + 1, &source.primitives[0].mesh);
                let entry = pack.entry(part.key.key).unwrap();
                (entry.offset, entry.stored)
            })
            .collect::<Vec<_>>();

        let source = FileSource::open(SOURCE, &cooked.pack).unwrap();
        let Some((mut player, log)) = player(source, &Limits::default()) else {
            return;
        };
        light(&mut player.engine);
        let close = camera(2.5);
        player.engine.scene_mut().set_lod_bias(0.004);
        player.set_camera(close);
        player.drain("flat-root").unwrap();
        let row = &player.geometry()[0];
        assert_eq!((row.active_pages, row.triangles), (1, 1), "{channel:?}");
        assert!(row.projected_error_px < 1.0, "{channel:?}");
        assert_eq!(content_reads(&log, &ranges), [0], "{channel:?}");
        let root = player.capture().unwrap();
        exact_image(&root, &reference(&coarse, close, texture.as_ref()));

        player.engine.scene_mut().set_lod_bias(1.0);
        player.drain("flat-leaves").unwrap();
        let row = &player.geometry()[0];
        assert_eq!((row.active_pages, row.triangles), (3, 3), "{channel:?}");
        assert_eq!(
            content_read_windows(&log, &ranges),
            [vec![0], vec![1, 2, 3]],
            "{channel:?}"
        );
        let leaves = player.capture().unwrap();
        exact_image(&leaves, &reference(&fine, close, texture.as_ref()));
        let clear = playback::CLEAR.to_srgb_u8();
        let covered = |image: &ImageData| {
            image
                .pixels
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|pixel| **pixel != clear)
                .count()
        };
        let diff = root
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(leaves.pixels.as_chunks::<4>().0)
            .filter(|(a, b)| a != b)
            .count();
        assert!(diff > 0, "{channel:?} changed no ordinary rendered pixels");
        if matches!(channel, Channel::Mask) {
            assert!(
                covered(&leaves) < covered(&root),
                "alpha changed no coverage"
            );
        } else {
            assert_eq!(
                covered(&leaves),
                covered(&root),
                "{channel:?} changed silhouette"
            );
        }
        println!(
            "appearance\tchannel={channel:?}\tdifferent_pixels={diff}\troot_coverage={}\tleaf_coverage={}",
            covered(&root),
            covered(&leaves)
        );
        player.check_idle().unwrap();
        player.unload().unwrap();
    }
}

fn receiver(engine: &mut Engine, local: bool) {
    engine.renderer_mut().set_settings(RenderSettings {
        shadow_map_size: if local { 0 } else { 256 },
        local_shadow_map_size: if local { 256 } else { 0 },
        depth_prepass: true,
        ..RenderSettings::default()
    });
    let scene = engine.scene_mut();
    scene.set_clear_color(playback::CLEAR);
    scene.set_camera(camera(2.5));
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.06));
    scene.set_shadows(ShadowSettings {
        distance: 8.0,
        cascades: 1,
        ..Default::default()
    });
    if local {
        scene.set_directional(DirectionalLight::new(-Vec3::Z, Color::WHITE, 0.0));
        let position = Vec3::new(4.5, 0.5, 2.4);
        scene.add_light(
            LocalLight::spot(position, -position, Color::WHITE, 24.0, 0.32, 0.56)
                .with_range(9.0)
                .with_shadows(true),
        );
    } else {
        scene.set_directional(DirectionalLight::new(
            Vec3::new(-1.8, -0.2, -1.0),
            Color::WHITE,
            1.9,
        ));
    }
    let mesh = scene
        .add_mesh(primitives::quad(Vec2::new(2.9, 2.2)))
        .unwrap();
    let material = scene
        .add_material(Material::pbr(Color::rgb(0.67, 0.52, 0.33)))
        .unwrap();
    scene.add_node(Node::new(mesh, material).with_cast_shadows(false));
}

fn receiver_reference(local: bool, source: Option<(&ModelData, &Texture)>) -> ImageData {
    let mut engine = playback::make_engine(SIZE, wgpu::Features::empty()).unwrap();
    receiver(&mut engine, local);
    if let Some((model, texture)) = source {
        let texture = texture.reference(&mut engine);
        let scene = engine.scene_mut();
        let caster = &model.primitives[0];
        let mesh = scene.add_mesh((*caster.mesh).clone()).unwrap();
        let material = scene
            .add_material(Material::from_desc(&model.materials[0], Some(texture)))
            .unwrap();
        scene.add_node(Node::new(mesh, material).with_transform(caster.transform));
    }
    let FrameOutcome::Rendered(stats) = engine.render_frame(Duration::ZERO).unwrap() else {
        panic!("ordinary receiver failed to render");
    };
    assert_eq!(stats.draw_calls, 1, "caster must stay off-camera");
    assert_eq!(stats.prepass_draw_calls, 1);
    assert_eq!(stats.shadow_draw_calls > 0, source.is_some() && !local);
    assert_eq!(stats.local_shadow_draw_calls > 0, source.is_some() && local);
    engine.read_headless_pixels().unwrap()
}

#[test]
fn off_camera_flat_caster_refines_from_each_shadow_domain_and_matches_independent_receiver() {
    let mut coarse = flat_model(Channel::Mask, false);
    let mut fine = flat_model(Channel::Mask, true);
    let transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(0.50),
        engine_core::math::Quat::IDENTITY,
        Vec3::new(2.25, 0.25, 1.2),
    );
    for model in [&mut coarse, &mut fine] {
        model.primitives[0].transform = transform;
        model.materials[0].double_sided = true;
    }
    let texture = Texture {
        format: TextureFormat::Rgba8UnormSrgb,
        role: TextureRole::BaseColor,
        size: 2,
        rgba: vec![
            255, 255, 255, 255, 255, 255, 255, 0, 255, 255, 255, 0, 255, 255, 255, 255,
        ],
    };
    let mut limits = GeometryLimits::default();
    limits.max_page_bytes = 390;
    let cooked = Cooked::write_with(
        &fine,
        &[AuthoredLevel {
            model: &coarse,
            splits: &[MeshSplits {
                mesh: 0,
                children: vec![vec![0, 1, 2]],
            }],
        }],
        limits,
        |manifest| Some(texture.cook(manifest)),
    );
    let pack = cooked.open_file();
    let manifest = AssetManifest::read(&pack, ASSET, limits.manifest).unwrap();
    let index = GeometryIndex::read(&pack, ASSET, manifest.geometry.unwrap(), limits).unwrap();
    let ranges = index
        .pages()
        .iter()
        .map(|part| {
            let entry = pack.entry(part.key.key).unwrap();
            (entry.offset, entry.stored)
        })
        .collect::<Vec<_>>();
    assert_eq!(ranges.len(), 4);
    // At the refined cut one layer reads six geometry ranges and one mask.
    let tight = Limits {
        uses: 7,
        ..Limits::default()
    };
    for local in [false, true] {
        let source = FileSource::open(SOURCE, &cooked.pack).unwrap();
        let Some((mut player, log)) = player(source, &tight) else {
            return;
        };
        receiver(&mut player.engine, local);
        player.engine.scene_mut().set_lod_bias(0.001);
        player.drain("off-camera-root").unwrap();
        assert_eq!(player.geometry()[0].triangles, 1);
        assert_eq!(content_reads(&log, &ranges), [0]);
        let texture_handle = player.instance.textures()[0];
        let image = player
            .engine
            .resident_info(texture_handle)
            .unwrap()
            .image
            .expect("an off-camera caster must request its actual mask");
        assert!(
            !image.visible_use,
            "a shadow read is not a camera color read"
        );
        let root = player.capture().unwrap();
        exact_image(&root, &receiver_reference(local, Some((&coarse, &texture))));
        let clear = receiver_reference(local, None);
        let shadowed = root
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(clear.pixels.as_chunks::<4>().0)
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            shadowed > 0,
            "the caster must change visible receiver pixels"
        );

        player.engine.scene_mut().set_lod_bias(1.0);
        player.drain("off-camera-leaves").unwrap();
        assert_eq!(player.geometry()[0].triangles, 3);
        assert_eq!(
            content_read_windows(&log, &ranges),
            [vec![0], vec![1, 2, 3]]
        );
        let stats = player.engine.geometry_stats().unwrap();
        assert_eq!(stats.main_draw_calls, 0);
        assert_eq!(stats.depth_draw_calls, 0);
        assert_eq!(stats.directional_shadow_draw_calls > 0, !local);
        assert_eq!(stats.local_shadow_draw_calls > 0, local);
        exact_image(
            &player.capture().unwrap(),
            &receiver_reference(local, Some((&fine, &texture))),
        );
        println!("appearance_caster\tlocal={local}\tvisible_receiver_difference={shadowed}");
        player.check_idle().unwrap();
        player.unload().unwrap();
    }
}
