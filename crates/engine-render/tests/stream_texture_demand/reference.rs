//! Upload the exact mip interval directly to wgpu and bind the five maps with
//! a public custom material. A fresh Renderer draws through the regular path.
//! Share the baseline PBR lighting math, with independent binding and decoding.

use std::sync::Arc;

use engine_core::ImageData;
use engine_render::PBR_FLAG_NORMAL_MAP;
use engine_render::shader::PBR_WGSL;
use engine_render::streaming::Pack;
use engine_render::streaming::codec::Decode;
use engine_render::streaming::ktx2::{self, PackedTexture};
use engine_render::streaming::manifest::{
    AssetManifest, Limits, Sampler, TextureVariant, WrapMode,
};
use engine_render::{
    Engine, Material, NoHooks, Node, OffscreenTarget, RawBindGroup, Renderer, Scene, UploadQueue,
    wgpu,
};

pub(crate) fn draw(
    engine: &Engine,
    pack: &Pack,
    manifest: &AssetManifest,
    choice: usize,
    base: u32,
) -> ImageData {
    let device = engine.device();
    let mut scene = Scene::new();
    scene.set_camera(*engine.scene().camera());
    scene.set_clear_color(engine.scene().clear_color());
    scene.set_ambient(*engine.scene().ambient());
    scene.set_directional(*engine.scene().directional());
    let variants: Vec<_> = manifest
        .textures
        .iter()
        .map(|tex| *tex.candidates().nth(choice).unwrap())
        .collect();
    let views: Vec<_> = variants
        .iter()
        .map(|&variant| preload(engine, pack, variant, base))
        .collect();
    let shader = scene
        .add_shader(
            "independent preloaded PBR",
            &reference_shader(
                variants[2].encoding.validate_native().unwrap().decode == Decode::NormalXyUnorm,
            ),
        )
        .unwrap();
    let layout_entries: Vec<_> = (1..=10)
        .map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: if binding % 2 == 0 {
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)
            } else {
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                }
            },
            count: None,
        })
        .collect();
    let layout = Arc::new(
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("independent reference layout"),
            entries: &layout_entries,
        }),
    );
    let materials: Vec<_> = manifest
        .materials
        .iter()
        .map(|authored| {
            let binding = authored.bindings;
            let maps = [
                binding.base_color,
                binding.metallic_roughness,
                binding.normal,
                binding.occlusion,
                binding.emissive,
            ]
            .map(Option::unwrap);
            let samplers = maps.map(|map| sampler(device, map.sampler));
            let entries: Vec<_> = maps
                .iter()
                .zip(samplers.iter())
                .enumerate()
                .flat_map(|(index, (map, sampler))| {
                    [
                        wgpu::BindGroupEntry {
                            binding: 2 * index as u32 + 1,
                            resource: wgpu::BindingResource::TextureView(
                                &views[map.texture as usize],
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2 * index as u32 + 2,
                            resource: wgpu::BindingResource::Sampler(sampler),
                        },
                    ]
                })
                .collect();
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("independent reference material"),
                layout: &layout,
                entries: &entries,
            });
            let authored = Material::from_desc(&authored.factors, None);
            let mut params = authored.pbr_params().unwrap();
            params.flags |= PBR_FLAG_NORMAL_MAP;
            scene
                .add_material(
                    Material::custom(shader)
                        .with_render_state(authored.render_state)
                        .with_params_pod(&params)
                        .with_raw_bind_group(RawBindGroup::new(layout.clone(), Arc::new(group))),
                )
                .unwrap()
        })
        .collect();
    let geometry = manifest
        .geometry
        .unwrap()
        .read(pack, manifest.key, Limits::default())
        .unwrap();
    let model = geometry.to_model(manifest, Limits::default()).unwrap();
    let mesh = scene.add_mesh((*model.primitives[0].mesh).clone()).unwrap();
    for primitive in model.primitives {
        scene.add_node(
            Node::new(mesh, materials[primitive.material.unwrap()])
                .with_transform(primitive.transform),
        );
    }
    let (width, height) = engine.size();
    let target =
        OffscreenTarget::new(device, width, height, engine.config().headless_format).unwrap();
    let mut renderer = Renderer::new(device, engine.config().render);
    let mut uploads = UploadQueue::new();
    let frame = renderer
        .encode(
            device,
            &mut scene,
            &target.frame_target(),
            &mut NoHooks,
            &mut uploads,
        )
        .unwrap();
    assert_eq!(frame.stats.nodes_drawn, 3);
    assert_eq!(frame.stats.nodes_skipped, 0);
    uploads.flush(engine.queue());
    engine
        .queue()
        .submit([frame.commands])
        .expect("reference submission");
    target.read_pixels(device, engine.queue()).unwrap()
}

fn sampler(device: &wgpu::Device, authored: Sampler) -> wgpu::Sampler {
    let address = |wrap| match wrap {
        WrapMode::Repeat => wgpu::AddressMode::Repeat,
        WrapMode::MirroredRepeat => wgpu::AddressMode::MirrorRepeat,
        WrapMode::ClampToEdge => wgpu::AddressMode::ClampToEdge,
    };
    // The shared fixture deliberately uses nearest min, mag and mip filters.
    device.create_sampler(&wgpu::SamplerDescriptor {
        address_mode_u: address(authored.wrap_s),
        address_mode_v: address(authored.wrap_t),
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    })
}

fn preload(engine: &Engine, pack: &Pack, variant: TextureVariant, base: u32) -> wgpu::TextureView {
    let file = PackedTexture::open(
        pack,
        variant.key,
        variant.encoding,
        variant.blob_len,
        ktx2::Limits::default(),
    )
    .unwrap();
    let format = variant.encoding.validate_native().unwrap().format;
    let width = variant.base_dimensions[0] >> base;
    let height = variant.base_dimensions[1] >> base;
    let levels = file.metadata().levels().len() as u32 - base;
    let (block_width, block_height) = format.block_dimensions();
    let texture = engine.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("diagnostic preloaded mip chain"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: format.wgpu_format().unwrap(),
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    for local in 0..levels {
        let entry = file.mip_entry((local + base) as usize).unwrap();
        let cols = (width >> local).max(1).div_ceil(block_width);
        let rows = (height >> local).max(1).div_ceil(block_height);
        let mut bytes = vec![0; (cols * rows * format.block_bytes()) as usize];
        pack.read_into(entry.key, &mut bytes).unwrap();
        engine.queue().write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: local,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(cols * format.block_bytes()),
                rows_per_image: Some(rows),
            },
            wgpu::Extent3d {
                width: cols * block_width,
                height: rows * block_height,
                depth_or_array_layers: 1,
            },
        );
    }
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

fn reference_shader(normal_xy: bool) -> String {
    let mut shader = PBR_WGSL.to_owned();
    for binding in 1..=8 {
        shader = shader.replace(
            &format!("@group(1) @binding({binding})"),
            &format!("@group(2) @binding({binding})"),
        );
    }
    shader.push_str(
        "\n@group(2) @binding(9) var ref_emission: texture_2d<f32>;
@group(2) @binding(10) var ref_emission_sampler: sampler;\n",
    );
    shader = shader.replace(
        "let texel = textureSample(base_texture, base_sampler, in.uv);",
        "let texel = textureSample(base_texture, base_sampler, in.uv);
         let ref_emissive = textureSample(ref_emission, ref_emission_sampler, in.uv).rgb * material.emissive.rgb;",
    );
    shader = shader.replace(
        "direct + ambient + material.emissive.rgb",
        "direct + ambient + ref_emissive",
    );
    if normal_xy {
        shader = shader.replace(
            "var m = textureSample(normal_texture, normal_sampler, in.uv).xyz * 2.0 - vec3<f32>(1.0);",
            "let rg = textureSample(normal_texture, normal_sampler, in.uv).rg * 2.0 - 1.0;
             var m = vec3<f32>(rg, sqrt(max(1.0 - dot(rg, rg), 0.0)));",
        );
    }
    shader
}
