#![cfg(test)]

use super::clusters::cooked_pbr_quad;
use super::*;
use crate::shader::SHADER_PRELUDE;
use crate::streaming::cluster::{ClusterMode, ClusterOptions};
use crate::visibility::{VisibilityMode, VisibilityReason};

const VERTEX_INDEX: &str = "
struct Output {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) source_vertex: u32,
}
@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @builtin(vertex_index) source_vertex: u32,
    instance: InstanceInput,
) -> Output {
    var out: Output;
    out.clip = frame.view_proj * instance_model(instance) * vec4<f32>(position, 1.0);
    out.source_vertex = source_vertex;
    return out;
}
@fragment
fn fs_main(input: Output) -> @location(0) vec4<f32> {
    let local = input.source_vertex < 3u;
    return encode_output(select(vec4<f32>(0.0, 1.0, 0.0, 1.0), vec4<f32>(1.0, 0.0, 0.0, 1.0), local));
}
";

fn load_quad(engine: &mut Engine, with_slabs: bool) -> (CookedInstance, StreamHub) {
    engine.renderer_mut().set_settings(RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    });
    engine
        .scene_mut()
        .set_camera(Camera::orthographic(2.0, 0.1, 10.0).looking_at(
            Vec3::Z * 3.0,
            Vec3::ZERO,
            Vec3::Y,
        ));
    let local = engine.scene().lights().next().unwrap().0;
    engine.scene_mut().remove_light(local).unwrap();
    let (instance, hub) = load_pack_with_slabs(
        engine,
        cooked_pbr_quad(),
        SessionLimits::default(),
        with_slabs,
    );
    let start = Instant::now();
    loop {
        engine.service_streaming(32, 1 << 20);
        engine.render_to_image(64, 64).unwrap();
        if engine
            .geometry_info(instance.meshes()[0])
            .is_some_and(|info| info.active_pages == 2)
            && engine
                .resident_info(instance.textures()[0])
                .is_some_and(|texture| {
                    texture.state == crate::streaming::texture::TextureState::Resident
                })
        {
            break;
        }
        wait(start, "two geometry chunks and base texture");
    }
    (instance, hub)
}

fn render_counted(engine: &mut Engine) -> (Vec<u8>, u64) {
    let count = |engine: &Engine| engine.renderer().geometry_stats().unwrap().main_draw_calls;
    let before = count(engine);
    let image = engine.render_to_image(64, 64).unwrap().pixels;
    (image, count(engine) - before)
}

#[test]
fn slabs_preserve_custom_vertex_indices_and_cluster_fallback() {
    let (Some(mut standalone), Some(mut batched)) = (engine(), engine()) else {
        return;
    };
    let (control, _control_hub) = load_quad(&mut standalone, false);
    let (slabs, _slab_hub) = load_quad(&mut batched, true);

    let handle = batched.scene().resolve(slabs.meshes()[0]).unwrap();
    let cut = batched.renderer().geometry_cut().unwrap();
    let pages = cut.pages(handle).unwrap();
    let first = pages[0].candidate.gpu_binding().unwrap();
    let second = pages[1].candidate.gpu_binding().unwrap();
    assert!(std::ptr::eq(first.slab.unwrap(), second.slab.unwrap()));
    assert_eq!(first.page_indices.end, second.page_indices.start);
    assert_eq!(second.vertex_prefix, 3);
    drop(cut);

    // Both parts render the same as standalone geometry; R9
    // consumes its original index offsets and R10 declines the slab layout.
    let (expected, calls) = render_counted(&mut standalone);
    assert_eq!(calls, 2);
    let (actual, calls) = render_counted(&mut batched);
    assert_eq!(actual, expected);
    assert_eq!(calls, 1);
    let standalone_depth = geometry_depth(&standalone, control.meshes()[0]);
    assert!(
        standalone_depth
            .as_chunks::<4>()
            .0
            .iter()
            .any(|word| f32::from_le_bytes(*word) < 0.5)
    );
    assert_eq!(
        geometry_depth(&batched, slabs.meshes()[0]),
        standalone_depth
    );
    for mode in [ClusterMode::CpuOracle, ClusterMode::Indirect] {
        batched
            .set_cluster_options(ClusterOptions::new(mode))
            .unwrap();
        assert_eq!(batched.render_to_image(64, 64).unwrap().pixels, expected);
        assert_eq!(batched.cluster_stats().unwrap().effective, mode);
    }

    batched
        .set_visibility_mode(VisibilityMode::Visibility)
        .unwrap();
    assert_eq!(batched.render_to_image(64, 64).unwrap().pixels, expected);
    let visibility = batched.visibility_stats().unwrap();
    assert_eq!(
        visibility.effective,
        VisibilityMode::Forward,
        "{visibility:?}"
    );
    if cfg!(target_os = "macos") {
        assert_eq!(
            visibility.reason,
            VisibilityReason::Layout,
            "{visibility:?}"
        );
    }
    batched
        .set_visibility_mode(VisibilityMode::Disabled)
        .unwrap();
    batched
        .set_cluster_options(ClusterOptions::new(ClusterMode::Direct))
        .unwrap();

    for (engine, instance) in [(&mut standalone, &control), (&mut batched, &slabs)] {
        let scene = engine.scene_mut();
        let shader = scene
            .add_shader(
                "slab-local vertex index",
                &format!("{SHADER_PRELUDE}\n{VERTEX_INDEX}"),
            )
            .unwrap();
        let custom = scene
            .add_material(Material::custom(shader).with_params(vec![0; 32]))
            .unwrap();
        let node = scene.resolve(instance.nodes()[0]).unwrap();
        scene.set_node_material(node, custom).unwrap();
    }
    let expected = standalone.render_to_image(64, 64).unwrap().pixels;
    assert!(expected.as_chunks::<4>().0.iter().any(|rgba| rgba[0] > 200));
    assert!(expected.as_chunks::<4>().0.iter().all(|rgba| rgba[1] < 10));
    let (actual, calls) = render_counted(&mut batched);
    assert_eq!(actual, expected);
    assert_eq!(calls, 2);
    assert!(standalone.take_errors().is_empty());
    assert!(batched.take_errors().is_empty());
}

// Use the live paged draw encoder with a stored, readable depth target.
fn geometry_depth(engine: &Engine, mesh: Scoped<MeshHandle>) -> Vec<u8> {
    let device = engine.device();
    let extent = wgpu::Extent3d {
        width: 64,
        height: 64,
        depth_or_array_layers: 1,
    };
    let depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("geometry slab depth differential"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = depth.create_view(&Default::default());
    let row = extent.width * 4;
    let bytes = u64::from(row * extent.height);
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            "
            @vertex fn vs(@location(0) point: vec3<f32>) -> @builtin(position) vec4<f32> {
                return vec4<f32>(point.xy, 0.4 + point.x * 0.1 + point.y * 0.05, 1.0);
            }
        "
            .into(),
        ),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 48,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x3],
            })],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: None,
        multiview_mask: None,
        cache: None,
    });
    let renderer = engine.renderer();
    let cut = renderer.geometry_cut().unwrap();
    let mesh = engine.scene().resolve(mesh).unwrap().index();
    let Some(DrawMesh::Paged(draw)) = DrawMesh::resolve(&renderer.mirrors, Some(&cut), mesh) else {
        panic!("depth oracle needs a live paged mesh");
    };
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut pins = PassPins::default();
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&pipeline);
        let (_, triangles) = draw.encode(&mut pass, 0..1, &mut pins, false).unwrap();
        assert_eq!(triangles, 2);
    }
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            aspect: wgpu::TextureAspect::DepthOnly,
            ..depth.as_image_copy()
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &output,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(extent.height),
            },
        },
        extent,
    );
    engine.queue().submit([encoder.finish()]).unwrap();
    output
        .slice(..)
        .map_async(wgpu::MapMode::Read, |result| result.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    output.slice(..).get_mapped_range().unwrap().to_vec()
}
