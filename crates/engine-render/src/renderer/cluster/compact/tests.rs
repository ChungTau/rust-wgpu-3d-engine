#![cfg(test)]

use wgpu::util::DeviceExt;

use super::*;
use crate::{Engine, EngineConfig, GpuConfig};

#[test]
fn metal_compaction_preserves_sparse_and_contiguous_indices_depth_and_empty_ranges() {
    let mut config = GpuConfig::default();
    if cfg!(target_os = "macos") {
        config.backends = wgpu::Backends::METAL;
    }
    let engine = match Engine::new_headless(&config, EngineConfig::default()) {
        Ok(engine) => engine,
        Err(error) if std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") => {
            eprintln!("SKIPPED (no GPU): {error}");
            return;
        }
        Err(error) => panic!("required GPU: {error}"),
    };
    let device = engine.device();
    let pipeline = Pipeline::new(device).unwrap();
    use wgpu::BufferUsages as Gpu;
    let init = |words: &[u32], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("compact workgroup test"),
            contents: bytemuck::cast_slice(words),
            usage,
        })
    };
    let retained = [1, 0, 1, 0, 0, 0, 0, 1, 1];
    let frozen_words: Vec<_> = retained
        .iter()
        .enumerate()
        .flat_map(|(slot, &live)| [3, live, (slot as u32 % 3) * 3, 0, 0])
        .collect();
    let frozen = init(&frozen_words, Gpu::STORAGE);
    let source_words: Vec<_> = [u32::MAX; 3].into_iter().chain(0..27).collect();
    let source = init(&source_words, Gpu::STORAGE | Gpu::INDEX);
    let argument_words = 30;
    let index_words = 27;
    let mut config_words = Vec::new();
    for (slot, bases, output) in [
        (0, &[3, 3, 3, 12][..], 0),
        (4, &[12, 12][..], 12),
        (6, &[21, 21, 21][..], 18),
    ] {
        let count = bases.len() as u32;
        let group = config_words.len() / (CONFIG_BYTES as usize / 4);
        config_words.extend([
            slot,
            count,
            output,
            count * 3,
            group as u32,
            argument_words,
            3,
        ]);
        config_words.extend(bases);
        config_words.resize((group + 1) * (CONFIG_BYTES as usize / 4), 0);
    }
    let config = init(&config_words, Gpu::STORAGE);
    let scratch_size = u64::from(argument_words + index_words) * 4;
    let make = |size, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("compact GPU readback"),
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let scratch = make(
        scratch_size,
        Gpu::STORAGE | Gpu::INDIRECT | Gpu::INDEX | Gpu::COPY_SRC,
    );
    let buffers = [&frozen, &source, &config, &scratch];
    let entries = std::array::from_fn::<_, 4, _>(|index| wgpu::BindGroupEntry {
        binding: index as u32,
        resource: buffers[index].as_entire_binding(),
    });
    let binding = Binding {
        group: device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("compact GPU workgroups"),
            layout: &pipeline.layout,
            entries: &entries,
        }),
        count: 3,
    };
    let mut encoder = device.create_command_encoder(&Default::default());
    Command {
        pipeline: pipeline.pipeline,
        bindings: vec![binding],
    }
    .encode(&mut encoder);

    let size = wgpu::Extent3d {
        width: 64,
        height: 16,
        depth_or_array_layers: 1,
    };
    let depth_bytes = u64::from(size.width * size.height * 4);
    let readback = make(
        scratch_size + depth_bytes * 2,
        Gpu::COPY_DST | Gpu::MAP_READ,
    );
    let depth_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("compact depth differential"),
        source: wgpu::ShaderSource::Wgsl("
            @vertex fn main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
                let corners = array<vec2f, 3>(
                    vec2f(-0.8, -0.8), vec2f(0.3, -0.8), vec2f(-0.3, 0.8)
                );
                let triangle = index / 3u;
                let shift = f32(triangle % 3u) * 0.25;
                return vec4f(corners[index % 3u] + vec2f(shift, 0.0), 0.2 + f32(triangle) * 0.05, 1.0);
            }
        ".into()),
    });
    let depth_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("compact depth comparison"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &depth_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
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
    for (index, compact) in [false, true].into_iter().enumerate() {
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("compact depth readback"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            texture_binding_view_dimension: None,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = depth.create_view(&Default::default());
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
            pass.set_pipeline(&depth_pipeline);
            if compact {
                for group in 0..3 {
                    let offset = group * 2 * ARG_BYTES;
                    pass.set_index_buffer(source.slice(12..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed_indirect(&scratch, offset);
                    pass.set_index_buffer(
                        scratch.slice(u64::from(argument_words) * 4..),
                        wgpu::IndexFormat::Uint32,
                    );
                    pass.draw_indexed_indirect(&scratch, offset + ARG_BYTES);
                }
            } else {
                pass.set_index_buffer(source.slice(12..), wgpu::IndexFormat::Uint32);
                for (slot, active) in retained.into_iter().enumerate() {
                    if active != 0 {
                        let start = slot as u32 * 3;
                        pass.draw_indexed(start..start + 3, 0, 0..1);
                    }
                }
            }
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                aspect: wgpu::TextureAspect::DepthOnly,
                ..depth.as_image_copy()
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: scratch_size + index as u64 * depth_bytes,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(size.height),
                },
            },
            size,
        );
    }
    encoder.copy_buffer_to_buffer(&scratch, 0, &readback, 0, scratch_size);
    engine.queue().submit([encoder.finish()]).unwrap();
    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |result| result.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = slice.get_mapped_range().unwrap();
    let (words, depth) = bytes.split_at(scratch_size as usize);
    let words: &[u32] = bytemuck::cast_slice(words);
    assert_eq!(
        &words[..argument_words as usize],
        &[
            0, 0, 0, 0, 0, 6, 1, 0, 0, 0, // Sparse survivors are packed in order.
            0, 0, 0, 0, 0, 0, 0, 12, 0, 0, // All culled.
            6, 1, 21, 0, 0, 0, 0, 18, 0, 0, // Contiguous subrange, zero copied words.
        ],
    );
    assert_eq!(
        &words[argument_words as usize..argument_words as usize + 6],
        &[0, 1, 2, 6, 7, 8]
    );
    assert!(
        words[argument_words as usize + 6..]
            .iter()
            .all(|&value| value == 0)
    );
    let (control, actual) = depth.split_at(depth_bytes as usize);
    assert!(
        control
            .as_chunks::<4>()
            .0
            .iter()
            .any(|word| f32::from_le_bytes(*word) < 0.9)
    );
    assert_eq!(actual, control);
}
