#![cfg(test)]

use engine_core::{Camera, glam::Vec3};

use super::*;
use crate::{GpuConfig, GpuContext};

fn perspective(position: Vec3, size: [u32; 2]) -> View {
    let camera =
        Camera::perspective(1.0, 0.25, 256.0).looking_at(position, position - Vec3::Z, Vec3::Y);
    View::new(
        camera.view_matrix(),
        camera.projection_matrix(size[0] as f32 / size[1] as f32),
        size,
        camera.projection,
    )
    .unwrap()
}

fn record(position: Vec3, range: f32) -> LocalLightRecord {
    LocalLightRecord {
        position_range: [position.x, position.y, position.z, range],
        ..LocalLightRecord::default()
    }
}

#[test]
fn shape_and_capability_limits_are_checked_before_allocation() {
    assert_eq!(
        Shape::new([16_384; 2], 256, 16_384),
        Err(Fallback::GridLimit)
    );
    assert_eq!(Shape::new([4097, 33], 256, 128), Err(Fallback::GridLimit));
    let shape = Shape::new([641, 361], 256, 4096).unwrap();
    assert_eq!(shape.tiles, [11, 6]);
    assert_eq!(shape.extent(), [22, 96]);
    assert_eq!(shape.bytes(), 33_792);

    let mut limits = wgpu::Limits::default();
    let mut format =
        wgpu::TextureFormat::Rgba32Uint.guaranteed_format_features(wgpu::Features::empty());
    assert!(compute_supported(&limits, format));
    limits.max_compute_invocations_per_workgroup = 63;
    assert!(!compute_supported(&limits, format));
    limits.max_compute_invocations_per_workgroup = 64;
    limits.max_uniform_buffer_binding_size = 8192;
    assert!(!compute_supported(&limits, format));
    limits.max_uniform_buffer_binding_size = 16_384;
    format
        .allowed_usages
        .remove(wgpu::TextureUsages::STORAGE_BINDING);
    assert!(!compute_supported(&limits, format));
}

#[test]
fn bounds_cover_reachable_fragments_across_perspective_and_depth_boundaries() {
    let size = [1025, 737];
    let shape = Shape::new(size, 1, 4096).unwrap();
    for eye in [Vec3::ZERO, Vec3::new(1e6, -1e5, 1e4)] {
        let view = perspective(eye, size);
        let full = view.span(&record(eye, 0.0), shape);
        assert_eq!(full.cells(), shape.cells());
        assert_eq!(
            view.span(&record(eye + Vec3::Z * 20.0, 1.0), shape).cells(),
            0
        );
        let crossing = view.span(&record(eye + Vec3::Z * 0.3, 0.8), shape);
        assert_eq!(crossing.first[..2], [0, 0]);
        assert_eq!(crossing.last[..2], [shape.tiles[0] - 1, shape.tiles[1] - 1]);

        // Project points at and on both sides of tile/slice boundaries, with
        // the same f32 camera matrices and fragment reciprocal-W mapping.
        for depth in [0.26, 0.5, 1.0, 4.0, 16.0, 64.0, 200.0] {
            for ndc_x in [-0.99, -0.5, 0.0, 0.25, 0.99] {
                for ndc_y in [-0.98, -0.25, 0.0, 0.5, 0.98] {
                    let p = eye
                        + Vec3::new(
                            ndc_x * depth / view.projection.x_axis.x,
                            ndc_y * depth / view.projection.y_axis.y,
                            -depth,
                        );
                    let light = record(p + Vec3::new(0.25, -0.25, -0.25), 0.5);
                    let span = view.span(&light, shape);
                    let clip = (view.projection * view.view) * p.extend(1.0);
                    let ndc = clip.truncate() / clip.w;
                    let tile = |fraction: f32, axis: usize| {
                        let index = (fraction * size[axis] as f32 / TILE as f32) as u32;
                        index.min(shape.tiles[axis] - 1)
                    };
                    let cell = [
                        tile(ndc.x * 0.5 + 0.5, 0),
                        tile(-ndc.y * 0.5 + 0.5, 1),
                        ((-(1.0 / clip.w).log2() * view.log[0] + view.log[1]) as u32)
                            .min(SLICES - 1),
                    ];
                    assert!(
                        cell.iter()
                            .enumerate()
                            .all(|(i, &cell)| { span.first[i] <= cell && cell <= span.last[i] }),
                        "{p:?} at eye {eye:?} reached omitted cell {cell:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn gpu_mask_matches_every_cpu_texel_and_covers_all_bit_boundaries() {
    let mut config = GpuConfig::default();
    if cfg!(target_os = "macos") {
        config.backends = wgpu::Backends::METAL;
    }
    let context = match GpuContext::new_headless(&config) {
        Ok(context) => context,
        Err(error) if std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") => {
            eprintln!("SKIPPED (no GPU): {error}");
            return;
        }
        Err(error) => panic!("required GPU: {error}"),
    };
    let device = context.device();
    let size = [545, 227];
    let view = perspective(Vec3::ZERO, size);
    let mut records: Vec<_> = (0..256)
        .map(|i| {
            let x = ((i * 203) % 137) as f32 * 0.11 - 5.0;
            let y = ((i * 23) % 51) as f32 * 0.16 - 4.0;
            let z = ((i * 73) % 257) as f32 * -0.14 + 2.0;
            record(Vec3::new(x, y, z), 1.4)
        })
        .collect();
    for i in [31, 32, 127, 128, 255] {
        records[i] = record(Vec3::ZERO, 0.0);
    }
    let mut masks = Vec::new();
    let shape = Shape::new(
        size,
        records.len(),
        device.limits().max_texture_dimension_2d,
    )
    .unwrap();
    Bounds::new(view, shape, &records).compose(shape, &mut masks);
    let mut grid = ViewGrid::default();
    let mut uploads = UploadQueue::new();
    let prepared = grid
        .prepare(
            device,
            &mut uploads,
            view,
            &records,
            Mode::ViewGpu,
            &mut 0,
            &mut masks,
        )
        .unwrap()
        .unwrap();
    assert!(prepared.dispatch);

    let [width, height] = shape.extent();
    let stride = (width * TEXEL_BYTES).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let destination = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("view light mask readback"),
        size: u64::from(stride * height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    grid.encode(&mut encoder, None);
    encoder.copy_texture_to_buffer(
        grid.texture.as_ref().unwrap().texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &destination,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    uploads.flush(context.queue());
    context.queue().submit([encoder.finish()]).unwrap();
    let slice = destination.slice(..);
    slice.map_async(wgpu::MapMode::Read, |result| {
        result.expect("light masks mapped")
    });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = slice.get_mapped_range().unwrap();
    let bytes_per_row = (width * TEXEL_BYTES) as usize;
    for (actual, expected) in mapped
        .chunks_exact(stride as usize)
        .zip(masks.chunks_exact(width as usize))
    {
        assert_eq!(
            &actual[..bytes_per_row],
            bytemuck::cast_slice::<_, u8>(expected)
        );
        for cell in expected.as_chunks::<2>().0 {
            for i in [31, 32, 127, 128, 255] {
                assert_ne!(cell[i / 128][(i / 32) % 4] & (1 << (i % 32)), 0);
            }
        }
    }
    drop(mapped);
    destination.unmap();
}

#[test]
fn enabled_view_paths_preserve_forward_color_and_depth_with_and_without_prepass() {
    use crate::{Material, NoHooks, Node, OffscreenTarget, RenderSettings, Renderer, Scene};
    use engine_core::{Color, LocalLight, primitives};

    let context = match GpuContext::new_headless(&GpuConfig::default()) {
        Ok(context) => context,
        Err(error) if std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") => {
            eprintln!("SKIPPED (no GPU): {error}");
            return;
        }
        Err(error) => panic!("required GPU: {error}"),
    };
    let device = context.device();
    let queue = context.queue();
    let [width, height] = [193, 131];
    let stride = crate::offscreen::padded_bytes_per_row(width, 4) as usize;
    let target =
        OffscreenTarget::new(device, width, height, wgpu::TextureFormat::Rgba8UnormSrgb).unwrap();
    let depth = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("view lighting depth control"),
        size: (stride * height as usize) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut scene = Scene::new();
    scene.set_camera(Camera::default().looking_at(Vec3::Z * 5.0, Vec3::ZERO, Vec3::Y));
    let mesh = scene.add_mesh(primitives::cube(1.0)).unwrap();
    let material = scene.add_material(Material::pbr(Color::WHITE)).unwrap();
    scene.add_node(Node::new(mesh, material));
    scene.add_node(Node::new(mesh, material).with_transform(Mat4::from_translation(Vec3::Z)));
    for i in 0..64 {
        let point = Vec3::new((i / 8) as f32 - 3.0, (i % 8) as f32 - 3.0, 2.0);
        scene.add_light(LocalLight::point(point, Color::WHITE, 0.2).with_range(3.5));
    }
    let mut renderer = Renderer::new(device, RenderSettings::default());
    let mut uploads = UploadQueue::new();
    let mut reference = None;
    for depth_prepass in [false, true] {
        renderer.set_settings(RenderSettings {
            sample_count: 1,
            depth_prepass,
            ..RenderSettings::default()
        });
        for mode in [Mode::Exhaustive, Mode::ViewCpu, Mode::ViewGpu] {
            renderer.set_forward_lighting_mode(mode);
            renderer.static_index.city_test_depth = Some(depth.clone());
            let frame = renderer
                .encode(
                    device,
                    &mut scene,
                    &target.frame_target(),
                    &mut NoHooks,
                    &mut uploads,
                )
                .unwrap();
            assert_eq!(renderer.forward_lighting_report().unwrap().effective, mode);
            assert_eq!(frame.stats.prepass_draw_calls != 0, depth_prepass);
            uploads.flush(queue);
            queue.submit([frame.commands]).unwrap();
            let color = target.read_pixels(device, queue).unwrap().pixels;

            let slice = depth.slice(..);
            slice.map_async(wgpu::MapMode::Read, |result| {
                result.expect("camera depth mapped")
            });
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let mapped = slice.get_mapped_range().unwrap();
            let depths: Vec<_> = mapped
                .chunks_exact(stride)
                .flat_map(|row| row[..width as usize * 4].iter().copied())
                .collect();
            drop(mapped);
            depth.unmap();
            if let Some((ref_color, ref_depth)) = &reference {
                assert_eq!(&color, ref_color, "{mode:?} prepass={depth_prepass}");
                assert_eq!(&depths, ref_depth, "{mode:?} prepass={depth_prepass}");
            } else {
                let centre = (height as usize / 2 * width as usize + width as usize / 2) * 4;
                assert_ne!(depths[..4], depths[centre..centre + 4]);
                reference = Some((color, depths));
            }
        }
    }
}
