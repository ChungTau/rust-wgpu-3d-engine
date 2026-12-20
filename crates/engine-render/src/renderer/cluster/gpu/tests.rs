#![cfg(test)]

use engine_core::glam::Vec3;
use wgpu::util::DeviceExt;

use super::*;
use crate::{Engine, EngineConfig, GpuConfig};

#[test]
fn metal_cull_writes_fixed_slots_and_authenticated_report_words() {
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
    let pipeline = Pipeline::create(device).expect("real WGSL pipeline");
    let layout = Layout {
        slots: 65,
        residents: 63,
        keys: 33,
        report_words: 6,
        row_start: 16,
        projection_start: 16 + 65 * 12,
        bit_start: 16 + 65 * 12 + 2 * 8,
        words: 16 + 65 * 12 + 2 * 8 + 2,
    };
    layout.check_device(&device.limits()).unwrap();
    assert_eq!(layout.groups(), 2);
    assert_eq!(
        Layout {
            slots: 63,
            ..layout
        }
        .groups(),
        1,
    );
    assert_eq!(
        Layout {
            slots: 64,
            ..layout
        }
        .groups(),
        1,
    );
    let one_short = wgpu::Limits {
        max_storage_buffer_binding_size: layout.table_bytes() - 1,
        ..device.limits()
    };
    assert!(matches!(
        layout.check_device(&one_short),
        Err(ClusterReason::Limit)
    ));

    let view = GpuView {
        vp: Mat4::IDENTITY,
        view: Mat4::IDENTITY,
        projection: Mat4::IDENTITY,
        extent: [64, 64],
        perspective: false,
        near: 0.1,
        bias: 1.0,
    };
    let front = Aabb::new(Vec3::new(-0.25, -0.25, 0.25), Vec3::new(0.25, 0.25, 0.5));
    let outside = Aabb::new(front.min + Vec3::X * 3.0, front.max + Vec3::X * 3.0);
    let marginal = Aabb::new(Vec3::new(1.000001, -0.25, 0.25), Vec3::new(1.01, 0.25, 0.5));
    let mut packed = Vec::new();
    push_floats(&mut packed, Mat4::IDENTITY.to_cols_array());
    for slot in 0..layout.residents {
        let bounds = match slot {
            1 => outside,
            2 => marginal,
            _ => front,
        };
        push_row(&mut packed, bounds, 0, CULL, [3 * slot, 3, 0, 0]);
    }
    push_row(&mut packed, front, 0, CULL | GEOMETRY, [0, 0, 0, 1]);
    push_row(&mut packed, outside, 0, CULL | GEOMETRY, [0, 0, 1, 1]);
    for _ in 0..2 {
        push_words(&mut packed, [1.0_f32.to_bits(), 0, 0, 0, 0, 0, 0, 0]);
    }
    push_words(&mut packed, [32, 2]);
    assert_eq!(packed.len() as u64, layout.table_bytes());
    assert_eq!(layout.params(view).len() as u64, PARAM_BYTES);
    let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("cluster test constants"),
        contents: &layout.params(view),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let table = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("cluster test slot table"),
        contents: &packed,
        usage: wgpu::BufferUsages::STORAGE,
    });
    let buffer = |size, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cluster kernel test"),
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    use wgpu::BufferUsages as Usage;
    let (args_size, report_size) = (layout.argument_bytes(), layout.feedback_bytes());
    let args = buffer(
        args_size,
        Usage::STORAGE | Usage::INDIRECT | Usage::COPY_SRC,
    );
    let report = buffer(
        report_size,
        Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
    );
    let gpu_readback = buffer(args_size + report_size, Usage::COPY_DST | Usage::MAP_READ);
    let command = pipeline.command(
        pipeline.bind(device, [&uniform, &table, &args, &report]),
        layout.groups(),
    );
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.clear_buffer(&report, 0, None);
    command.encode(&mut encoder);
    encoder.copy_buffer_to_buffer(&args, 0, &gpu_readback, 0, args_size);
    encoder.copy_buffer_to_buffer(&report, 0, &gpu_readback, args_size, report_size);
    engine.queue().submit([encoder.finish()]).unwrap();
    let slice = gpu_readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |result| result.expect("cluster map"));
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    {
        let bytes = slice.get_mapped_range().unwrap();
        let words: &[u32] = bytemuck::cast_slice(&bytes);
        let (records, tail) = words[..args_size as usize / 4].as_chunks::<5>();
        assert!(tail.is_empty());
        for (slot, record) in records.iter().enumerate() {
            let index = slot as u32;
            let expected = if index < layout.residents {
                [3, u32::from(index != 1), 3 * index, 0, 0]
            } else {
                [0; 5]
            };
            assert_eq!(*record, expected, "argument slot {slot}");
        }
        assert_eq!(&words[args_size as usize / 4..], &[0, 63, 62, 0, 0, 1]);
    }
    gpu_readback.unmap();
}
