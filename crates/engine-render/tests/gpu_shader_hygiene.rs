//! GPU test of the degenerate inputs of the prelude's guarded helpers:
//! `safe_normalize` of a zero vector and `light_sample` of a light at the
//! surface point give the +Z fallback and finite values, read back from an
//! `Rgba16Float` target (which keeps NaN and infinity, unlike 8-bit ones).

mod common;

use common::*;
use engine_render::prelude::*;
use engine_render::shader::SHADER_PRELUDE;
use engine_render::{OffscreenTarget, RenderSettings, padded_bytes_per_row};

const SIZE: u32 = 48;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Three vertical strips across the screen-filling quad: `safe_normalize`
/// of zero, then the direction and the radiance of a point light placed at
/// the surface point itself. The light's colour times 1 / 0.01^2 (the 1 cm
/// clamp of the falloff) is (1, 2, 3).
const PROBE_WGSL: &str = "
struct VertexOutput {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
};
@vertex
fn vs_main(@location(0) position: vec3<f32>, instance: InstanceInput) -> VertexOutput {
    let world = instance_model(instance) * vec4<f32>(position, 1.0);
    var out: VertexOutput;
    out.clip = frame.view_proj * world;
    out.world = world.xyz;
    return out;
}
@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    var light: LocalLight;
    light.position_range = vec4<f32>(in.world, 4.0);
    light.color_cone_scale = vec4<f32>(1e-4, 2e-4, 3e-4, 0.0);
    light.direction_cone_offset = vec4<f32>(0.0, 0.0, -1.0, 1.0);
    let sample = light_sample(light, in.world);
    if in.world.x < -0.34 {
        return vec4<f32>(safe_normalize(vec3<f32>(0.0)), 1.0);
    }
    if in.world.x < 0.34 {
        return vec4<f32>(sample.direction, 1.0);
    }
    return vec4<f32>(sample.radiance, 1.0);
}
";

/// The binary16 value `bits` as `f32`, or `None` for NaN and infinity.
fn finite_f16(bits: u16) -> Option<f32> {
    let exponent = (bits >> 10) & 0x1f;
    let mantissa = f32::from(bits & 0x3ff);
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    match exponent {
        0x1f => None,
        0 => Some(sign * mantissa * 2f32.powi(-24)),
        e => Some(sign * (1.0 + mantissa / 1024.0) * 2f32.powi(i32::from(e) - 15)),
    }
}

/// Reads back `target` as one RGBA value per pixel, row by row; panics on a
/// NaN or infinite channel.
fn read_rgba16f(engine: &Engine, target: &OffscreenTarget) -> Vec<[f32; 4]> {
    let (device, queue) = (engine.device(), engine.queue());
    let padded = padded_bytes_per_row(SIZE, 8);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hygiene readback"),
        size: u64::from(padded) * u64::from(SIZE),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_texture_to_buffer(
        target.texture().as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(SIZE),
            },
        },
        wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
    );
    let index = queue.submit([encoder.finish()]);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, |result| result.expect("map"));
    device
        .poll(wgpu::PollType::Wait {
            submission_index: index,
            timeout: None,
        })
        .expect("poll");
    let mapped = buffer.get_mapped_range(..).expect("mapped range");
    let mut texels = Vec::with_capacity((SIZE * SIZE) as usize);
    for (y, row) in mapped
        .chunks(padded as usize)
        .take(SIZE as usize)
        .enumerate()
    {
        for (x, texel) in row[..SIZE as usize * 8]
            .as_chunks::<8>()
            .0
            .iter()
            .enumerate()
        {
            let mut rgba = [0.0; 4];
            for (c, bytes) in texel.as_chunks::<2>().0.iter().enumerate() {
                let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
                rgba[c] = finite_f16(bits)
                    .unwrap_or_else(|| panic!("pixel ({x}, {y}) channel {c} = {bits:#06x}"));
            }
            texels.push(rgba);
        }
    }
    texels
}

#[track_caller]
fn assert_near(actual: [f32; 4], expected: [f32; 4], tolerance: f32, what: &str) {
    assert!(
        actual
            .iter()
            .zip(expected)
            .all(|(a, e)| (a - e).abs() <= tolerance),
        "{what}: {actual:?}, expected ~{expected:?}"
    );
}

#[test]
fn degenerate_helper_inputs_give_the_finite_fallback() {
    let Some(mut engine) = engine_with(
        SIZE,
        SIZE,
        RenderSettings {
            sample_count: 1,
            ..RenderSettings::default()
        },
    ) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let shader = scene
        .add_shader("hygiene-probe", &format!("{SHADER_PRELUDE}\n{PROBE_WGSL}"))
        .expect("shader");
    let mesh = scene
        .add_mesh(primitives::quad(Vec2::splat(2.0)))
        .expect("mesh");
    let material = scene
        .add_material(Material::custom(shader))
        .expect("material");
    scene.add_node(Node::new(mesh, material));

    let target = OffscreenTarget::new(engine.device(), SIZE, SIZE, FORMAT).expect("target");
    engine.render_to(&target).expect("render");
    let errors = engine.take_errors();
    assert!(errors.is_empty(), "{errors:?}");
    // Every texel, the strip edges included, is finite.
    let texels = read_rgba16f(&engine, &target);
    let at = |x: u32| texels[(SIZE / 2 * SIZE + x) as usize];
    let plus_z = [0.0, 0.0, 1.0, 1.0];
    assert_near(at(SIZE / 6), plus_z, 0.0, "safe_normalize(0)");
    assert_near(at(SIZE / 2), plus_z, 0.0, "light_sample direction");
    // binary16 keeps 11 significant bits.
    assert_near(
        at(SIZE * 5 / 6),
        [1.0, 2.0, 3.0, 1.0],
        3e-3,
        "light_sample radiance",
    );
}
