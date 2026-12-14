//! GPU tests of per-node immediate data (`var<immediate>`).

mod common;

use common::*;
use engine_render::prelude::*;
use engine_render::{GpuError, ImmediateData, RenderMode, SceneError, ShaderError};

/// Colours each node from its immediate data: `color + add`.
const IMMEDIATE_WGSL: &str = r#"
struct Frame {
    view_proj: mat4x4<f32>,
};
@group(0) @binding(0) var<uniform> frame: Frame;

struct Immediates {
    color: vec4<f32>,
    add: vec4<f32>,
};
var<immediate> imm: Immediates;

@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @location(11) m0: vec4<f32>,
    @location(12) m1: vec4<f32>,
    @location(13) m2: vec4<f32>,
    @location(14) m3: vec4<f32>,
) -> @builtin(position) vec4<f32> {
    return frame.view_proj * mat4x4<f32>(m0, m1, m2, m3) * vec4<f32>(position, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return imm.color + imm.add;
}
"#;

const SIZE: u32 = 64;

/// A headless engine with `immediate_size` bytes of immediate data, or
/// `None` (test skipped) without a GPU or without immediate data support.
/// Metal always supports it, so there it is never skipped.
fn engine_with_immediates(immediate_size: u32) -> Option<Engine> {
    let gpu = GpuConfig {
        immediate_size,
        ..GpuConfig::default()
    };
    let config = EngineConfig {
        mode: RenderMode::OnDemand,
        headless_size: (SIZE, SIZE),
        ..EngineConfig::default()
    };
    match Engine::new_headless(&gpu, config) {
        Ok(engine) => Some(engine),
        Err(RenderError::Gpu(GpuError::RequestDevice(message)))
            if message.contains("immediate") && !cfg!(target_vendor = "apple") =>
        {
            eprintln!("SKIPPED (no immediate data support): {message}");
            None
        }
        // No adapter at all: skipped (or failed with W3D_REQUIRE_GPU=1).
        Err(_) => engine(SIZE, SIZE).map(|_| panic!("engine creation failed with immediates")),
    }
}

fn quad() -> MeshData {
    MeshBuilder::new()
        .positions(&[
            [-0.15, -0.15, 0.0],
            [0.15, -0.15, 0.0],
            [0.15, 0.15, 0.0],
            [-0.15, 0.15, 0.0],
        ])
        .indices_u16(&[0, 1, 2, 0, 2, 3])
        .build()
        .expect("mesh")
}

fn data(values: &[f32]) -> ImmediateData {
    ImmediateData::new(bytemuck::cast_slice(values).to_vec()).expect("immediate data")
}

fn at(x: f32, y: f32) -> Mat4 {
    Mat4::from_translation(Vec3::new(x, y, 0.0))
}

/// Pixel coordinate of world `v` (-1..1) in the 64×64 orthographic view.
fn pixel(v: f32) -> u32 {
    ((v + 1.0) * 0.5 * SIZE as f32) as u32
}

fn draw(engine: &mut Engine) -> (RenderStats, ImageData) {
    let target = OffscreenTarget::new(
        engine.device(),
        SIZE,
        SIZE,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .expect("target");
    let stats = engine.render_to(&target).expect("render");
    let image = target
        .read_pixels(engine.device(), engine.queue())
        .expect("readback");
    (stats, image)
}

#[test]
fn nodes_sharing_mesh_and_material_get_their_own_immediate_data() {
    let Some(mut engine) = engine_with_immediates(32) else {
        return;
    };
    assert!(engine.context().capabilities().max_immediate_size >= 32);
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::WHITE);
    let shader = scene
        .add_shader("immediates", IMMEDIATE_WGSL)
        .expect("valid shader");
    let mesh = scene.add_mesh(quad()).expect("mesh");
    let material = scene
        .add_material(Material::custom(shader))
        .expect("material");
    let node = |transform| Node::new(mesh, material).with_transform(transform);
    // Full block: red split across both members.
    let red = scene.add_node(
        node(at(-0.6, 0.0)).with_immediates(data(&[0.5, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0])),
    );
    // No data: the whole block is zero.
    scene.add_node(node(at(0.0, 0.0)));
    // Half the block: `add` is zero.
    let green = scene.add_node(node(at(0.6, 0.0)).with_immediates(data(&[0.0, 1.0, 0.0, 1.0])));
    // Two instances sharing one node's data draw in one call.
    scene.add_node(
        node(Mat4::IDENTITY)
            .with_instances(vec![
                InstanceTransform::new(at(-0.6, 0.6)),
                InstanceTransform::new(at(0.6, 0.6)),
            ])
            .with_immediates(data(&[0.0, 0.0, 1.0, 1.0])),
    );
    // Another plain node: merges with the first one.
    scene.add_node(node(at(0.0, -0.6)));

    let (stats, image) = draw(&mut engine);
    save_png("immediates", &image);
    assert!(engine.take_errors().is_empty());
    let mid = pixel(0.0);
    let top = SIZE - 1 - pixel(0.6);
    let bottom = SIZE - 1 - pixel(-0.6);
    assert_px(&image, pixel(-0.6), mid, [255, 0, 0], 1);
    assert_px(&image, pixel(0.0), mid, [0, 0, 0], 1);
    assert_px(&image, pixel(0.6), mid, [0, 255, 0], 1);
    assert_px(&image, pixel(-0.6), top, [0, 0, 255], 1);
    assert_px(&image, pixel(0.6), top, [0, 0, 255], 1);
    assert_px(&image, pixel(0.0), bottom, [0, 0, 0], 1);
    assert_px(&image, pixel(0.0), top, [255, 255, 255], 1);
    // Plain pair, red, green, blue pair.
    assert_eq!(stats.draw_calls, 4);
    assert_eq!(stats.instances, 6);
    assert_eq!(stats.immediate_writes, 4);
    assert_eq!(stats.nodes_skipped, 0);

    // Changing a node's data shows on the next frame; equal data is no
    // change.
    let scene = engine.scene_mut();
    let yellow = data(&[1.0, 1.0, 0.0, 1.0]);
    assert_eq!(
        scene.set_node_immediates(green, Some(yellow.clone())),
        Ok(true)
    );
    assert_eq!(scene.set_node_immediates(green, Some(yellow)), Ok(false));
    // Data longer than the shader's block: the node is skipped.
    let too_long = data(&[1.0; 12]);
    assert_eq!(scene.set_node_immediates(red, Some(too_long)), Ok(true));
    let (stats, image) = draw(&mut engine);
    assert_px(&image, pixel(0.6), mid, [255, 255, 0], 1);
    assert_px(&image, pixel(-0.6), mid, [255, 255, 255], 1);
    assert_eq!(stats.nodes_skipped, 1);
    assert_eq!(stats.draw_calls, 3);
    assert!(engine.take_errors().is_empty());
}

#[test]
fn shaders_need_a_device_with_enough_immediate_data() {
    // 16 bytes enabled, the shader's block is 32.
    let Some(mut engine) = engine_with_immediates(16) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    let shader = scene
        .add_shader("immediates", IMMEDIATE_WGSL)
        .expect("the shader itself is valid");
    let mesh = scene.add_mesh(quad()).expect("mesh");
    let material = scene
        .add_material(Material::custom(shader))
        .expect("material");
    scene.add_node(Node::new(mesh, material));
    let (stats, _) = draw(&mut engine);
    assert_eq!(stats.nodes_skipped, 1);
    assert_reports_missing_room(engine.take_errors());
    // Reported once, not every frame.
    draw(&mut engine);
    assert!(engine.take_errors().is_empty());
}

#[test]
fn immediate_data_is_off_by_default() {
    let Some(mut engine) = engine(SIZE, SIZE) else {
        return;
    };
    assert_eq!(engine.context().capabilities().max_immediate_size, 0);
    let scene = engine.scene_mut();
    let shader = scene
        .add_shader("immediates", IMMEDIATE_WGSL)
        .expect("valid shader");
    let mesh = scene.add_mesh(quad()).expect("mesh");
    let material = scene
        .add_material(Material::custom(shader))
        .expect("material");
    scene.add_node(Node::new(mesh, material));
    let (stats, _) = draw(&mut engine);
    assert_eq!(stats.nodes_skipped, 1);
    assert_reports_missing_room(engine.take_errors());
}

/// The shader is reported with a hint to enable immediate data, and its
/// material as unusable; nothing else (no device validation error).
fn assert_reports_missing_room(errors: Vec<RenderError>) {
    assert_eq!(errors.len(), 2, "{errors:?}");
    assert!(
        errors.iter().any(|e| matches!(
            e,
            RenderError::Shader(ShaderError::Interface { message, .. })
                if message.contains("GpuConfig::immediate_size")
        )),
        "{errors:?}"
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, RenderError::Scene(SceneError::InvalidMaterial(_)))),
        "{errors:?}"
    );
}

#[test]
fn invalid_immediate_sizes_are_rejected_at_device_creation() {
    for size in [6, 260] {
        let gpu = GpuConfig {
            immediate_size: size,
            ..GpuConfig::default()
        };
        match GpuContext::new_headless(&gpu) {
            Err(GpuError::RequestDevice(message)) => {
                assert!(message.contains("immediate_size"), "{message}");
            }
            Err(GpuError::NoAdapter(_)) => {
                // No GPU: covered by the other tests' skip handling.
                if context().is_none() {
                    return;
                }
                panic!("no adapter with immediate_size {size}");
            }
            other => panic!("immediate_size {size}: {other:?}"),
        }
    }
}
