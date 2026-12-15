//! GPU tests of the experimental MSL fragment stage and programmable
//! blending (`BlendMode::Programmable`): a fragment function that reads the
//! colour already in the target with `[[color(0)]]`.

mod common;

use common::*;
use engine_render::prelude::*;
use engine_render::shader::ValidatedShader;
use engine_render::{BlendMode, GpuError, RenderMode, ShaderError};

/// Vertex stage and interface: the material's `color` parameter and the
/// instance tint reach the fragment stage.
const DIFFERENCE_WGSL: &str = r#"
struct Frame {
    view_proj: mat4x4<f32>,
};
@group(0) @binding(0) var<uniform> frame: Frame;

struct Params {
    color: vec4<f32>,
};
@group(1) @binding(0) var<uniform> params: Params;

struct VertexOutput {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) tint: vec4<f32>,
};

@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @location(11) m0: vec4<f32>,
    @location(12) m1: vec4<f32>,
    @location(13) m2: vec4<f32>,
    @location(14) m3: vec4<f32>,
    @location(15) tint: vec4<f32>,
) -> VertexOutput {
    var out: VertexOutput;
    out.clip = frame.view_proj * mat4x4<f32>(m0, m1, m2, m3) * vec4<f32>(position, 1.0);
    out.tint = tint;
    return out;
}
"#;

/// Difference blend, `|color × tint − dst|`, which fixed-function blending
/// cannot do. Fragment slots: `buffer(0)` frame globals, `buffer(1)` the
/// material parameters.
const DIFFERENCE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Params {
    float4 color;
};

struct FragmentInput {
    float4 tint [[user(loc0), flat]];
};

fragment float4 fs_main(FragmentInput in [[stage_in]],
                        float4 dst [[color(0)]],
                        constant Params& params [[buffer(1)]]) {
    return float4(abs(params.color.rgb * in.tint.rgb - dst.rgb), 1.0);
}
"#;

const SIZE: u32 = 64;

fn config() -> EngineConfig {
    EngineConfig {
        mode: RenderMode::OnDemand,
        headless_size: (SIZE, SIZE),
        ..EngineConfig::default()
    }
}

/// A headless engine with passthrough shaders, or `None` (test skipped)
/// without a GPU or without them. Metal always has them, so there it is
/// never skipped.
fn engine_with_passthrough() -> Option<Engine> {
    let gpu = GpuConfig {
        passthrough_shaders: true,
        ..GpuConfig::default()
    };
    match Engine::new_headless(&gpu, config()) {
        Ok(engine) => {
            if !engine.context().capabilities().msl_fragment_shaders
                && !cfg!(target_vendor = "apple")
            {
                eprintln!("SKIPPED (not Metal)");
                return None;
            }
            Some(engine)
        }
        Err(RenderError::Gpu(GpuError::RequestDevice(message)))
            if message.contains("passthrough") && !cfg!(target_vendor = "apple") =>
        {
            eprintln!("SKIPPED (no passthrough shaders): {message}");
            None
        }
        Err(_) => engine(SIZE, SIZE).map(|_| panic!("engine creation failed with passthrough")),
    }
}

fn quad() -> MeshData {
    MeshBuilder::new()
        .positions(&[
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
        ])
        .indices_u16(&[0, 1, 2, 0, 2, 3])
        .build()
        .expect("mesh")
}

/// Placement of a quad spanning `x0..x1` horizontally and `-0.5..0.5`
/// vertically, at depth `z`.
fn span(x0: f32, x1: f32, z: f32) -> Mat4 {
    Mat4::from_translation(Vec3::new((x0 + x1) / 2.0, 0.0, z))
        * Mat4::from_scale(Vec3::new(x1 - x0, 1.0, 1.0))
}

/// Pixel column of world `x` (-1..1) in the 64×64 orthographic view.
fn column(x: f32) -> u32 {
    ((x + 1.0) * 0.5 * SIZE as f32) as u32
}

/// Renders to a linear `Rgba8Unorm` target, so the stored bytes are the
/// shader's output (the built-in shaders sRGB-encode for such targets; the
/// colours they draw here are 0 or 1, which encoding keeps).
fn draw(engine: &mut Engine) -> (RenderStats, ImageData) {
    let target = OffscreenTarget::new(engine.device(), SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm)
        .expect("target");
    let stats = engine.render_to(&target).expect("render");
    let image = target
        .read_pixels(engine.device(), engine.queue())
        .expect("readback");
    (stats, image)
}

fn difference_material(scene: &mut Scene) -> MaterialHandle {
    // SAFETY: DIFFERENCE_MSL is a correct fragment stage for DIFFERENCE_WGSL: `fs_main` reads
    // `user(loc0)` (the flat tint) and the material parameters at buffer(1), within bounds.
    let shader = unsafe {
        scene.add_shader_with_msl_fragment("difference", DIFFERENCE_WGSL, DIFFERENCE_MSL)
    }
    .expect("valid shader");
    scene
        .add_material(
            Material::custom(shader)
                .with_params_pod(&[0.25f32, 0.5, 0.75, 1.0])
                .with_blend(BlendMode::Programmable),
        )
        .expect("material")
}

#[test]
fn an_msl_fragment_stage_blends_with_what_the_target_holds() {
    let Some(mut engine) = engine_with_passthrough() else {
        return;
    };
    assert!(engine.context().capabilities().msl_fragment_shaders);
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    // Components of 0 or 1: the engine sRGB-encodes the clear colour for a
    // linear target, which keeps them.
    scene.set_clear_color(Color::new(1.0, 0.0, 0.0, 1.0));
    let mesh = scene.add_mesh(quad()).expect("mesh");
    let green = scene
        .add_material(Material::unlit(Color::new(0.0, 1.0, 0.0, 1.0)))
        .expect("material");
    let difference = difference_material(scene);
    // Opaque green on the left half, then two programmable quads, the
    // nearer one (drawn last) over part of the farther one.
    scene.add_node(Node::new(mesh, green).with_transform(span(-1.0, 0.0, -0.1)));
    scene.add_node(Node::new(mesh, difference).with_transform(span(-0.5, 0.5, 0.0)));
    scene.add_node(Node::new(mesh, difference).with_transform(span(0.25, 0.75, 0.1)));

    let (stats, image) = draw(&mut engine);
    save_png("programmable_blend", &image);
    assert!(engine.take_errors().is_empty());
    assert_eq!(stats.nodes_drawn, 3);
    let row = SIZE / 2;
    // c = (0.25, 0.5, 0.75); each programmable draw writes |c − dst|.
    assert_px(&image, column(-0.75), row, [0, 255, 0], 1); // green only
    assert_px(&image, column(-0.25), row, [64, 128, 191], 1); // |c − green|
    assert_px(&image, column(0.1), row, [191, 128, 191], 1); // |c − clear|
    assert_px(&image, column(0.4), row, [128, 0, 0], 1); // |c − |c − clear||
    assert_px(&image, column(0.9), row, [255, 0, 0], 1); // clear only
}

#[test]
fn msl_fragment_stages_need_passthrough_shaders() {
    let Some(mut engine) = engine(SIZE, SIZE) else {
        return;
    };
    assert!(!engine.context().capabilities().msl_fragment_shaders);
    let scene = engine.scene_mut();
    let mesh = scene.add_mesh(quad()).expect("mesh");
    let material = difference_material(scene);
    scene.add_node(Node::new(mesh, material));
    let (stats, _) = draw(&mut engine);
    assert_eq!(stats.nodes_skipped, 1);
    let errors = engine.take_errors();
    assert!(
        errors.iter().any(|e| matches!(
            e,
            RenderError::Shader(ShaderError::Interface { message, .. })
                if message.contains("GpuConfig::passthrough_shaders")
        )),
        "{errors:?}"
    );
    assert_eq!(errors.len(), 2, "the shader and its material: {errors:?}");
    draw(&mut engine);
    assert!(engine.take_errors().is_empty(), "reported once");
}

/// Exercises part (a) of the safety contract of
/// `add_shader_with_msl_fragment` only: MSL that does not compile is not a
/// safety violation, it is reported and its material skipped. Part (b) (a
/// fragment that matches the interface and stays in bounds) cannot be
/// tested from here; it is the caller's guarantee.
#[test]
fn msl_that_does_not_compile_is_reported_not_fatal() {
    let Some(mut engine) = engine_with_passthrough() else {
        return;
    };
    let scene = engine.scene_mut();
    let mesh = scene.add_mesh(quad()).expect("mesh");
    // SAFETY: invalid on purpose; it never compiles, so it never runs
    // (compile failure is allowed by the contract).
    let shader = unsafe {
        scene.add_shader_with_msl_fragment("broken", DIFFERENCE_WGSL, "fragment fs_main( {")
    }
    .expect("only the WGSL is checked here");
    let material = scene
        .add_material(Material::custom(shader).with_params(vec![0; 16]))
        .expect("material");
    scene.add_node(Node::new(mesh, material));
    let (stats, _) = draw(&mut engine);
    assert_eq!(stats.nodes_skipped, 1);
    let errors = engine.take_errors();
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, RenderError::Shader(ShaderError::Device { .. }))),
        "{errors:?}"
    );
    // The device survives: an ordinary scene still renders (in front of the
    // default camera, so frustum culling keeps it).
    let scene = engine.scene_mut();
    let red = scene
        .add_material(Material::unlit(Color::new(1.0, 0.0, 0.0, 1.0)))
        .expect("material");
    scene.add_node(
        Node::new(mesh, red).with_transform(Mat4::from_translation(Vec3::new(0.0, 0.0, -2.0))),
    );
    let (stats, _) = draw(&mut engine);
    assert_eq!(stats.nodes_drawn, 1);
    assert!(!engine.context().errors().is_device_lost());
}

#[test]
fn the_msl_must_define_fs_main() {
    // SAFETY: rejected before anything is compiled.
    let result =
        unsafe { ValidatedShader::with_msl_fragment("x", DIFFERENCE_WGSL, "fragment void f() {}") };
    assert!(matches!(result, Err(ShaderError::Interface { .. })));
}

#[test]
fn passthrough_shaders_are_off_by_default() {
    assert!(!GpuConfig::default().passthrough_shaders);
}
