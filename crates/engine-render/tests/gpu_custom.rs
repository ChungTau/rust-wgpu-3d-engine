//! GPU tests of the extension points: custom shaders and vertex attributes,
//! storage buffers (and their sizes), compute hooks, post-processing, dynamic
//! meshes and error handling.

mod common;

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use common::*;
use engine_render::ext::{self, BindEntry, Gpu};
use engine_render::prelude::*;
use engine_render::{
    ComputeTask, FullscreenPass, FullscreenPassDesc, RawBindGroup, RenderSettings, SceneError,
    ShaderError,
};

/// Reads a palette colour from a storage buffer, indexed by a custom `u32`
/// vertex attribute at location 5.
const PALETTE_WGSL: &str = r#"
struct Frame {
    view_proj: mat4x4<f32>,
};
@group(0) @binding(0) var<uniform> frame: Frame;
@group(2) @binding(0) var<storage, read> palette: array<vec4<f32>>;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(5) slot: u32,
};

struct VertexOutput {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) slot: u32,
};

@vertex
fn vs_main(
    vertex: VertexInput,
    @location(11) m0: vec4<f32>,
    @location(12) m1: vec4<f32>,
    @location(13) m2: vec4<f32>,
    @location(14) m3: vec4<f32>,
) -> VertexOutput {
    var out: VertexOutput;
    out.clip = frame.view_proj * mat4x4<f32>(m0, m1, m2, m3) * vec4<f32>(vertex.position, 1.0);
    out.slot = vertex.slot;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return palette[in.slot];
}
"#;

/// Two quads (left: slot 0, right: slot 1) with a custom `u32` attribute.
fn two_slot_quads() -> MeshData {
    let quad = |x0: f32, x1: f32| {
        [
            [x0, -0.4, 0.0],
            [x1, -0.4, 0.0],
            [x1, 0.4, 0.0],
            [x0, 0.4, 0.0],
        ]
    };
    let positions: Vec<[f32; 3]> = quad(-0.9, -0.1).into_iter().chain(quad(0.1, 0.9)).collect();
    let slots: [u32; 8] = [0, 0, 0, 0, 1, 1, 1, 1];
    MeshBuilder::new()
        .positions(&positions)
        .custom(0, VertexFormat::Uint32, 5, bytemuck::cast_slice(&slots))
        .indices_u16(&[0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7])
        .build()
        .expect("mesh")
}

fn colors(list: &[[f32; 4]]) -> Vec<u8> {
    bytemuck::cast_slice(list).to_vec()
}

/// Builds the palette scene; returns the palette buffer.
fn palette_scene(engine: &mut Engine) -> BufferHandle {
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let shader = scene
        .add_shader("palette", PALETTE_WGSL)
        .expect("valid shader");
    let palette = scene.add_buffer(colors(&[[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]]));
    let mesh = scene.add_mesh(two_slot_quads()).expect("mesh");
    let material = scene
        .add_material(Material::custom(shader).with_buffer(palette))
        .expect("material");
    scene.add_node(Node::new(mesh, material));
    palette
}

#[test]
fn custom_shader_reads_custom_attribute_and_storage_buffer() {
    let Some(mut engine) = engine(64, 64) else {
        return;
    };
    let palette = palette_scene(&mut engine);
    let image = render(&mut engine);
    save_png("custom_palette", &image);
    assert_px(&image, 16, 32, [255, 0, 0], 1);
    assert_px(&image, 48, 32, [0, 255, 0], 1);
    assert_px(&image, 32, 32, [0, 0, 0], 1);
    assert_px(&image, 16, 4, [0, 0, 0], 1);
    assert!(engine.take_errors().is_empty());

    // Partial storage buffer update.
    engine
        .scene_mut()
        .update_buffer(palette, 16, &colors(&[[0.0, 0.0, 1.0, 1.0]]))
        .expect("update");
    let image = render(&mut engine);
    assert_px(&image, 16, 32, [255, 0, 0], 1);
    assert_px(&image, 48, 32, [0, 0, 255], 1);
    assert!(matches!(
        engine.scene_mut().update_buffer(palette, 2, &[0; 4]),
        Err(SceneError::Unaligned { .. })
    ));
    assert!(matches!(
        engine.scene_mut().update_buffer(palette, 32, &[0; 4]),
        Err(SceneError::OutOfRange { .. })
    ));
}

/// Overwrites `palette[1]` with blue in a compute pass before the main
/// pass.
struct ComputeHook {
    palette: BufferHandle,
    task: Option<ComputeTask>,
    runs: Arc<AtomicU32>,
}

const RECOLOR_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> palette: array<vec4<f32>>;

@compute @workgroup_size(1)
fn recolor() {
    palette[1] = vec4<f32>(0.0, 0.0, 1.0, 1.0);
}
"#;

impl FrameHooks for ComputeHook {
    fn before_main_pass(&mut self, ctx: &mut FrameContext<'_>) {
        if self.task.is_none() {
            self.task = Some(
                ComputeTask::new(ctx.gpu, "recolor", RECOLOR_WGSL, "recolor", None)
                    .expect("compute"),
            );
        }
        let (Some(task), Some(buffer)) = (&self.task, ctx.storage_buffer(self.palette)) else {
            return;
        };
        let group = ctx
            .gpu
            .create_bind_group(
                Some("recolor"),
                &task.bind_group_layout(0),
                &[BindEntry::buffer(0, buffer)],
            )
            .expect("bind group");
        task.dispatch(&mut ctx.encoder, &[(&group).into()], [1, 1, 1]);
        self.runs.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn compute_hook_writes_a_buffer_consumed_by_the_main_pass() {
    let Some(mut engine) = engine(64, 64) else {
        return;
    };
    let palette = palette_scene(&mut engine);
    let runs = Arc::new(AtomicU32::new(0));
    engine.set_hooks(Box::new(ComputeHook {
        palette,
        task: None,
        runs: Arc::clone(&runs),
    }));
    let image = render(&mut engine);
    save_png("compute_hook", &image);
    assert_eq!(runs.load(Ordering::SeqCst), 1);
    // The CPU copy still says green; the GPU copy was recoloured.
    assert_px(&image, 16, 32, [255, 0, 0], 1);
    assert_px(&image, 48, 32, [0, 0, 255], 1);
    assert!(engine.take_errors().is_empty());
}

/// Renders the main pass into an intermediate texture and inverts it into
/// the output.
#[derive(Default)]
struct InvertHook {
    pass: Option<FullscreenPass>,
    sampler: Option<ext::Sampler>,
    /// `FrameContext::scene_color_generation` of every frame.
    generations: Vec<u64>,
}

const INVERT_WGSL: &str = r#"
@group(0) @binding(0) var scene_color: texture_2d<f32>;
@group(0) @binding(1) var scene_sampler: sampler;

@fragment
fn fs_main(v: FullscreenVertex) -> @location(0) vec4<f32> {
    let c = textureSample(scene_color, scene_sampler, v.uv);
    return vec4<f32>(1.0 - c.rgb, 1.0);
}
"#;

impl FrameHooks for InvertHook {
    fn intermediate_format(&self) -> Option<wgpu::TextureFormat> {
        Some(wgpu::TextureFormat::Rgba8Unorm)
    }

    fn after_main_pass(&mut self, ctx: &mut FrameContext<'_>) {
        self.generations.push(ctx.scene_color_generation);
        let pass = self.pass.get_or_insert_with(|| {
            FullscreenPass::new(
                ctx.gpu,
                &FullscreenPassDesc {
                    label: "invert",
                    fragment_wgsl: INVERT_WGSL,
                    fragment_entry: None,
                    format: ctx.output_format,
                    blend: None,
                    bind_group_layouts: None,
                },
            )
            .expect("fullscreen pass")
        });
        let sampler = self
            .sampler
            .get_or_insert_with(|| ctx.gpu.create_sampler(&wgpu::SamplerDescriptor::default()));
        let group = pass
            .bind_group(ctx.scene_color_generation, |pass| {
                ctx.gpu.create_bind_group(
                    Some("invert"),
                    &pass.bind_group_layout(0).expect("group 0"),
                    &[
                        BindEntry::texture_view(0, ctx.scene_color),
                        BindEntry::sampler(1, sampler),
                    ],
                )
            })
            .expect("bind group");
        pass.draw_to_output(ctx, &[(&group).into()], None)
            .expect("draw");
    }
}

fn red_quad_scene(engine: &mut Engine) {
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let mesh = scene
        .add_mesh(primitives::quad(Vec2::splat(1.0)))
        .expect("mesh");
    let material = scene
        .add_material(Material::unlit(Color::RED))
        .expect("material");
    scene.add_node(Node::new(mesh, material));
}

#[test]
fn fullscreen_post_process_through_an_intermediate_target() {
    let Some(mut engine) = engine(64, 64) else {
        return;
    };
    red_quad_scene(&mut engine);
    engine.set_hooks(Box::new(InvertHook::default()));
    let image = render(&mut engine);
    save_png("post_invert", &image);
    // Red on black becomes cyan on white (the intermediate is non-sRGB, so
    // the built-in shader stores encoded values and inversion is exact).
    assert_px(&image, 32, 32, [0, 255, 255], 2);
    assert_px(&image, 2, 2, [255, 255, 255], 2);
}

#[test]
fn post_pass_bind_group_is_made_once_per_scene_colour_view() {
    let Some(mut engine) = engine(64, 64) else {
        return;
    };
    red_quad_scene(&mut engine);
    engine.set_hooks(Box::new(InvertHook::default()));
    const FRAMES: usize = 6;
    for _ in 0..FRAMES {
        engine.render_to_image(64, 64).expect("render");
    }
    let hook = engine.hooks::<InvertHook>().expect("installed hook");
    assert_eq!(hook.generations.len(), FRAMES);
    assert!(
        hook.generations.windows(2).all(|w| w[0] == w[1]),
        "constant size: one scene colour view {:?}",
        hook.generations
    );
    let pass = hook.pass.as_ref().expect("pass");
    assert_eq!(pass.bind_groups_created(), 1);

    // A new size re-creates the intermediate: one more bind group, kept
    // for the following frames.
    for _ in 0..3 {
        engine.render_to_image(48, 40).expect("render");
    }
    let hook = engine.hooks::<InvertHook>().expect("installed hook");
    assert_ne!(hook.generations[FRAMES - 1], hook.generations[FRAMES]);
    assert_eq!(hook.pass.as_ref().expect("pass").bind_groups_created(), 2);
    // So does dropping the attachments (trim).
    engine.trim();
    engine.render_to_image(48, 40).expect("render");
    let hook = engine.hooks::<InvertHook>().expect("installed hook");
    assert_eq!(hook.pass.as_ref().expect("pass").bind_groups_created(), 3);
    let image = engine.render_to_image(48, 40).expect("render");
    assert_px(&image, 24, 20, [0, 255, 255], 2);
    assert!(engine.take_errors().is_empty());
}

#[test]
fn dynamic_meshes_update_in_place() {
    let Some(mut engine) = engine(64, 64) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let quad = primitives::quad(Vec2::splat(0.5));
    let stride = quad.layout.stride as usize;
    let mesh = scene
        .add_mesh_with(quad.clone(), MeshUsage::Dynamic)
        .expect("mesh");
    let material = scene
        .add_material(Material::unlit(Color::WHITE))
        .expect("material");
    scene.add_node(Node::new(mesh, material));
    let before = render(&mut engine);
    assert_px(&before, 32, 32, [255, 255, 255], 1);

    // Move every vertex 0.6 units right by rewriting the position bytes.
    let mut data = quad.vertex_data.clone();
    for v in 0..quad.vertex_count as usize {
        let x = bytemuck::pod_read_unaligned::<f32>(&data[v * stride..v * stride + 4]) + 0.6;
        data[v * stride..v * stride + 4].copy_from_slice(&x.to_ne_bytes());
    }
    engine
        .scene_mut()
        .update_mesh_vertices(mesh, 0, &data)
        .expect("update");
    let after = render(&mut engine);
    save_png("dynamic_mesh", &after);
    assert_px(&after, 32, 32, [0, 0, 0], 1);
    assert_px(&after, 51, 32, [255, 255, 255], 1);

    // Partial update: only vertex 2 (top right) moves back left.
    let v2 = &quad.vertex_data[2 * stride..3 * stride];
    engine
        .scene_mut()
        .update_mesh_vertices(mesh, 2, v2)
        .expect("partial update");
    let partial = render(&mut engine);
    assert!(count(&partial, |p| p[0] > 128) < count(&after, |p| p[0] > 128));

    let static_mesh = engine
        .scene_mut()
        .add_mesh(primitives::cube(1.0))
        .expect("mesh");
    assert!(matches!(
        engine
            .scene_mut()
            .update_mesh_vertices(static_mesh, 0, &[0; 48]),
        Err(SceneError::NotDynamic)
    ));
    assert!(matches!(
        engine
            .scene_mut()
            .update_mesh_vertices(mesh, 3, &data[..2 * stride]),
        Err(SceneError::OutOfRange { .. })
    ));
}

#[test]
fn invalid_wgsl_is_reported_not_panicked() {
    let mut scene = Scene::new();
    assert!(matches!(
        scene.add_shader("broken", "fn ("),
        Err(ShaderError::Parse { .. })
    ));
    assert!(matches!(
        scene.add_shader(
            "no vertex",
            "@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }"
        ),
        Err(ShaderError::MissingEntryPoint { .. })
    ));
    assert!(matches!(
        scene.add_shader(
            "bad group",
            "@group(3) @binding(0) var<uniform> x: vec4<f32>;
             @vertex fn vs_main() -> @builtin(position) vec4<f32> { return x; }"
        ),
        Err(ShaderError::Interface { .. })
    ));

    let Some(context) = context() else { return };
    let device = context.device();
    let gpu = Gpu::new(device, ext::next_generation());
    assert!(ComputeTask::new(gpu, "broken", "fn (", "main", None).is_err());
    assert!(matches!(
        ComputeTask::new(
            gpu,
            "missing",
            "@compute @workgroup_size(1) fn other() {}",
            "main",
            None
        ),
        Err(RenderError::Shader(ShaderError::MissingEntryPoint { .. }))
    ));
    let desc = FullscreenPassDesc {
        label: "broken",
        fragment_wgsl: "@fragment fn fs_main( -> {",
        fragment_entry: None,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        blend: None,
        bind_group_layouts: None,
    };
    assert!(matches!(
        FullscreenPass::new(gpu, &desc),
        Err(RenderError::Shader(ShaderError::Parse { .. }))
    ));
    assert!(context.errors().take().is_empty());
}

/// Declares `@group(2)` as a uniform while the material's raw bind group
/// has a storage buffer there: naga accepts it, pipeline creation does not.
const MISMATCHED_WGSL: &str = r#"
struct Frame { view_proj: mat4x4<f32> };
@group(0) @binding(0) var<uniform> frame: Frame;
@group(2) @binding(0) var<uniform> tint: vec4<f32>;

@vertex
fn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return frame.view_proj * vec4<f32>(position, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return tint;
}
"#;

#[test]
fn device_validation_errors_are_captured() {
    let Some(mut engine) = engine(32, 32) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let shader = scene
        .add_shader("mismatched", MISMATCHED_WGSL)
        .expect("naga accepts it");
    let mesh = scene
        .add_mesh(primitives::quad(Vec2::splat(1.0)))
        .expect("mesh");
    let raw = storage_bind_group(engine.device(), 16);
    let scene = engine.scene_mut();
    let bad = scene
        .add_material(Material::custom(shader).with_raw_bind_group(raw))
        .expect("material");
    let good = scene
        .add_material(Material::unlit(Color::GREEN))
        .expect("material");
    scene.add_node(Node::new(mesh, bad));
    scene.add_node(
        Node::new(mesh, good).with_transform(Mat4::from_translation(Vec3::new(0.0, 0.0, 0.5))),
    );

    let target = OffscreenTarget::new(engine.device(), 32, 32, wgpu::TextureFormat::Rgba8UnormSrgb)
        .expect("target");
    let stats = engine
        .render_to(&target)
        .expect("the frame is still produced");
    assert_eq!(stats.nodes_skipped, 1);
    assert_eq!(stats.nodes_drawn, 1);
    let image = target
        .read_pixels(engine.device(), engine.queue())
        .expect("readback");
    assert_px(&image, 16, 16, [0, 255, 0], 1);
    let errors = engine.take_errors();
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, RenderError::Shader(ShaderError::Device { .. }))),
        "{errors:?}"
    );
    assert!(
        !errors
            .iter()
            .any(|e| matches!(e, RenderError::Validation(_))),
        "nothing escaped the error scopes: {errors:?}"
    );
    // The failure is cached: the next frame neither retries nor re-reports.
    let stats = engine.render_to(&target).expect("render");
    assert_eq!(stats.pipelines_created, 0);
    assert!(engine.take_errors().is_empty());

    // Explicit layouts that do not match the shader.
    let layout = engine.gpu().create_bind_group_layout(
        None,
        &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    );
    let result = ComputeTask::new(
        engine.gpu(),
        "recolor",
        RECOLOR_WGSL,
        "recolor",
        Some(&[(&layout).into()]),
    );
    assert!(matches!(
        result,
        Err(RenderError::Shader(ShaderError::Device { .. }))
    ));

    // Unaligned staging is rejected before it reaches the queue.
    let mut uploads = UploadQueue::new();
    let buffer = engine.device().create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    assert!(matches!(
        uploads.stage_buffer(&buffer, 1, &[0; 4]),
        Err(RenderError::Unaligned { .. })
    ));
    assert!(engine.context().errors().take().is_empty());
}

#[test]
fn msaa_requests_are_clamped_and_reported() {
    let Some(engine) = engine_with(
        16,
        16,
        RenderSettings {
            sample_count: 64,
            ..RenderSettings::default()
        },
    ) else {
        return;
    };
    let samples = engine.renderer().settings().sample_count;
    assert!(samples.is_power_of_two() && samples <= 16, "{samples}");
}

/// A `@group(2)` bind group of one read-only storage buffer of `size` bytes.
fn storage_bind_group(device: &wgpu::Device, size: u64) -> RawBindGroup {
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("raw storage"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("raw storage"),
        size,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("raw storage"),
        layout: &layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });
    RawBindGroup::new(Arc::new(layout), Arc::new(group))
}

/// Reads `tint[0]` from a storage array of four `vec4<f32>` (64 bytes) at
/// `@group(2) @binding(0)`; the vertex position is the clip position.
const TINT_WGSL: &str = r#"
@group(2) @binding(0) var<storage, read> tint: array<vec4<f32>, 4>;

@vertex
fn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(position, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return tint[0];
}
"#;

/// Green, as the first `vec4<f32>` of `len` bytes.
fn green_bytes(len: usize) -> Vec<u8> {
    let mut bytes = vec![0; len];
    let green: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
    let n = len.min(16);
    bytes[..n].copy_from_slice(&bytemuck::cast_slice::<f32, u8>(&green)[..n]);
    bytes
}

/// A scene of two quads over the centre: one of the `TINT_WGSL` shader
/// reading a storage buffer of `bytes`, one unlit green. Returns the buffer.
fn tint_scene(engine: &mut Engine, bytes: Vec<u8>) -> BufferHandle {
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let shader = scene.add_shader("tint", TINT_WGSL).expect("shader");
    let buffer = scene.add_buffer(bytes);
    let mesh = scene
        .add_mesh(primitives::quad(Vec2::splat(1.0)))
        .expect("mesh");
    let tinted = scene
        .add_material(Material::custom(shader).with_buffer(buffer))
        .expect("material");
    let green = scene
        .add_material(Material::unlit(Color::GREEN))
        .expect("material");
    scene.add_node(Node::new(mesh, tinted));
    scene.add_node(Node::new(mesh, green));
    buffer
}

fn tint_target(engine: &Engine) -> OffscreenTarget {
    OffscreenTarget::new(engine.device(), 32, 32, wgpu::TextureFormat::Rgba8UnormSrgb)
        .expect("target")
}

/// The one `InvalidMaterial` error of `errors`, which holds no validation
/// error.
fn invalid_material(errors: &[RenderError]) -> String {
    assert!(
        !errors
            .iter()
            .any(|e| matches!(e, RenderError::Validation(_))),
        "nothing reached the device: {errors:?}"
    );
    match errors {
        [RenderError::Scene(SceneError::InvalidMaterial(message))] => message.clone(),
        _ => panic!("one invalid material: {errors:?}"),
    }
}

#[test]
fn an_undersized_storage_buffer_skips_only_its_material() {
    for size in [16usize, 60] {
        let Some(mut engine) = engine(32, 32) else {
            return;
        };
        tint_scene(&mut engine, green_bytes(size));
        let target = tint_target(&engine);
        let stats = engine.render_to(&target).expect("the frame is produced");
        assert_eq!((stats.nodes_drawn, stats.nodes_skipped), (1, 1), "{size}");
        let message = invalid_material(&engine.take_errors());
        assert!(
            message.contains("`tint`")
                && message.contains("64")
                && message.contains(&size.to_string()),
            "{message}"
        );
        let image = target
            .read_pixels(engine.device(), engine.queue())
            .expect("readback");
        assert_px(&image, 16, 16, [0, 255, 0], 1);
        // The next frame is fine too, and does not report again.
        let stats = engine.render_to(&target).expect("the next frame");
        assert_eq!((stats.nodes_drawn, stats.nodes_skipped), (1, 1));
        assert!(engine.take_errors().is_empty());
        assert!(engine.context().errors().take().is_empty());
    }
}

#[test]
fn a_large_enough_storage_buffer_draws() {
    for size in [64usize, 80] {
        let Some(mut engine) = engine(32, 32) else {
            return;
        };
        tint_scene(&mut engine, green_bytes(size));
        let target = tint_target(&engine);
        let stats = engine.render_to(&target).expect("render");
        assert_eq!((stats.nodes_drawn, stats.nodes_skipped), (2, 0), "{size}");
        assert!(engine.take_errors().is_empty());
        let image = target
            .read_pixels(engine.device(), engine.queue())
            .expect("readback");
        assert_px(&image, 16, 16, [0, 255, 0], 1);
    }
}

#[test]
fn shrinking_a_storage_buffer_invalidates_its_material() {
    let Some(mut engine) = engine(32, 32) else {
        return;
    };
    let buffer = tint_scene(&mut engine, green_bytes(64));
    let target = tint_target(&engine);
    let stats = engine.render_to(&target).expect("render");
    assert_eq!((stats.nodes_drawn, stats.nodes_skipped), (2, 0));
    assert!(engine.take_errors().is_empty());

    engine
        .scene_mut()
        .replace_buffer(buffer, green_bytes(16))
        .expect("replace");
    let stats = engine.render_to(&target).expect("render");
    assert_eq!((stats.nodes_drawn, stats.nodes_skipped), (1, 1));
    let message = invalid_material(&engine.take_errors());
    assert!(
        message.contains("64") && message.contains("16"),
        "{message}"
    );

    engine
        .scene_mut()
        .replace_buffer(buffer, green_bytes(64))
        .expect("replace");
    let stats = engine.render_to(&target).expect("render");
    assert_eq!((stats.nodes_drawn, stats.nodes_skipped), (2, 0));
    assert!(engine.take_errors().is_empty());
    assert!(engine.context().errors().take().is_empty());
}

#[test]
fn a_frame_that_fails_validation_is_not_submitted_and_its_raw_material_is_quarantined() {
    let Some(mut engine) = engine(32, 32) else {
        return;
    };
    // The raw bind group's buffer is 16 bytes; the shader reads 64. Nothing
    // the renderer can see says so before the commands are finished.
    let small = storage_bind_group(engine.device(), 16);
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let shader = scene.add_shader("tint", TINT_WGSL).expect("shader");
    let mesh = scene
        .add_mesh(primitives::quad(Vec2::splat(1.0)))
        .expect("mesh");
    let raw = scene
        .add_material(
            Material::custom(shader)
                .with_params(vec![0; 16])
                .with_raw_bind_group(small),
        )
        .expect("material");
    let green = scene
        .add_material(Material::unlit(Color::GREEN))
        .expect("material");
    scene.add_node(Node::new(mesh, raw));
    scene.add_node(Node::new(mesh, green));
    let target = tint_target(&engine);

    let submissions = engine.submissions();
    let failed = engine.render_to(&target);
    assert!(
        matches!(&failed, Err(RenderError::Validation(m)) if m.contains("64")),
        "{failed:?}"
    );
    assert_eq!(engine.submissions(), submissions, "nothing submitted");
    let message = invalid_material(&engine.take_errors());
    assert!(message.contains("raw bind group"), "{message}");
    assert!(
        engine.context().errors().take().is_empty(),
        "nothing uncaptured"
    );

    // The next frames draw the rest.
    for _ in 0..2 {
        let stats = engine.render_to(&target).expect("the next frame");
        assert_eq!((stats.nodes_drawn, stats.nodes_skipped), (1, 1));
        assert!(engine.take_errors().is_empty(), "reported once");
    }
    let image = target
        .read_pixels(engine.device(), engine.queue())
        .expect("readback");
    assert_px(&image, 16, 16, [0, 255, 0], 1);

    // An equal-length parameter change tries the raw material again. Its
    // group is still invalid and must be quarantined again.
    let submissions = engine.submissions();
    engine
        .scene_mut()
        .set_material_params(raw, vec![1; 16])
        .expect("params");
    let failed = engine.render_to(&target);
    assert!(matches!(&failed, Err(RenderError::Validation(m)) if m.contains("64")));
    assert_eq!(engine.submissions(), submissions);
    assert!(invalid_material(&engine.take_errors()).contains("raw bind group"));

    // Swap the group before a parameter edit in the same frame.
    let large = storage_bind_group(engine.device(), 64);
    let scene = engine.scene_mut();
    scene
        .material_mut(raw)
        .expect("raw material")
        .raw_bind_group = Some(large);
    scene.set_material_params(raw, vec![2; 16]).expect("params");
    let stats = engine.render_to(&target).expect("render");
    assert_eq!((stats.nodes_drawn, stats.nodes_skipped), (2, 0));
    assert!(engine.take_errors().is_empty());
    assert!(engine.context().errors().take().is_empty());
}
