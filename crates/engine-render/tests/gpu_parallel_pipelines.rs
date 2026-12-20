//! GPU tests of compiling a frame's new material pipelines on several
//! threads (`Renderer::set_compile_threads`): the same pipelines, pixels,
//! statistics and errors (in the same order) as one thread, validation
//! errors captured on the compiling threads, no threads once the
//! pipelines are cached, the same few threads for every later batch, and
//! panics reaching the caller.

mod common;

use std::collections::HashSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

use common::*;
use engine_render::prelude::*;
use engine_render::{RawBindGroup, RenderSettings, ShaderError};

const SIZE: u32 = 48;

/// A custom shader drawing a constant colour.
const FLAT_WGSL: &str = r#"
struct Frame { view_proj: mat4x4<f32> };
@group(0) @binding(0) var<uniform> frame: Frame;

@vertex
fn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(position * 0.2 + vec3<f32>(0.6, -0.6, 0.0), 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 1.0, 1.0);
}
"#;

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

fn storage_bind_group(device: &wgpu::Device) -> RawBindGroup {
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
        size: 16,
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

/// A quad whose location 3 (the built-in shaders' vertex colour, a float
/// vector) is an integer attribute: the built-in shaders cannot draw it.
fn integer_colour_quad() -> MeshData {
    let positions = [
        [-0.2, -0.2, 0.0],
        [0.2, -0.2, 0.0],
        [0.2, 0.2, 0.0],
        [-0.2, 0.2, 0.0],
    ];
    let colours = [[1u32; 4]; 4];
    MeshBuilder::new()
        .positions(&positions)
        .custom(0, VertexFormat::Uint32x4, 3, bytemuck::cast_slice(&colours))
        .indices_u16(&[0, 1, 2, 0, 2, 3])
        .build()
        .expect("mesh")
}

fn at(x: f32, y: f32) -> Mat4 {
    Mat4::from_translation(Vec3::new(x, y, 0.0)) * Mat4::from_scale(Vec3::splat(0.6))
}

/// An engine compiling new pipelines on `threads` threads.
fn engine_on(threads: usize, prepass: bool) -> Option<Engine> {
    let mut engine = engine_with(
        SIZE,
        SIZE,
        RenderSettings {
            depth_prepass: prepass,
            ..RenderSettings::default()
        },
    )?;
    engine.renderer_mut().set_compile_threads(threads);
    Some(engine)
}

/// Seven or more distinct material pipelines (plus the depth prepass
/// variants of the opaque built-in ones), one material used by three nodes.
fn varied_scene(engine: &mut Engine) {
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let quad = scene
        .add_mesh(primitives::quad(Vec2::splat(1.0)))
        .expect("mesh");
    let cube = scene
        .add_mesh(primitives::cuboid(Vec3::splat(0.6)))
        .expect("mesh");
    let flat = scene.add_shader("flat", FLAT_WGSL).expect("shader");
    let materials = [
        Material::lit(Color::new(0.9, 0.2, 0.1, 1.0)),
        Material::pbr(Color::new(0.1, 0.8, 0.2, 1.0)),
        Material::unlit(Color::new(0.1, 0.2, 0.9, 1.0)),
        Material::unlit(Color::new(1.0, 1.0, 0.0, 0.5)).with_blend(BlendMode::AlphaBlend),
        Material::lit(Color::WHITE).double_sided(),
        Material::unlit(Color::new(0.0, 1.0, 1.0, 1.0)).with_cull(CullMode::None),
        Material::custom(flat),
    ];
    let handles: Vec<_> = materials
        .into_iter()
        .map(|m| scene.add_material(m).expect("material"))
        .collect();
    let spots = [
        (-0.7, 0.7),
        (0.0, 0.7),
        (0.7, 0.7),
        (-0.7, 0.0),
        (0.0, 0.0),
        (0.7, 0.0),
        (-0.7, -0.7),
    ];
    for (i, (&material, &(x, y))) in handles.iter().zip(&spots).enumerate() {
        let mesh = if i % 2 == 0 { quad } else { cube };
        scene.add_node(Node::new(mesh, material).with_transform(at(x, y)));
    }
    // The first material again (a cache hit within the frame), on the
    // other mesh layout too (one more pipeline).
    scene.add_node(Node::new(cube, handles[0]).with_transform(at(0.0, -0.7)));
    scene.add_node(Node::new(quad, handles[0]).with_transform(at(0.3, -0.7)));
}

/// The statistics without their timings.
fn counts(stats: RenderStats) -> RenderStats {
    RenderStats {
        encode_time: Default::default(),
        submit_time: Default::default(),
        gpu_main_pass_time: None,
        ..stats
    }
}

/// Renders a frame and returns its statistics (timings cleared) and image.
fn frame(engine: &mut Engine) -> (RenderStats, ImageData) {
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
    (counts(stats), image)
}

static VARIED_SPAWNS: AtomicU32 = AtomicU32::new(0);

#[test]
fn several_threads_match_one() {
    let Some(mut one) = engine_on(1, true) else {
        return;
    };
    let Some(mut four) = engine_on(4, true) else {
        return;
    };
    four.renderer_mut().set_compile_thread_setup(Some(|| {
        VARIED_SPAWNS.fetch_add(1, Ordering::SeqCst);
    }));
    varied_scene(&mut one);
    varied_scene(&mut four);

    let (stats_one, image_one) = frame(&mut one);
    let (stats_four, image_four) = frame(&mut four);
    assert!(one.take_errors().is_empty());
    assert!(four.take_errors().is_empty());
    assert!(
        stats_one.pipelines_created >= 8,
        "distinct pipelines: {stats_one:?}"
    );
    assert!(stats_one.prepass_draw_calls > 0, "{stats_one:?}");
    assert_eq!(stats_one.nodes_drawn, 9);
    assert_eq!(stats_one, stats_four);
    assert_eq!(
        one.renderer().resource_counts(),
        four.renderer().resource_counts()
    );
    assert!(image_one.pixels == image_four.pixels, "same pixels");
    assert!(
        count(&image_one, |p| p[0] > 0 || p[1] > 0 || p[2] > 0) > 0,
        "something is drawn"
    );
    assert_eq!(
        VARIED_SPAWNS.load(Ordering::SeqCst),
        3,
        "three threads helped the calling one"
    );

    // Cached: the second frame creates nothing and is the same.
    let (again_one, image_again) = frame(&mut one);
    let (again_four, _) = frame(&mut four);
    assert_eq!(again_one.pipelines_created, 0);
    assert_eq!(again_one, again_four);
    assert!(image_again.pixels == image_one.pixels);
    assert_eq!(VARIED_SPAWNS.load(Ordering::SeqCst), 3, "no threads");
}

/// Builds a scene whose pipelines fail in three ways, in this node order:
/// a good one, `bad-a` (device), the built-in lit shader on an integer
/// colour (interface; its depth prepass variant is never made), `bad-b`
/// (device), another good one, `bad-c` (device).
fn failing_scene(engine: &mut Engine) {
    let raw = storage_bind_group(engine.device());
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let quad = scene
        .add_mesh(primitives::quad(Vec2::splat(1.0)))
        .expect("mesh");
    let integer = scene.add_mesh(integer_colour_quad()).expect("mesh");
    let bad = |scene: &mut Scene, name: &str| {
        let shader = scene
            .add_shader(name, MISMATCHED_WGSL)
            .expect("naga accepts it");
        scene
            .add_material(Material::custom(shader).with_raw_bind_group(raw.clone()))
            .expect("material")
    };
    let green = scene
        .add_material(Material::unlit(Color::GREEN))
        .expect("material");
    let bad_a = bad(scene, "bad-a");
    let lit = scene
        .add_material(Material::lit(Color::WHITE))
        .expect("material");
    let bad_b = bad(scene, "bad-b");
    let blue = scene
        .add_material(Material::pbr(Color::new(0.0, 0.0, 1.0, 1.0)))
        .expect("material");
    let bad_c = bad(scene, "bad-c");
    scene.add_node(Node::new(quad, green).with_transform(at(-0.5, 0.5)));
    scene.add_node(Node::new(quad, bad_a).with_transform(at(0.5, 0.5)));
    scene.add_node(Node::new(integer, lit).with_transform(at(0.0, 0.0)));
    scene.add_node(Node::new(quad, bad_b).with_transform(at(-0.5, -0.5)));
    scene.add_node(Node::new(quad, blue).with_transform(at(0.5, -0.5)));
    scene.add_node(Node::new(quad, bad_c).with_transform(at(0.0, -0.5)));
}

/// What each error is about: `(kind, shader name)`.
fn described(errors: &[RenderError]) -> Vec<(&'static str, String)> {
    errors
        .iter()
        .map(|e| match e {
            RenderError::Shader(ShaderError::Device { name, .. }) => ("device", name.clone()),
            RenderError::Shader(ShaderError::Interface { name, .. }) => ("interface", name.clone()),
            other => panic!("unexpected error: {other}"),
        })
        .collect()
}

#[test]
fn errors_are_reported_once_in_the_sequential_order() {
    let Some(mut one) = engine_on(1, true) else {
        return;
    };
    let Some(mut four) = engine_on(4, true) else {
        return;
    };
    failing_scene(&mut one);
    failing_scene(&mut four);
    let (stats_one, image_one) = frame(&mut one);
    let (stats_four, image_four) = frame(&mut four);
    let errors_one = one.take_errors();
    let errors_four = four.take_errors();

    let order = described(&errors_one);
    assert_eq!(order.len(), 4, "each failure once: {errors_one:?}");
    assert_eq!(
        order.iter().map(|(kind, _)| *kind).collect::<Vec<_>>(),
        ["device", "interface", "device", "device"]
    );
    assert_eq!(order[0].1, "bad-a");
    assert_eq!(order[2].1, "bad-b");
    assert_eq!(order[3].1, "bad-c");
    // The very same errors, messages included, in the same order.
    let text = |errors: &[RenderError]| errors.iter().map(|e| e.to_string()).collect::<Vec<_>>();
    assert_eq!(text(&errors_one), text(&errors_four));

    assert_eq!((stats_one.nodes_drawn, stats_one.nodes_skipped), (2, 4));
    assert_eq!(stats_one, stats_four);
    // No depth-only variant of the failed lit pipeline (only the threads
    // compiled it, speculatively): the same entries as one thread.
    assert_eq!(
        one.renderer().resource_counts(),
        four.renderer().resource_counts()
    );
    assert!(image_one.pixels == image_four.pixels);
    assert_px(&image_one, SIZE / 4, SIZE / 4, [0, 255, 0], 1);

    // Failures are cached: nothing is retried or reported again.
    for engine in [&mut one, &mut four] {
        let (stats, _) = frame(engine);
        assert_eq!(stats.pipelines_created, 0);
        assert!(engine.take_errors().is_empty());
    }
}

static CAPTURE_SPAWNS: AtomicU32 = AtomicU32::new(0);

#[test]
fn validation_errors_are_captured_on_the_compiling_threads() {
    let Some(mut engine) = engine_on(4, false) else {
        return;
    };
    engine.renderer_mut().set_compile_thread_setup(Some(|| {
        CAPTURE_SPAWNS.fetch_add(1, Ordering::SeqCst);
    }));
    let raw = storage_bind_group(engine.device());
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let quad = scene
        .add_mesh(primitives::quad(Vec2::splat(1.0)))
        .expect("mesh");
    let green = scene
        .add_material(Material::unlit(Color::GREEN))
        .expect("material");
    scene.add_node(Node::new(quad, green));
    // Eight failing pipelines: whichever thread compiles them, an error
    // left to the device would reach its uncaptured-error handler (and
    // fail the frame) instead of the material's report.
    let names: Vec<String> = (0..8).map(|i| format!("bad-{i}")).collect();
    for name in &names {
        let shader = scene
            .add_shader(name, MISMATCHED_WGSL)
            .expect("naga accepts it");
        let material = scene
            .add_material(Material::custom(shader).with_raw_bind_group(raw.clone()))
            .expect("material");
        scene.add_node(Node::new(quad, material).with_transform(at(0.0, 0.0)));
    }

    let (stats, image) = frame(&mut engine);
    assert_eq!(stats.pipelines_created, 1);
    assert_eq!((stats.nodes_drawn, stats.nodes_skipped), (1, 8));
    assert_px(&image, SIZE / 2, SIZE / 2, [0, 255, 0], 1);
    let errors = engine.take_errors();
    let reported: Vec<_> = described(&errors);
    assert_eq!(
        reported,
        names
            .iter()
            .map(|n| ("device", n.clone()))
            .collect::<Vec<_>>(),
        "every failure reported once, in node order: {errors:?}"
    );
    assert!(
        engine.context().errors().take().is_empty(),
        "nothing reached the uncaptured-error handler"
    );
    assert_eq!(CAPTURE_SPAWNS.load(Ordering::SeqCst), 3);
}

static CACHE_SPAWNS: AtomicU32 = AtomicU32::new(0);

#[test]
fn cached_pipelines_need_no_threads() {
    let Some(mut engine) = engine_on(4, false) else {
        return;
    };
    engine.renderer_mut().set_compile_thread_setup(Some(|| {
        CACHE_SPAWNS.fetch_add(1, Ordering::SeqCst);
    }));
    varied_scene(&mut engine);
    let (first, _) = frame(&mut engine);
    assert!(first.pipelines_created >= 7, "{first:?}");
    let spawned = CACHE_SPAWNS.load(Ordering::SeqCst);
    assert_eq!(spawned, 3);
    let pipelines = engine.renderer().resource_counts().pipelines;

    for _ in 0..3 {
        let (stats, _) = frame(&mut engine);
        assert_eq!(stats.pipelines_created, 0);
    }
    // A new material with the state of an existing one: its first frame
    // finds the pipeline in the global cache.
    let scene = engine.scene_mut();
    let quad = scene
        .add_mesh(primitives::quad(Vec2::splat(1.0)))
        .expect("mesh");
    let same = scene
        .add_material(Material::unlit(Color::new(0.5, 0.5, 0.5, 1.0)))
        .expect("material");
    scene.add_node(Node::new(quad, same).with_transform(at(0.7, -0.7)));
    let (stats, _) = frame(&mut engine);
    assert_eq!(stats.pipelines_created, 0);
    assert_eq!(engine.renderer().resource_counts().pipelines, pipelines);

    // One new pipeline is compiled on the calling thread.
    let scene = engine.scene_mut();
    let front = scene
        .add_material(Material::unlit(Color::WHITE).with_cull(CullMode::Front))
        .expect("material");
    scene.add_node(Node::new(quad, front).with_transform(at(0.7, -0.7)));
    let (stats, _) = frame(&mut engine);
    assert_eq!(stats.pipelines_created, 1);
    assert_eq!(engine.renderer().resource_counts().pipelines, pipelines + 1);
    assert!(engine.take_errors().is_empty());
    assert_eq!(CACHE_SPAWNS.load(Ordering::SeqCst), spawned, "no threads");
}

#[test]
fn a_panic_on_a_compiling_thread_reaches_the_caller() {
    let Some(mut engine) = engine_on(4, false) else {
        return;
    };
    engine
        .renderer_mut()
        .set_compile_thread_setup(Some(|| panic!("compile thread setup failed")));
    varied_scene(&mut engine);
    let target = OffscreenTarget::new(
        engine.device(),
        SIZE,
        SIZE,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .expect("target");
    let result = catch_unwind(AssertUnwindSafe(|| engine.render_to(&target)));
    let panic = result.expect_err("the panic reaches the caller");
    let message = panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or_default();
    assert_eq!(message, "compile thread setup failed");
}

/// Threads that ran the setup function of
/// `new_pipelines_every_frame_reuse_the_same_threads`.
static REUSED_THREADS: Mutex<Vec<ThreadId>> = Mutex::new(Vec::new());

#[test]
fn new_pipelines_every_frame_reuse_the_same_threads() {
    let Some(mut engine) = engine_on(4, false) else {
        return;
    };
    engine.renderer_mut().set_compile_thread_setup(Some(|| {
        REUSED_THREADS
            .lock()
            .expect("lock")
            .push(thread::current().id());
    }));
    let quad = engine
        .scene_mut()
        .add_mesh(primitives::quad(Vec2::splat(1.0)))
        .expect("mesh");
    // Every frame brings four pipelines no earlier frame had: wgpu keeps
    // error-scope state per thread that ever compiled, so the threads must
    // be the same ones each time, not new ones.
    for frame_number in 0..12 {
        let scene = engine.scene_mut();
        for i in 0..4 {
            let source = FLAT_WGSL.replace(
                "vec4<f32>(1.0, 0.0, 1.0, 1.0)",
                &format!("vec4<f32>(1.0, {}.0, {i}.0, 1.0)", frame_number),
            );
            let shader = scene
                .add_shader(&format!("flat-{frame_number}-{i}"), &source)
                .expect("shader");
            let material = scene
                .add_material(Material::custom(shader))
                .expect("material");
            scene.add_node(Node::new(quad, material).with_transform(at(0.0, 0.0)));
        }
        let (stats, _) = frame(&mut engine);
        assert_eq!(stats.pipelines_created, 4, "frame {frame_number}");
        assert!(engine.take_errors().is_empty());
    }
    let started = REUSED_THREADS.lock().expect("lock").clone();
    let distinct: HashSet<ThreadId> = started.iter().copied().collect();
    assert_eq!(started.len(), 3, "three threads started, once each");
    assert_eq!(distinct.len(), 3);
    assert!(!distinct.contains(&thread::current().id()));
}
