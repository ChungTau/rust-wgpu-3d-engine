//! GPU tests of scheduling, resource lifetime and device-loss recovery.

mod common;

use std::time::Duration;

use common::*;
use engine_render::prelude::*;
use engine_render::{
    FramePacing, NoHooks, RawBindGroup, RenderMode, ResourceRetention, SceneError, ShaderError,
};

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

/// A unlit red quad in front of an orthographic camera.
fn simple_scene(engine: &mut Engine) -> NodeHandle {
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let mesh = scene
        .add_mesh(primitives::quad(Vec2::splat(1.0)))
        .expect("mesh");
    let material = scene
        .add_material(Material::unlit(Color::RED))
        .expect("material");
    scene.add_node(Node::new(mesh, material))
}

#[test]
fn on_demand_submits_only_when_something_changed() {
    let Some(mut engine) = engine(32, 32) else {
        return;
    };
    let node = simple_scene(&mut engine);
    assert_eq!(engine.submissions(), 0);
    assert!(matches!(
        engine.render_frame(ms(0)),
        Ok(FrameOutcome::Rendered(_))
    ));
    assert_eq!(engine.submissions(), 1);
    for t in 1..10 {
        assert_eq!(
            engine.render_frame(ms(t * 16)).expect("frame"),
            FrameOutcome::Skipped(SkipReason::Idle)
        );
    }
    assert_eq!(engine.submissions(), 1, "a static scene submits nothing");

    engine
        .scene_mut()
        .set_node_transform(node, Mat4::from_translation(Vec3::X * 0.1))
        .expect("node");
    assert!(matches!(
        engine.render_frame(ms(200)),
        Ok(FrameOutcome::Rendered(_))
    ));
    assert_eq!(engine.submissions(), 2, "one mutation, one more submission");
    assert_eq!(
        engine.render_frame(ms(216)).expect("frame"),
        FrameOutcome::Skipped(SkipReason::Idle)
    );
    assert_eq!(engine.submissions(), 2);

    engine.request_frame();
    assert!(matches!(
        engine.render_frame(ms(232)),
        Ok(FrameOutcome::Rendered(_))
    ));
    assert_eq!(engine.submissions(), 3);

    // Continuous mode renders every tick, pacing permitting.
    engine.set_render_mode(RenderMode::Continuous);
    engine.set_pacing(FramePacing::MaxFps(30));
    assert!(matches!(
        engine.render_frame(ms(300)),
        Ok(FrameOutcome::Rendered(_))
    ));
    assert_eq!(
        engine.render_frame(ms(301)).expect("frame"),
        FrameOutcome::Skipped(SkipReason::Paced)
    );
    assert!(matches!(
        engine.render_frame(ms(340)),
        Ok(FrameOutcome::Rendered(_))
    ));
    assert_eq!(engine.submissions(), 5);
}

#[test]
fn needs_frame_tracks_requests_scene_changes_and_pause() {
    let Some(mut engine) = engine(32, 32) else {
        return;
    };
    let node = simple_scene(&mut engine);
    assert!(engine.needs_frame(), "the first frame is always needed");
    assert!(matches!(
        engine.render_frame(ms(0)),
        Ok(FrameOutcome::Rendered(_))
    ));
    assert!(!engine.needs_frame(), "a rendered, unchanged scene is idle");
    engine
        .scene_mut()
        .set_node_transform(node, Mat4::from_translation(Vec3::X * 0.1))
        .expect("node");
    assert!(engine.needs_frame(), "a scene change needs a frame");
    engine.pause();
    assert!(!engine.needs_frame(), "nothing is needed while paused");
    engine.resume();
    assert!(engine.needs_frame());
    assert!(matches!(
        engine.render_frame(ms(16)),
        Ok(FrameOutcome::Rendered(_))
    ));
    assert!(!engine.needs_frame());
    engine.request_frame();
    assert!(engine.needs_frame());
    engine.set_render_mode(RenderMode::Continuous);
    assert!(matches!(
        engine.render_frame(ms(32)),
        Ok(FrameOutcome::Rendered(_))
    ));
    assert!(engine.needs_frame(), "continuous mode always needs frames");
}

#[test]
fn pause_and_resume() {
    let Some(mut engine) = engine(32, 32) else {
        return;
    };
    let node = simple_scene(&mut engine);
    engine.pause();
    assert_eq!(
        engine.render_frame(ms(0)).expect("frame"),
        FrameOutcome::Skipped(SkipReason::Paused)
    );
    engine.scene_mut().node_mut(node).expect("node").tint = Color::GREEN;
    assert_eq!(
        engine.render_frame(ms(16)).expect("frame"),
        FrameOutcome::Skipped(SkipReason::Paused)
    );
    assert_eq!(engine.submissions(), 0, "nothing is submitted while paused");
    engine.resume();
    assert!(matches!(
        engine.render_frame(ms(32)),
        Ok(FrameOutcome::Rendered(_))
    ));
    assert_eq!(engine.submissions(), 1);
    assert_eq!(
        engine.render_frame(ms(48)).expect("frame"),
        FrameOutcome::Skipped(SkipReason::Idle)
    );
    let image = engine.read_headless_pixels().expect("readback");
    assert_px(&image, 16, 16, [0, 0, 0], 1); // red × green tint
}

#[test]
fn resource_churn_does_not_grow_mirror_tables() {
    let Some(mut engine) = engine_with(
        16,
        16,
        RenderSettings {
            sample_count: 1,
            ..RenderSettings::default()
        },
    ) else {
        return;
    };
    engine.scene_mut().set_camera(ortho_camera());
    let mut peak_slots = 0;
    for round in 0..100u32 {
        let mut created = Vec::new();
        for i in 0..10u32 {
            let scene = engine.scene_mut();
            let mesh = scene
                .add_mesh(primitives::quad(Vec2::splat(0.1 + 0.01 * i as f32)))
                .expect("mesh");
            let color = Color::rgb((round % 7) as f32 / 7.0, i as f32 / 10.0, 0.5);
            let image = ImageData::solid(color, 4, 4).expect("image");
            let texture = scene
                .add_texture(image, TextureOptions::NEAREST)
                .expect("texture");
            let material = scene
                .add_material(Material::unlit_textured(Color::WHITE, texture))
                .expect("material");
            let node = scene.add_node(Node::new(mesh, material));
            created.push((mesh, texture, material, node));
        }
        assert!(matches!(
            engine.render_frame(ms(u64::from(round) * 16)),
            Ok(FrameOutcome::Rendered(_))
        ));
        let counts = engine.renderer().resource_counts();
        assert_eq!(
            (counts.meshes, counts.textures, counts.materials),
            (10, 10, 10)
        );
        peak_slots = peak_slots.max(counts.mirror_slots);
        let scene = engine.scene_mut();
        for (mesh, texture, material, node) in created {
            scene.remove_node(node).expect("node");
            scene.remove_material(material).expect("material");
            scene.remove_texture(texture).expect("texture");
            scene.remove_mesh(mesh).expect("mesh");
        }
    }
    assert!(matches!(
        engine.render_frame(ms(5000)),
        Ok(FrameOutcome::Rendered(_))
    ));
    let counts = engine.renderer().resource_counts();
    assert_eq!(
        (counts.meshes, counts.textures, counts.materials),
        (0, 0, 0)
    );
    // 10 meshes + 10 textures + 10 materials + 3 built-in shaders.
    assert!(peak_slots <= 33, "mirror tables grew to {peak_slots} slots");
    assert!(counts.mirror_slots <= 3, "{counts:?}");
    assert_eq!(engine.scene().mesh_count(), 0);
    assert!(engine.take_errors().is_empty());
}

#[test]
fn steady_state_encoding_does_not_grow_scratch_buffers() {
    let Some(mut engine) = engine(32, 32) else {
        return;
    };
    let node = simple_scene(&mut engine);
    engine.set_render_mode(RenderMode::Continuous);
    for t in 0..3 {
        engine.render_frame(ms(t * 16)).expect("frame");
    }
    let growth = engine.renderer().scratch_growth_events();
    for t in 3..103u64 {
        engine
            .scene_mut()
            .set_node_transform(node, Mat4::from_rotation_z(t as f32 * 0.01))
            .expect("node");
        match engine.render_frame(ms(t * 16)).expect("frame") {
            FrameOutcome::Rendered(stats) => {
                assert_eq!(stats.pipelines_created, 0);
                assert_eq!(stats.draw_calls, 1);
            }
            other => panic!("{other:?}"),
        }
    }
    assert_eq!(
        engine.renderer().scratch_growth_events(),
        growth,
        "scratch buffers grew in the steady state"
    );
    assert_eq!(engine.submissions(), 103);
}

fn reference_scene(engine: &mut Engine) {
    let scene = engine.scene_mut();
    scene.set_camera(Camera::default().looking_at(Vec3::new(2.0, 1.5, 2.5), Vec3::ZERO, Vec3::Y));
    let checker =
        ImageData::checkerboard(32, 32, 8, Color::WHITE, Color::rgb(0.8, 0.2, 0.1)).expect("image");
    let texture = scene
        .add_texture(checker, TextureOptions::default())
        .expect("texture");
    let mesh = scene.add_mesh(primitives::cube(1.0)).expect("mesh");
    let material = scene
        .add_material(Material::lit_textured(Color::WHITE, texture))
        .expect("material");
    scene.add_node(Node::new(mesh, material));
    let sphere = scene
        .add_mesh(primitives::uv_sphere(0.4, 32, 16))
        .expect("mesh");
    let glass = scene
        .add_material(Material::lit(Color::new(0.2, 0.5, 1.0, 0.5)))
        .expect("material");
    scene.add_node(
        Node::new(sphere, glass).with_transform(Mat4::from_translation(Vec3::new(0.6, 0.6, 0.6))),
    );
}

#[test]
fn invalidate_device_then_reencode_reproduces_the_image() {
    let Some(mut engine) = engine(96, 96) else {
        return;
    };
    reference_scene(&mut engine);
    let first = render(&mut engine);
    engine.renderer_mut().invalidate_device();
    assert_eq!(engine.renderer().resource_counts().meshes, 0);
    let second = render(&mut engine);
    assert_eq!(first.pixels, second.pixels);
    engine.renderer_mut().trim();
    let third = render(&mut engine);
    assert_eq!(first.pixels, third.pixels);
    assert!(engine.take_errors().is_empty());
}

#[test]
fn recover_device_after_loss() {
    let Some(mut engine) = engine(64, 64) else {
        return;
    };
    reference_scene(&mut engine);
    assert!(matches!(
        engine.render_frame(ms(0)),
        Ok(FrameOutcome::Rendered(_))
    ));
    let before = engine.read_headless_pixels().expect("readback");
    engine.device().destroy();
    // Some backends report the loss only once the device is polled.
    let _ = engine.render_frame(ms(16));
    let _ = engine.context().wait_idle();
    assert!(
        engine.context().is_device_lost(),
        "destroy() reports device loss"
    );
    assert!(matches!(
        engine.render_frame(ms(32)),
        Err(RenderError::DeviceLost)
    ));

    engine.recover_device().expect("recover");
    assert!(!engine.context().is_device_lost());
    assert!(matches!(
        engine.render_frame(ms(48)),
        Ok(FrameOutcome::Rendered(_))
    ));
    let after = engine.read_headless_pixels().expect("readback");
    assert_eq!(before.pixels, after.pixels);
}

#[test]
fn released_cpu_copies_cannot_be_re_realised() {
    let Some(mut engine) = engine(32, 32) else {
        return;
    };
    engine
        .scene_mut()
        .set_retention(ResourceRetention::ReleaseAfterUpload);
    simple_scene(&mut engine);
    let image = render(&mut engine);
    assert_px(&image, 16, 16, [255, 0, 0], 1);
    let mesh = engine.scene().nodes().next().expect("node").1.mesh;
    assert!(engine.scene().mesh(mesh).is_none(), "CPU copy released");
    assert!(engine.scene().mesh_info(mesh).is_some(), "metadata kept");

    engine.renderer_mut().invalidate_device();
    let image = render(&mut engine);
    assert_px(&image, 16, 16, [0, 0, 0], 1);
    let errors = engine.take_errors();
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, RenderError::ResourceUnavailable(_))),
        "{errors:?}"
    );
}

#[test]
fn renderer_requires_uploads_to_be_flushed() {
    let Some(context) = context() else { return };
    let device = context.device();
    let mut renderer = Renderer::new(device, RenderSettings::default());
    let mut scene = Scene::new();
    scene.set_camera(front_camera());
    let mesh = scene.add_mesh(primitives::cube(1.0)).expect("mesh");
    let material = scene
        .add_material(Material::lit(Color::WHITE))
        .expect("material");
    scene.add_node(Node::new(mesh, material));
    let target =
        OffscreenTarget::new(device, 32, 32, wgpu::TextureFormat::Bgra8Unorm).expect("target");
    let mut uploads = UploadQueue::new();
    let frame = renderer
        .encode(
            device,
            &mut scene,
            &target.frame_target(),
            &mut NoHooks,
            &mut uploads,
        )
        .expect("encode");
    assert!(!uploads.is_empty());
    assert!(matches!(
        renderer.encode(
            device,
            &mut scene,
            &target.frame_target(),
            &mut NoHooks,
            &mut uploads
        ),
        Err(RenderError::PendingUploads)
    ));
    let stats = uploads.flush(context.queue());
    assert!(stats.bytes > 0 && stats.texture_writes >= 1);
    context.queue().submit([frame.commands]);

    // A discarded frame forces a full re-upload instead of drawing from
    // unwritten buffers.
    let _abandoned = renderer
        .encode(
            device,
            &mut scene,
            &target.frame_target(),
            &mut NoHooks,
            &mut uploads,
        )
        .expect("encode");
    uploads.discard();
    let frame = renderer
        .encode(
            device,
            &mut scene,
            &target.frame_target(),
            &mut NoHooks,
            &mut uploads,
        )
        .expect("encode");
    assert!(uploads.pending_bytes() > 1000, "mesh data staged again");
    uploads.flush(context.queue());
    context.queue().submit([frame.commands]);
    let image = target
        .read_pixels(device, context.queue())
        .expect("readback");
    assert!(count(&image, |p| brightness(p) > 100.0) > 50);
    assert!(renderer.take_errors().is_empty());
    assert!(context.errors().take().is_empty());
    assert!(matches!(
        renderer.encode(
            device,
            &mut scene,
            &engine_render::FrameTarget {
                width: 0,
                ..target.frame_target()
            },
            &mut NoHooks,
            &mut uploads
        ),
        Err(RenderError::InvalidTarget(_))
    ));
}

#[test]
fn reports_adapter_capabilities() {
    let Some(context) = context() else { return };
    let caps = context.capabilities();
    eprintln!(
        "adapter: {} ({:?}, {:?}), max texture {}, compute {}",
        caps.adapter_name,
        caps.backend,
        caps.device_type,
        caps.max_texture_dimension_2d,
        caps.compute
    );
    assert!(caps.max_texture_dimension_2d >= 2048);
    let samples = context.clamp_sample_count(
        8,
        &[
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureFormat::Depth32Float,
        ],
    );
    eprintln!("max MSAA (<= 8) for Rgba8UnormSrgb + Depth32Float: {samples}");
    assert!(samples >= 4);
}

/// Renders `engine` into a new 64×64 target: the frame's stats and its pixels.
fn draw_64(engine: &mut Engine) -> (RenderStats, ImageData) {
    let target = OffscreenTarget::new(engine.device(), 64, 64, wgpu::TextureFormat::Rgba8UnormSrgb)
        .expect("target");
    let stats = engine.render_to(&target).expect("render");
    let image = target
        .read_pixels(engine.device(), engine.queue())
        .expect("readback");
    (stats, image)
}

/// A red quad drawn with a custom copy of the unlit shader.
fn custom_shader_scene(engine: &mut Engine) -> ShaderHandle {
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let shader = scene
        .add_shader("copy", engine_render::shader::UNLIT_WGSL)
        .expect("shader");
    let mut material = Material::unlit(Color::RED);
    material.shader = shader;
    let mesh = scene.add_mesh(primitives::quad(Vec2::ONE)).expect("mesh");
    let material = scene.add_material(material).expect("material");
    scene.add_node(Node::new(mesh, material));
    shader
}

#[test]
fn a_removed_shader_stops_drawing_before_any_trim() {
    let Some(mut engine) = engine(64, 64) else {
        return;
    };
    let shader = custom_shader_scene(&mut engine);
    let (stats, image) = draw_64(&mut engine);
    assert_px(&image, 32, 32, [255, 0, 0], 1);
    assert_eq!(stats.nodes_skipped, 0);
    assert!(engine.take_errors().is_empty());

    engine.scene_mut().remove_shader(shader).expect("remove");
    let (stats, image) = draw_64(&mut engine);
    assert_px(&image, 32, 32, [0, 0, 0], 1);
    assert_eq!(stats.nodes_skipped, 1);
    let errors = engine.take_errors();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].to_string().contains("shader"), "{errors:?}");

    // Reported once, not every frame.
    let (stats, _) = draw_64(&mut engine);
    assert_eq!(stats.nodes_skipped, 1);
    assert!(engine.take_errors().is_empty());
}

#[test]
fn a_shader_in_a_reused_slot_does_not_revive_the_old_material() {
    let Some(mut engine) = engine(64, 64) else {
        return;
    };
    let shader = custom_shader_scene(&mut engine);
    let (_, image) = draw_64(&mut engine);
    assert_px(&image, 32, 32, [255, 0, 0], 1);
    engine.scene_mut().remove_shader(shader).expect("remove");
    let replacement = engine
        .scene_mut()
        .add_shader("other", engine_render::shader::UNLIT_WGSL)
        .expect("shader");
    assert_eq!(replacement.index(), shader.index(), "the slot is reused");
    assert_ne!(replacement, shader);
    let (stats, image) = draw_64(&mut engine);
    assert_px(&image, 32, 32, [0, 0, 0], 1);
    assert_eq!(stats.nodes_skipped, 1);
}

#[test]
fn removing_a_shader_keeps_surviving_pipelines_and_recorded_draws() {
    let Some(context) = context() else { return };
    let device = context.device();
    let queue = context.queue();
    let mut renderer = Renderer::new(
        device,
        RenderSettings {
            sample_count: 1,
            ..RenderSettings::default()
        },
    );
    let mut scene = Scene::new();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let mesh = scene
        .add_mesh(primitives::quad(Vec2::splat(0.6)))
        .expect("mesh");
    let source = engine_render::shader::UNLIT_WGSL;
    let retired = scene.add_shader("retired", source).expect("shader");
    let retained = scene.add_shader("retained", source).expect("shader");
    let [_, _, survivor] = [
        (retired, Color::RED, Vec3::new(-0.5, 0.5, 0.0)),
        (retired, Color::BLUE, Vec3::new(-0.5, -0.5, 0.0)),
        (retained, Color::GREEN, Vec3::new(0.5, 0.5, 0.0)),
    ]
    .map(|(shader, color, offset)| {
        let mut material = Material::unlit(color);
        material.shader = shader;
        // Two pipeline variants of the retiring shader, followed by the survivor.
        material.render_state.depth_write = offset.y > 0.0;
        let material = scene.add_material(material).expect("material");
        scene.add_node(Node::new(mesh, material).with_transform(Mat4::from_translation(offset)));
        material
    });
    let target = || {
        OffscreenTarget::new(device, 64, 64, wgpu::TextureFormat::Rgba8UnormSrgb).expect("target")
    };
    let before = target();
    let after = target();
    let mut uploads = UploadQueue::new();
    let recorded = renderer
        .encode(
            device,
            &mut scene,
            &before.frame_target(),
            &mut NoHooks,
            &mut uploads,
        )
        .expect("first encode");
    assert_eq!(recorded.stats.pipelines_created, 3);
    assert!(renderer.take_errors().is_empty());
    uploads.flush(queue);

    scene.remove_shader(retired).expect("remove");
    let abandoned = renderer
        .encode(
            device,
            &mut scene,
            &after.frame_target(),
            &mut NoHooks,
            &mut uploads,
        )
        .expect("encode after removal");
    assert_eq!(abandoned.stats.pipelines_created, 0);
    assert_eq!(renderer.resource_counts().pipelines, 1);
    let errors = renderer.take_errors();
    assert_eq!(errors.len(), 2, "{errors:?}");
    assert!(
        errors.iter().all(|error| matches!(error,
            RenderError::Scene(SceneError::InvalidMaterial(message)) if message.contains("shader")
        )),
        "{errors:?}"
    );
    drop(abandoned);
    drop(uploads);

    // Submission takes place after the two pipelines have left the cache.
    queue.submit([recorded.commands]);
    let image = before
        .read_pixels(device, queue)
        .expect("recorded readback");
    assert_px(&image, 16, 16, [255, 0, 0], 1);
    assert_px(&image, 16, 48, [0, 0, 255], 1);
    assert_px(&image, 48, 16, [0, 255, 0], 1);

    // The renderer must also retry after dropping the next frame's uploads.
    let mut uploads = UploadQueue::new();
    for (retry, expected) in [(true, [0, 255, 0]), (false, [255, 255, 255])] {
        if !retry {
            scene
                .set_material_color(survivor, Color::WHITE)
                .expect("surviving material");
        }
        let frame = renderer
            .encode(
                device,
                &mut scene,
                &after.frame_target(),
                &mut NoHooks,
                &mut uploads,
            )
            .expect("retry and partial material sync");
        assert_eq!(frame.stats.pipelines_created, 0);
        assert_eq!((frame.stats.nodes_drawn, frame.stats.nodes_skipped), (1, 2));
        assert_eq!(renderer.resource_counts().pipelines, 1);
        uploads.flush(queue);
        queue.submit([frame.commands]);
        let image = after.read_pixels(device, queue).expect("readback");
        assert_px(&image, 16, 16, [0, 0, 0], 1);
        assert_px(&image, 16, 48, [0, 0, 0], 1);
        assert_px(&image, 48, 16, expected, 1);
    }
    assert!(context.errors().take().is_empty());
}

// Valid WGSL with a fragment output incompatible with a normalized color target.
const INTEGER_OUTPUT_WGSL: &str = r"
@vertex
fn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(position, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<u32> {
    return vec4<u32>(255u);
}
";

#[test]
fn reloading_a_shader_reclaims_successful_and_failed_entries() {
    let Some(mut engine) = engine_with(
        64,
        64,
        RenderSettings {
            sample_count: 1,
            ..RenderSettings::default()
        },
    ) else {
        return;
    };
    let original = custom_shader_scene(&mut engine);
    let mesh = engine.scene().nodes().next().expect("original node").1.mesh;
    let target = OffscreenTarget::new(engine.device(), 64, 64, wgpu::TextureFormat::Rgba8UnormSrgb)
        .expect("target");
    let first = engine.render_to(&target).expect("initial draw");
    assert_eq!(first.pipelines_created, 1);
    assert!(engine.take_errors().is_empty());
    engine
        .scene_mut()
        .remove_shader(original)
        .expect("remove original shader");

    // The original material stays in the scene as the same shader slot is reused.
    for round in 0..32 {
        let failing = round % 4 == 0;
        let (name, source) = if failing {
            ("integer output", INTEGER_OUTPUT_WGSL)
        } else {
            ("replacement", engine_render::shader::UNLIT_WGSL)
        };
        let scene = engine.scene_mut();
        let shader = scene.add_shader(name, source).expect("valid WGSL");
        assert_eq!(shader.index(), original.index(), "round {round}");
        assert_ne!(shader, original);
        let mut material = Material::unlit(Color::BLUE);
        material.shader = shader;
        let material = scene.add_material(material).expect("material");
        let node = scene.add_node(Node::new(mesh, material));

        let stats = engine.render_to(&target).expect("reload draw");
        assert_eq!(
            stats.pipelines_created,
            u32::from(!failing),
            "round {round}"
        );
        assert_eq!(stats.nodes_drawn, u32::from(!failing), "round {round}");
        assert_eq!(stats.nodes_skipped, 1 + u32::from(failing), "round {round}");
        assert_eq!(
            engine.renderer().resource_counts().pipelines,
            1,
            "round {round}"
        );
        let errors = engine.take_errors();
        assert_eq!(
            errors.len(),
            usize::from(failing) + usize::from(round == 0),
            "{errors:?}"
        );
        if failing {
            assert!(errors.iter().any(|error| matches!(error,
                RenderError::Shader(ShaderError::Device { name, .. }) if name == "integer output"
            )), "{errors:?}");
        }
        let warm = engine.render_to(&target).expect("same shader again");
        assert_eq!(warm.pipelines_created, 0, "round {round}");
        assert_eq!(warm.nodes_drawn, stats.nodes_drawn, "round {round}");
        assert_eq!(warm.nodes_skipped, stats.nodes_skipped, "round {round}");
        assert!(engine.take_errors().is_empty());
        if round == 0 || round == 31 {
            let expected = if failing { [0, 0, 0] } else { [0, 0, 255] };
            let image = target
                .read_pixels(engine.device(), engine.queue())
                .expect("readback");
            assert_px(&image, 32, 32, expected, 1);
        }

        let scene = engine.scene_mut();
        scene.remove_node(node).expect("node");
        scene.remove_material(material).expect("material");
        scene.remove_shader(shader).expect("shader");
    }

    let stats = engine.render_to(&target).expect("draw after final removal");
    assert_eq!((stats.nodes_drawn, stats.nodes_skipped), (0, 1));
    assert_eq!(engine.renderer().resource_counts().pipelines, 0);
    assert!(engine.take_errors().is_empty());
}

/// A scene with one unlit quad of `color` in front of an orthographic camera.
fn quad_scene(color: Color) -> Scene {
    let mut scene = Scene::new();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let mesh = scene.add_mesh(primitives::quad(Vec2::ONE)).expect("mesh");
    let material = scene
        .add_material(Material::unlit(color))
        .expect("material");
    scene.add_node(Node::new(mesh, material));
    scene
}

#[test]
fn replacing_the_scene_draws_the_new_one() {
    let Some(mut engine) = engine(64, 64) else {
        return;
    };
    *engine.scene_mut() = quad_scene(Color::RED);
    assert!(matches!(
        engine.render_frame(ms(0)),
        Ok(FrameOutcome::Rendered(_))
    ));
    assert_px(
        &engine.read_headless_pixels().expect("readback"),
        32,
        32,
        [255, 0, 0],
        1,
    );
    assert!(!engine.needs_frame());

    // The same construction: equal revisions, slots and generations.
    let green = quad_scene(Color::GREEN);
    assert_eq!(green.revision(), engine.scene().revision());
    *engine.scene_mut() = green;
    assert!(engine.needs_frame(), "another scene needs a frame");
    assert!(matches!(
        engine.render_frame(ms(16)),
        Ok(FrameOutcome::Rendered(_))
    ));
    assert_px(
        &engine.read_headless_pixels().expect("readback"),
        32,
        32,
        [0, 255, 0],
        1,
    );
    // Also through `render_to_image`, which always renders.
    *engine.scene_mut() = quad_scene(Color::BLUE);
    assert_px(&render(&mut engine), 32, 32, [0, 0, 255], 1);
    assert!(engine.take_errors().is_empty());
}

#[test]
fn two_scenes_through_one_renderer_in_turn() {
    let Some(context) = context() else { return };
    let device = context.device();
    let mut renderer = Renderer::new(device, RenderSettings::default());
    let target =
        OffscreenTarget::new(device, 64, 64, wgpu::TextureFormat::Rgba8UnormSrgb).expect("target");
    let mut uploads = UploadQueue::new();
    let mut scenes = [quad_scene(Color::RED), quad_scene(Color::GREEN)];
    for (which, rgb) in [(0, [255, 0, 0]), (1, [0, 255, 0]), (0, [255, 0, 0])] {
        let scene = &mut scenes[which];
        let frame = renderer
            .encode_frame(
                device,
                scene,
                &target.frame_target(),
                &mut NoHooks,
                &mut uploads,
            )
            .expect("encode");
        uploads.flush(context.queue());
        context.queue().submit(frame.commands);
        let image = target
            .read_pixels(device, context.queue())
            .expect("readback");
        assert_px(&image, 32, 32, rgb, 1);
    }
    assert!(renderer.take_errors().is_empty());
    assert!(context.errors().take().is_empty());
}

#[test]
fn missing_resources_do_not_grow_the_error_list_without_bound() {
    let Some(mut engine) = engine(16, 16) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_retention(ResourceRetention::ReleaseAfterUpload);
    scene.set_camera(ortho_camera());
    let texture = scene
        .add_texture(
            ImageData::solid(Color::RED, 4, 4).expect("image"),
            TextureOptions::NEAREST,
        )
        .expect("texture");
    let material = scene
        .add_material(Material::unlit_textured(Color::WHITE, texture))
        .expect("material");
    let mesh = scene.add_mesh(primitives::quad(Vec2::ONE)).expect("mesh");
    scene.add_node(Node::new(mesh, material));
    render(&mut engine);
    assert!(engine.take_errors().is_empty());

    // The CPU copies are gone: every resource sync reports both again.
    engine.renderer_mut().invalidate_device();
    for i in 0..200 {
        let color = Color::rgb(i as f32 / 200.0, 1.0, 1.0);
        engine
            .scene_mut()
            .set_material_color(material, color)
            .expect("material");
        render(&mut engine);
    }
    let errors = engine.renderer_mut().take_errors();
    assert!(errors.len() <= 64, "{} errors kept", errors.len());
    assert!(engine.renderer().dropped_errors() > 0);
}

/// Loses the engine's device and recovers it.
fn lose_and_recover(engine: &mut Engine, now: u64) {
    engine.device().destroy();
    // Some backends report the loss only once the device is polled.
    let _ = engine.render_frame(ms(now));
    let _ = engine.context().wait_idle();
    assert!(engine.context().is_device_lost());
    engine.recover_device().expect("recover");
}

#[test]
fn device_generation_counts_recoveries() {
    let Some(mut engine) = engine(32, 32) else {
        return;
    };
    simple_scene(&mut engine);
    assert_eq!(engine.device_generation(), 0);
    assert!(engine.render_frame(ms(0)).is_ok());
    lose_and_recover(&mut engine, 16);
    assert_eq!(engine.device_generation(), 1);
    assert!(engine.render_frame(ms(32)).is_ok());
    lose_and_recover(&mut engine, 48);
    assert_eq!(engine.device_generation(), 2);
    // Rendering does not count.
    assert!(engine.render_frame(ms(64)).is_ok());
    assert_eq!(engine.device_generation(), 2);
}

const TINT_WGSL: &str = r"
@group(2) @binding(0) var<storage, read> tint: array<vec4<f32>, 4>;

@vertex
fn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(position, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return tint[0];
}
";

/// A raw bind group of a 64-byte, read-only storage buffer on `device`.
fn tint_group(device: &wgpu::Device) -> RawBindGroup {
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("raw tint"),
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
        label: Some("raw tint"),
        size: 64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("raw tint"),
        layout: &layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });
    RawBindGroup::new(std::sync::Arc::new(layout), std::sync::Arc::new(group))
}

#[test]
fn a_raw_bind_group_of_a_lost_device_is_quarantined() {
    let Some(mut engine) = engine(32, 32) else {
        return;
    };
    let raw = tint_group(engine.device());
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let shader = scene.add_shader("tint", TINT_WGSL).expect("shader");
    let mesh = scene
        .add_mesh(primitives::quad(Vec2::splat(1.0)))
        .expect("mesh");
    let custom = scene
        .add_material(Material::custom(shader).with_raw_bind_group(raw))
        .expect("material");
    let green = scene
        .add_material(Material::unlit(Color::GREEN))
        .expect("material");
    scene.add_node(Node::new(mesh, custom));
    scene.add_node(Node::new(mesh, green));
    let target = |engine: &Engine| {
        OffscreenTarget::new(engine.device(), 32, 32, wgpu::TextureFormat::Rgba8UnormSrgb)
            .expect("target")
    };
    let stats = engine.render_to(&target(&engine)).expect("render");
    assert_eq!((stats.nodes_drawn, stats.nodes_skipped), (2, 0));
    assert!(engine.take_errors().is_empty());

    // The application does not replace its bind group after recovering.
    // wgpu refuses the old device's layout when the pipeline is made (or, at
    // the latest, when the frame is finished): at most one frame fails, the
    // material is reported once and skipped, and the rest is drawn.
    lose_and_recover(&mut engine, 16);
    let after = target(&engine);
    let mut failed = 0;
    let mut errors = Vec::new();
    let mut last = None;
    for _ in 0..3 {
        match engine.render_to(&after) {
            Ok(stats) => last = Some(stats),
            Err(RenderError::Validation(_)) => failed += 1,
            Err(other) => panic!("{other}"),
        }
        errors.extend(engine.take_errors());
    }
    assert!(failed <= 1, "at most one frame fails: {failed}");
    match &errors[..] {
        [RenderError::Shader(ShaderError::Device { name, .. })] => assert_eq!(name, "tint"),
        [RenderError::Scene(SceneError::InvalidMaterial(m))] => {
            assert!(m.contains("raw bind group"), "{m}")
        }
        _ => panic!("the material is reported once, and nothing else: {errors:?}"),
    }
    let stats = last.expect("frames after it");
    assert_eq!((stats.nodes_drawn, stats.nodes_skipped), (1, 1));
    let image = after
        .read_pixels(engine.device(), engine.queue())
        .expect("readback");
    assert_eq!(px(&image, 16, 16), [0, 255, 0, 255], "the rest is drawn");

    // Rebuilt on the new device, it draws again.
    let raw = tint_group(engine.device());
    engine
        .scene_mut()
        .set_material(custom, Material::custom(shader).with_raw_bind_group(raw))
        .expect("set");
    let stats = engine.render_to(&after).expect("render");
    assert_eq!((stats.nodes_drawn, stats.nodes_skipped), (2, 0));
    assert!(engine.take_errors().is_empty());
}
