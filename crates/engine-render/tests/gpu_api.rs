//! GPU tests of the `Engine` API: sample count before the first frame,
//! scene time in headless rendering, typed hook access, frame timings,
//! polling, the cached `render_to_image` target, change detection in
//! on-demand mode, and sRGB handling of fullscreen passes.

mod common;

use std::time::{Duration, Instant};

use common::*;
use engine_render::ext::{self, BindEntry, Gpu, Recorder};
use engine_render::prelude::*;
use engine_render::shader::SHADER_PRELUDE;
use engine_render::{
    FullscreenPass, FullscreenPassDesc, NoHooks, RenderMode, RenderSettings, SkipReason,
};

#[test]
fn sample_count_is_known_before_the_first_frame() {
    let Some(mut engine) = engine(32, 32) else {
        return;
    };
    let samples = engine.sample_count();
    assert!([1, 2, 4, 8, 16].contains(&samples), "{samples}");
    assert_eq!(engine.renderer().sample_count(), Some(samples));
    assert_eq!(
        engine.config().render.sample_count,
        4,
        "the request is kept"
    );
    let stats = engine
        .render_to(
            &OffscreenTarget::new(engine.device(), 32, 32, wgpu::TextureFormat::Rgba8UnormSrgb)
                .expect("target"),
        )
        .expect("render");
    assert_eq!(stats.sample_count, samples);
    assert_eq!(engine.sample_count(), samples);

    // A bare renderer knows nothing until a device and format are given.
    let mut renderer = Renderer::new(engine.device(), RenderSettings::default());
    assert_eq!(renderer.sample_count(), None);
    let resolved =
        renderer.resolve_sample_count(engine.device(), wgpu::TextureFormat::Rgba8UnormSrgb);
    assert_eq!(resolved, samples);
    assert_eq!(renderer.sample_count(), Some(resolved));
    // Other settings: the resolved count no longer applies.
    renderer.set_settings(RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    });
    assert_eq!(renderer.sample_count(), None);
    assert_eq!(
        renderer.resolve_sample_count(engine.device(), wgpu::TextureFormat::Rgba8UnormSrgb),
        1
    );
    assert!(engine.take_errors().is_empty());
}

/// A fullscreen-ish quad whose red channel is `fract(time)`.
const TIME_WGSL: &str = r#"
@vertex
fn vs_main(@location(0) position: vec3<f32>, instance: InstanceInput) -> @builtin(position) vec4<f32> {
    return frame.view_proj * instance_model(instance) * vec4<f32>(position, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return encode_output(vec4<f32>(fract(frame.params.x), 0.0, 0.0, 1.0));
}
"#;

fn time_scene(engine: &mut Engine) {
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    let shader = scene
        .add_shader("time", &format!("{SHADER_PRELUDE}\n{TIME_WGSL}"))
        .expect("shader");
    let mesh = scene
        .add_mesh(primitives::quad(Vec2::splat(4.0)))
        .expect("mesh");
    let material = scene
        .add_material(Material::custom(shader).double_sided())
        .expect("material");
    scene.add_node(Node::new(mesh, material));
}

#[test]
fn headless_renders_use_the_engine_time() {
    let Some(mut engine) = engine(16, 16) else {
        return;
    };
    time_scene(&mut engine);
    assert_eq!(engine.time(), 0.0);
    engine.set_time(0.25);
    let early = render(&mut engine);
    engine.set_time(0.75);
    let late = render(&mut engine);
    engine.set_time(0.25);
    let again = render(&mut engine);
    assert!(
        px(&late, 8, 8)[0] > px(&early, 8, 8)[0] + 40,
        "{:?} vs {:?}",
        px(&late, 8, 8),
        px(&early, 8, 8)
    );
    assert_eq!(early.pixels, again.pixels, "same time, same image");

    // `render_frame` takes its time from `now`.
    engine
        .render_frame(Duration::from_millis(1750))
        .expect("frame");
    assert_eq!(engine.time(), 1.75);
    // An idle tick (on-demand, nothing changed) keeps the scene time.
    assert_eq!(
        engine
            .render_frame(Duration::from_millis(2500))
            .expect("tick"),
        FrameOutcome::Skipped(SkipReason::Idle)
    );
    assert_eq!(engine.time(), 1.75);
    let from_frame = engine.read_headless_pixels().expect("readback");
    assert!(near(
        px(&from_frame, 8, 8),
        px(&late, 8, 8)[..3].try_into().expect("rgb"),
        1
    ));
    assert!(engine.take_errors().is_empty());
}

/// Counts its frames; its colour is the scene's business.
#[derive(Default)]
struct CountingHooks {
    frames: u32,
    flag: bool,
}

impl FrameHooks for CountingHooks {
    fn after_main_pass(&mut self, _ctx: &mut FrameContext<'_>) {
        self.frames += 1;
    }
}

#[test]
fn installed_hooks_stay_reachable_and_request_frames() {
    let Some(mut engine) = engine(16, 16) else {
        return;
    };
    assert!(engine.hooks::<NoHooks>().is_some());
    engine.set_hooks(Box::new(CountingHooks::default()));
    assert!(engine.hooks::<NoHooks>().is_none());
    assert!(engine.hooks_mut::<NoHooks>().is_none());

    let mut now = Duration::ZERO;
    let mut tick = |engine: &mut Engine| {
        now += Duration::from_millis(16);
        engine.render_frame(now).expect("frame")
    };
    assert!(matches!(tick(&mut engine), FrameOutcome::Rendered(_)));
    assert_eq!(
        tick(&mut engine),
        FrameOutcome::Skipped(SkipReason::Idle),
        "on-demand: idle"
    );
    assert_eq!(engine.hooks::<CountingHooks>().expect("hooks").frames, 1);

    // A change through `hooks_mut` is shown without `request_frame`.
    engine.hooks_mut::<CountingHooks>().expect("hooks").flag = true;
    assert!(matches!(tick(&mut engine), FrameOutcome::Rendered(_)));
    assert_eq!(tick(&mut engine), FrameOutcome::Skipped(SkipReason::Idle));
    let hooks = engine.hooks::<CountingHooks>().expect("hooks");
    assert!(hooks.flag);
    assert_eq!(hooks.frames, 2);

    // Taken back out, still the same object.
    let taken: Box<dyn std::any::Any> = engine.take_hooks();
    let taken = taken.downcast::<CountingHooks>().expect("concrete type");
    assert_eq!(taken.frames, 2);
    assert!(engine.hooks::<NoHooks>().is_some());
    assert!(matches!(tick(&mut engine), FrameOutcome::Rendered(_)));
}

#[test]
fn frame_stats_time_encode_and_submit() {
    let Some(mut engine) = engine(64, 64) else {
        return;
    };
    time_scene(&mut engine);
    let target = OffscreenTarget::new(engine.device(), 64, 64, wgpu::TextureFormat::Rgba8UnormSrgb)
        .expect("target");
    let stats = engine.render_to(&target).expect("render");
    assert!(stats.encode_time > Duration::ZERO, "{stats:?}");
    assert!(stats.submit_time > Duration::ZERO, "{stats:?}");
    match engine.render_frame(Duration::ZERO).expect("frame") {
        FrameOutcome::Rendered(stats) => {
            assert!(stats.encode_time > Duration::ZERO && stats.submit_time > Duration::ZERO);
        }
        other => panic!("expected a frame, got {other:?}"),
    }
    // Driving the renderer directly: encode is timed, submit is the
    // caller's and stays zero.
    let mut renderer = Renderer::new(engine.device(), RenderSettings::default());
    let mut uploads = UploadQueue::new();
    let mut scene = Scene::new();
    let encoded = renderer
        .encode(
            engine.device(),
            &mut scene,
            &target.frame_target(),
            &mut NoHooks,
            &mut uploads,
        )
        .expect("encode");
    assert!(encoded.stats.encode_time > Duration::ZERO);
    assert_eq!(encoded.stats.submit_time, Duration::ZERO);
    uploads.flush(engine.queue());
    engine.queue().submit([encoded.commands]);

    let context = engine.context();
    assert!(
        context
            .wait_idle_timeout(Duration::from_secs(10))
            .expect("timed wait")
    );
    // Nothing in flight once the device is idle.
    assert!(
        context
            .wait_idle_timeout(Duration::ZERO)
            .expect("zero-time wait")
    );
    context.wait_idle().expect("wait");
    assert!(engine.maintain().expect("poll"));
}

#[test]
fn render_to_image_reuses_its_target() {
    let Some(mut engine) = engine(32, 32) else {
        return;
    };
    time_scene(&mut engine);
    assert!(engine.image_target().is_none());
    let first = engine.render_to_image(32, 24).expect("render");
    let texture = engine.image_target().expect("kept").texture().clone();
    for _ in 0..3 {
        let image = engine.render_to_image(32, 24).expect("render");
        assert_eq!(image.pixels, first.pixels);
        assert_eq!(
            engine.image_target().expect("kept").texture(),
            &texture,
            "no new allocation at the same size"
        );
    }
    let resized = engine.render_to_image(20, 10).expect("render");
    assert_eq!((resized.width, resized.height), (20, 10));
    let target = engine.image_target().expect("kept");
    assert_eq!(target.size(), (20, 10));
    assert_ne!(target.texture(), &texture, "a new size allocates");

    engine.release_image_target();
    assert!(engine.image_target().is_none());
    engine.render_to_image(20, 10).expect("render");
    assert!(engine.image_target().is_some());
    engine.trim();
    assert!(engine.image_target().is_none());
    assert!(engine.take_errors().is_empty());
}

const READBACK_TIMEOUT: Duration = Duration::from_secs(10);

#[test]
fn offscreen_readback_poll_matches_blocking_and_finishes_once() {
    let Some(mut engine) = engine(19, 11) else {
        return;
    };
    time_scene(&mut engine);
    engine.set_time(0.25);
    let target = OffscreenTarget::new(engine.device(), 19, 11, wgpu::TextureFormat::Rgba8UnormSrgb)
        .expect("target");
    engine.render_to(&target).expect("render");
    let mut readback = target
        .begin_read_pixels(engine.device(), engine.queue())
        .expect("begin readback");

    let started = Instant::now();
    let image = loop {
        if let Some(image) = readback.poll(engine.device()).expect("poll readback") {
            break image;
        }
        assert!(
            started.elapsed() < READBACK_TIMEOUT,
            "readback did not finish"
        );
        std::thread::sleep(Duration::from_millis(1));
    };
    let expected = target
        .read_pixels(engine.device(), engine.queue())
        .expect("blocking readback");
    assert_eq!(image, expected);
    assert!(matches!(
        readback.poll(engine.device()),
        Err(RenderError::Readback(message)) if message == "already finished"
    ));
    assert!(engine.take_errors().is_empty());
}

#[test]
fn render_to_image_readbacks_complete_independently() {
    let Some(mut engine) = engine(19, 11) else {
        return;
    };
    time_scene(&mut engine);
    engine.set_time(0.25);
    let expected_early = render(&mut engine);
    let mut early = engine.begin_render_to_image(19, 11).expect("begin early");
    let target = engine
        .image_target()
        .expect("first target")
        .texture()
        .clone();
    engine.set_time(0.75);
    let mut late = engine.begin_render_to_image(19, 11).expect("begin late");
    assert_eq!(
        engine.image_target().expect("reused target").texture(),
        &target
    );
    // The later request can be finished before consuming the earlier image.
    let late = late
        .wait(engine.device(), READBACK_TIMEOUT)
        .expect("wait for late readback")
        .expect("late image");
    let early = engine
        .poll_readback(&mut early)
        .expect("poll early readback")
        .expect("early image");
    let expected_late = render(&mut engine);
    assert_eq!(early, expected_early);
    assert_eq!(late, expected_late);
    assert_ne!(early.pixels, late.pixels);
    assert!(engine.take_errors().is_empty());
}

#[test]
fn dropped_readback_leaves_the_device_usable() {
    let Some(mut engine) = engine(3, 2) else {
        return;
    };
    let readback = engine.begin_render_to_image(3, 2).expect("begin readback");
    drop(readback);
    let image = engine
        .image_target()
        .expect("target")
        .read_pixels(engine.device(), engine.queue())
        .expect("read after dropping ticket");
    assert_eq!((image.width, image.height, image.pixels.len()), (3, 2, 24));
    assert!(engine.take_errors().is_empty());
}

#[test]
fn readback_zero_timeout_can_be_retried() {
    let Some(mut engine) = engine(9, 5) else {
        return;
    };
    let mut readback = engine.begin_render_to_image(9, 5).expect("begin readback");
    let image = match readback
        .wait(engine.device(), Duration::ZERO)
        .expect("zero-time wait")
    {
        Some(image) => image,
        None => readback
            .wait(engine.device(), READBACK_TIMEOUT)
            .expect("wait for pending readback")
            .expect("image before deadline"),
    };
    assert_eq!((image.width, image.height), (9, 5));
    assert!(engine.take_errors().is_empty());
}

#[test]
fn readback_error_finishes_the_ticket() {
    let Some(mut engine) = engine(3, 2) else {
        return;
    };
    let Some(other) = context() else {
        return;
    };
    let mut readback = engine.begin_render_to_image(3, 2).expect("begin readback");
    assert!(matches!(
        readback.poll(other.device()),
        Err(RenderError::Readback(message)) if message.contains("different device")
    ));
    assert!(matches!(
        readback.wait(engine.device(), READBACK_TIMEOUT),
        Err(RenderError::Readback(message)) if message == "already finished"
    ));
    assert!(engine.take_errors().is_empty());
}

#[test]
fn bgra_readback_matches_rgba() {
    let Some(mut engine) = engine(13, 7) else {
        return;
    };
    time_scene(&mut engine);
    engine.set_time(0.75);
    let rgba = render(&mut engine);
    let bgra_target =
        OffscreenTarget::new(engine.device(), 13, 7, wgpu::TextureFormat::Bgra8UnormSrgb)
            .expect("BGRA target");
    engine.render_to(&bgra_target).expect("render to BGRA");
    let mut readback = bgra_target
        .begin_read_pixels(engine.device(), engine.queue())
        .expect("begin BGRA readback");
    let bgra = readback
        .wait(engine.device(), READBACK_TIMEOUT)
        .expect("wait for BGRA")
        .expect("BGRA image");
    assert!(px(&rgba, 6, 3)[0] > px(&rgba, 6, 3)[2]);
    assert_eq!(bgra, rgba);
    assert_eq!(
        bgra,
        bgra_target
            .read_pixels(engine.device(), engine.queue())
            .expect("blocking BGRA"),
    );
    assert!(engine.take_errors().is_empty());
}

#[test]
fn config_is_readable() {
    let Some(mut engine) = engine(24, 16) else {
        return;
    };
    assert_eq!(engine.render_mode(), RenderMode::OnDemand);
    assert_eq!(engine.config().headless_size, (24, 16));
    engine.set_render_mode(RenderMode::Continuous);
    assert_eq!(engine.render_mode(), RenderMode::Continuous);
    assert_eq!(engine.config().mode, RenderMode::Continuous);
}

/// A scene edit returning whether it changed anything.
type Change = Box<dyn Fn(&mut Scene) -> bool>;

#[test]
fn equal_values_cost_no_frame_in_on_demand_mode() {
    let Some(mut engine) = engine(16, 16) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    let mesh = scene
        .add_mesh(primitives::quad(Vec2::splat(1.0)))
        .expect("mesh");
    let material = scene
        .add_material(Material::unlit(Color::RED))
        .expect("material");
    let node = scene.add_node(Node::new(mesh, material));
    let buffer = scene.add_buffer(vec![1; 16]);

    let mut now = Duration::ZERO;
    let mut submissions_after = |engine: &mut Engine, change: &dyn Fn(&mut Scene) -> bool| {
        let changed = change(engine.scene_mut());
        let before = engine.submissions();
        for _ in 0..3 {
            now += Duration::from_millis(16);
            engine.render_frame(now).expect("frame");
        }
        (changed, engine.submissions() - before)
    };
    // Settle.
    submissions_after(&mut engine, &|_| false);

    let camera = ortho_camera();
    let moved = camera.looking_at(Vec3::new(0.1, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
    let transform = Mat4::from_translation(Vec3::X * 0.1);
    let cases: Vec<(&str, Change, Change)> = vec![
        (
            "camera",
            Box::new(move |s| s.set_camera(camera)),
            Box::new(move |s| s.set_camera(moved)),
        ),
        (
            "clear colour",
            Box::new(|s| s.set_clear_color(s.clear_color())),
            Box::new(|s| s.set_clear_color(Color::BLUE)),
        ),
        (
            "ambient",
            Box::new(|s| s.set_ambient(*s.ambient())),
            Box::new(|s| {
                let mut a = *s.ambient();
                a.intensity += 0.1;
                s.set_ambient(a)
            }),
        ),
        (
            "node transform",
            Box::new(move |s| s.set_node_transform(node, Mat4::IDENTITY).expect("node")),
            Box::new(move |s| s.set_node_transform(node, transform).expect("node")),
        ),
        (
            "node tint",
            Box::new(move |s| s.set_node_tint(node, Color::WHITE).expect("node")),
            Box::new(move |s| s.set_node_tint(node, Color::GREEN).expect("node")),
        ),
        (
            "node visibility",
            Box::new(move |s| s.set_node_visible(node, true).expect("node")),
            Box::new(move |s| s.set_node_visible(node, false).expect("node")),
        ),
        (
            "material colour",
            Box::new(move |s| {
                s.set_material_color(material, Color::RED)
                    .expect("material")
            }),
            Box::new(move |s| {
                s.set_material_color(material, Color::BLUE)
                    .expect("material")
            }),
        ),
        (
            "buffer bytes",
            Box::new(move |s| s.update_buffer(buffer, 0, &[1; 16]).expect("buffer")),
            Box::new(move |s| s.update_buffer(buffer, 0, &[2; 16]).expect("buffer")),
        ),
    ];
    for (name, same, different) in &cases {
        let revision = engine.scene().revision();
        assert_eq!(
            submissions_after(&mut engine, same.as_ref()),
            (false, 0),
            "{name}: an equal value"
        );
        assert_eq!(engine.scene().revision(), revision, "{name}");
        assert_eq!(
            submissions_after(&mut engine, different.as_ref()),
            (true, 1),
            "{name}: a different value"
        );
        assert_eq!(engine.scene().revision(), revision + 1, "{name}");
    }
    // The `_mut` accessors always count as a change.
    assert_eq!(
        submissions_after(&mut engine, &|s| {
            s.camera_mut();
            true
        }),
        (true, 1)
    );
    assert!(engine.take_errors().is_empty());
}

/// Writes the linear colour of a uniform through `fullscreen_output`.
const SOLID_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> color: vec4<f32>;

@fragment
fn fs_main(v: FullscreenVertex) -> @location(0) vec4<f32> {
    return fullscreen_output(color);
}
"#;

#[test]
fn fullscreen_pass_displays_the_same_colours_on_srgb_and_unorm_targets() {
    let Some(context) = context() else { return };
    let device = context.device();
    let queue = context.queue();
    // Owner code: it holds the device, so it may wrap it (and its objects).
    let gpu = Gpu::new(device, ext::next_generation());
    let mut pass = FullscreenPass::new(
        gpu,
        &FullscreenPassDesc {
            label: "solid",
            fragment_wgsl: SOLID_WGSL,
            fragment_entry: None,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            blend: None,
            bind_group_layouts: None,
        },
    )
    .expect("pass");
    let linear = [0.2f32, 0.5, 0.8, 1.0];
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("colour"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&linear));
    let buffer = gpu.adopt_buffer(buffer);
    // One bind group, made once, for both formats' pipelines.
    let group = pass
        .bind_group(0, |pass| {
            gpu.create_bind_group(
                Some("colour"),
                &pass.bind_group_layout(0).expect("group 0"),
                &[BindEntry::buffer(0, &buffer)],
            )
        })
        .expect("bind group");
    let mut images = Vec::new();
    for format in [
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Bgra8Unorm,
    ] {
        let target = OffscreenTarget::new(device, 8, 8, format).expect("target");
        let view = gpu.adopt_texture_view(target.view().clone());
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut recorder = Recorder::new(&mut encoder, gpu.generation());
        pass.draw(
            gpu,
            &mut recorder,
            (&view).into(),
            format,
            &[(&group).into()],
            Some(wgpu::Color::BLACK),
        )
        .expect("draw");
        assert!(recorder.take_error().is_none());
        queue.submit([encoder.finish()]);
        images.push(target.read_pixels(device, queue).expect("readback"));
    }
    assert_eq!(pass.formats().count(), 3);
    assert_eq!(pass.bind_groups_created(), 1);
    let expected = [124u8, 188, 231]; // sRGB encoding of 0.2, 0.5, 0.8
    for image in &images {
        assert_px(image, 4, 4, expected, 1);
    }
    assert!(context.errors().take().is_empty());
}
