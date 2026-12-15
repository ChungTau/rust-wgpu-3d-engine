//! GPU tests of what becomes of a frame's uploads. [`UploadQueue::defer_into`]: a frame that is
//! encoded and then dropped without being submitted keeps its staged writes for the next submitted
//! frame, so nothing reads unwritten buffers and nothing has to be re-created. Discarding: the next
//! frame re-creates only what the discarded writes created or updated — through the same queue or
//! a fresh one, giving back CPU copies released after upload — and an unresolved frame refuses the
//! next one.

mod common;

use common::*;
use engine_render::prelude::*;
use engine_render::{
    FrameStage, FrameStages, NoHooks, RenderStats, ResourceRetention, FRAME_GLOBALS_SIZE,
};

fn scene() -> Scene {
    let mut scene = Scene::new();
    scene.set_retention(ResourceRetention::ReleaseAfterUpload);
    scene.set_camera(front_camera());
    scene.set_clear_color(Color::BLACK);
    let mesh = scene.add_mesh(primitives::cube(1.0)).expect("mesh");
    let texture = scene
        .add_texture(
            ImageData::solid(Color::WHITE, 4, 4).expect("image"),
            TextureOptions::default(),
        )
        .expect("texture");
    let material = scene
        .add_material(Material::unlit_textured(Color::RED, texture))
        .expect("material");
    scene.add_node(Node::new(mesh, material));
    scene
}

#[test]
fn a_dropped_frame_keeps_its_uploads_for_the_next_one() {
    let Some(context) = context() else { return };
    let (device, queue) = (context.device(), context.queue());
    let target =
        OffscreenTarget::new(device, 32, 32, wgpu::TextureFormat::Rgba8UnormSrgb).expect("target");

    // The reference: one frame, submitted.
    let mut reference_scene = scene();
    let mut reference = Renderer::new(device, RenderSettings::default());
    let mut uploads = UploadQueue::new();
    let frame = reference
        .encode(
            device,
            &mut reference_scene,
            &target.frame_target(),
            &mut NoHooks,
            &mut uploads,
        )
        .expect("encode");
    uploads.flush(queue);
    queue.submit([frame.commands]);
    let expected = target.read_pixels(device, queue).expect("readback");
    let red = |p: [u8; 4]| p[0] > 200 && p[1] < 40 && p[2] < 40;
    assert!(count(&expected, red) > 50, "the reference shows the cube");

    // The same scene: the first frame is encoded, then dropped unsubmitted.
    let mut scene = scene();
    let mut renderer = Renderer::new(device, RenderSettings::default());
    let mut uploads = UploadQueue::new();
    let mut deferred = UploadQueue::new();
    let dropped = renderer
        .encode(
            device,
            &mut scene,
            &target.frame_target(),
            &mut NoHooks,
            &mut uploads,
        )
        .expect("encode");
    drop(dropped);
    let staged = uploads.pending_bytes();
    uploads.defer_into(&mut deferred);
    assert!(uploads.is_empty());
    assert_eq!(deferred.pending_bytes(), staged);
    let globals = FRAME_GLOBALS_SIZE;
    assert!(
        staged > globals + 1000,
        "mesh and texture bytes were staged"
    );
    assert!(
        scene
            .nodes()
            .next()
            .is_some_and(|(_, node)| scene.mesh(node.mesh).is_none()),
        "the mesh's CPU copy is released: a re-creation could not restore it"
    );

    // The next frame neither fails with pending uploads nor stages everything again.
    let frame = renderer
        .encode(
            device,
            &mut scene,
            &target.frame_target(),
            &mut NoHooks,
            &mut uploads,
        )
        .expect("encode after a deferral");
    assert!(
        uploads.pending_bytes() < globals + 1000,
        "only per-frame data (frame globals and instances) is staged again: {}",
        uploads.pending_bytes()
    );
    // Older writes first.
    let carried = deferred.flush(queue);
    uploads.flush(queue);
    queue.submit([frame.commands]);
    assert_eq!(carried.bytes, staged);
    let image = target.read_pixels(device, queue).expect("readback");
    assert_eq!(image.pixels, expected.pixels, "the same picture");
    assert!(renderer.take_errors().is_empty());
    assert!(context.errors().take().is_empty());

    // Two deferrals in a row keep their order: the newer per-frame data wins.
    for _ in 0..2 {
        let dropped = renderer
            .encode(
                device,
                &mut scene,
                &target.frame_target(),
                &mut NoHooks,
                &mut uploads,
            )
            .expect("encode");
        drop(dropped);
        uploads.defer_into(&mut deferred);
    }
    let frame = renderer
        .encode(
            device,
            &mut scene,
            &target.frame_target(),
            &mut NoHooks,
            &mut uploads,
        )
        .expect("encode");
    deferred.flush(queue);
    uploads.flush(queue);
    queue.submit([frame.commands]);
    let image = target.read_pixels(device, queue).expect("readback");
    assert_eq!(image.pixels, expected.pixels);
    assert!(renderer.take_errors().is_empty());
}

/// A green quad over the centre of an orthographic view.
fn green_scene(retention: ResourceRetention) -> (Scene, MeshHandle) {
    let mut scene = Scene::new();
    scene.set_retention(retention);
    scene.set_clear_color(Color::BLACK);
    scene.set_camera(ortho_camera());
    let mesh = scene.add_mesh(primitives::quad(Vec2::ONE)).expect("mesh");
    let material = scene
        .add_material(Material::unlit(Color::GREEN))
        .expect("material");
    scene.add_node(Node::new(mesh, material));
    (scene, mesh)
}

fn centre(image: &ImageData) -> [u8; 4] {
    px(image, image.width / 2, image.height / 2)
}

#[test]
fn a_discarded_frame_is_drawn_again_through_a_fresh_queue() {
    let Some(context) = context() else { return };
    let (device, queue) = (context.device(), context.queue());
    let target =
        OffscreenTarget::new(device, 32, 32, wgpu::TextureFormat::Rgba8UnormSrgb).expect("target");
    for retention in [
        ResourceRetention::KeepCpuCopies,
        ResourceRetention::ReleaseAfterUpload,
    ] {
        for fresh in [true, false] {
            let (mut scene, _) = green_scene(retention);
            let mut renderer = Renderer::new(device, RenderSettings::default());
            let mut uploads = UploadQueue::new();
            let abandoned = renderer
                .encode(
                    device,
                    &mut scene,
                    &target.frame_target(),
                    &mut NoHooks,
                    &mut uploads,
                )
                .expect("encode");
            drop(abandoned);
            uploads.discard();
            if fresh {
                uploads = UploadQueue::new();
            }
            let frame = renderer
                .encode(
                    device,
                    &mut scene,
                    &target.frame_target(),
                    &mut NoHooks,
                    &mut uploads,
                )
                .expect("encode again");
            assert!(uploads.pending_bytes() > 1000, "the quad is staged again");
            uploads.flush(queue);
            queue.submit([frame.commands]);
            let image = target.read_pixels(device, queue).expect("readback");
            assert_eq!(frame.stats.nodes_drawn, 1);
            assert_eq!(
                centre(&image),
                [0, 255, 0, 255],
                "{retention:?}, fresh queue {fresh}"
            );
            assert!(renderer.take_errors().is_empty());
        }
    }
    assert!(context.errors().take().is_empty());
}

/// Hooks with a stage that always fails.
struct Fail;

impl FrameHooks for Fail {
    fn stages(&mut self) -> FrameStages {
        FrameStages::ALL
    }

    fn encode_stage(&mut self, _: FrameStage, _: &mut FrameContext<'_>) -> Result<(), String> {
        Err("failed on purpose".to_owned())
    }
}

fn green_engine(retention: ResourceRetention) -> Option<(Engine, MeshHandle, OffscreenTarget)> {
    let mut engine = engine(32, 32)?;
    let scene = engine.scene_mut();
    scene.set_retention(retention);
    scene.set_clear_color(Color::BLACK);
    scene.set_camera(ortho_camera());
    let mesh = scene.add_mesh(primitives::quad(Vec2::ONE)).expect("mesh");
    let material = scene
        .add_material(Material::unlit(Color::GREEN))
        .expect("material");
    scene.add_node(Node::new(mesh, material));
    let target = OffscreenTarget::new(engine.device(), 32, 32, wgpu::TextureFormat::Rgba8UnormSrgb)
        .expect("target");
    Some((engine, mesh, target))
}

fn drawn(stats: &RenderStats) -> (u32, u32) {
    (stats.nodes_drawn, stats.nodes_skipped)
}

#[test]
fn a_failed_stage_keeps_what_earlier_frames_uploaded() {
    for retention in [
        ResourceRetention::KeepCpuCopies,
        ResourceRetention::ReleaseAfterUpload,
    ] {
        let Some((mut engine, _, target)) = green_engine(retention) else {
            return;
        };
        let first = engine.render_to(&target).expect("the first frame");
        assert_eq!(drawn(&first), (1, 0));
        engine.set_hooks(Box::new(Fail));
        let failed = engine.render_to(&target);
        assert!(matches!(failed, Err(RenderError::Hook(_))), "{failed:?}");
        engine.set_hooks(Box::new(NoHooks));
        let stats = engine.render_to(&target).expect("the retry");
        assert_eq!(drawn(&stats), (1, 0), "{retention:?}");
        assert!(engine.take_errors().is_empty(), "{retention:?}");
        // The mesh the first frame uploaded is not uploaded again.
        assert!(
            stats.upload_bytes < first.upload_bytes,
            "{} after {}",
            stats.upload_bytes,
            first.upload_bytes
        );
        let image = target
            .read_pixels(engine.device(), engine.queue())
            .expect("readback");
        assert_eq!(centre(&image), [0, 255, 0, 255]);
    }
}

#[test]
fn a_discarded_first_upload_is_restored_when_cpu_copies_are_released() {
    let Some((mut engine, mesh, target)) = green_engine(ResourceRetention::ReleaseAfterUpload)
    else {
        return;
    };
    // The very first frame, which creates everything, fails and is
    // discarded: its writes held the only CPU copies.
    engine.set_hooks(Box::new(Fail));
    assert!(engine.render_to(&target).is_err());
    assert!(engine.scene().mesh(mesh).is_none(), "released when staged");
    engine.set_hooks(Box::new(NoHooks));
    let stats = engine.render_to(&target).expect("the retry");
    assert_eq!(drawn(&stats), (1, 0));
    assert!(engine.take_errors().is_empty());
    let image = target
        .read_pixels(engine.device(), engine.queue())
        .expect("readback");
    assert_eq!(centre(&image), [0, 255, 0, 255]);
    assert!(
        engine.scene().mesh(mesh).is_none(),
        "released again once uploaded"
    );
}

#[test]
fn switching_queues_with_an_unresolved_batch_is_refused() {
    let Some(context) = context() else { return };
    let (device, queue) = (context.device(), context.queue());
    let target =
        OffscreenTarget::new(device, 32, 32, wgpu::TextureFormat::Rgba8UnormSrgb).expect("target");
    for flush in [true, false] {
        let (mut scene, _) = green_scene(ResourceRetention::KeepCpuCopies);
        let mut renderer = Renderer::new(device, RenderSettings::default());
        let mut first = UploadQueue::new();
        let mut second = UploadQueue::new();
        let mut encode = |renderer: &mut Renderer, uploads: &mut UploadQueue| {
            renderer.encode(
                device,
                &mut scene,
                &target.frame_target(),
                &mut NoHooks,
                uploads,
            )
        };
        let frame = encode(&mut renderer, &mut first).expect("encode");
        let refused = encode(&mut renderer, &mut second);
        assert!(
            matches!(refused, Err(RenderError::PendingUploads)),
            "{refused:?}"
        );
        assert!(second.is_empty(), "nothing staged by the refused frame");
        if flush {
            first.flush(queue);
            queue.submit([frame.commands]);
        } else {
            first.discard();
        }
        let frame = encode(&mut renderer, &mut second).expect("once resolved");
        second.flush(queue);
        queue.submit([frame.commands]);
        let image = target.read_pixels(device, queue).expect("readback");
        assert_eq!(centre(&image), [0, 255, 0, 255], "flushed first: {flush}");
        assert!(renderer.take_errors().is_empty());
    }
}

#[test]
fn a_deferred_batch_that_is_later_discarded_rolls_back() {
    let Some(context) = context() else { return };
    let (device, queue) = (context.device(), context.queue());
    let target =
        OffscreenTarget::new(device, 32, 32, wgpu::TextureFormat::Rgba8UnormSrgb).expect("target");
    let mut reference_scene = scene();
    let mut reference = Renderer::new(device, RenderSettings::default());
    let mut uploads = UploadQueue::new();
    let frame = reference
        .encode(
            device,
            &mut reference_scene,
            &target.frame_target(),
            &mut NoHooks,
            &mut uploads,
        )
        .expect("encode");
    uploads.flush(queue);
    queue.submit([frame.commands]);
    let expected = target.read_pixels(device, queue).expect("readback");

    let mut scene = scene();
    let mut renderer = Renderer::new(device, RenderSettings::default());
    let mut later = UploadQueue::new();
    let mut encode = |renderer: &mut Renderer, uploads: &mut UploadQueue| {
        renderer
            .encode(
                device,
                &mut scene,
                &target.frame_target(),
                &mut NoHooks,
                uploads,
            )
            .expect("encode")
    };
    // Dropped: its writes (which create the cube and its texture, whose CPU
    // copies are then released) are kept for later.
    drop(encode(&mut renderer, &mut uploads));
    uploads.defer_into(&mut later);
    renderer.frame_dropped();
    // The next frame trusts them to follow; its own writes are flushed.
    let unsent = encode(&mut renderer, &mut uploads);
    assert!(uploads.pending_bytes() < FRAME_GLOBALS_SIZE + 1000);
    uploads.flush(queue);
    drop(unsent);
    // They never do.
    later.discard();
    let frame = encode(&mut renderer, &mut uploads);
    assert!(uploads.pending_bytes() > 1000, "created again");
    uploads.flush(queue);
    queue.submit([frame.commands]);
    let image = target.read_pixels(device, queue).expect("readback");
    assert_eq!(image.pixels, expected.pixels);
    assert!(renderer.take_errors().is_empty());
    assert!(context.errors().take().is_empty());
}
