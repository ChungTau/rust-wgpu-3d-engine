//! GPU test of [`UploadQueue::defer_into`]: a frame that is encoded and then dropped without
//! being submitted keeps its staged writes for the next submitted frame, so nothing reads
//! unwritten buffers and nothing has to be re-created (which would lose resources whose CPU
//! copies were released after upload).

mod common;

use common::*;
use engine_render::prelude::*;
use engine_render::{NoHooks, ResourceRetention, FRAME_GLOBALS_SIZE};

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
