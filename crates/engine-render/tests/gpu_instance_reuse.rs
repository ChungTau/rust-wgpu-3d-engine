//! Resident instance records of a single large draw, checked against a
//! fresh renderer that must write the entire stream.

mod common;

use std::sync::Arc;

use common::{context, count, ortho_camera};
use engine_core::{DirectionalLight, LocalLight};
use engine_render::prelude::*;
use engine_render::{
    EncodedFrame, FRAME_GLOBALS_SIZE, FrameStage, FrameStages, NoHooks, RawBindGroup,
};

const LARGE: usize = 10_000;
const MINIMUM: usize = 1024;

fn settings() -> RenderSettings {
    RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    }
}

fn with_instances(n: usize) -> u64 {
    FRAME_GLOBALS_SIZE + 80 * n as u64
}

fn instances(n: usize, first_tint: Color) -> Vec<InstanceTransform> {
    // Most quads are outside the view, keeping the readback tests cheap.
    // Two visible placements and tints give edits observable consequences.
    let mut instances = vec![InstanceTransform::new(Mat4::from_translation(Vec3::X * 80.0)); n];
    instances[0] =
        InstanceTransform::new(Mat4::from_translation(Vec3::X * -0.4)).with_tint(first_tint);
    instances[1] =
        InstanceTransform::new(Mat4::from_translation(Vec3::X * 0.4)).with_tint(Color::GREEN);
    instances
}

fn scene(n: usize, first_tint: Color) -> (Scene, NodeHandle) {
    let mut scene = Scene::new();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let mesh = scene.add_mesh(primitives::quad(Vec2::splat(0.45))).unwrap();
    let material = scene.add_material(Material::unlit(Color::WHITE)).unwrap();
    let node = scene.add_node(Node::new(mesh, material).with_instances(instances(n, first_tint)));
    (scene, node)
}

struct Gpu {
    context: GpuContext,
    target: OffscreenTarget,
}

impl Gpu {
    fn open() -> Option<Self> {
        let context = context()?;
        let target = OffscreenTarget::new(
            context.device(),
            48,
            48,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        )
        .unwrap();
        Some(Self { context, target })
    }

    fn renderer(&self) -> Renderer {
        Renderer::new(self.context.device(), settings())
    }

    fn encode(
        &self,
        renderer: &mut Renderer,
        scene: &mut Scene,
        uploads: &mut UploadQueue,
    ) -> Result<EncodedFrame, RenderError> {
        renderer.encode(
            self.context.device(),
            scene,
            &self.target.frame_target(),
            &mut NoHooks,
            uploads,
        )
    }

    fn read(&self) -> ImageData {
        let image = self
            .target
            .read_pixels(self.context.device(), self.context.queue())
            .unwrap();
        assert!(self.context.errors().take().is_empty());
        image
    }

    fn submit(&self, frame: EncodedFrame, uploads: &mut UploadQueue) -> (RenderStats, ImageData) {
        let queue = self.context.queue();
        assert_eq!(uploads.flush(queue).bytes, frame.stats.upload_bytes);
        queue.submit([frame.commands]);
        (frame.stats, self.read())
    }

    fn render(
        &self,
        renderer: &mut Renderer,
        scene: &mut Scene,
        uploads: &mut UploadQueue,
    ) -> (RenderStats, ImageData) {
        let frame = self.encode(renderer, scene, uploads).unwrap();
        self.submit(frame, uploads)
    }

    #[track_caller]
    fn expect_bytes(
        &self,
        renderer: &mut Renderer,
        scene: &mut Scene,
        uploads: &mut UploadQueue,
        bytes: u64,
    ) -> ImageData {
        let (stats, image) = self.render(renderer, scene, uploads);
        assert_eq!(stats.upload_bytes, bytes, "{stats:?}");
        image
    }

    #[track_caller]
    fn expect_fresh_image(&self, scene: &mut Scene, image: &ImageData) {
        let (_, fresh) = self.render(&mut self.renderer(), scene, &mut UploadQueue::new());
        assert_image_eq(image, &fresh);
    }
}

#[track_caller]
fn assert_image_eq(a: &ImageData, b: &ImageData) {
    assert_eq!(a.pixels.len(), b.pixels.len());
    let first_difference = a.pixels.iter().zip(&b.pixels).position(|(a, b)| a != b);
    assert_eq!(
        first_difference, None,
        "RGBA byte offset of first difference"
    );
}

#[test]
fn stationary_instances_avoid_800000_bytes_and_match_fresh_camera_images() {
    let Some(gpu) = Gpu::open() else { return };
    let (mut scene, _) = scene(LARGE, Color::RED);
    let mut renderer = gpu.renderer();
    let mut uploads = UploadQueue::new();
    let (first, image) = gpu.render(&mut renderer, &mut scene, &mut uploads);
    assert_eq!((first.nodes_drawn, first.instances), (1, LARGE as u32));
    assert!(first.upload_bytes >= with_instances(LARGE));
    assert!(count(&image, |p| p[0] > 250 && p[1] == 0) > 20);
    assert!(count(&image, |p| p[0] == 0 && p[1] > 250) > 20);
    let (cached, still) = gpu.render(&mut renderer, &mut scene, &mut uploads);
    assert_eq!(cached.upload_bytes, FRAME_GLOBALS_SIZE);
    assert_image_eq(&still, &image);

    let dropped = gpu.encode(&mut renderer, &mut scene, &mut uploads).unwrap();
    drop(dropped);
    renderer.frame_dropped();
    uploads.flush(gpu.context.queue());
    let (fallback, still_full) = gpu.render(&mut renderer, &mut scene, &mut uploads);
    assert_eq!(fallback.upload_bytes - cached.upload_bytes, 800_000);
    assert_image_eq(&still_full, &still);

    let offset = Vec3::X * 0.2;
    scene.set_camera(ortho_camera().looking_at(Vec3::Z * 5.0 + offset, offset, Vec3::Y));
    renderer.set_time(30.0);
    let moved = gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, FRAME_GLOBALS_SIZE);
    assert!(
        moved.pixels != image.pixels,
        "camera globals must still update"
    );
    gpu.expect_fresh_image(&mut scene, &moved);
}

#[test]
fn node_edits_growth_and_slot_reuse_write_the_current_records() {
    let Some(gpu) = Gpu::open() else { return };
    let (mut scene, node) = scene(MINIMUM, Color::RED);
    let mut renderer = gpu.renderer();
    let mut uploads = UploadQueue::new();
    let other_mesh = scene.add_mesh(primitives::quad(Vec2::splat(0.3))).unwrap();
    let other_material = scene.add_material(Material::unlit(Color::WHITE)).unwrap();
    let (_, old) = gpu.render(&mut renderer, &mut scene, &mut uploads);
    let full = with_instances(MINIMUM);

    assert!(!scene.set_node_tint(node, Color::WHITE).unwrap());
    gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, FRAME_GLOBALS_SIZE);
    assert!(
        scene
            .set_node_tint(node, Color::rgb(0.5, 1.0, 1.0))
            .unwrap()
    );
    let tinted = gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, full);
    assert!(tinted.pixels != old.pixels);
    gpu.expect_fresh_image(&mut scene, &tinted);

    scene
        .set_node_transform(node, Mat4::from_translation(Vec3::Y * 0.2))
        .unwrap();
    let transformed = gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, full);
    assert!(transformed.pixels != tinted.pixels);
    gpu.expect_fresh_image(&mut scene, &transformed);

    let mut replacements = instances(MINIMUM, Color::BLUE);
    replacements[0].transform = Mat4::from_translation(Vec3::Y * -0.3);
    scene.set_node_instances(node, Some(replacements)).unwrap();
    let replaced = gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, full);
    assert!(replaced.pixels != transformed.pixels);
    gpu.expect_fresh_image(&mut scene, &replaced);
    scene.node_mut(node).unwrap().instances.as_mut().unwrap()[1].tint = Color::RED;
    let borrowed = gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, full);
    assert!(borrowed.pixels != replaced.pixels);
    gpu.expect_fresh_image(&mut scene, &borrowed);

    scene.set_node_mesh(node, other_mesh).unwrap();
    gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, full);
    scene.set_node_material(node, other_material).unwrap();
    gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, full);
    scene.set_node_visible(node, false).unwrap();
    gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, FRAME_GLOBALS_SIZE);
    scene.set_node_visible(node, true).unwrap();
    gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, full);

    // A hidden live node disqualifies reuse, even though only one draws.
    let hidden = scene.add_node(Node::new(other_mesh, other_material).with_visible(false));
    gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, full);
    gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, full);
    scene.remove_node(hidden).unwrap();
    gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, full);

    let larger =
        Node::new(other_mesh, other_material).with_instances(instances(2 * MINIMUM, Color::RED));
    scene.set_node(node, larger).unwrap();
    let larger = gpu.expect_bytes(
        &mut renderer,
        &mut scene,
        &mut uploads,
        with_instances(2 * MINIMUM),
    );
    gpu.expect_fresh_image(&mut scene, &larger);
    gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, FRAME_GLOBALS_SIZE);

    scene.remove_node(node).unwrap();
    let reused = scene.add_node(
        Node::new(other_mesh, other_material).with_instances(instances(2 * MINIMUM, Color::BLUE)),
    );
    assert_eq!(reused.index(), node.index());
    assert_ne!(reused.generation(), node.generation());
    let blue = gpu.expect_bytes(
        &mut renderer,
        &mut scene,
        &mut uploads,
        with_instances(2 * MINIMUM),
    );
    assert!(blue.pixels != larger.pixels);
    gpu.expect_fresh_image(&mut scene, &blue);

    scene
        .set_node_instances(reused, Some(instances(MINIMUM - 1, Color::RED)))
        .unwrap();
    let below_minimum = with_instances(MINIMUM - 1);
    gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, below_minimum);
    gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, below_minimum);
}

#[test]
fn two_renderers_scene_switches_trim_and_device_changes_use_independent_buffers() {
    let Some(gpu) = Gpu::open() else { return };
    let (mut red_scene, red_node) = scene(MINIMUM, Color::RED);
    let (mut blue_scene, blue_node) = scene(MINIMUM, Color::BLUE);
    assert_eq!(red_node, blue_node);
    assert_eq!(red_scene.revision(), blue_scene.revision());
    let (mut a, mut b) = (gpu.renderer(), gpu.renderer());
    let mut uploads = UploadQueue::new();
    let full = with_instances(MINIMUM);
    let (_, red) = gpu.render(&mut a, &mut red_scene, &mut uploads);
    let (b_first, same_red) = gpu.render(&mut b, &mut red_scene, &mut uploads);
    assert!(b_first.upload_bytes >= full);
    assert_image_eq(&red, &same_red);
    gpu.expect_bytes(&mut a, &mut red_scene, &mut uploads, FRAME_GLOBALS_SIZE);
    gpu.expect_bytes(&mut b, &mut red_scene, &mut uploads, FRAME_GLOBALS_SIZE);

    let (swapped, blue) = gpu.render(&mut a, &mut blue_scene, &mut uploads);
    assert!(swapped.upload_bytes >= full && blue.pixels != red.pixels);
    gpu.expect_fresh_image(&mut blue_scene, &blue);
    gpu.expect_bytes(&mut b, &mut red_scene, &mut uploads, FRAME_GLOBALS_SIZE);
    let (swapped_back, same_red) = gpu.render(&mut a, &mut red_scene, &mut uploads);
    assert!(swapped_back.upload_bytes >= full);
    assert_image_eq(&red, &same_red);
    red_scene
        .set_node_instances(red_node, Some(instances(MINIMUM, Color::BLUE)))
        .unwrap();
    for renderer in [&mut a, &mut b] {
        let new_blue = gpu.expect_bytes(renderer, &mut red_scene, &mut uploads, full);
        assert_image_eq(&new_blue, &blue);
        gpu.expect_bytes(renderer, &mut red_scene, &mut uploads, FRAME_GLOBALS_SIZE);
    }

    a.trim();
    assert_image_eq(
        &blue,
        &gpu.expect_bytes(&mut a, &mut red_scene, &mut uploads, full),
    );
    gpu.expect_bytes(&mut a, &mut red_scene, &mut uploads, FRAME_GLOBALS_SIZE);
    a.invalidate_device();
    let (reset, reset_image) = gpu.render(&mut a, &mut red_scene, &mut uploads);
    assert!(reset.upload_bytes >= full);
    assert_image_eq(&blue, &reset_image);

    let another = Gpu::open().expect("the first GPU context was available");
    assert_ne!(gpu.context.device(), another.context.device());
    let (moved, moved_image) = another.render(&mut a, &mut red_scene, &mut uploads);
    assert!(moved.upload_bytes >= full);
    assert_image_eq(&blue, &moved_image);
    another.expect_bytes(&mut a, &mut red_scene, &mut uploads, FRAME_GLOBALS_SIZE);
}

#[test]
fn deferred_and_discarded_batches_fall_back_until_a_full_write_is_flushed() {
    let Some(gpu) = Gpu::open() else { return };
    let (mut scene, node) = scene(MINIMUM, Color::RED);
    let mut renderer = gpu.renderer();
    let mut uploads = UploadQueue::new();
    let mut later = UploadQueue::new();
    let full = with_instances(MINIMUM);

    // Flushing is enough for residency: these writes reach the next
    // submission even if this particular command buffer never runs.
    let flushed = gpu.encode(&mut renderer, &mut scene, &mut uploads).unwrap();
    assert!(flushed.stats.upload_bytes >= full);
    uploads.flush(gpu.context.queue());
    drop(flushed);
    let red = gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, FRAME_GLOBALS_SIZE);
    gpu.expect_fresh_image(&mut scene, &red);

    scene
        .set_node_instances(node, Some(instances(MINIMUM, Color::BLUE)))
        .unwrap();
    let abandoned = gpu.encode(&mut renderer, &mut scene, &mut uploads).unwrap();
    assert_eq!(abandoned.stats.upload_bytes, full);
    assert!(matches!(
        gpu.encode(&mut renderer, &mut scene, &mut later),
        Err(RenderError::PendingUploads)
    ));
    drop(abandoned);
    uploads.defer_into(&mut later);
    // A second deferred write, then a newer draw with a third payload.
    scene
        .set_node_instances(node, Some(instances(MINIMUM, Color::RED)))
        .unwrap();
    let deferred = gpu.encode(&mut renderer, &mut scene, &mut uploads).unwrap();
    assert_eq!(deferred.stats.upload_bytes, full);
    drop(deferred);
    uploads.defer_into(&mut later);
    scene
        .set_node_instances(node, Some(instances(MINIMUM, Color::BLUE)))
        .unwrap();
    let retry = gpu.encode(&mut renderer, &mut scene, &mut uploads).unwrap();
    assert_eq!(retry.stats.upload_bytes, full);
    assert_eq!(later.flush(gpu.context.queue()).bytes, 2 * full);
    let (_, blue) = gpu.submit(retry, &mut uploads);
    assert!(red.pixels != blue.pixels);
    gpu.expect_fresh_image(&mut scene, &blue);
    gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, full);
    gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, FRAME_GLOBALS_SIZE);

    let discarded = gpu.encode(&mut renderer, &mut scene, &mut uploads).unwrap();
    assert_eq!(discarded.stats.upload_bytes, FRAME_GLOBALS_SIZE);
    drop(discarded);
    renderer.frame_dropped();
    uploads.defer_into(&mut later);
    drop(later);
    let (recovered, recovered_image) = gpu.render(&mut renderer, &mut scene, &mut uploads);
    assert!(recovered.upload_bytes >= full);
    assert_image_eq(&blue, &recovered_image);
    gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, FRAME_GLOBALS_SIZE);
}

#[derive(Default)]
struct Stages {
    calls: Vec<FrameStage>,
    fail: bool,
}

impl FrameHooks for Stages {
    fn stages(&mut self) -> FrameStages {
        FrameStages::ALL
    }

    fn encode_stage(&mut self, stage: FrameStage, _: &mut FrameContext<'_>) -> Result<(), String> {
        self.calls.push(stage);
        if self.fail && stage == FrameStage::AfterMainPass {
            return Err("stage failure".into());
        }
        Ok(())
    }
}

#[test]
fn staged_commands_reuse_flat_uploads_and_hook_failures_rewrite_on_retry() {
    let Some(gpu) = Gpu::open() else { return };
    let (mut scene, node) = scene(MINIMUM, Color::RED);
    let mut renderer = gpu.renderer();
    let mut uploads = UploadQueue::new();
    let mut hooks = Stages::default();
    let (_, red) = gpu.render(&mut renderer, &mut scene, &mut uploads);
    let device = gpu.context.device();
    let queue = gpu.context.queue();
    let target = gpu.target.frame_target();
    let staged = renderer
        .encode_frame(device, &mut scene, &target, &mut hooks, &mut uploads)
        .unwrap();
    assert_eq!(hooks.calls, FrameStage::ALL);
    assert_eq!(staged.commands.len(), 6);
    assert_eq!(staged.stats.upload_bytes, FRAME_GLOBALS_SIZE);
    assert_eq!(uploads.flush(queue).bytes, FRAME_GLOBALS_SIZE);
    queue.submit(staged.commands);
    assert_image_eq(&red, &gpu.read());

    hooks.fail = true;
    hooks.calls.clear();
    // Fail late while the previous records already match, then fail with
    // changed data after the upload was staged.
    for bytes in [FRAME_GLOBALS_SIZE, with_instances(MINIMUM)] {
        let failed = renderer.encode_frame(device, &mut scene, &target, &mut hooks, &mut uploads);
        assert!(matches!(failed, Err(RenderError::Hook(m)) if m.contains("stage failure")));
        assert_eq!(
            hooks.calls,
            [FrameStage::BeforeMainPass, FrameStage::AfterMainPass]
        );
        hooks.calls.clear();
        assert_eq!(uploads.pending_bytes(), bytes);
        uploads.discard();
        let (recovered, image) = gpu.render(&mut renderer, &mut scene, &mut uploads);
        assert!(recovered.upload_bytes >= with_instances(MINIMUM));
        gpu.expect_fresh_image(&mut scene, &image);
        scene
            .set_node_instances(node, Some(instances(MINIMUM, Color::BLUE)))
            .unwrap();
    }
    assert!(
        !scene
            .set_node_instances(node, Some(instances(MINIMUM, Color::BLUE)))
            .unwrap()
    );
    let blue = gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, FRAME_GLOBALS_SIZE);
    assert!(blue.pixels != red.pixels);
    gpu.expect_fresh_image(&mut scene, &blue);
}

#[test]
fn occlusion_and_each_shadow_setting_keep_the_full_upload_path() {
    let Some(gpu) = Gpu::open() else { return };
    let (mut scene, _) = scene(MINIMUM, Color::RED);
    let mut renderer = gpu.renderer();
    let mut uploads = UploadQueue::new();
    let full = with_instances(MINIMUM);
    scene.set_directional(DirectionalLight::new(Vec3::NEG_Z, Color::WHITE, 1.0));
    scene.add_light(
        LocalLight::point(Vec3::Z, Color::WHITE, 2.0)
            .with_range(6.0)
            .with_shadows(true),
    );
    gpu.render(&mut renderer, &mut scene, &mut uploads);
    for enabled in [
        RenderSettings {
            shadow_map_size: 32,
            ..settings()
        },
        RenderSettings {
            local_shadow_map_size: 32,
            ..settings()
        },
        RenderSettings {
            occlusion_culling: true,
            ..settings()
        },
    ] {
        gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, FRAME_GLOBALS_SIZE);
        renderer.set_settings(enabled);
        for _ in 0..2 {
            let (stats, _) = gpu.render(&mut renderer, &mut scene, &mut uploads);
            assert!(stats.upload_bytes >= full, "{enabled:?} {stats:?}");
            assert_eq!(stats.instances, MINIMUM as u32);
        }
        renderer.set_settings(settings());
        gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, full);
    }
}

#[test]
fn quarantining_a_material_forces_a_new_upload_when_the_single_draw_returns() {
    let Some(gpu) = Gpu::open() else { return };
    let (mut scene, node) = scene(MINIMUM, Color::RED);
    let mut renderer = gpu.renderer();
    let mut uploads = UploadQueue::new();
    let device = gpu.context.device();
    let (_, expected) = gpu.render(&mut renderer, &mut scene, &mut uploads);
    gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, FRAME_GLOBALS_SIZE);

    // The pipeline accepts the layout with no minimum, but submission
    // validation requires 64 bytes and the raw buffer supplies just 16.
    let shader = scene
        .add_shader(
            "instance reuse quarantine",
            r#"
@group(2) @binding(0) var<storage, read> tint: array<vec4<f32>, 4>;
@vertex fn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(position, 1.0);
}
@fragment fn fs_main() -> @location(0) vec4<f32> {
    return tint[0];
}
"#,
        )
        .unwrap();
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });
    let material = scene.node(node).unwrap().material;
    scene
        .set_material(
            material,
            Material::custom(shader)
                .with_raw_bind_group(RawBindGroup::new(Arc::new(layout), Arc::new(bind_group))),
        )
        .unwrap();
    let failed = gpu.encode(&mut renderer, &mut scene, &mut uploads);
    assert!(matches!(failed, Err(RenderError::Validation(m)) if m.contains("64")));
    assert!(
        renderer
            .take_errors()
            .iter()
            .any(|e| e.to_string().contains("raw bind group"))
    );
    uploads.discard();
    let (quarantined, _) = gpu.render(&mut renderer, &mut scene, &mut uploads);
    assert_eq!((quarantined.nodes_drawn, quarantined.nodes_skipped), (0, 1));

    // Restore the material through the same handle; the node never changes.
    scene
        .set_material(material, Material::unlit(Color::WHITE))
        .unwrap();
    let (restored, image) = gpu.render(&mut renderer, &mut scene, &mut uploads);
    assert!(restored.upload_bytes >= with_instances(MINIMUM));
    assert_image_eq(&expected, &image);
    gpu.expect_bytes(&mut renderer, &mut scene, &mut uploads, FRAME_GLOBALS_SIZE);
}
