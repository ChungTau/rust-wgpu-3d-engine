//! GPU readback for renderers that share a scene but own independent mirrors.

mod common;

use common::{context, px};
use engine_render::prelude::*;
use engine_render::{NoHooks, ResourceRetention};

const STORAGE_COLOR: &str = r#"
@group(2) @binding(0) var<storage, read> color: vec4<f32>;

@vertex
fn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(position.xy, 0.5, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return color;
}
"#;

const VERTEX_COLOR: &str = r#"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) red: f32,
};

@vertex
fn vs_main(@location(0) position: vec3<f32>) -> VertexOutput {
    return VertexOutput(vec4<f32>(position.xy, 0.5, 1.0), position.z);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(in.red, 0.0, 1.0, 1.0);
}
"#;

const BLACK: [u8; 4] = [0, 0, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const MAGENTA: [u8; 4] = [255, 0, 255, 255];
const WHITE: [u8; 4] = [255, 255, 255, 255];

struct TestGpu {
    context: GpuContext,
    target: OffscreenTarget,
}

impl TestGpu {
    fn new() -> Option<Self> {
        let context = context()?;
        let info = context.device().adapter_info();
        eprintln!("backend={:?}, adapter={}", info.backend, info.name);
        let target = OffscreenTarget::new(
            context.device(),
            32,
            32,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        )
        .expect("offscreen target");
        Some(Self { context, target })
    }

    fn renderer(&self) -> Renderer {
        Renderer::new(
            self.context.device(),
            RenderSettings {
                sample_count: 1,
                ..RenderSettings::default()
            },
        )
    }

    fn draw(&self, renderer: &mut Renderer, scene: &mut Scene) -> (ImageData, u64, u32) {
        let (device, queue) = (self.context.device(), self.context.queue());
        let mut uploads = UploadQueue::new();
        let frame = renderer
            .encode(
                device,
                scene,
                &self.target.frame_target(),
                &mut NoHooks,
                &mut uploads,
            )
            .expect("encode");
        let draws = frame.stats.draw_calls;
        let pending = uploads.pending_bytes();
        uploads.flush(queue);
        queue.submit([frame.commands]);
        let image = self.target.read_pixels(device, queue).expect("readback");
        assert!(self.context.errors().take().is_empty());
        (image, pending, draws)
    }

    fn draw_ok(&self, renderer: &mut Renderer, scene: &mut Scene) -> (ImageData, u64) {
        let (image, pending, draws) = self.draw(renderer, scene);
        let errors = renderer.take_errors();
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(draws, 1);
        (image, pending)
    }

    fn discard(&self, renderer: &mut Renderer, scene: &mut Scene) {
        let mut uploads = UploadQueue::new();
        let frame = renderer
            .encode(
                self.context.device(),
                scene,
                &self.target.frame_target(),
                &mut NoHooks,
                &mut uploads,
            )
            .expect("encode abandoned frame");
        drop(frame);
        uploads.discard();
        assert!(renderer.take_errors().is_empty());
    }
}

fn color_bytes(color: [f32; 4]) -> Vec<u8> {
    bytemuck::cast_slice(&color).to_vec()
}

#[test]
fn sharing_storage_buffers_recovers_a_range_consumed_by_another_renderer() {
    let Some(gpu) = TestGpu::new() else { return };
    let mut scene = Scene::new();
    scene.set_retention(ResourceRetention::KeepCpuCopies);
    let shader = scene.add_shader("storage color", STORAGE_COLOR).unwrap();
    let buffer = scene.add_buffer(color_bytes([0.0, 0.0, 1.0, 1.0]));
    let material = scene
        .add_material(Material::custom(shader).with_buffer(buffer))
        .unwrap();
    let mesh = scene.add_mesh(primitives::quad(Vec2::ONE)).unwrap();
    scene.add_node(Node::new(mesh, material));
    let center = |image: &ImageData| px(image, 16, 16);
    let (mut a, mut b) = (gpu.renderer(), gpu.renderer());
    assert_eq!(center(&gpu.draw_ok(&mut a, &mut scene).0), BLUE);
    assert_eq!(center(&gpu.draw_ok(&mut b, &mut scene).0), BLUE);
    let (_, warm_a) = gpu.draw_ok(&mut a, &mut scene);
    let (_, warm_b) = gpu.draw_ok(&mut b, &mut scene);

    assert!(
        scene
            .update_buffer(buffer, 0, &1.0_f32.to_ne_bytes())
            .unwrap()
    );
    let (image_a, bytes_a) = gpu.draw_ok(&mut a, &mut scene);
    assert_eq!(center(&image_a), MAGENTA);
    assert_eq!(bytes_a, warm_a + 4);

    assert!(
        scene
            .update_buffer(buffer, 4, &1.0_f32.to_ne_bytes())
            .unwrap()
    );
    let (b_first, bytes_b) = gpu.draw_ok(&mut b, &mut scene);
    let (b_next, next_bytes) = gpu.draw_ok(&mut b, &mut scene);
    let (rebuilt, _) = gpu.draw_ok(&mut gpu.renderer(), &mut scene);
    assert_eq!(center(&rebuilt), WHITE);
    let actual = (center(&b_first), center(&b_next), bytes_b - warm_b);
    assert_eq!(actual, (center(&rebuilt), center(&rebuilt), 16));
    assert_eq!(b_first.pixels, rebuilt.pixels);
    assert_eq!(b_next.pixels, rebuilt.pixels);
    assert_eq!(next_bytes, warm_b);

    // Two writes before the draw retain the base from before the first write.
    assert!(
        scene
            .update_buffer(buffer, 4, &0.0_f32.to_ne_bytes())
            .unwrap()
    );
    // An unrelated scene change can advance the global revision in between.
    scene.set_exposure(2.0);
    assert!(
        scene
            .update_buffer(buffer, 0, &0.0_f32.to_ne_bytes())
            .unwrap()
    );
    let (union, bytes) = gpu.draw_ok(&mut b, &mut scene);
    assert_eq!(center(&union), BLUE);
    assert_eq!(bytes, warm_b + 8);

    // Wholesale replacement and a recycled slot both precede partial edits.
    scene
        .replace_buffer(buffer, color_bytes([1.0, 0.0, 0.0, 1.0]))
        .unwrap();
    assert!(
        scene
            .update_buffer(buffer, 4, &1.0_f32.to_ne_bytes())
            .unwrap()
    );
    assert_eq!(
        center(&gpu.draw_ok(&mut b, &mut scene).0),
        [255, 255, 0, 255]
    );
    scene.remove_buffer(buffer).unwrap();
    let reused = scene.add_buffer(color_bytes([0.0, 1.0, 0.0, 1.0]));
    assert_eq!(reused.index(), buffer.index());
    assert_ne!(reused.generation(), buffer.generation());
    scene.material_mut(material).unwrap().buffers[0] = reused;
    assert!(
        scene
            .update_buffer(reused, 8, &1.0_f32.to_ne_bytes())
            .unwrap()
    );
    assert_eq!(
        center(&gpu.draw_ok(&mut b, &mut scene).0),
        [0, 255, 255, 255]
    );
}

fn triangle(center_x: f32, red: f32) -> [[f32; 3]; 3] {
    [
        [center_x - 0.5, -0.8, red],
        [center_x + 0.5, -0.8, red],
        [center_x, 0.8, red],
    ]
}

fn vertex_mesh(left_red: f32, right_red: f32) -> MeshData {
    let vertices = [triangle(-0.5, left_red), triangle(0.5, right_red)];
    let layout = VertexLayout::builder()
        .attribute(VertexSemantic::Position, VertexFormat::Float32x3)
        .build()
        .unwrap();
    MeshData::new(
        layout,
        bytemuck::cast_slice(&vertices).to_vec(),
        None,
        PrimitiveTopology::TriangleList,
    )
    .unwrap()
}

fn vertex_scene() -> (Scene, MeshHandle, NodeHandle) {
    let mut scene = Scene::new();
    scene.set_clear_color(Color::BLACK);
    let shader = scene.add_shader("vertex color", VERTEX_COLOR).unwrap();
    let material = scene.add_material(Material::custom(shader)).unwrap();
    let mesh = scene
        .add_mesh_with(vertex_mesh(0.0, 0.0), MeshUsage::Dynamic)
        .unwrap();
    let node = scene.add_node(Node::new(mesh, material));
    (scene, mesh, node)
}

fn change_triangle(scene: &mut Scene, mesh: MeshHandle, first: u32, x: f32, red: f32) {
    assert!(
        scene
            .update_mesh_vertices(mesh, first, bytemuck::cast_slice(&triangle(x, red)))
            .unwrap()
    );
}

fn triangle_colors(image: &ImageData) -> ([u8; 4], [u8; 4]) {
    (px(image, 8, 16), px(image, 24, 16))
}

#[test]
fn sharing_dynamic_vertices_recovers_a_range_consumed_by_another_renderer() {
    let Some(gpu) = TestGpu::new() else { return };
    let (mut scene, mesh, _) = vertex_scene();
    scene.set_retention(ResourceRetention::KeepCpuCopies);
    let stride = u64::from(scene.mesh_info(mesh).unwrap().layout.stride);
    let (mut a, mut b) = (gpu.renderer(), gpu.renderer());
    assert_eq!(
        triangle_colors(&gpu.draw_ok(&mut a, &mut scene).0),
        (BLUE, BLUE)
    );
    assert_eq!(
        triangle_colors(&gpu.draw_ok(&mut b, &mut scene).0),
        (BLUE, BLUE)
    );
    let (_, warm_a) = gpu.draw_ok(&mut a, &mut scene);
    let (_, warm_b) = gpu.draw_ok(&mut b, &mut scene);

    change_triangle(&mut scene, mesh, 0, -0.5, 1.0);
    let (image_a, bytes_a) = gpu.draw_ok(&mut a, &mut scene);
    assert_eq!(triangle_colors(&image_a), (MAGENTA, BLUE));
    assert_eq!(bytes_a, warm_a + 3 * stride);

    change_triangle(&mut scene, mesh, 3, 0.5, 1.0);
    let (b_first, bytes_b) = gpu.draw_ok(&mut b, &mut scene);
    let (b_next, next_bytes) = gpu.draw_ok(&mut b, &mut scene);
    let (rebuilt, _) = gpu.draw_ok(&mut gpu.renderer(), &mut scene);
    let colors = triangle_colors(&rebuilt);
    assert_eq!(colors, (MAGENTA, MAGENTA));
    let actual = (
        triangle_colors(&b_first),
        triangle_colors(&b_next),
        bytes_b - warm_b,
    );
    assert_eq!(actual, (colors, colors, 6 * stride));
    assert_eq!(b_first.pixels, rebuilt.pixels);
    assert_eq!(b_next.pixels, rebuilt.pixels);
    assert_eq!(next_bytes, warm_b);
    b.invalidate_device();
    assert_eq!(gpu.draw_ok(&mut b, &mut scene).0.pixels, rebuilt.pixels);

    let left = triangle(-0.5, 0.0);
    assert!(
        scene
            .update_mesh_vertices(mesh, 2, bytemuck::cast_slice(&left[2..]))
            .unwrap()
    );
    scene.set_exposure(2.0);
    assert!(
        scene
            .update_mesh_vertices(mesh, 0, bytemuck::cast_slice(&left[..2]))
            .unwrap()
    );
    let (union, bytes) = gpu.draw_ok(&mut b, &mut scene);
    assert_eq!(triangle_colors(&union), (BLUE, MAGENTA));
    assert_eq!(bytes, warm_b + 3 * stride);
}

#[test]
fn a_behind_renderer_cannot_consume_another_renderers_released_mesh_patch() {
    let Some(gpu) = TestGpu::new() else { return };
    let (mut scene, mesh, _) = vertex_scene();
    let (mut a, mut b) = (gpu.renderer(), gpu.renderer());
    gpu.draw_ok(&mut b, &mut scene);
    scene.set_retention(ResourceRetention::ReleaseAfterUpload);
    gpu.draw_ok(&mut a, &mut scene);
    assert!(scene.mesh(mesh).is_none());

    change_triangle(&mut scene, mesh, 0, -0.5, 1.0);
    assert_eq!(
        triangle_colors(&gpu.draw_ok(&mut a, &mut scene).0),
        (MAGENTA, BLUE)
    );
    change_triangle(&mut scene, mesh, 3, 0.5, 1.0);
    let (behind, _, draws) = gpu.draw(&mut b, &mut scene);
    let errors = b.take_errors();
    // Draw A before asserting so the readback also proves who got the patch.
    let (owner, _) = gpu.draw_ok(&mut a, &mut scene);
    assert!(
        errors
            .iter()
            .any(|error| matches!(error, RenderError::ResourceUnavailable(_))),
        "lagging renderer reported {errors:?}, drew {draws}, and produced {:?}. Owner produced {:?}",
        triangle_colors(&behind),
        triangle_colors(&owner),
    );
    assert_eq!(draws, 0);
    assert_eq!(triangle_colors(&behind), (BLACK, BLACK));
    assert_eq!(triangle_colors(&owner), (MAGENTA, MAGENTA));

    // A replacement lets the renderer build a correct mirror again.
    scene.replace_mesh(mesh, vertex_mesh(0.0, 1.0)).unwrap();
    assert_eq!(
        triangle_colors(&gpu.draw_ok(&mut b, &mut scene).0),
        (BLUE, MAGENTA)
    );

    // A staged patch is also unrecoverable if its own renderer discards it.
    change_triangle(&mut scene, mesh, 0, -0.5, 1.0);
    gpu.discard(&mut b, &mut scene);
    let (after_discard, _, draws) = gpu.draw(&mut b, &mut scene);
    let errors = b.take_errors();
    assert!(
        matches!(errors.as_slice(), [RenderError::ResourceUnavailable(_)]),
        "{errors:?}"
    );
    assert_eq!(draws, 0);
    assert_eq!(triangle_colors(&after_discard), (BLACK, BLACK));
}

#[test]
fn discarded_dynamic_updates_rebuild_from_retained_vertices() {
    let Some(gpu) = TestGpu::new() else { return };
    let (mut scene, mesh, node) = vertex_scene();
    let (mut a, mut b) = (gpu.renderer(), gpu.renderer());
    gpu.draw_ok(&mut a, &mut scene);
    gpu.draw_ok(&mut b, &mut scene);
    change_triangle(&mut scene, mesh, 0, -0.5, 1.0);
    gpu.discard(&mut a, &mut scene);
    change_triangle(&mut scene, mesh, 3, 0.5, 1.0);
    let (retry, _) = gpu.draw_ok(&mut a, &mut scene);
    let (rebuilt, _) = gpu.draw_ok(&mut gpu.renderer(), &mut scene);
    assert_eq!(triangle_colors(&retry), (MAGENTA, MAGENTA));
    assert_eq!(retry.pixels, rebuilt.pixels);

    scene.remove_mesh(mesh).unwrap();
    let reused = scene
        .add_mesh_with(vertex_mesh(0.0, 0.0), MeshUsage::Dynamic)
        .unwrap();
    assert_eq!(reused.index(), mesh.index());
    assert_ne!(reused.generation(), mesh.generation());
    scene.set_node_mesh(node, reused).unwrap();
    change_triangle(&mut scene, reused, 3, 0.5, 1.0);
    assert_eq!(
        triangle_colors(&gpu.draw_ok(&mut b, &mut scene).0),
        (BLUE, MAGENTA)
    );
    b.invalidate_device();
    let (after_invalidate, _) = gpu.draw_ok(&mut b, &mut scene);
    let (rebuilt, _) = gpu.draw_ok(&mut gpu.renderer(), &mut scene);
    assert_eq!(after_invalidate.pixels, rebuilt.pixels);
}
