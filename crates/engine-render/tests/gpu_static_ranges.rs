//! Pixel and draw-counter coverage for static index range culling.

mod common;

use std::num::NonZeroUsize;

use common::{context, ortho_camera, px};
use engine_core::mesh::StandardVertex;
use engine_core::{
    Indices, MeshData, PrimitiveTopology, VertexFormat, VertexLayout, VertexSemantic,
};
use engine_render::NoHooks;
use engine_render::prelude::*;

const SIZE: u32 = 64;
const CHUNK: usize = 256;
const TAIL: usize = 3;
const TOTAL: u64 = (5 * CHUNK + TAIL) as u64;
const VISIBLE: u64 = (CHUNK + TAIL) as u64;

fn mesh(middle_x: f32) -> MeshData {
    let vertices = [-0.5, middle_x, 0.5]
        .into_iter()
        .flat_map(|x| [[x - 0.3, -0.35, 0.0], [x + 0.3, -0.35, 0.0], [x, 0.35, 0.0]])
        .map(|position| StandardVertex::new(position, [0.0, 0.0, 1.0], [0.0; 2], [1.0; 4]))
        .collect();
    // A visible first chunk, four offscreen chunks, then a visible partial chunk.
    let indices = std::iter::repeat_n([0, 1, 2], CHUNK)
        .chain(std::iter::repeat_n([3, 4, 5], 4 * CHUNK))
        .chain(std::iter::repeat_n([6, 7, 8], TAIL))
        .flatten()
        .collect();
    MeshData::from_standard_vertices(vertices, Some(Indices::U16(indices))).unwrap()
}

fn scene(cull: bool, transform: Mat4) -> (Scene, MeshHandle) {
    let mut scene = Scene::new();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let mesh = scene.add_mesh(mesh(32.0)).unwrap();
    let material = scene.add_material(Material::unlit(Color::WHITE)).unwrap();
    scene.add_node(
        Node::new(mesh, material)
            .with_transform(transform)
            .with_cull(cull),
    );
    (scene, mesh)
}

fn renderer(context: &GpuContext, cap: Option<NonZeroUsize>) -> Renderer {
    let settings = RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    };
    let mut renderer = Renderer::new(context.device(), settings);
    if cap.is_some() {
        renderer.set_static_range_draw_cap(cap);
    }
    renderer
}

fn target(context: &GpuContext) -> OffscreenTarget {
    OffscreenTarget::new(
        context.device(),
        SIZE,
        SIZE,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .expect("offscreen target")
}

fn render(
    context: &GpuContext,
    target: &OffscreenTarget,
    scene: &mut Scene,
    renderer: &mut Renderer,
) -> (RenderStats, ImageData) {
    let device = context.device();
    let queue = context.queue();
    let mut uploads = UploadQueue::new();
    let frame = renderer
        .encode(
            device,
            scene,
            &target.frame_target(),
            &mut NoHooks,
            &mut uploads,
        )
        .expect("encode frame");
    uploads.flush(queue);
    queue.submit([frame.commands]);
    let image = target.read_pixels(device, queue).expect("read back frame");
    let errors = context.errors().take();
    assert!(errors.is_empty(), "{errors:?}");
    (frame.stats, image)
}

#[track_caller]
fn assert_work(stats: RenderStats, draws: u32, triangles: u64) {
    assert_eq!(
        (stats.draw_calls, stats.triangles),
        (draws, triangles),
        "{stats:?}"
    );
    assert_eq!(
        (stats.prepass_draw_calls, stats.occlusion_culled_draws),
        (0, 0)
    );
}

#[test]
fn static_ranges_keep_visible_pixels_and_respect_cap_and_eligibility() {
    let Some(context) = context() else { return };
    let target = target(&context);
    let (mut eligible, _) = scene(true, Mat4::IDENTITY);
    let (baseline, expected) = render(
        &context,
        &target,
        &mut eligible,
        &mut renderer(&context, None),
    );
    assert_work(baseline, 1, TOTAL);
    assert_eq!(px(&expected, SIZE / 4, SIZE / 2), [255; 4]);
    assert_eq!(px(&expected, 3 * SIZE / 4, SIZE / 2), [255; 4]);
    assert_eq!(px(&expected, SIZE / 2, SIZE / 2), [0, 0, 0, 255]);

    for (cap, draws, triangles) in [(64, 2, VISIBLE), (1, 1, TOTAL)] {
        let (stats, actual) = render(
            &context,
            &target,
            &mut eligible,
            &mut renderer(&context, NonZeroUsize::new(cap)),
        );
        assert_work(stats, draws, triangles);
        assert!(
            actual.pixels == expected.pixels,
            "pixels changed with cap {cap}"
        );
    }

    for (label, (mut ineligible, _)) in [
        ("node culling disabled", scene(false, Mat4::IDENTITY)),
        (
            "non-identity transform",
            scene(true, Mat4::from_translation(Vec3::Y * 0.25)),
        ),
    ] {
        let (baseline, expected) = render(
            &context,
            &target,
            &mut ineligible,
            &mut renderer(&context, None),
        );
        let (stats, actual) = render(
            &context,
            &target,
            &mut ineligible,
            &mut renderer(&context, NonZeroUsize::new(64)),
        );
        assert_work(baseline, 1, TOTAL);
        assert_work(stats, 1, TOTAL);
        assert!(
            actual.pixels == expected.pixels,
            "pixels changed with {label}"
        );
    }
}

#[test]
fn replacing_a_static_mesh_refreshes_range_bounds() {
    let Some(context) = context() else { return };
    let target = target(&context);
    let (mut scene, handle) = scene(true, Mat4::IDENTITY);
    let mut enabled = renderer(&context, NonZeroUsize::new(64));
    let (before, old_image) = render(&context, &target, &mut scene, &mut enabled);
    assert_work(before, 2, VISIBLE);
    assert_eq!(px(&old_image, SIZE / 2, SIZE / 2), [0, 0, 0, 255]);

    scene
        .replace_mesh(handle, mesh(0.0))
        .expect("replace static mesh");
    let (after, new_image) = render(&context, &target, &mut scene, &mut enabled);
    let (baseline, expected) = render(&context, &target, &mut scene, &mut renderer(&context, None));
    assert_work(after, 1, TOTAL);
    assert_work(baseline, 1, TOTAL);
    assert_eq!(px(&new_image, SIZE / 2, SIZE / 2), [255; 4]);
    assert!(
        new_image.pixels == expected.pixels,
        "pixels changed after mesh replacement"
    );
}

fn compact_mesh(keep_uv: bool, keep_color: bool, stride: u32) -> MeshData {
    let mut layout =
        VertexLayout::builder().attribute(VertexSemantic::Position, VertexFormat::Float32x3);
    if keep_uv {
        layout = layout.attribute(VertexSemantic::TexCoord(0), VertexFormat::Float32x2);
    }
    if keep_color {
        layout = layout.attribute(VertexSemantic::Color(0), VertexFormat::Float32x4);
    }
    let layout = layout.build().unwrap();
    assert_eq!(layout.stride, stride);

    let source = mesh(32.0);
    let mut vertices = Vec::with_capacity(source.vertex_count as usize * stride as usize);
    for bytes in source
        .vertex_data
        .chunks_exact(source.layout.stride as usize)
    {
        let vertex = bytemuck::pod_read_unaligned::<StandardVertex>(bytes);
        vertices.extend_from_slice(bytemuck::bytes_of(&vertex.position));
        if keep_uv {
            vertices.extend_from_slice(bytemuck::bytes_of(&vertex.uv));
        }
        if keep_color {
            vertices.extend_from_slice(bytemuck::bytes_of(&vertex.color));
        }
    }
    let indices = Indices::U32(source.indices.unwrap().iter().collect());
    MeshData::new(
        layout,
        vertices,
        Some(indices),
        PrimitiveTopology::TriangleList,
    )
    .unwrap()
}

#[test]
fn compact_u32_ranges_follow_camera_and_cap_changes_on_the_same_renderer() {
    let Some(context) = context() else { return };
    let target = target(&context);
    let cap = NonZeroUsize::new(64);
    let mut enabled = renderer(&context, cap);
    let mut reference = renderer(&context, None);
    for (keep_uv, keep_color, stride) in [
        (false, false, 12),
        (true, false, 20),
        (false, true, 28),
        (true, true, 36),
    ] {
        let (mut scene, handle) = scene(true, Mat4::IDENTITY);
        scene
            .replace_mesh(handle, compact_mesh(keep_uv, keep_color, stride))
            .unwrap();
        for (x, cap, draws, triangles) in [
            (0.0, cap, 2, VISIBLE),
            (32.0, cap, 1, (4 * CHUNK) as u64),
            (32.0, cap, 1, (4 * CHUNK) as u64),
            (0.0, NonZeroUsize::new(1), 1, TOTAL),
            (0.0, None, 1, TOTAL),
            (0.0, cap, 2, VISIBLE),
        ] {
            let focus = Vec3::X * x;
            scene.set_camera(ortho_camera().looking_at(focus + Vec3::Z * 5.0, focus, Vec3::Y));
            enabled.set_static_range_draw_cap(cap);
            let (stats, actual) = render(&context, &target, &mut scene, &mut enabled);
            let (baseline, expected) = render(&context, &target, &mut scene, &mut reference);
            assert_work(stats, draws, triangles);
            assert_work(baseline, 1, TOTAL);
            let witness_x = if x == 0.0 { SIZE / 4 } else { SIZE / 2 };
            assert_eq!(px(&expected, witness_x, SIZE / 2), [255; 4]);
            assert!(
                actual.pixels == expected.pixels,
                "stride {stride}, camera x {x}, cap {cap:?}"
            );
        }

        let quad = scene.add_mesh(primitives::quad(Vec2::splat(0.2))).unwrap();
        let material = scene.add_material(Material::unlit(Color::RED)).unwrap();
        let fixed = Node::new(quad, material).with_transform(Mat4::from_translation(Vec3::Y * 0.7));
        scene.add_node(fixed);
        enabled.set_static_range_draw_cap(NonZeroUsize::new(1));
        let (fallback, actual) = render(&context, &target, &mut scene, &mut enabled);
        let (baseline, expected) = render(&context, &target, &mut scene, &mut reference);
        assert_work(fallback, 2, TOTAL + 2);
        assert_work(baseline, 2, TOTAL + 2);
        assert!(
            actual.pixels == expected.pixels,
            "insufficient cap, stride {stride}"
        );
    }
}
