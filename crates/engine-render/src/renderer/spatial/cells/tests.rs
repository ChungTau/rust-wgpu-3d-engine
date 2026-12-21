#![cfg(test)]

use super::*;
use crate::{
    CullMode, FrameHooks, GpuConfig, GpuContext, Lod, LodLevel, Material, MeshHandle, NoHooks,
    Node, OffscreenTarget, RenderSettings, RenderStats, Renderer, UploadQueue,
};
use engine_core::{Color, MeshBuilder, MeshData, primitives};

const WIDTH: u32 = 128;
const HEIGHT: u32 = 96;
const HIDDEN: u32 = 24;
const GRID: CityCellGrid = CityCellGrid {
    origin: Vec3::new(-2.0, -2.0, -7.0),
    cell_size: Vec3::new(4.0, 4.0, 6.0),
    dimensions: [1, 1, 2],
};

fn wall_mesh(side: CityCellSide, min: f32, max: f32) -> MeshData {
    let plane = match side {
        CityCellSide::MinX | CityCellSide::MinY => -2.0,
        CityCellSide::MaxX | CityCellSide::MaxY => 2.0,
        CityCellSide::MinZ => -7.0,
        CityCellSide::MaxZ => -1.0,
    };
    let uv = [[min, -2.1], [max, -2.1], [max, 2.1], [min, 2.1]];
    let positions = uv.map(|[u, v]| match side.slot() / 2 {
        0 => [plane, v, u - 4.0],
        1 => [v, plane, u - 4.0],
        _ => [u, v, plane],
    });
    MeshBuilder::new()
        .positions(&positions)
        .indices_u16(&[0, 1, 2, 0, 2, 3])
        .build()
        .unwrap()
}

struct Room {
    scene: Scene,
    walls: Vec<CityCellWall>,
    divider: MeshHandle,
    straddler: NodeHandle,
    uncullable: NodeHandle,
    proxy: NodeHandle,
}

fn room(offscreen: usize) -> Room {
    use CityCellSide::*;
    let mut scene = Scene::new();
    let mut wall_material = Material::unlit(Color::rgb(0.25, 0.35, 0.6));
    wall_material.render_state.cull = CullMode::None;
    let wall_material = scene.add_material(wall_material).unwrap();
    let mut walls = Vec::new();
    for side in [MinX, MaxX, MinY, MaxY, MinZ, MaxZ] {
        let span = if side.slot() / 2 == 2 { 2.1 } else { 3.1 };
        let mesh = scene.add_mesh(wall_mesh(side, -span, span)).unwrap();
        let node = scene.add_node(Node::new(mesh, wall_material).with_cull(false));
        walls.push(CityCellWall {
            cell: [0, 0, 0],
            side,
            node,
        });
    }
    let divider = scene.node(walls[5].node).unwrap().mesh;
    let material = scene
        .add_material(Material::unlit(Color::rgb(1.0, 0.1, 0.1)))
        .unwrap();
    let separate = scene
        .add_material(Material::unlit(Color::rgb(0.3, 1.0, 0.1)))
        .unwrap();
    let cube = scene.add_mesh(primitives::cube(0.35)).unwrap();
    let add_cube = |scene: &mut Scene, point| {
        scene.add_node(Node::new(cube, material).with_transform(Mat4::from_translation(point)))
    };
    for i in 0..HIDDEN {
        let x = (i % 6) as f32 * 0.23 - 0.575;
        let y = (i / 6) as f32 * 0.23 - 0.345;
        add_cube(&mut scene, Vec3::new(x, y, -4.0));
    }
    for _ in 0..offscreen {
        add_cube(&mut scene, Vec3::new(80.0, 0.0, -4.0));
    }
    let straddler = scene.add_node(
        Node::new(cube, separate)
            .with_transform(Mat4::from_translation(Vec3::new(-0.8, 0.0, -0.95))),
    );
    let uncullable = scene.add_node(
        Node::new(cube, separate)
            .with_transform(Mat4::from_translation(Vec3::new(0.8, 0.0, -3.0)))
            .with_cull(false),
    );
    let coarse = scene.add_mesh(primitives::cube(0.32)).unwrap();
    let proxy = scene.add_node(
        Node::new(cube, separate)
            .with_transform(Mat4::from_translation(Vec3::new(0.0, 0.8, -3.0)))
            .with_lod(Lod::new(vec![LodLevel::new(coarse, 3.0)]).unwrap()),
    );
    Room {
        scene,
        walls,
        divider,
        straddler,
        uncullable,
        proxy,
    }
}

fn perspective(z: f32) -> Camera {
    Camera::perspective(0.95, 0.25, 60.0).looking_at(
        Vec3::new(0.0, 0.0, z),
        Vec3::new(0.0, 0.0, z - 1.0),
        Vec3::Y,
    )
}

fn orthographic(height: f32) -> Camera {
    Camera::orthographic(height, 0.25, 60.0).looking_at(Vec3::Z * 2.0, Vec3::ZERO, Vec3::Y)
}

#[test]
fn certificate_leaves_partial_faces_and_alternate_draws_open() {
    let mut room = room(0);
    room.scene.set_city_cells(GRID, &room.walls).unwrap();
    let plan = room.scene.city_cells.as_ref().unwrap();
    assert!(plan.exterior.contains(&1));
    assert!(!plan.exterior.contains(&0));
    let mut query = Query::default();
    let camera = perspective(2.0);
    let near = near_extent(&camera, camera.view_projection(1.0)).unwrap();
    query.flood(plan, near);
    assert!(!query.visited_at(0));
    assert!(query.visited_at(1));
    for handle in [room.straddler, room.uncullable, room.proxy] {
        assert!(!plan.members.contains_key(&handle.index()));
    }

    let thin_gap = wall_mesh(CityCellSide::MaxZ, -2.1, 1.999);
    room.scene.replace_mesh(room.divider, thin_gap).unwrap();
    assert!(matches!(
        room.scene.set_city_cells(GRID, &room.walls),
        Err(CityCellError::UnprovenWall(_))
    ));
    room.scene.set_city_cells(GRID, &room.walls[..5]).unwrap();
    let plan = room.scene.city_cells.as_ref().unwrap();
    query.flood(plan, near);
    assert!(query.visited_at(0));

    let mut duplicates = room.walls[..5].to_vec();
    duplicates.push(room.walls[0]);
    assert_eq!(
        room.scene.set_city_cells(GRID, &duplicates),
        Err(CityCellError::InvalidAdjacency)
    );
    let oversized = CityCellGrid {
        dimensions: [1024, 1024, 1],
        ..GRID
    };
    assert_eq!(
        room.scene.set_city_cells(oversized, &[]),
        Err(CityCellError::InvalidGrid)
    );
}

fn gpu() -> Option<GpuContext> {
    match GpuContext::new_headless(&GpuConfig::default()) {
        Ok(gpu) => {
            #[cfg(target_os = "macos")]
            assert_eq!(gpu.adapter_info().backend, wgpu::Backend::Metal);
            Some(gpu)
        }
        Err(error) => {
            assert_ne!(
                std::env::var("W3D_REQUIRE_GPU").as_deref(),
                Ok("1"),
                "{error}"
            );
            eprintln!("SKIPPED (no GPU adapter): {error}");
            None
        }
    }
}

impl super::super::StaticIndex {
    pub(in crate::renderer) fn capture_city_depth(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        attachments: &crate::target::Attachments,
        [width, height]: [u32; 2],
    ) {
        if let Some(buffer) = self.city_test_depth.take()
            && let Some(depth) = &attachments.active.depth
        {
            let mut source = depth.texture().as_image_copy();
            source.aspect = wgpu::TextureAspect::DepthOnly;
            encoder.copy_texture_to_buffer(
                source,
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(crate::offscreen::padded_bytes_per_row(width, 4)),
                        rows_per_image: Some(height),
                    },
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
}

struct ResultFrame {
    stats: RenderStats,
    color: Vec<u8>,
    depth: Vec<u8>,
}

fn render(
    gpu: &GpuContext,
    renderer: &mut Renderer,
    scene: &mut Scene,
    hooks: &mut dyn FrameHooks,
) -> ResultFrame {
    let target = OffscreenTarget::new(
        gpu.device(),
        WIDTH,
        HEIGHT,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .unwrap();
    let row = crate::offscreen::padded_bytes_per_row(WIDTH, 4);
    let buffer = (renderer.settings.sample_count == 1 && renderer.settings.depth_format.is_some())
        .then(|| {
            gpu.device().create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: u64::from(row) * u64::from(HEIGHT),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
    renderer.static_index.city_test_depth.clone_from(&buffer);
    let mut uploads = UploadQueue::new();
    let frame = renderer
        .encode(
            gpu.device(),
            scene,
            &target.frame_target(),
            hooks,
            &mut uploads,
        )
        .unwrap();
    uploads.flush(gpu.queue());
    gpu.queue().submit([frame.commands]);
    let color = target
        .read_pixels(gpu.device(), gpu.queue())
        .unwrap()
        .pixels;
    let depth = buffer.map_or_else(Vec::new, |buffer| {
        let (tx, rx) = std::sync::mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
        gpu.device()
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        rx.recv().unwrap().unwrap();
        let mapped = buffer.slice(..).get_mapped_range().unwrap();
        mapped
            .chunks_exact(row as usize)
            .flat_map(|chunk| chunk[..WIDTH as usize * 4].iter().copied())
            .collect()
    });
    assert!(renderer.take_errors().is_empty());
    let errors = gpu.errors().take();
    assert!(errors.is_empty(), "{errors:?}");
    ResultFrame {
        stats: frame.stats,
        color,
        depth,
    }
}

fn compare(
    gpu: &GpuContext,
    baseline: &mut Renderer,
    optimized: &mut Renderer,
    scene: &mut Scene,
    label: &str,
    expected: CityCellVisibility,
) -> Vec<u8> {
    let plan = scene.city_cells.take();
    baseline.static_index.invalidate();
    let before = render(gpu, baseline, scene, &mut NoHooks);
    scene.city_cells = plan;
    let after = render(gpu, optimized, scene, &mut NoHooks);
    assert_eq!(optimized.city_cell_visibility(), expected, "{label}");
    assert!(before.color == after.color, "{label}: color differs");
    assert!(
        before.depth == after.depth,
        "{label}: forward Depth32Float differs"
    );
    assert!(
        after
            .depth
            .as_chunks::<4>()
            .0
            .iter()
            .any(|bytes| *bytes != 1.0f32.to_ne_bytes())
    );
    let removed = match expected {
        CityCellVisibility::Applied { culled, .. } => culled,
        _ => 0,
    };
    assert_eq!(
        before.stats.nodes_drawn,
        after.stats.nodes_drawn + removed,
        "{label}"
    );
    assert_eq!(
        before.stats.nodes_culled + removed,
        after.stats.nodes_culled,
        "{label}"
    );
    assert_eq!(
        before.stats.nodes_skipped, after.stats.nodes_skipped,
        "{label}"
    );
    assert_eq!(
        before.stats.nodes_lod_reduced, after.stats.nodes_lod_reduced,
        "{label}"
    );
    assert_eq!(
        before.stats.shadow_casters, after.stats.shadow_casters,
        "{label}"
    );
    assert_eq!(
        before.stats.shadow_draw_calls, after.stats.shadow_draw_calls,
        "{label}"
    );
    assert_eq!(
        before.stats.instances,
        after.stats.instances + removed,
        "{label}"
    );
    assert_eq!(
        before.stats.triangles,
        after.stats.triangles + u64::from(removed) * 12,
        "{label}"
    );
    if removed != 0 {
        assert!(after.stats.draw_calls < before.stats.draw_calls, "{label}");
        assert!(
            after.stats.prepass_draw_calls < before.stats.prepass_draw_calls,
            "{label}"
        );
        assert!(after.stats.shadow_casters > 0, "{label}");
    }
    eprintln!(
        "{label}: main nodes {} -> {}, frustum+cell rejected {} -> {}, main draws {} -> {}, depth draws {} -> {}, shadow casters {} -> {}",
        before.stats.nodes_drawn,
        after.stats.nodes_drawn,
        before.stats.nodes_culled,
        after.stats.nodes_culled,
        before.stats.draw_calls,
        after.stats.draw_calls,
        before.stats.prepass_draw_calls,
        after.stats.prepass_draw_calls,
        before.stats.shadow_casters,
        after.stats.shadow_casters,
    );
    after.color
}

#[test]
fn metal_matches_legacy_color_and_depth_for_seams_views_edits_and_unavailable_walls() {
    use CityCellVisibility::*;
    let Some(gpu) = gpu() else { return };
    let settings = RenderSettings {
        sample_count: 1,
        depth_prepass: true,
        shadow_map_size: 64,
        ..RenderSettings::default()
    };
    let mut baseline = Renderer::new(gpu.device(), settings);
    let mut optimized = Renderer::new(gpu.device(), settings);
    let mut room = room(1050);
    room.scene.set_camera(perspective(2.0));
    room.scene.set_city_cells(GRID, &room.walls).unwrap();

    let closed = compare(
        &gpu,
        &mut baseline,
        &mut optimized,
        &mut room.scene,
        "closed perspective",
        Applied {
            passed: 9,
            culled: HIDDEN,
        },
    );
    assert!(
        optimized
            .draws
            .iter()
            .any(|draw| draw.node == room.straddler.index())
    );
    assert!(
        optimized
            .draws
            .iter()
            .any(|draw| draw.node == room.uncullable.index())
    );
    assert!(
        optimized
            .draws
            .iter()
            .any(|draw| draw.node == room.proxy.index())
    );
    compare(
        &gpu,
        &mut baseline,
        &mut optimized,
        &mut room.scene,
        "closed perspective + warm frustum index",
        Applied {
            passed: 9,
            culled: HIDDEN,
        },
    );
    assert!(optimized.static_index.built);

    room.scene.set_camera(orthographic(2.5));
    compare(
        &gpu,
        &mut baseline,
        &mut optimized,
        &mut room.scene,
        "contained orthographic near rectangle",
        Applied {
            passed: 9,
            culled: HIDDEN,
        },
    );
    room.scene.set_camera(orthographic(4.0));
    compare(
        &gpu,
        &mut baseline,
        &mut optimized,
        &mut room.scene,
        "orthographic near rectangle reaches exterior",
        UnsupportedView,
    );
    room.scene.set_camera(perspective(-0.94));
    compare(
        &gpu,
        &mut baseline,
        &mut optimized,
        &mut room.scene,
        "near plane passes divider",
        Applied {
            passed: 32,
            culled: 0,
        },
    );
    room.scene.set_camera(perspective(-1.5));
    let inside = compare(
        &gpu,
        &mut baseline,
        &mut optimized,
        &mut room.scene,
        "inside disconnected room",
        Applied {
            passed: 32,
            culled: 0,
        },
    );
    assert_ne!(closed, inside);

    room.scene
        .set_camera(Camera::perspective(0.95, 0.25, 60.0).looking_at(
            Vec3::new(2.5, 0.0, 2.0),
            Vec3::new(0.0, 0.0, -3.0),
            Vec3::Y,
        ));
    compare(
        &gpu,
        &mut baseline,
        &mut optimized,
        &mut room.scene,
        "outside view",
        UnsupportedView,
    );
    room.scene.set_camera(perspective(2.0));
    let moving_door = room.walls[5].node;
    room.scene
        .set_node_transform(moving_door, Mat4::from_translation(Vec3::X * 4.0))
        .unwrap();
    let moved = compare(
        &gpu,
        &mut baseline,
        &mut optimized,
        &mut room.scene,
        "moving door exposes interior",
        SceneChanged,
    );
    assert_ne!(closed, moved);
    room.scene
        .set_node_transform(moving_door, Mat4::IDENTITY)
        .unwrap();
    room.scene.set_city_cells(GRID, &room.walls).unwrap();

    // Two wall panels leave a narrow opening through which the hidden room
    // is visible. The authored face remains open even with a small gap.
    room.scene
        .replace_mesh(room.divider, wall_mesh(CityCellSide::MaxZ, -2.1, -0.017))
        .unwrap();
    let right = room
        .scene
        .add_mesh(wall_mesh(CityCellSide::MaxZ, 0.017, 2.1))
        .unwrap();
    let right_node = Node {
        mesh: right,
        ..room.scene.node(moving_door).unwrap().clone()
    };
    let right_node = room.scene.add_node(right_node);
    assert!(matches!(
        room.scene.set_city_cells(GRID, &room.walls),
        Err(CityCellError::UnprovenWall(_))
    ));
    room.scene.set_city_cells(GRID, &room.walls[..5]).unwrap();
    let slit = compare(
        &gpu,
        &mut baseline,
        &mut optimized,
        &mut room.scene,
        "window with thin gap",
        Applied {
            passed: 34,
            culled: 0,
        },
    );
    assert_ne!(closed, slit);
    room.scene.remove_node(right_node).unwrap();
    room.scene.remove_mesh(right).unwrap();

    room.scene
        .replace_mesh(room.divider, wall_mesh(CityCellSide::MaxZ, -2.1, -0.05))
        .unwrap();
    let open = compare(
        &gpu,
        &mut baseline,
        &mut optimized,
        &mut room.scene,
        "edited divider / open door",
        SceneChanged,
    );
    assert_ne!(closed, open);
    room.scene.set_city_cells(GRID, &room.walls[..5]).unwrap();
    compare(
        &gpu,
        &mut baseline,
        &mut optimized,
        &mut room.scene,
        "compiled open door connectivity",
        Applied {
            passed: 33,
            culled: 0,
        },
    );

    room.scene
        .replace_mesh(room.divider, wall_mesh(CityCellSide::MaxZ, -2.1, 2.1))
        .unwrap();
    room.scene.set_city_cells(GRID, &room.walls).unwrap();
    optimized.trim();
    compare(
        &gpu,
        &mut baseline,
        &mut optimized,
        &mut room.scene,
        "reinstalled wall after renderer trim",
        Applied {
            passed: 9,
            culled: HIDDEN,
        },
    );

    // No scene mutation here. An absent GPU wall also invalidates the
    // current proof, even when CPU handle and revisions still match.
    for renderer in [&mut baseline, &mut optimized] {
        renderer.mirrors.meshes[room.divider.index() as usize] = None;
    }
    compare(
        &gpu,
        &mut baseline,
        &mut optimized,
        &mut room.scene,
        "unavailable GPU wall",
        MissingWall,
    );

    optimized.set_settings(RenderSettings {
        frustum_culling: false,
        ..settings
    });
    baseline.set_settings(RenderSettings {
        frustum_culling: false,
        ..settings
    });
    compare(
        &gpu,
        &mut baseline,
        &mut optimized,
        &mut room.scene,
        "frustum culling disabled",
        UnsupportedFrame,
    );
}

#[test]
fn metal_four_sample_color_and_incompatible_passes() {
    use CityCellVisibility::*;
    let Some(gpu) = gpu() else { return };
    let settings = RenderSettings {
        depth_prepass: true,
        ..RenderSettings::default()
    };
    let mut baseline = Renderer::new(gpu.device(), settings);
    let mut optimized = Renderer::new(gpu.device(), settings);
    let mut room = room(0);
    room.scene.set_camera(perspective(2.0));
    let before = render(&gpu, &mut baseline, &mut room.scene, &mut NoHooks);
    room.scene.set_city_cells(GRID, &room.walls).unwrap();
    let after = render(&gpu, &mut optimized, &mut room.scene, &mut NoHooks);
    assert_eq!(before.stats.sample_count, 4);
    assert_eq!(after.stats.sample_count, 4);
    assert_eq!(
        optimized.city_cell_visibility(),
        Applied {
            passed: 9,
            culled: HIDDEN
        }
    );
    assert!(before.color == after.color, "4x MSAA resolve differs");

    #[derive(Default)]
    struct CustomHooks;
    impl FrameHooks for CustomHooks {}
    let hooked = render(&gpu, &mut optimized, &mut room.scene, &mut CustomHooks);
    assert_eq!(optimized.city_cell_visibility(), UnsupportedFrame);
    assert!(before.color == hooked.color);
    assert_eq!(before.stats.nodes_drawn, hooked.stats.nodes_drawn);
    assert_eq!(before.stats.draw_calls, hooked.stats.draw_calls);

    for unsupported in [
        RenderSettings {
            depth_prepass: false,
            ..settings
        },
        RenderSettings {
            depth_format: None,
            ..settings
        },
    ] {
        optimized.set_settings(unsupported);
        baseline.set_settings(unsupported);
        let plan = room.scene.city_cells.take();
        let before = render(&gpu, &mut baseline, &mut room.scene, &mut NoHooks);
        room.scene.city_cells = plan;
        let after = render(&gpu, &mut optimized, &mut room.scene, &mut NoHooks);
        assert_eq!(optimized.city_cell_visibility(), UnsupportedFrame);
        assert!(before.color == after.color);
        assert_eq!(before.stats.nodes_drawn, after.stats.nodes_drawn);
    }
}
