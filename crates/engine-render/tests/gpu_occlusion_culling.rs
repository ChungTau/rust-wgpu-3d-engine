//! GPU tests of occlusion culling: hidden instances are not drawn while every frame matches the
//! same frame without culling (with and without MSAA, perspective and orthographic, through a
//! one-pixel gap at an odd target size), objects that come into view are drawn in the same frame,
//! instances are tested one by one, only eligible nodes are tested, and culling follows scene
//! changes, resizes and device recovery.

mod common;

use std::f32::consts::FRAC_PI_2;

use common::*;
use engine_render::prelude::*;
use engine_render::{BlendMode, OffscreenTarget, RenderSettings, RenderState, RenderStats};

const SIZE: (u32, u32) = (72, 56);

/// GPU counters of a frame: instances tested, drawn by the first prepass
/// phase, by the second phase and by the main pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Counts {
    tested: u32,
    first: u32,
    second: u32,
    main: u32,
}

fn settings(sample_count: u32, occlusion_culling: bool) -> RenderSettings {
    RenderSettings {
        sample_count,
        occlusion_culling,
        ..RenderSettings::default()
    }
}

/// An engine with culling and one without, showing the same scene.
struct Pair {
    culled: Engine,
    reference: Engine,
    size: (u32, u32),
}

impl Pair {
    fn new(samples: u32, size: (u32, u32)) -> Option<Self> {
        Some(Self {
            culled: engine_with(size.0, size.1, settings(samples, true))?,
            reference: engine_with(size.0, size.1, settings(samples, false))?,
            size,
        })
    }

    /// Applies `edit` to both scenes.
    fn edit<R>(&mut self, mut edit: impl FnMut(&mut Scene) -> R) -> R {
        edit(self.reference.scene_mut());
        edit(self.culled.scene_mut())
    }

    /// Renders both, asserts the pixels match and returns the culled
    /// frame's stats and counters.
    fn frame(&mut self, what: &str) -> (RenderStats, Counts) {
        let (_, expected, _) = frame(&mut self.reference, self.size, false);
        let (stats, image, counts) = frame(&mut self.culled, self.size, true);
        assert_same(&image, &expected, what);
        (stats, counts.expect("counts"))
    }
}

fn counts_buffer(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("counts"),
        size: 16,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    })
}

fn read_counts(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Counts {
    let slice = buffer.slice(..);
    slice.map_async(wgpu::MapMode::Read, |result| result.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let mapped = slice.get_mapped_range().expect("mapped");
    let mut words = mapped
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b));
    let counts = Counts {
        tested: words.next().unwrap(),
        first: words.next().unwrap(),
        second: words.next().unwrap(),
        main: words.next().unwrap(),
    };
    drop(mapped);
    buffer.unmap();
    counts
}

/// Renders a frame: its stats, pixels and (when asked) culling counters.
fn frame(
    engine: &mut Engine,
    size: (u32, u32),
    counted: bool,
) -> (RenderStats, ImageData, Option<Counts>) {
    let buffer = counted.then(|| counts_buffer(engine.device()));
    if let Some(buffer) = &buffer {
        engine
            .renderer_mut()
            .write_occlusion_culling_counts(buffer, 0);
    }
    let target = OffscreenTarget::new(
        engine.device(),
        size.0,
        size.1,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .expect("target");
    let stats = engine.render_to(&target).expect("render");
    let image = target
        .read_pixels(engine.device(), engine.queue())
        .expect("pixels");
    let errors = engine.take_errors();
    assert!(errors.is_empty(), "{errors:?}");
    let counts = buffer
        .as_ref()
        .map(|buffer| read_counts(engine.device(), buffer));
    (stats, image, counts)
}

fn assert_same(actual: &ImageData, expected: &ImageData, what: &str) {
    assert_eq!(
        (actual.width, actual.height),
        (expected.width, expected.height)
    );
    let differing = actual
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected.pixels.as_chunks::<4>().0.iter())
        .filter(|(a, b)| a != b)
        .count();
    if differing > 0 {
        save_png(&format!("occlusion-{what}-culled"), actual);
        save_png(&format!("occlusion-{what}-expected"), expected);
    }
    assert_eq!(differing, 0, "{what}: {differing} pixels differ");
}

fn camera() -> Camera {
    Camera::default().looking_at(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, Vec3::Y)
}

fn node(scene: &mut Scene, mesh: MeshData, material: Material, transform: Mat4) -> NodeHandle {
    let mesh = scene.add_mesh(mesh).expect("mesh");
    let material = scene.add_material(material).expect("material");
    scene.add_node(Node::new(mesh, material).with_transform(transform))
}

/// A quad of `size` facing the camera (+Z) at `at`.
fn wall(scene: &mut Scene, size: Vec2, at: Vec3) -> NodeHandle {
    node(
        scene,
        primitives::plane(size, 1),
        Material::lit(Color::rgb(0.6, 0.6, 0.6)),
        Mat4::from_translation(at) * Mat4::from_rotation_x(FRAC_PI_2),
    )
}

fn cube(scene: &mut Scene, size: f32, at: Vec3, color: Color) -> NodeHandle {
    node(
        scene,
        primitives::cube(size),
        Material::unlit(color),
        Mat4::from_translation(at) * Mat4::from_rotation_y(0.4),
    )
}

/// An 8 × 8 wall at z = 0 hiding 25 red cubes at z = -3; two green cubes
/// in front of it and two blue ones beside it are visible. Returns the
/// wall.
fn wall_scene(scene: &mut Scene) -> NodeHandle {
    scene.set_camera(camera());
    let wall = wall(scene, Vec2::splat(8.0), Vec3::ZERO);
    // One mesh and a material per colour: a batch per colour.
    let mesh = scene.add_mesh(primitives::cube(0.5)).expect("mesh");
    let groups = [
        (
            Color::RED,
            (0..25)
                .map(|i| Vec3::new((i % 5) as f32 - 2.0, (i / 5) as f32 - 2.0, -3.0))
                .collect::<Vec<_>>(),
        ),
        (
            Color::GREEN,
            vec![Vec3::new(-1.5, 0.0, 2.0), Vec3::new(1.5, 0.0, 2.0)],
        ),
        (
            Color::BLUE,
            vec![Vec3::new(-5.6, 0.0, -3.0), Vec3::new(5.6, 0.0, -3.0)],
        ),
    ];
    for (color, places) in groups {
        let material = scene
            .add_material(Material::unlit(color))
            .expect("material");
        for at in places {
            scene.add_node(
                Node::new(mesh, material)
                    .with_transform(Mat4::from_translation(at) * Mat4::from_rotation_y(0.4)),
            );
        }
    }
    wall
}

/// Everything tested: the wall and 29 cubes.
const TESTED: u32 = 30;
/// Visible: the wall, the green and the blue cubes.
const VISIBLE: u32 = 5;

#[test]
fn hidden_instances_are_not_drawn() {
    for samples in [1, 4] {
        let Some(mut pair) = Pair::new(samples, SIZE) else {
            return;
        };
        pair.edit(wall_scene);
        // No history yet: the first phase draws everything in view.
        let (stats, counts) = pair.frame(&format!("first-{samples}x"));
        assert_eq!(stats.occlusion_culled_draws, 4, "wall, red, green, blue");
        assert_eq!(stats.occlusion_tested_instances, TESTED);
        assert!(stats.prepass_draw_calls > 0);
        assert_eq!(
            counts,
            Counts {
                tested: TESTED,
                first: TESTED,
                second: 0,
                main: VISIBLE
            },
            "{samples}x"
        );
        // Then only what was visible.
        for i in 0..2 {
            let (_, counts) = pair.frame(&format!("next-{samples}x-{i}"));
            assert_eq!(
                counts,
                Counts {
                    tested: TESTED,
                    first: VISIBLE,
                    second: 0,
                    main: VISIBLE
                },
                "{samples}x"
            );
        }
    }
}

#[test]
fn a_counts_request_waits_for_a_frame_with_a_cull_plan() {
    let Some(mut pair) = Pair::new(1, SIZE) else {
        return;
    };
    use engine_render::FramePass;
    pair.culled
        .renderer_mut()
        .set_frame_diagnostics_enabled(true);
    let diagnostics = |engine: &Engine| {
        let frame = engine.renderer().frame_diagnostics().unwrap();
        (
            frame.work.dispatches,
            frame.passes().last().map(|pass| pass.kind),
        )
    };
    let buffer = counts_buffer(pair.culled.device());
    let unchanged = Counts {
        tested: 11,
        first: 22,
        second: 33,
        main: 44,
    };
    let set_sentinel = |engine: &Engine| {
        let words = [
            unchanged.tested,
            unchanged.first,
            unchanged.second,
            unchanged.main,
        ];
        engine
            .queue()
            .write_buffer(&buffer, 0, bytemuck::cast_slice(&words));
    };
    set_sentinel(&pair.culled);
    pair.culled
        .renderer_mut()
        .write_occlusion_culling_counts(&buffer, 0);
    let (empty, _, _) = frame(&mut pair.culled, SIZE, false);
    assert_eq!(empty.occlusion_tested_instances, 0);
    assert_eq!(diagnostics(&pair.culled), (0, Some(FramePass::Forward)));
    assert_eq!(read_counts(pair.culled.device(), &buffer), unchanged);

    pair.edit(wall_scene);
    let (_, expected, _) = frame(&mut pair.reference, SIZE, false);
    let (counted, image, _) = frame(&mut pair.culled, SIZE, false);
    assert_eq!(counted.occlusion_tested_instances, TESTED);
    let (dispatches, last_pass) = diagnostics(&pair.culled);
    assert!(dispatches > 2);
    assert_eq!(last_pass, Some(FramePass::OcclusionReadback));
    assert_eq!(
        read_counts(pair.culled.device(), &buffer),
        Counts {
            tested: TESTED,
            first: TESTED,
            second: 0,
            main: VISIBLE,
        }
    );
    assert_same(&image, &expected, "pending counts");

    set_sentinel(&pair.culled);
    let (uncounted, image, _) = frame(&mut pair.culled, SIZE, false);
    assert_eq!(uncounted.occlusion_tested_instances, TESTED);
    assert_eq!(
        diagnostics(&pair.culled),
        (dispatches, Some(FramePass::Forward))
    );
    assert_eq!(read_counts(pair.culled.device(), &buffer), unchanged);
    assert_same(&image, &expected, "no counts requested");
}

#[test]
fn trim_keeps_recorded_commands_alive_and_restarts_culling_history() {
    let Some(mut pair) = Pair::new(1, SIZE) else {
        return;
    };
    pair.edit(wall_scene);
    pair.frame("warm cull history");
    let (_, expected, _) = frame(&mut pair.reference, SIZE, false);

    // Use the renderer entry point so trim happens after recording, before submission.
    let device = pair.culled.device().clone();
    let queue = pair.culled.queue().clone();
    let mut uploads = UploadQueue::new();
    let buffer = counts_buffer(&device);
    let target =
        OffscreenTarget::new(&device, SIZE.0, SIZE.1, wgpu::TextureFormat::Rgba8UnormSrgb).unwrap();
    let mut renderer = std::mem::replace(
        pair.culled.renderer_mut(),
        Renderer::new(&device, settings(1, true)),
    );
    let mut render = |renderer: &mut Renderer, trim: bool, expected_first: u32| {
        renderer.write_occlusion_culling_counts(&buffer, 0);
        let encoded = renderer
            .encode(
                &device,
                pair.culled.scene_mut(),
                &target.frame_target(),
                &mut engine_render::NoHooks,
                &mut uploads,
            )
            .expect("encode");
        assert_eq!(encoded.stats.occlusion_tested_instances, TESTED);
        if trim {
            renderer.trim();
        }
        uploads.flush(&queue);
        queue
            .submit([encoded.commands])
            .expect("submit recorded culling commands");
        let image = target.read_pixels(&device, &queue).expect("pixels");
        assert_same(&image, &expected, "trim");
        assert_eq!(
            read_counts(&device, &buffer),
            Counts {
                tested: TESTED,
                first: expected_first,
                second: 0,
                main: VISIBLE,
            }
        );
        assert!(renderer.take_errors().is_empty());
    };
    render(&mut renderer, true, VISIBLE);
    render(&mut renderer, false, TESTED);
    render(&mut renderer, false, VISIBLE);
    assert!(pair.culled.take_errors().is_empty());
}

#[test]
fn objects_that_come_into_view_are_drawn_in_the_same_frame() {
    let Some(mut pair) = Pair::new(4, SIZE) else {
        return;
    };
    let wall = pair.edit(wall_scene);
    pair.frame("before");
    pair.frame("settled");
    // The wall drops to the bottom of the view: the 25 cubes behind it
    // are visible now, although the previous frame did not draw them.
    pair.edit(|scene| {
        scene
            .set_node_transform(
                wall,
                Mat4::from_translation(Vec3::new(0.0, -7.0, 0.0))
                    * Mat4::from_rotation_x(FRAC_PI_2),
            )
            .expect("move");
    });
    let (_, counts) = pair.frame("revealed");
    assert_eq!(
        counts,
        Counts {
            tested: TESTED,
            first: VISIBLE,
            second: 25,
            main: TESTED
        }
    );
    // And back: hidden again from the next frame on.
    pair.edit(|scene| {
        scene
            .set_node_transform(wall, Mat4::from_rotation_x(FRAC_PI_2))
            .expect("move");
    });
    let (_, counts) = pair.frame("hidden again");
    assert_eq!(
        (counts.first, counts.second, counts.main),
        (TESTED, 0, VISIBLE)
    );
    let (_, counts) = pair.frame("hidden settled");
    assert_eq!(
        (counts.first, counts.second, counts.main),
        (VISIBLE, 0, VISIBLE)
    );
}

#[test]
fn a_one_pixel_gap_is_enough() {
    // Two walls leave a gap about a pixel wide at an odd target size; a
    // bright cube behind them shows only through it.
    for samples in [1, 4] {
        let Some(mut pair) = Pair::new(samples, (67, 45)) else {
            return;
        };
        pair.edit(|scene| {
            scene.set_camera(camera());
            // 45 pixels show 2 tan(25°) × 10 ≈ 9.3 units at the walls.
            let gap = 9.3 / 45.0 * 0.6;
            wall(scene, Vec2::splat(8.0), Vec3::new(-4.0 - gap, 0.0, 0.0));
            wall(scene, Vec2::splat(8.0), Vec3::new(4.0 + gap, 0.0, 0.0));
            cube(scene, 2.0, Vec3::new(0.0, 0.0, -3.0), Color::WHITE);
        });
        for i in 0..3 {
            let (_, counts) = pair.frame(&format!("gap-{samples}x-{i}"));
            assert_eq!(counts.main, 3, "both walls and the cube ({samples}x)");
        }
    }
}

#[test]
fn orthographic_views_are_culled() {
    let Some(mut pair) = Pair::new(1, SIZE) else {
        return;
    };
    pair.edit(|scene| {
        wall_scene(scene);
        scene.set_camera(Camera::orthographic(14.0, 0.1, 100.0).looking_at(
            Vec3::new(0.0, 0.0, 10.0),
            Vec3::ZERO,
            Vec3::Y,
        ));
    });
    pair.frame("ortho");
    let (_, counts) = pair.frame("ortho settled");
    assert_eq!((counts.tested, counts.main), (TESTED, VISIBLE));
}

#[test]
fn instances_are_tested_one_by_one() {
    let Some(mut pair) = Pair::new(1, SIZE) else {
        return;
    };
    pair.edit(|scene| {
        scene.set_camera(camera());
        wall(scene, Vec2::splat(4.0), Vec3::ZERO);
        let mesh = scene.add_mesh(primitives::cube(0.5)).expect("mesh");
        let material = scene
            .add_material(Material::unlit(Color::RED))
            .expect("material");
        let row = (0..10)
            .map(|i| {
                InstanceTransform::new(Mat4::from_translation(Vec3::new(i as f32 - 4.5, 0.0, -3.0)))
            })
            .collect();
        scene.add_node(Node::new(mesh, material).with_instances(row));
    });
    pair.frame("row");
    let (stats, counts) = pair.frame("row settled");
    assert_eq!(stats.occlusion_tested_instances, 11);
    assert_eq!(counts.tested, 11);
    // The wall hides |x| <= 1.5 (four instances) and shows |x| >= 3.5
    // (four); the pyramid may keep the two at |x| = 2.5 next to its edge.
    assert!((5..=7).contains(&counts.main), "{counts:?}");
}

#[test]
fn only_eligible_nodes_are_tested() {
    let Some(mut pair) = Pair::new(1, SIZE) else {
        return;
    };
    pair.edit(|scene| {
        wall_scene(scene);
        let at = |x| Mat4::from_translation(Vec3::new(x, 1.0, -3.0));
        // Each hidden, none tested: blended, culling turned off, a dynamic
        // mesh and a custom shader.
        node(
            scene,
            primitives::cube(0.5),
            Material::unlit(Color::new(1.0, 0.0, 0.0, 0.5)).with_render_state(RenderState {
                blend: BlendMode::AlphaBlend,
                ..RenderState::default()
            }),
            at(-1.0),
        );
        let opted_out = cube(scene, 0.5, Vec3::new(0.0, 1.0, -3.0), Color::RED);
        scene.node_mut(opted_out).expect("node").cull = false;
        let dynamic = scene
            .add_mesh_with(primitives::cube(0.5), MeshUsage::Dynamic)
            .expect("mesh");
        let material = scene
            .add_material(Material::unlit(Color::RED))
            .expect("material");
        scene.add_node(Node::new(dynamic, material).with_transform(at(1.0)));
        let shader = scene
            .add_shader(
                "plain",
                &format!(
                    "{}
@vertex
fn vs_main(@location(0) position: vec3<f32>, i: InstanceInput) -> @builtin(position) vec4<f32> {{
    return frame.view_proj * instance_model(i) * vec4<f32>(position, 1.0);
}}
@fragment
fn fs_main() -> @location(0) vec4<f32> {{
    return encode_output(vec4<f32>(1.0, 0.0, 0.0, 1.0));
}}
",
                    engine_render::shader::SHADER_PRELUDE
                ),
            )
            .expect("shader");
        let custom = scene
            .add_material(Material::custom(shader))
            .expect("material");
        let mesh = scene.add_mesh(primitives::cube(0.5)).expect("mesh");
        scene.add_node(Node::new(mesh, custom).with_transform(at(2.0)));
    });
    pair.frame("eligible");
    let (stats, counts) = pair.frame("eligible settled");
    assert_eq!(stats.occlusion_tested_instances, TESTED);
    assert_eq!(counts.tested, TESTED);
    assert_eq!(counts.main, VISIBLE);
}

#[test]
fn culling_needs_the_setting_and_a_depth_buffer() {
    let Some(mut engine) = engine_with(SIZE.0, SIZE.1, settings(1, false)) else {
        return;
    };
    wall_scene(engine.scene_mut());
    let (stats, _, _) = frame(&mut engine, SIZE, false);
    assert_eq!(stats.occlusion_culled_draws, 0);
    assert_eq!(stats.prepass_draw_calls, 0);
    engine.renderer_mut().set_settings(RenderSettings {
        depth_format: None,
        ..settings(1, true)
    });
    let (stats, _, _) = frame(&mut engine, SIZE, false);
    assert_eq!(stats.occlusion_culled_draws, 0);
    assert_eq!(stats.prepass_draw_calls, 0);
    engine.renderer_mut().set_settings(settings(1, true));
    let (stats, _, counts) = frame(&mut engine, SIZE, true);
    assert_eq!(stats.occlusion_culled_draws, 4);
    assert_eq!(counts.expect("counts").main, VISIBLE);
}

#[test]
fn culling_follows_scene_changes_resizes_and_device_recovery() {
    let Some(mut pair) = Pair::new(4, SIZE) else {
        return;
    };
    pair.edit(wall_scene);
    pair.frame("start");
    pair.frame("settled");
    // A new node changes the batch layout: the history starts afresh.
    let extra = pair.edit(|scene| cube(scene, 0.5, Vec3::new(0.0, 0.0, -2.0), Color::RED));
    let (_, counts) = pair.frame("added");
    assert_eq!(
        (counts.tested, counts.first, counts.main),
        (TESTED + 1, TESTED + 1, VISIBLE)
    );
    pair.edit(|scene| scene.remove_node(extra).expect("remove"));
    pair.frame("removed");
    let (_, counts) = pair.frame("removed settled");
    assert_eq!((counts.first, counts.main), (VISIBLE, VISIBLE));
    // Another size, too narrow for the blue cubes.
    pair.size = (41, 77);
    pair.frame("resized");
    let (_, counts) = pair.frame("resized settled");
    assert_eq!(counts.main, VISIBLE - 2);
    // A new device.
    pair.culled.renderer_mut().invalidate_device();
    pair.frame("recovered");
    let (_, counts) = pair.frame("recovered settled");
    assert_eq!((counts.first, counts.main), (VISIBLE - 2, VISIBLE - 2));
}

#[test]
fn objects_around_the_camera_are_drawn() {
    // A cube crossing the camera's plane beside it, drawn without face
    // culling so its inside shows.
    let Some(mut pair) = Pair::new(1, SIZE) else {
        return;
    };
    pair.edit(|scene| {
        scene.set_camera(camera());
        wall(scene, Vec2::splat(30.0), Vec3::new(0.0, 0.0, -10.0));
        node(
            scene,
            primitives::cube(1.0),
            Material::unlit(Color::GREEN).with_render_state(RenderState {
                cull: CullMode::None,
                ..RenderState::default()
            }),
            Mat4::from_translation(Vec3::new(0.6, -0.3, 9.6)),
        );
    });
    for i in 0..2 {
        let (_, counts) = pair.frame(&format!("near-{i}"));
        assert_eq!(counts.main, 2);
    }
}

/// Places the two walls of [`slit_scene`] so the slit between them is
/// `width` wide (closed when negative) and centred at `x`.
fn place_slit(scene: &mut Scene, walls: [NodeHandle; 2], x: f32, width: f32) {
    for (wall, side) in walls.into_iter().zip([-1.0f32, 1.0]) {
        let centre = x + side * (width * 0.5 + 10.0);
        scene
            .set_node_transform(
                wall,
                Mat4::from_translation(Vec3::new(centre, 0.0, 0.0))
                    * Mat4::from_rotation_x(FRAC_PI_2),
            )
            .expect("move");
    }
}

/// Two 20 × 20 walls at z = 0 and a white cube behind them.
fn slit_scene(scene: &mut Scene) -> [NodeHandle; 2] {
    scene.set_camera(camera());
    let walls = [
        wall(scene, Vec2::splat(20.0), Vec3::ZERO),
        wall(scene, Vec2::splat(20.0), Vec3::ZERO),
    ];
    cube(scene, 3.0, Vec3::new(0.0, 0.0, -3.0), Color::WHITE);
    place_slit(scene, walls, 0.0, -0.1);
    walls
}

#[test]
fn newly_visible_objects_behind_narrow_gaps_are_drawn() {
    // The slit opens at a new place every other frame, so the cube behind
    // it was hidden in the previous frame and only the second phase can
    // find it, through texels about a pixel wide, at an odd target size.
    for samples in [1, 4] {
        let Some(mut pair) = Pair::new(samples, (67, 45)) else {
            return;
        };
        let walls = pair.edit(slit_scene);
        pair.frame(&format!("closed-{samples}x"));
        let mut found = 0;
        for i in 0..12 {
            // 45 pixels show about 9.3 units at the walls: 0.21 per pixel.
            let x = -1.2 + i as f32 * 0.213;
            let width = [0.12, 0.2, 0.3][i % 3];
            pair.edit(|scene| place_slit(scene, walls, x, width));
            let (_, counts) = pair.frame(&format!("open-{samples}x-{i}"));
            found += counts.second;
            pair.edit(|scene| place_slit(scene, walls, x, -0.1));
            pair.frame(&format!("shut-{samples}x-{i}"));
        }
        assert!(
            found > 0,
            "the cube was found through the slit ({samples}x)"
        );
    }
}

#[test]
fn objects_crossing_the_camera_plane_are_drawn() {
    // A cube hidden behind a wall in one frame crosses the camera's plane
    // in the next: the first phase does not draw it.
    let Some(mut pair) = Pair::new(1, SIZE) else {
        return;
    };
    let near = pair.edit(|scene| {
        scene.set_camera(camera());
        wall(scene, Vec2::splat(30.0), Vec3::ZERO);
        node(
            scene,
            primitives::cube(1.0),
            Material::unlit(Color::GREEN).with_render_state(RenderState {
                cull: CullMode::None,
                ..RenderState::default()
            }),
            Mat4::from_translation(Vec3::new(0.6, -0.3, -5.0)),
        )
    });
    pair.frame("hidden");
    let (_, counts) = pair.frame("hidden settled");
    assert_eq!(counts.main, 1);
    pair.edit(|scene| {
        scene
            .set_node_transform(near, Mat4::from_translation(Vec3::new(0.6, -0.3, 9.6)))
            .expect("move");
    });
    let (_, counts) = pair.frame("crossing");
    assert_eq!((counts.second, counts.main), (1, 2));
}

#[test]
fn ambient_occlusion_sees_every_phase() {
    // The occlusion pass reads the depth of both prepass phases: lit cubes
    // stand on a lit floor (creases), and a wall that hid some of them
    // drops away, so the floor is drawn by the first phase and the cubes by
    // the second.
    let Some(mut pair) = Pair::new(1, SIZE) else {
        return;
    };
    let wall = pair.edit(|scene| {
        scene.set_camera(Camera::default().looking_at(
            Vec3::new(0.0, 4.0, 8.0),
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::Y,
        ));
        scene.set_ambient(engine_core::AmbientLight::new(Color::WHITE, 0.8));
        scene.set_ambient_occlusion(Some(engine_render::AmbientOcclusion::default()));
        node(
            scene,
            primitives::plane(Vec2::splat(20.0), 1),
            Material::lit(Color::WHITE),
            Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0)),
        );
        let mesh = scene.add_mesh(primitives::cube(1.0)).expect("mesh");
        let material = scene
            .add_material(Material::lit(Color::rgb(0.8, 0.7, 0.6)))
            .expect("material");
        for x in [-2.0, 0.0, 2.0] {
            scene.add_node(
                Node::new(mesh, material)
                    .with_transform(Mat4::from_translation(Vec3::new(x, -0.5, -2.0))),
            );
        }
        wall(scene, Vec2::new(10.0, 4.0), Vec3::new(0.0, 0.0, 0.0))
    });
    pair.frame("ao");
    let (_, counts) = pair.frame("ao settled");
    assert_eq!(counts.main, 2, "the floor and the wall");
    pair.edit(|scene| {
        scene
            .set_node_transform(
                wall,
                Mat4::from_translation(Vec3::new(0.0, -3.5, 3.0))
                    * Mat4::from_rotation_x(FRAC_PI_2),
            )
            .expect("move");
    });
    let (_, counts) = pair.frame("ao revealed");
    assert_eq!((counts.second, counts.main), (3, 5));
}

#[test]
fn objects_through_a_fence_are_found() {
    // A fence of narrow slats with gaps about a pixel wide, in front of a
    // field of small cubes. A plug closes the fence every other frame and
    // the fence moves by a fraction of a pixel, so the cubes seen through
    // the gaps were hidden in the previous frame: only the second phase,
    // through the finest pyramid texels, can find them.
    for samples in [1, 4] {
        let Some(mut pair) = Pair::new(samples, (67, 45)) else {
            return;
        };
        // 45 pixels show about 9.3 units at z = 0: 0.207 per pixel.
        let pixel = 9.3 / 45.0;
        let (fence, plug) = pair.edit(|scene| {
            scene.set_camera(camera());
            let slat = scene
                .add_mesh(primitives::plane(Vec2::new(3.0 * pixel, 12.0), 1))
                .expect("mesh");
            let grey = scene
                .add_material(Material::lit(Color::rgb(0.6, 0.6, 0.6)))
                .expect("material");
            let slats = (-12..=12)
                .map(|i| {
                    InstanceTransform::new(
                        Mat4::from_translation(Vec3::new(i as f32 * 4.0 * pixel, 0.0, 0.0))
                            * Mat4::from_rotation_x(FRAC_PI_2),
                    )
                })
                .collect();
            let fence = scene.add_node(Node::new(slat, grey).with_instances(slats));
            let cube = scene.add_mesh(primitives::cube(0.25)).expect("mesh");
            let white = scene
                .add_material(Material::unlit(Color::WHITE))
                .expect("material");
            for i in 0..60 {
                let (x, y) = ((i % 12) as f32 - 5.5, (i / 12) as f32 - 2.0);
                scene.add_node(
                    Node::new(cube, white).with_transform(Mat4::from_translation(Vec3::new(
                        x * 0.37,
                        y * 0.6,
                        -3.0,
                    ))),
                );
            }
            let plug = wall(scene, Vec2::splat(12.0), Vec3::new(0.0, 0.0, 0.5));
            (fence, plug)
        });
        let plug_at = |z: f32| {
            Mat4::from_translation(Vec3::new(0.0, 0.0, z)) * Mat4::from_rotation_x(FRAC_PI_2)
        };
        pair.frame(&format!("fence-{samples}x"));
        let mut found = 0;
        for i in 0..16 {
            let shift = i as f32 * 0.29 * pixel;
            pair.edit(|scene| {
                scene
                    .set_node_transform(fence, Mat4::from_translation(Vec3::new(shift, 0.0, 0.0)))
                    .expect("fence");
                // Behind the cubes: still in view, hidden.
                scene.set_node_transform(plug, plug_at(-6.0)).expect("plug");
            });
            let (_, counts) = pair.frame(&format!("fence-open-{samples}x-{i}"));
            found += counts.second;
            pair.edit(|scene| {
                scene.set_node_transform(plug, plug_at(0.5)).expect("plug");
            });
            pair.frame(&format!("fence-shut-{samples}x-{i}"));
        }
        assert!(found > 0, "cubes were found through the fence ({samples}x)");
    }
}

#[test]
fn long_objects_crossing_the_camera_plane_are_drawn() {
    // A long box from far behind a wall to behind the camera, beside the
    // view's centre: its corners in front of the camera are all far away,
    // but its part between the camera and the wall is visible.
    let Some(mut pair) = Pair::new(1, SIZE) else {
        return;
    };
    let long = pair.edit(|scene| {
        scene.set_camera(camera());
        wall(scene, Vec2::splat(40.0), Vec3::new(0.0, 0.0, -5.0));
        node(
            scene,
            primitives::cube(1.0),
            Material::unlit(Color::GREEN).with_render_state(RenderState {
                cull: CullMode::None,
                ..RenderState::default()
            }),
            Mat4::from_translation(Vec3::new(1.5, -1.5, -30.0))
                * Mat4::from_scale(Vec3::new(0.4, 0.4, 2.0)),
        )
    });
    pair.frame("long hidden");
    pair.frame("long hidden settled");
    pair.edit(|scene| {
        scene
            .set_node_transform(
                long,
                Mat4::from_translation(Vec3::new(1.5, -1.5, -14.0))
                    * Mat4::from_scale(Vec3::new(0.4, 0.4, 52.0)),
            )
            .expect("move");
    });
    let (_, counts) = pair.frame("long crossing");
    assert_eq!((counts.second, counts.main), (1, 2));
}

#[test]
fn batches_that_are_not_culled_keep_their_instances() {
    // Batches in sort order: a wall, a sphere that may not be culled, three
    // red cubes (culled), another such sphere, two green cubes (culled). The
    // second sphere is drawn from the scene's instance records after a
    // culled batch drew from the compacted ones, in the prepass and in the
    // main pass.
    let Some(mut pair) = Pair::new(1, SIZE) else {
        return;
    };
    pair.edit(|scene| {
        scene.set_camera(camera());
        wall(scene, Vec2::splat(30.0), Vec3::new(0.0, 0.0, -5.0));
        let mesh = scene.add_mesh(primitives::cube(0.5)).expect("mesh");
        let yellow = scene
            .add_material(Material::unlit(Color::rgb(1.0, 1.0, 0.0)))
            .expect("material");
        let red = scene
            .add_material(Material::unlit(Color::RED))
            .expect("material");
        let orange = scene
            .add_material(Material::unlit(Color::rgb(1.0, 0.5, 0.0)))
            .expect("material");
        let green = scene
            .add_material(Material::unlit(Color::GREEN))
            .expect("material");
        let at = |x: f32, y: f32| Mat4::from_translation(Vec3::new(x, y, 0.0));
        for x in [-3.0, -2.0, -1.0] {
            scene.add_node(Node::new(mesh, red).with_transform(at(x, 2.0)));
        }
        let sphere = scene
            .add_mesh(primitives::uv_sphere(1.2, 24, 12))
            .expect("mesh");
        for (material, x) in [(yellow, 3.0), (orange, -3.0)] {
            let mut node = Node::new(sphere, material).with_transform(at(x, -2.5));
            node.cull = false;
            scene.add_node(node);
        }
        for x in [1.0, 3.0] {
            scene.add_node(Node::new(mesh, green).with_transform(at(x, 2.0)));
        }
    });
    for i in 0..3 {
        let (stats, counts) = pair.frame(&format!("mixed-{i}"));
        assert_eq!(stats.occlusion_culled_draws, 3);
        assert_eq!((counts.tested, counts.main), (6, 6));
    }
}

#[test]
fn one_pixel_objects_beside_occluders_are_found() {
    // An orthographic view of one unit per pixel on a 67 × 45 target, whose
    // first pyramid level is 33 × 22. Tiny cubes sit in pixels where a
    // pyramid texel range rounded down would put them in the next texel
    // (column 2 and row 20), right beside occluders filling the texel the
    // pixel maps to; a plug hides them every other frame.
    let size = (67, 45);
    let Some(mut pair) = Pair::new(1, size) else {
        return;
    };
    // The centre of pixel (column, row).
    let pixel = |c: f32, r: f32| Vec3::new(-33.5 + c + 0.5, 22.5 - r - 0.5, 0.0);
    let plug = pair.edit(|scene| {
        scene.set_camera(Camera::orthographic(45.0, 0.1, 100.0).looking_at(
            Vec3::new(0.0, 0.0, 10.0),
            Vec3::ZERO,
            Vec3::Y,
        ));
        let grey = scene
            .add_material(Material::unlit(Color::rgb(0.5, 0.5, 0.5)))
            .expect("material");
        let block = |scene: &mut Scene, columns: (f32, f32), rows: (f32, f32), z: f32| {
            let lo = pixel(columns.0, rows.1) - Vec3::splat(0.5);
            let hi = pixel(columns.1, rows.0) + Vec3::splat(0.5);
            let mesh = scene
                .add_mesh(primitives::plane(Vec2::new(hi.x - lo.x, hi.y - lo.y), 1))
                .expect("mesh");
            let centre = (lo + hi) * 0.5;
            scene.add_node(Node::new(mesh, grey).with_transform(
                Mat4::from_translation(Vec3::new(centre.x, centre.y, z))
                    * Mat4::from_rotation_x(FRAC_PI_2),
            ))
        };
        // Columns 0-1 of rows 18-23 beside a cube in pixel (2, 21), and
        // rows 18-19 of columns 4-6 above a cube in pixel (5, 20).
        block(scene, (0.0, 1.0), (18.0, 23.0), 0.0);
        block(scene, (4.0, 6.0), (18.0, 19.0), 0.0);
        let cube = scene.add_mesh(primitives::cube(0.4)).expect("mesh");
        let white = scene
            .add_material(Material::unlit(Color::WHITE))
            .expect("material");
        for (c, r) in [(2.0, 21.0), (5.0, 20.0)] {
            let at = pixel(c, r) + Vec3::new(0.0, 0.0, -3.0);
            scene.add_node(Node::new(cube, white).with_transform(Mat4::from_translation(at)));
        }
        block(scene, (2.0, 14.0), (12.0, 30.0), -1.0)
    });
    let plug_at = |z: f32| {
        let c = (pixel(2.0, 30.0) + pixel(14.0, 12.0)) * 0.5;
        Mat4::from_translation(Vec3::new(c.x, c.y, z)) * Mat4::from_rotation_x(FRAC_PI_2)
    };
    pair.frame("probe shut");
    for i in 0..3 {
        // Behind the cubes: still in view, hidden.
        pair.edit(|scene| scene.set_node_transform(plug, plug_at(-6.0)).expect("plug"));
        let (_, counts) = pair.frame(&format!("probe open {i}"));
        assert_eq!(counts.second, 2, "both cubes found");
        pair.edit(|scene| scene.set_node_transform(plug, plug_at(-1.0)).expect("plug"));
        pair.frame(&format!("probe shut {i}"));
    }
}

/// `count` small cubes in a grid behind and beside a 4 × 4 wall.
fn grid(count: u32) -> Vec<InstanceTransform> {
    let side = (count as f32).sqrt().ceil() as u32;
    (0..count)
        .map(|i| {
            let (x, y) = (i % side, i / side);
            let at = Vec3::new(
                (x as f32 / side as f32 - 0.5) * 12.0,
                (y as f32 / side as f32 - 0.5) * 9.0,
                -3.0,
            );
            InstanceTransform::new(Mat4::from_translation(at))
        })
        .collect()
}

/// A draw list whose cull buffers would pass the device's storage binding
/// limit (three 80-byte records per instance; 128 MiB by default) is drawn
/// without culling, with no device error, and is culled again once it fits.
#[test]
fn frames_past_the_device_limits_are_drawn_unculled() {
    let Some(mut pair) = Pair::new(1, SIZE) else {
        return;
    };
    let limit = pair
        .culled
        .device()
        .limits()
        .max_storage_buffer_binding_size;
    // One more instance than the culled lists' binding holds.
    let many = (limit / (3 * 80)) as u32 + 1;
    let node = pair.edit(|scene| {
        scene.set_camera(camera());
        wall(scene, Vec2::splat(4.0), Vec3::ZERO);
        let mesh = scene.add_mesh(primitives::cube(0.01)).expect("mesh");
        let material = scene
            .add_material(Material::unlit(Color::RED))
            .expect("material");
        scene.add_node(Node::new(mesh, material).with_instances(grid(many)))
    });
    let (stats, _) = pair.frame("past the limits");
    assert_eq!(stats.occlusion_tested_instances, 0);
    assert_eq!(stats.occlusion_culled_draws, 0);
    pair.edit(|scene| {
        scene
            .set_node_instances(node, Some(grid(1000)))
            .expect("instances");
    });
    pair.frame("within the limits");
    let (stats, _) = pair.frame("within the limits, settled");
    assert_eq!(stats.occlusion_tested_instances, 1001);
}
