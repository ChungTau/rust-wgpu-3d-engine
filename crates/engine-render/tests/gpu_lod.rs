//! GPU tests of levels of detail: the level follows the camera's distance (with hysteresis and the
//! scene's bias), the cull distance hides the node, shadows use the same level, frustum culling
//! uses the level's bounds, instanced nodes switch together, a reused node slot starts afresh, a
//! removed level mesh skips the node, and a renderer moved to another scene (or a node given other
//! levels) picks levels as a fresh renderer would.

mod common;

use common::*;
use engine_core::{AmbientLight, Camera, DirectionalLight, LocalLight};
use engine_render::prelude::*;
use engine_render::{NoHooks, OffscreenTarget, RenderSettings, RenderStats};

const SIZE: u32 = 64;

/// Spheres whose triangle counts tell the levels apart.
fn sphere(segments: u32) -> MeshData {
    primitives::uv_sphere(0.5, segments, segments / 2)
}

fn camera_at(distance: f32) -> Camera {
    Camera::default().looking_at(Vec3::new(0.0, 0.0, distance), Vec3::ZERO, Vec3::Y)
}

struct Levels {
    meshes: [MeshHandle; 3],
    triangles: [u64; 3],
    material: MaterialHandle,
}

fn engine() -> Option<(Engine, Levels)> {
    let mut engine = engine_with(
        SIZE,
        SIZE,
        RenderSettings {
            sample_count: 1,
            ..RenderSettings::default()
        },
    )?;
    let scene = engine.scene_mut();
    let data = [sphere(32), sphere(16), sphere(8)];
    let triangles = data.each_ref().map(|d| d.triangle_count() as u64);
    let meshes = data.map(|d| scene.add_mesh(d).expect("mesh"));
    let material = scene
        .add_material(Material::unlit(Color::WHITE))
        .expect("material");
    Some((
        engine,
        Levels {
            meshes,
            triangles,
            material,
        },
    ))
}

/// Level 1 from 10, level 2 from 20, hidden from 40, hysteresis 10%.
fn lod(levels: &Levels) -> Lod {
    Lod::new(vec![
        LodLevel::new(levels.meshes[1], 10.0),
        LodLevel::new(levels.meshes[2], 20.0),
    ])
    .expect("lod")
    .with_cull_distance(40.0)
    .expect("cull")
    .with_hysteresis(0.1)
}

fn stats_at(engine: &mut Engine, distance: f32) -> RenderStats {
    engine.scene_mut().set_camera(camera_at(distance));
    frame(engine).0
}

/// Renders a frame with the scene's camera: its stats and pixels.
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
        .expect("pixels");
    let errors = engine.take_errors();
    assert!(errors.is_empty(), "{errors:?}");
    (stats, image)
}

/// The level drawn: 0..=2 by triangle count, 3 when hidden.
fn level(levels: &Levels, stats: &RenderStats) -> usize {
    if stats.nodes_lod_culled == 1 {
        assert_eq!(stats.nodes_drawn, 0);
        return 3;
    }
    assert_eq!(stats.nodes_drawn, 1);
    let level = levels
        .triangles
        .iter()
        .position(|t| *t == stats.triangles)
        .expect("a level's triangle count");
    assert_eq!(stats.nodes_lod_reduced, u32::from(level > 0));
    level
}

#[test]
fn the_level_follows_the_distance_with_hysteresis() {
    let Some((mut engine, levels)) = engine() else {
        return;
    };
    let node = Node::new(levels.meshes[0], levels.material).with_lod(lod(&levels));
    engine.scene_mut().add_node(node);
    // Camera distance to the sphere's centre, going out and back in.
    let path = [
        (3.0, 0),
        (9.9, 0),
        (10.1, 1),
        (9.5, 1), // inside the 10% band: stays
        (8.9, 0),
        (25.0, 2),
        (19.0, 2),
        (17.9, 1),
        (45.0, 3),
        (38.0, 3),
        (35.0, 2),
        (2.0, 0),
    ];
    for (distance, expected) in path {
        let stats = stats_at(&mut engine, distance);
        assert_eq!(level(&levels, &stats), expected, "at {distance}");
    }
}

#[test]
fn the_bias_divides_the_distance() {
    let Some((mut engine, levels)) = engine() else {
        return;
    };
    engine
        .scene_mut()
        .add_node(Node::new(levels.meshes[0], levels.material).with_lod(lod(&levels)));
    assert_eq!(level(&levels, &stats_at(&mut engine, 15.0)), 1);
    assert!(engine.scene_mut().set_lod_bias(2.0));
    // 15 / 2 = 7.5: below 10 x 0.9, back to the finest level.
    assert_eq!(level(&levels, &stats_at(&mut engine, 15.0)), 0);
    assert_eq!(level(&levels, &stats_at(&mut engine, 50.0)), 2);
    assert!(engine.scene_mut().set_lod_bias(0.5));
    assert_eq!(level(&levels, &stats_at(&mut engine, 50.0)), 3);
}

#[test]
fn the_distance_is_measured_to_the_bounds_centre() {
    // A sphere 20 units behind its node's origin: with the camera 5 units
    // in front of the origin, the sphere is 25 away.
    let Some((mut engine, levels)) = engine() else {
        return;
    };
    let scene = engine.scene_mut();
    let mut behind = sphere(32);
    behind
        .transform(&Mat4::from_translation(Vec3::new(0.0, 0.0, -20.0)))
        .expect("transform");
    let behind = scene.add_mesh(behind).expect("mesh");
    scene.add_node(Node::new(behind, levels.material).with_lod(lod(&levels)));
    let stats = stats_at(&mut engine, 5.0);
    assert_eq!(stats.nodes_drawn, 1);
    assert_eq!(stats.triangles, levels.triangles[2]);
}

#[test]
fn nodes_without_levels_are_unaffected() {
    let Some((mut engine, levels)) = engine() else {
        return;
    };
    engine
        .scene_mut()
        .add_node(Node::new(levels.meshes[0], levels.material));
    for distance in [3.0, 30.0, 300.0] {
        let stats = stats_at(&mut engine, distance);
        assert_eq!(level(&levels, &stats), 0);
    }
}

#[test]
fn instanced_nodes_switch_together() {
    let Some((mut engine, levels)) = engine() else {
        return;
    };
    let instances = (0..4)
        .map(|i| {
            InstanceTransform::new(Mat4::from_translation(Vec3::new(i as f32 - 1.5, 0.0, 0.0)))
        })
        .collect();
    engine.scene_mut().add_node(
        Node::new(levels.meshes[0], levels.material)
            .with_instances(instances)
            .with_lod(lod(&levels)),
    );
    for (distance, expected) in [(5.0, 0), (12.0, 1), (25.0, 2)] {
        let stats = stats_at(&mut engine, distance);
        assert_eq!(stats.instances, 4);
        assert_eq!(
            stats.triangles,
            levels.triangles[expected] * 4,
            "at {distance}"
        );
    }
}

#[test]
fn new_nodes_and_returning_levels_start_afresh() {
    let Some((mut engine, levels)) = engine() else {
        return;
    };
    let node = Node::new(levels.meshes[0], levels.material).with_lod(lod(&levels));
    let first = engine.scene_mut().add_node(node.clone());
    assert_eq!(level(&levels, &stats_at(&mut engine, 12.0)), 1);
    // In the band, the same node keeps level 1...
    assert_eq!(level(&levels, &stats_at(&mut engine, 9.5)), 1);
    // ...while a new node in its slot takes the distance's level.
    engine.scene_mut().remove_node(first).expect("remove");
    let second = engine.scene_mut().add_node(node.clone());
    assert_eq!(second.index(), first.index());
    assert_eq!(level(&levels, &stats_at(&mut engine, 9.5)), 0);
    // Levels removed for a frame and given back also start afresh.
    assert_eq!(level(&levels, &stats_at(&mut engine, 12.0)), 1);
    let plain = Node {
        lod: None,
        ..node.clone()
    };
    engine.scene_mut().set_node(second, plain).expect("set");
    assert_eq!(level(&levels, &stats_at(&mut engine, 9.5)), 0);
    engine.scene_mut().set_node(second, node).expect("set");
    assert_eq!(level(&levels, &stats_at(&mut engine, 9.5)), 0);
}

#[test]
fn a_removed_level_mesh_skips_the_node() {
    let Some((mut engine, levels)) = engine() else {
        return;
    };
    engine
        .scene_mut()
        .add_node(Node::new(levels.meshes[0], levels.material).with_lod(lod(&levels)));
    engine
        .scene_mut()
        .remove_mesh(levels.meshes[1])
        .expect("remove");
    let stats = stats_at(&mut engine, 12.0);
    assert_eq!(stats.nodes_drawn, 0);
    assert_eq!(stats.nodes_skipped, 1);
    // The other levels still draw.
    assert_eq!(level(&levels, &stats_at(&mut engine, 3.0)), 0);
    assert_eq!(level(&levels, &stats_at(&mut engine, 25.0)), 2);
}

#[test]
fn frustum_culling_uses_the_levels_bounds() {
    // The node's own mesh is at the centre of the view; its level 1 mesh is
    // far to the left, outside it. The distance is measured to the own
    // mesh's bounds, so level 1 starts at 10 and is then culled.
    let Some((mut engine, levels)) = engine() else {
        return;
    };
    let scene = engine.scene_mut();
    let mut away = sphere(16);
    away.transform(&Mat4::from_translation(Vec3::new(-50.0, 0.0, 0.0)))
        .expect("transform");
    let away = scene.add_mesh(away).expect("mesh");
    let lod = Lod::new(vec![LodLevel::new(away, 10.0)]).expect("lod");
    scene.add_node(Node::new(levels.meshes[0], levels.material).with_lod(lod));
    let near = stats_at(&mut engine, 5.0);
    assert_eq!((near.nodes_drawn, near.nodes_culled), (1, 0));
    assert_eq!(near.triangles, levels.triangles[0]);
    let far = stats_at(&mut engine, 12.0);
    assert_eq!((far.nodes_drawn, far.nodes_culled), (0, 1));
    assert_eq!(far.triangles, 0);
}

/// Dark ground pixels seen from straight above: the shadow, beside its
/// caster, of a cube lit at 45 degrees.
fn shadow_pixels(engine: &mut Engine, height: f32) -> (usize, RenderStats) {
    engine
        .scene_mut()
        .set_camera(Camera::orthographic(8.0, 0.1, 100.0).looking_at(
            Vec3::new(0.0, 1.5 + height, 0.0),
            Vec3::new(0.0, 1.5, 0.0),
            Vec3::NEG_Z,
        ));
    let (stats, image) = frame(engine);
    (count(&image, |p| p[3] == 255 && p[0] < 30), stats)
}

#[test]
fn shadows_use_the_same_level() {
    let Some(mut engine) = engine_with(
        SIZE,
        SIZE,
        RenderSettings {
            sample_count: 1,
            shadow_map_size: 1024,
            ..RenderSettings::default()
        },
    ) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_directional(DirectionalLight::new(
        Vec3::new(1.0, -1.0, 0.0),
        Color::WHITE,
        1.0,
    ));
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.0));
    let lit = scene
        .add_material(Material::lit(Color::WHITE))
        .expect("material");
    let ground = scene
        .add_mesh(primitives::plane(Vec2::splat(8.0), 1))
        .expect("mesh");
    scene.add_node(Node::new(ground, lit).with_cast_shadows(false));
    let big = scene.add_mesh(primitives::cube(1.5)).expect("mesh");
    let small = scene.add_mesh(primitives::cube(0.5)).expect("mesh");
    let lod = Lod::new(vec![LodLevel::new(small, 8.0)])
        .expect("lod")
        .with_cull_distance(16.0)
        .expect("cull");
    scene.add_node(
        Node::new(big, lit)
            .with_transform(Mat4::from_translation(Vec3::new(0.0, 1.5, 0.0)))
            .with_lod(lod),
    );
    // Shadow beside the cube: about 2.25 x 1.5 units for the big cube, 1 x
    // 0.5 for the small one (64 pixels per 8 units: 8 per unit).
    let (big_shadow, near) = shadow_pixels(&mut engine, 4.0);
    assert_eq!((near.nodes_lod_reduced, near.shadow_casters), (0, 1));
    assert!((180..=260).contains(&big_shadow), "{big_shadow}");
    let (small_shadow, mid) = shadow_pixels(&mut engine, 10.0);
    assert_eq!((mid.nodes_lod_reduced, mid.shadow_casters), (1, 1));
    assert!((20..=50).contains(&small_shadow), "{small_shadow}");
    let (no_shadow, far) = shadow_pixels(&mut engine, 20.0);
    assert_eq!((far.nodes_lod_culled, far.shadow_casters), (1, 0));
    assert_eq!(no_shadow, 0);
}

/// Encodes, flushes, submits and reads back one frame of `scene` with `renderer`.
fn draw_with(
    context: &GpuContext,
    renderer: &mut Renderer,
    scene: &mut Scene,
    target: &OffscreenTarget,
) -> (RenderStats, ImageData) {
    let (device, queue) = (context.device(), context.queue());
    let mut uploads = UploadQueue::new();
    let frame = renderer
        .encode(
            device,
            scene,
            &target.frame_target(),
            &mut NoHooks,
            &mut uploads,
        )
        .expect("encode");
    uploads.flush(queue);
    queue.submit([frame.commands]);
    let image = target.read_pixels(device, queue).expect("pixels");
    let errors = renderer.take_errors();
    assert!(errors.is_empty(), "{errors:?}");
    (frame.stats, image)
}

/// A quad hidden from 5 units on (5% hysteresis), seen from `distance`.
fn culled_from_five(distance: f32) -> Scene {
    let mut scene = Scene::new();
    scene.set_clear_color(Color::BLACK);
    scene.set_camera(camera_at(distance));
    let mesh = scene.add_mesh(primitives::quad(Vec2::ONE)).expect("mesh");
    let material = scene
        .add_material(Material::unlit(Color::GREEN))
        .expect("material");
    let lod = Lod::new(vec![])
        .expect("lod")
        .with_cull_distance(5.0)
        .expect("cull");
    scene.add_node(Node::new(mesh, material).with_lod(lod));
    scene
}

#[test]
fn lod_history_does_not_cross_scenes() {
    let Some(context) = context() else { return };
    let device = context.device();
    let target = OffscreenTarget::new(device, SIZE, SIZE, wgpu::TextureFormat::Rgba8UnormSrgb)
        .expect("target");
    let settings = RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    };
    let mut reused = Renderer::new(device, settings);
    let (first, _) = draw_with(&context, &mut reused, &mut culled_from_five(6.0), &target);
    assert_eq!((first.nodes_lod_culled, first.nodes_drawn), (1, 0));
    // Another scene whose node sits in the same slot, inside the hysteresis
    // band of the first scene's culled node: a first selection draws it.
    let (stats, image) = draw_with(&context, &mut reused, &mut culled_from_five(4.9), &target);
    let mut fresh = Renderer::new(device, settings);
    let (expected, expected_image) =
        draw_with(&context, &mut fresh, &mut culled_from_five(4.9), &target);
    assert_eq!((expected.nodes_lod_culled, expected.nodes_drawn), (0, 1));
    assert_eq!((stats.nodes_lod_culled, stats.nodes_drawn), (0, 1));
    assert_eq!(image.pixels, expected_image.pixels);
}

/// A cube that casts directional and local shadows on a ground plane,
/// hidden from 8 units on, seen from `distance`.
fn shadowed_scene(distance: f32) -> Scene {
    let mut scene = Scene::new();
    scene.set_clear_color(Color::BLACK);
    scene.set_camera(Camera::default().looking_at(
        Vec3::new(0.0, 2.0, distance),
        Vec3::ZERO,
        Vec3::Y,
    ));
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.0));
    scene.set_directional(DirectionalLight::new(
        Vec3::new(1.0, -1.0, 0.0),
        Color::WHITE,
        1.0,
    ));
    scene.add_light(
        LocalLight::point(Vec3::new(-1.0, 1.5, 0.0), Color::WHITE, 6.0).with_shadows(true),
    );
    let lit = scene
        .add_material(Material::lit(Color::WHITE))
        .expect("material");
    let ground = scene
        .add_mesh(primitives::plane(Vec2::splat(8.0), 1))
        .expect("mesh");
    scene.add_node(
        Node::new(ground, lit)
            .with_transform(Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0)))
            .with_cast_shadows(false),
    );
    let cube = scene.add_mesh(primitives::cube(0.5)).expect("mesh");
    let lod = Lod::new(vec![])
        .expect("lod")
        .with_cull_distance(8.0)
        .expect("cull")
        .with_hysteresis(0.2);
    scene.add_node(Node::new(cube, lit).with_lod(lod));
    scene
}

#[test]
fn the_first_shadow_views_of_a_new_scene_match_a_fresh_renderer() {
    let Some(context) = context() else { return };
    let device = context.device();
    let target = OffscreenTarget::new(device, SIZE, SIZE, wgpu::TextureFormat::Rgba8UnormSrgb)
        .expect("target");
    let settings = RenderSettings {
        sample_count: 1,
        shadow_map_size: 512,
        local_shadow_map_size: 256,
        ..RenderSettings::default()
    };
    let mut reused = Renderer::new(device, settings);
    let (first, _) = draw_with(&context, &mut reused, &mut shadowed_scene(9.0), &target);
    assert_eq!(first.nodes_lod_culled, 1);
    assert_eq!((first.shadow_casters, first.local_shadow_casters), (0, 0));
    // Inside the first scene's hysteresis band (8 x 0.8 = 6.4 < 7.5 < 8).
    let (stats, image) = draw_with(&context, &mut reused, &mut shadowed_scene(7.5), &target);
    let mut fresh = Renderer::new(device, settings);
    let (expected, expected_image) =
        draw_with(&context, &mut fresh, &mut shadowed_scene(7.5), &target);
    assert_eq!(expected.nodes_lod_culled, 0);
    assert_eq!(expected.shadow_casters, 1);
    assert!(expected.local_shadow_casters >= 1);
    assert_eq!(
        (
            stats.nodes_lod_culled,
            stats.shadow_casters,
            stats.local_shadow_casters
        ),
        (
            expected.nodes_lod_culled,
            expected.shadow_casters,
            expected.local_shadow_casters
        )
    );
    assert_eq!(image.pixels, expected_image.pixels);
}

#[test]
fn changing_a_nodes_lod_policy_resets_its_history() {
    let Some((mut engine, levels)) = engine() else {
        return;
    };
    let node = Node::new(levels.meshes[0], levels.material).with_lod(lod(&levels));
    let handle = engine.scene_mut().add_node(node.clone());
    assert_eq!(level(&levels, &stats_at(&mut engine, 12.0)), 1);
    // A wider band (20%) for the same node: its previous level belongs to
    // the old levels, so 9.5 is a first selection and picks level 0 (the
    // old level and the new band would have kept level 1).
    let wider = node.clone().with_lod(lod(&levels).with_hysteresis(0.2));
    engine.scene_mut().set_node(handle, wider).expect("set");
    assert_eq!(level(&levels, &stats_at(&mut engine, 9.5)), 0);
    // Unchanged levels keep their history.
    assert_eq!(level(&levels, &stats_at(&mut engine, 12.0)), 1);
    assert_eq!(level(&levels, &stats_at(&mut engine, 9.5)), 1);
}
