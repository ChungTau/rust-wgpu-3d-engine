//! GPU tests of frustum culling: culled frames are pixel-identical to unculled ones, only nodes
//! entirely outside the view are culled, the exceptions (custom shaders, `Node::cull`, instances,
//! dynamic meshes) are always drawn, and blended nodes sort by the centre of their bounds.

mod common;

use common::*;
use engine_render::prelude::*;
use engine_render::shader::SHADER_PRELUDE;
use engine_render::{InstanceTransform, MeshUsage, RenderSettings, RenderStats};

const SIZE: u32 = 64;

/// A custom shader that places the mesh exactly as the built-in ones do.
const CUSTOM_WGSL: &str = r#"
@vertex
fn vs_main(@location(0) position: vec3<f32>, instance: InstanceInput) -> @builtin(position) vec4<f32> {
    return frame.view_proj * instance_model(instance) * vec4<f32>(position, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return encode_output(vec4<f32>(0.0, 1.0, 0.0, 1.0));
}
"#;

fn culling_engine(frustum_culling: bool) -> Option<Engine> {
    engine_with(
        SIZE,
        SIZE,
        RenderSettings {
            frustum_culling,
            ..RenderSettings::default()
        },
    )
}

/// At (0, 0, 10) looking down −Z, 60° vertical field of view, far 50.
fn camera() -> Camera {
    Camera::perspective(60f32.to_radians(), 0.1, 50.0).looking_at(
        Vec3::new(0.0, 0.0, 10.0),
        Vec3::ZERO,
        Vec3::Y,
    )
}

fn at(x: f32, y: f32, z: f32) -> Mat4 {
    Mat4::from_translation(Vec3::new(x, y, z))
}

fn render(engine: &mut Engine) -> (RenderStats, Vec<u8>) {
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
    assert!(engine.take_errors().is_empty());
    (stats, image.pixels)
}

/// A grid of cubes around and behind the camera: some in view, some straddling the edges of the
/// view, some entirely outside it.
fn grid(engine: &mut Engine) -> usize {
    let scene = engine.scene_mut();
    scene.set_camera(camera());
    let mesh = scene.add_mesh(primitives::cube(1.0)).expect("mesh");
    let materials = [
        Material::lit(Color::rgb(0.9, 0.3, 0.2)),
        Material::unlit(Color::rgb(0.2, 0.6, 0.9)),
        Material::lit(Color::new(0.3, 0.9, 0.3, 0.5)),
    ]
    .map(|m| scene.add_material(m).expect("material"));
    let mut count = 0;
    for x in -12_i32..=12 {
        for z in -12..=12 {
            let transform = at(x as f32 * 2.0, (x + z) as f32 * 0.3, z as f32 * 2.0)
                * Mat4::from_rotation_y((x * z) as f32 * 0.2);
            let material = materials[(x + z).rem_euclid(3_i32) as usize];
            scene.add_node(Node::new(mesh, material).with_transform(transform));
            count += 1;
        }
    }
    count
}

#[test]
fn culled_frames_match_unculled_ones() {
    let (Some(mut culled), Some(mut drawn)) = (culling_engine(true), culling_engine(false)) else {
        return;
    };
    let nodes = grid(&mut culled);
    grid(&mut drawn);
    let (culled_stats, culled_pixels) = render(&mut culled);
    let (drawn_stats, drawn_pixels) = render(&mut drawn);
    assert_eq!(drawn_stats.nodes_culled, 0);
    assert_eq!(drawn_stats.nodes_drawn as usize, nodes);
    assert!(culled_stats.nodes_culled > 0, "{culled_stats:?}");
    assert!(culled_stats.nodes_drawn > 0, "{culled_stats:?}");
    assert_eq!(
        (culled_stats.nodes_culled + culled_stats.nodes_drawn) as usize,
        nodes
    );
    assert!(culled_stats.triangles < drawn_stats.triangles);
    assert!(
        culled_pixels == drawn_pixels,
        "culling changed the image ({} of {} nodes culled)",
        culled_stats.nodes_culled,
        nodes
    );
    println!(
        "culled {} of {nodes} nodes; triangles {} -> {}",
        culled_stats.nodes_culled, drawn_stats.triangles, culled_stats.triangles
    );
}

#[test]
fn only_nodes_entirely_outside_the_view_are_culled() {
    let Some(mut engine) = culling_engine(true) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(camera());
    let mesh = scene.add_mesh(primitives::cube(1.0)).expect("mesh");
    let material = scene
        .add_material(Material::lit(Color::WHITE))
        .expect("material");
    // In view; straddling the right edge (half-width at z = 0 is about 5.77); behind the
    // camera; beyond the far plane; far to the side.
    for transform in [
        at(0.0, 0.0, 0.0),
        at(6.0, 0.0, 0.0),
        at(0.0, 0.0, 12.0),
        at(0.0, 0.0, -45.0),
        at(30.0, 0.0, 0.0),
    ] {
        scene.add_node(Node::new(mesh, material).with_transform(transform));
    }
    let (stats, _) = render(&mut engine);
    assert_eq!((stats.nodes_drawn, stats.nodes_culled), (2, 3), "{stats:?}");
}

#[test]
fn exceptions_are_always_drawn() {
    let Some(mut engine) = culling_engine(true) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(camera());
    let cube = primitives::cube(1.0);
    let mesh = scene.add_mesh(cube.clone()).expect("mesh");
    let dynamic = scene
        .add_mesh_with(cube, MeshUsage::Dynamic)
        .expect("dynamic mesh");
    let lit = scene
        .add_material(Material::lit(Color::WHITE))
        .expect("material");
    let shader = scene
        .add_shader("custom", &format!("{SHADER_PRELUDE}\n{CUSTOM_WGSL}"))
        .expect("shader");
    let custom = scene
        .add_material(Material::custom(shader))
        .expect("material");
    let outside = at(30.0, 0.0, 0.0);
    // Culled: a built-in shader on a static mesh.
    scene.add_node(Node::new(mesh, lit).with_transform(outside));
    // Drawn: a custom shader, `cull` off, instanced, a dynamic mesh.
    scene.add_node(Node::new(mesh, custom).with_transform(outside));
    scene.add_node(
        Node::new(mesh, lit)
            .with_transform(outside)
            .with_cull(false),
    );
    scene.add_node(Node::new(mesh, lit).with_instances(vec![InstanceTransform::new(outside); 2]));
    scene.add_node(Node::new(dynamic, lit).with_transform(outside));
    let (stats, _) = render(&mut engine);
    assert_eq!((stats.nodes_drawn, stats.nodes_culled), (4, 1), "{stats:?}");

    // With culling off, nothing is culled.
    let mut settings = engine.renderer().settings();
    settings.frustum_culling = false;
    engine.renderer_mut().set_settings(settings);
    let (stats, _) = render(&mut engine);
    assert_eq!((stats.nodes_drawn, stats.nodes_culled), (5, 0), "{stats:?}");
}

#[test]
fn blended_nodes_sort_by_the_centre_of_their_bounds() {
    let Some(mut engine) = culling_engine(true) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(camera());
    // A red quad whose geometry lies 6 units behind its origin, and a blue quad 3 units behind
    // the origin. By origin the red one is nearer and would be drawn last; by the centre of its
    // bounds it is farther and is drawn first, so blue ends up on top.
    let mut far_geometry = primitives::quad(Vec2::splat(20.0));
    far_geometry
        .transform(&at(0.0, 0.0, -6.0))
        .expect("transform");
    let far = scene.add_mesh(far_geometry).expect("mesh");
    let near = scene
        .add_mesh(primitives::quad(Vec2::splat(20.0)))
        .expect("mesh");
    let red = scene
        .add_material(Material::unlit(Color::new(1.0, 0.0, 0.0, 0.5)))
        .expect("material");
    let blue = scene
        .add_material(Material::unlit(Color::new(0.0, 0.0, 1.0, 0.5)))
        .expect("material");
    scene.add_node(Node::new(far, red));
    scene.add_node(Node::new(near, blue).with_transform(at(0.0, 0.0, -3.0)));
    let (stats, pixels) = render(&mut engine);
    assert_eq!(stats.nodes_drawn, 2);
    let centre = ((SIZE / 2 * SIZE + SIZE / 2) * 4) as usize;
    let [r, _, b, _] = [
        pixels[centre],
        pixels[centre + 1],
        pixels[centre + 2],
        pixels[centre + 3],
    ];
    assert!(
        b > r,
        "blue must be drawn over red: {:?}",
        &pixels[centre..centre + 4]
    );
}
