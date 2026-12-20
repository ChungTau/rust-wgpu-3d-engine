//! The offscreen-rendering scene: a sphere ringed by a spiral of tinted,
//! instanced cubes on a ground plane.

use engine_core::glam::{Mat4, Quat, Vec3};
use engine_core::{Camera, Color, primitives};
use engine_render::{InstanceTransform, Material, Node, Scene, SceneError};
use examples_common::style;

/// Number of cube instances in the spiral.
pub const CUBES: usize = 36;

/// Builds the scene (no window, no device needed).
pub fn build_scene(scene: &mut Scene) -> Result<(), SceneError> {
    style::apply(scene);
    style::add_ground(scene, 12.0, 0.0)?;

    let sphere = scene.add_mesh(primitives::uv_sphere(0.9, 64, 32))?;
    let sphere_material =
        scene.add_material(Material::lit(Color::from_srgb(0.80, 0.81, 0.85, 1.0)))?;
    scene.add_node(
        Node::new(sphere, sphere_material).with_transform(Mat4::from_translation(Vec3::Y * 0.9)),
    );

    // One instanced node: a single draw call for all cubes, each with its
    // own transform and tint.
    let cube = scene.add_mesh(primitives::cube(0.32))?;
    let cube_material = scene.add_material(Material::lit(Color::WHITE))?;
    let instances = (0..CUBES)
        .map(|i| {
            let t = i as f32 / CUBES as f32;
            let angle = t * std::f32::consts::TAU * 1.5;
            let radius = 1.5 + 1.3 * t;
            let position = Vec3::new(angle.cos() * radius, 0.16 + 1.6 * t, angle.sin() * radius);
            let transform = Mat4::from_rotation_translation(
                Quat::from_rotation_y(-angle) * Quat::from_rotation_z(0.4 * t),
                position,
            );
            let tint = style::palette(0).lerp(style::palette(4), t);
            InstanceTransform::new(transform).with_tint(tint)
        })
        .collect();
    scene.add_node(Node::new(cube, cube_material).with_instances(instances));

    scene.set_camera(
        Camera::perspective(40f32.to_radians(), 0.1, 100.0).looking_at(
            Vec3::new(5.2, 4.2, 6.4),
            Vec3::new(0.0, 0.9, 0.0),
            Vec3::Y,
        ),
    );
    Ok(())
}
