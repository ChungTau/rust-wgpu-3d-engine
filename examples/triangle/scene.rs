//! The triangle scene: one vertex-coloured triangle, unlit.

use engine_core::glam::Vec3;
use engine_core::{Camera, Color, primitives};
use engine_render::{Material, Node, Scene};
use examples_common::{Example, ExampleError, ExampleInfo, Setup};

/// The triangle example (no state: the scene never changes).
pub struct Triangle;

impl Example for Triangle {
    fn info() -> ExampleInfo {
        ExampleInfo {
            controls: "Esc quits",
            ..ExampleInfo::new("triangle", "triangle — engine example")
        }
    }

    fn build(scene: &mut Scene, _setup: &Setup<'_>) -> Result<Self, ExampleError> {
        // Red, green and blue corners; the unlit material multiplies its
        // colour (white) with the vertex colours.
        let mesh = scene.add_mesh(primitives::triangle())?;
        let material = scene.add_material(Material::unlit(Color::WHITE).double_sided())?;
        scene.add_node(Node::new(mesh, material));
        scene.set_camera(
            Camera::perspective(45f32.to_radians(), 0.1, 10.0).looking_at(
                Vec3::new(0.0, 0.0, 1.6),
                Vec3::ZERO,
                Vec3::Y,
            ),
        );
        scene.set_clear_color(examples_common::style::background());
        Ok(Triangle)
    }
}
