//! The textured-cube scene: a rotating, lit cube with a procedural,
//! mipmapped checkerboard texture.

use engine_core::glam::{Mat4, Vec3};
use engine_core::{primitives, Camera, Color, ImageData, OrbitController};
use engine_render::{Engine, Material, Node, NodeHandle, RenderMode, Scene, TextureOptions};
use examples_common::{style, Example, ExampleError, ExampleInfo, Setup};

/// Rotation speeds about Y and X in radians per second.
const SPIN: (f32, f32) = (0.7, 0.31);

/// The procedural texture: 512² pixels, 8×8 checker cells in two warm
/// tones with a thin darker grid line on every cell border.
pub fn checker_texture() -> Result<ImageData, ExampleError> {
    let size = 512;
    let cell = size / 8;
    let light = Color::from_srgb(0.98, 0.86, 0.62, 1.0);
    let dark = Color::from_srgb(0.86, 0.36, 0.22, 1.0);
    let line = Color::from_srgb(0.35, 0.12, 0.08, 1.0);
    Ok(ImageData::from_fn(size, size, |x, y| {
        let (cx, cy) = (x % cell, y % cell);
        if cx < 3 || cy < 3 {
            line
        } else if ((x / cell) + (y / cell)).is_multiple_of(2) {
            light
        } else {
            dark
        }
    })?)
}

/// Example state.
pub struct TexturedCube {
    /// The cube node.
    pub cube: NodeHandle,
    /// Mouse-driven camera.
    pub orbit: OrbitController,
}

impl TexturedCube {
    /// The cube transform at `time` seconds.
    pub fn transform_at(time: f32) -> Mat4 {
        Mat4::from_rotation_y(time * SPIN.0) * Mat4::from_rotation_x(time * SPIN.1)
    }
}

impl Example for TexturedCube {
    fn info() -> ExampleInfo {
        ExampleInfo {
            controls: "left-drag orbit, right/shift-drag pan, scroll zoom, Esc quits",
            mode: RenderMode::Continuous,
            screenshot_time: 1.1,
            ..ExampleInfo::new("textured-cube", "textured cube — engine example")
        }
    }

    fn build(scene: &mut Scene, _setup: &Setup<'_>) -> Result<Self, ExampleError> {
        style::apply(scene);
        // `TextureOptions::default()` generates the full mip chain on the
        // CPU and samples it trilinearly.
        let texture = scene.add_texture(checker_texture()?, TextureOptions::default())?;
        let mesh = scene.add_mesh(primitives::cube(1.4))?;
        let material = scene.add_material(Material::lit_textured(Color::WHITE, texture))?;
        let cube =
            scene.add_node(Node::new(mesh, material).with_transform(Self::transform_at(0.0)));
        scene.set_camera(Camera::perspective(40f32.to_radians(), 0.1, 100.0));
        let mut orbit = OrbitController::new(Vec3::ZERO, 4.0);
        orbit.pitch = 0.42;
        orbit.yaw = 0.55;
        orbit.min_distance = 1.5;
        orbit.max_distance = 30.0;
        Ok(Self { cube, orbit })
    }

    fn orbit(&mut self) -> Option<&mut OrbitController> {
        Some(&mut self.orbit)
    }

    fn update(&mut self, engine: &mut Engine, time: f32) {
        // Continuous mode: the transform changes every frame.
        let _ = engine
            .scene_mut()
            .set_node_transform(self.cube, Self::transform_at(time));
    }
}
