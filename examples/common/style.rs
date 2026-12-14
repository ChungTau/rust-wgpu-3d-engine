//! The shared look of the examples: background, lights, a ground plane and
//! a few procedural textures. Everything is generated in code; the
//! examples ship no asset files.

use engine_core::glam::{Mat4, Vec2, Vec3};
use engine_core::{primitives, AmbientLight, Color, DirectionalLight, ImageData};
use engine_render::{Material, Node, NodeHandle, Scene, SceneError, TextureOptions};

/// The background (clear) colour: a dark slate blue.
pub fn background() -> Color {
    Color::from_srgb(0.13, 0.15, 0.20, 1.0)
}

/// A warm key light from the upper left-front and a cool sky-coloured
/// ambient term.
pub fn apply_lights(scene: &mut Scene) {
    scene.set_directional(DirectionalLight::new(
        Vec3::new(-0.45, -1.0, -0.6),
        Color::from_srgb(1.0, 0.95, 0.88, 1.0),
        2.0,
    ));
    scene.set_ambient(AmbientLight::new(
        Color::from_srgb(0.62, 0.70, 0.86, 1.0),
        0.38,
    ));
}

/// Background plus lights.
pub fn apply(scene: &mut Scene) {
    scene.set_clear_color(background());
    apply_lights(scene);
}

/// A soft two-tone checkerboard for floors (`size`² pixels, 8×8 cells).
pub fn floor_texture(size: u32) -> ImageData {
    let a = Color::from_srgb(0.44, 0.46, 0.50, 1.0);
    let b = Color::from_srgb(0.36, 0.38, 0.42, 1.0);
    // `size` comes from the examples themselves; 8 cells across.
    ImageData::checkerboard(size, size, (size / 8).max(1), a, b)
        .unwrap_or_else(|_| ImageData::solid(a, 1, 1).expect("1x1 image"))
}

/// Adds a lit, checkered ground plane of `extent`×`extent` world units
/// whose top surface is at height `y`.
pub fn add_ground(scene: &mut Scene, extent: f32, y: f32) -> Result<NodeHandle, SceneError> {
    let texture = scene.add_texture(floor_texture(256), TextureOptions::default())?;
    let mesh = scene.add_mesh(primitives::plane(Vec2::splat(extent), 1))?;
    let material = scene.add_material(Material::lit_textured(Color::WHITE, texture))?;
    Ok(scene
        .add_node(Node::new(mesh, material).with_transform(Mat4::from_translation(Vec3::Y * y))))
}

/// A small palette of saturated, well-lit colours (linear).
pub fn palette(i: usize) -> Color {
    const SRGB: [[f32; 3]; 6] = [
        [0.95, 0.45, 0.35], // coral
        [0.20, 0.72, 0.70], // teal
        [0.98, 0.76, 0.28], // gold
        [0.58, 0.45, 0.90], // violet
        [0.35, 0.62, 0.95], // sky
        [0.52, 0.82, 0.42], // leaf
    ];
    let [r, g, b] = SRGB[i % SRGB.len()];
    Color::from_srgb(r, g, b, 1.0)
}
