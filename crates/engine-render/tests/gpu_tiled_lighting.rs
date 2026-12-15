//! GPU tests of tiled lighting: with up to 16 lights every frame matches the forward loop pixel
//! for pixel (Lambert and PBR, point, spot, unbounded and shadowed lights, blended surfaces in
//! front of the prepass depth, perspective and orthographic, with and without MSAA, resizes and
//! device recovery); more lights are shaded, each where it reaches; and the tiles list only the
//! lights that reach them.

mod common;

use std::f32::consts::FRAC_PI_2;

use common::*;
use engine_render::prelude::*;
use engine_render::shader::SHADER_PRELUDE;
use engine_render::{
    BlendMode, OffscreenTarget, PbrMaterial, RenderSettings, RenderState, RenderStats,
};

const SIZE: (u32, u32) = (72, 56);

fn settings(sample_count: u32, tiled_lighting: bool) -> RenderSettings {
    RenderSettings {
        sample_count,
        tiled_lighting,
        local_shadow_map_size: 256,
        ..RenderSettings::default()
    }
}

/// An engine with tiled lighting and one without, showing the same scene.
struct Pair {
    tiled: Engine,
    reference: Engine,
    size: (u32, u32),
}

impl Pair {
    fn new(samples: u32, size: (u32, u32)) -> Option<Self> {
        Some(Self {
            tiled: engine_with(size.0, size.1, settings(samples, true))?,
            reference: engine_with(size.0, size.1, settings(samples, false))?,
            size,
        })
    }

    fn edit<R>(&mut self, mut edit: impl FnMut(&mut Scene) -> R) -> R {
        edit(self.reference.scene_mut());
        edit(self.tiled.scene_mut())
    }

    /// Renders both, asserts the pixels match and returns the tiled
    /// frame's stats.
    fn frame(&mut self, what: &str) -> RenderStats {
        let (_, expected) = frame(&mut self.reference, self.size, FORMAT);
        let (stats, image) = frame(&mut self.tiled, self.size, FORMAT);
        assert_same(&image, &expected, what);
        stats
    }
}

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

fn frame(
    engine: &mut Engine,
    size: (u32, u32),
    format: wgpu::TextureFormat,
) -> (RenderStats, ImageData) {
    let target = OffscreenTarget::new(engine.device(), size.0, size.1, format).expect("target");
    let stats = engine.render_to(&target).expect("render");
    let image = target
        .read_pixels(engine.device(), engine.queue())
        .expect("pixels");
    let errors = engine.take_errors();
    assert!(errors.is_empty(), "{errors:?}");
    (stats, image)
}

fn assert_same(actual: &ImageData, expected: &ImageData, what: &str) {
    assert_eq!(
        (actual.width, actual.height),
        (expected.width, expected.height)
    );
    let differing = actual
        .pixels
        .chunks_exact(4)
        .zip(expected.pixels.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    if differing > 0 {
        save_png(&format!("tiled-{what}-tiled"), actual);
        save_png(&format!("tiled-{what}-expected"), expected);
    }
    assert_eq!(differing, 0, "{what}: {differing} pixels differ");
}

fn node(scene: &mut Scene, mesh: MeshData, material: Material, transform: Mat4) -> NodeHandle {
    let mesh = scene.add_mesh(mesh).expect("mesh");
    let material = scene.add_material(material).expect("material");
    scene.add_node(Node::new(mesh, material).with_transform(transform))
}

/// A room of Lambert and PBR surfaces lit by twelve local lights of every
/// kind, with a blended pane in front lit by a light that reaches nothing
/// else. The pane is in front of every prepass depth of its tiles, so its
/// fragments need the tiles' lights at any depth.
fn room(scene: &mut Scene, camera: Camera) {
    scene.set_camera(camera);
    scene.set_ambient(engine_core::AmbientLight::new(Color::WHITE, 0.05));
    // Back wall and floor.
    node(
        scene,
        primitives::plane(Vec2::new(20.0, 12.0), 1),
        Material::lit(Color::rgb(0.8, 0.8, 0.8)),
        Mat4::from_translation(Vec3::new(0.0, 0.0, -2.0)) * Mat4::from_rotation_x(FRAC_PI_2),
    );
    node(
        scene,
        primitives::plane(Vec2::new(20.0, 12.0), 1),
        PbrMaterial {
            roughness: 0.4,
            ..PbrMaterial::new(Color::rgb(0.7, 0.6, 0.5))
        }
        .into_material(),
        Mat4::from_translation(Vec3::new(0.0, -2.0, 2.0)),
    );
    for (i, x) in [-2.5f32, 0.0, 2.5].into_iter().enumerate() {
        node(
            scene,
            primitives::uv_sphere(0.8, 24, 12),
            PbrMaterial {
                metallic: i as f32 * 0.5,
                roughness: 0.3 + i as f32 * 0.2,
                ..PbrMaterial::new(Color::rgb(0.9, 0.9, 0.9))
            }
            .into_material(),
            Mat4::from_translation(Vec3::new(x, -1.2, 0.0)),
        );
    }
    // The blended pane, well in front of the wall.
    node(
        scene,
        primitives::plane(Vec2::new(2.0, 1.5), 1),
        Material::lit(Color::new(0.9, 0.9, 1.0, 0.5)).with_render_state(RenderState {
            blend: BlendMode::AlphaBlend,
            cull: CullMode::None,
            ..RenderState::default()
        }),
        Mat4::from_translation(Vec3::new(2.0, 1.5, 4.0)) * Mat4::from_rotation_x(FRAC_PI_2),
    );
    let warm = Color::rgb(1.0, 0.8, 0.6);
    let lights = [
        LocalLight::point(Vec3::new(-4.0, 1.0, -1.0), warm, 3.0).with_range(3.0),
        LocalLight::point(Vec3::new(4.0, -1.0, 1.0), Color::rgb(0.5, 0.7, 1.0), 4.0)
            .with_range(4.0),
        LocalLight::point(Vec3::new(0.0, -1.5, 1.2), Color::WHITE, 2.0).with_range(2.5),
        LocalLight::point(Vec3::new(-1.5, 2.5, -1.5), Color::GREEN, 2.0).with_range(2.0),
        // Unbounded.
        LocalLight::point(Vec3::new(0.0, 4.0, 6.0), Color::WHITE, 6.0),
        LocalLight::spot(
            Vec3::new(-2.5, 2.0, 1.5),
            Vec3::new(0.0, -1.0, -0.3),
            Color::rgb(1.0, 0.3, 0.3),
            8.0,
            0.3,
            0.5,
        )
        .with_range(6.0)
        .with_shadows(true),
        LocalLight::spot(
            Vec3::new(3.0, 3.0, 3.0),
            Vec3::new(-0.3, -1.0, -0.6),
            Color::rgb(0.3, 1.0, 0.6),
            6.0,
            0.2,
            0.6,
        )
        .with_range(8.0),
        LocalLight::point(Vec3::new(1.0, 0.5, 0.5), Color::rgb(1.0, 1.0, 0.4), 2.0)
            .with_range(2.0)
            .with_shadows(true),
        // Lights only the pane (it is 1.5 in front of it, the wall 7.5).
        LocalLight::point(Vec3::new(2.0, 1.5, 5.0), Color::rgb(1.0, 0.2, 1.0), 3.0).with_range(1.5),
        LocalLight::point(Vec3::new(-6.0, -1.8, 3.0), Color::rgb(0.2, 0.2, 1.0), 2.0)
            .with_range(1.5),
        LocalLight::point(Vec3::new(5.5, 3.0, -1.8), Color::rgb(1.0, 0.5, 0.0), 2.0)
            .with_range(1.0),
        // Beside the view: lights nothing in it.
        LocalLight::point(Vec3::new(30.0, 0.0, 0.0), Color::RED, 50.0).with_range(3.0),
    ];
    for light in lights {
        scene.add_light(light);
    }
}

fn perspective() -> Camera {
    Camera::default().looking_at(Vec3::new(0.0, 0.5, 9.0), Vec3::new(0.0, 0.0, 0.0), Vec3::Y)
}

#[test]
fn tiled_lighting_matches_the_forward_loop() {
    for samples in [1, 4] {
        for (name, camera) in [
            ("perspective", perspective()),
            (
                "orthographic",
                Camera::orthographic(9.0, 0.1, 50.0).looking_at(
                    Vec3::new(1.0, 2.0, 12.0),
                    Vec3::ZERO,
                    Vec3::Y,
                ),
            ),
        ] {
            let Some(mut pair) = Pair::new(samples, SIZE) else {
                return;
            };
            pair.edit(|scene| room(scene, camera));
            let what = format!("room-{name}-{samples}x");
            let stats = pair.frame(&what);
            assert_eq!(stats.light_tiles, 5 * 4, "{what}");
            // The light beside the view is culled on the CPU.
            assert_eq!(stats.local_lights, 11, "{what}");
            assert_eq!(stats.local_shadow_layers, 7, "{what}");
            pair.frame(&format!("{what} again"));
        }
    }
}

#[test]
fn tiled_lighting_follows_resizes_settings_and_device_recovery() {
    let Some(mut pair) = Pair::new(4, SIZE) else {
        return;
    };
    pair.edit(|scene| room(scene, perspective()));
    pair.frame("start");
    // Odd sizes leave partial tiles at the right and bottom. A light moves
    // in the same frame, so tiles of the previous size would be stale.
    let moved: Vec<_> = pair.tiled.scene().lights().map(|(h, _)| h).collect();
    pair.edit(|scene| {
        let light = LocalLight::point(Vec3::new(-3.0, -1.0, 1.0), Color::rgb(0.2, 1.0, 1.0), 3.0)
            .with_range(2.0);
        scene.set_light(moved[2], light).expect("light");
    });
    pair.size = (67, 45);
    let stats = pair.frame("resized");
    assert_eq!(stats.light_tiles, 5 * 3);
    pair.tiled.renderer_mut().invalidate_device();
    pair.frame("recovered");
    // Lights moved and removed.
    let lights: Vec<_> = pair
        .tiled
        .scene()
        .lights()
        .map(|(handle, _)| handle)
        .collect();
    pair.edit(|scene| {
        let light = LocalLight::point(Vec3::new(-1.0, 1.0, 3.0), Color::WHITE, 3.0).with_range(2.0);
        scene.set_light(lights[0], light).expect("light");
        scene.remove_light(lights[4]).expect("remove");
    });
    pair.frame("lights changed");
    // Without lights the culling pass is skipped and the tiles keep the
    // previous frame's bits, which no shader reads; they are culled again
    // as soon as a light returns.
    let lights: Vec<_> = pair
        .tiled
        .scene()
        .lights()
        .map(|(handle, _)| handle)
        .collect();
    pair.edit(|scene| {
        for &light in &lights {
            scene.remove_light(light).expect("remove");
        }
    });
    let stats = pair.frame("no lights");
    assert_eq!((stats.light_tiles, stats.local_lights), (5 * 3, 0));
    pair.edit(|scene| {
        scene.add_light(
            LocalLight::point(Vec3::new(1.0, -1.0, 2.0), Color::rgb(1.0, 0.5, 0.2), 4.0)
                .with_range(3.0),
        );
    });
    let stats = pair.frame("a light again");
    assert_eq!((stats.light_tiles, stats.local_lights), (5 * 3, 1));
    // Off, and without a depth buffer, nothing is tiled.
    let mut settings = pair.tiled.renderer().settings();
    settings.tiled_lighting = false;
    pair.tiled.renderer_mut().set_settings(settings);
    assert_eq!(pair.frame("off").light_tiles, 0);
    let flat = RenderSettings {
        sample_count: 1,
        depth_format: None,
        tiled_lighting: true,
        ..RenderSettings::default()
    };
    let Some(mut engine) = engine_with(SIZE.0, SIZE.1, flat) else {
        return;
    };
    room(engine.scene_mut(), perspective());
    let (stats, _) = frame(&mut engine, SIZE, FORMAT);
    assert_eq!((stats.light_tiles, stats.local_lights), (0, 11));
}

/// 48 small lights over a floor seen from above, in three groups of 16
/// that each light one strip of the floor.
fn strips(scene: &mut Scene, groups: &[usize]) {
    scene.set_camera(Camera::orthographic(12.0, 0.1, 50.0).looking_at(
        Vec3::new(0.0, 20.0, 0.0),
        Vec3::ZERO,
        Vec3::NEG_Z,
    ));
    scene.set_ambient(engine_core::AmbientLight::new(Color::WHITE, 0.05));
    node(
        scene,
        primitives::plane(Vec2::new(40.0, 14.0), 1),
        Material::lit(Color::WHITE),
        Mat4::IDENTITY,
    );
    for &group in groups {
        let centre = -10.0 + 10.0 * group as f32;
        for i in 0..16 {
            let x = centre + (i % 4) as f32 * 2.0 - 3.0;
            let z = (i / 4) as f32 * 2.0 - 3.0;
            let hue = [
                Color::rgb(1.0, 0.4, 0.2),
                Color::rgb(0.3, 1.0, 0.4),
                Color::rgb(0.4, 0.5, 1.0),
            ][(i + group) % 3];
            scene.add_light(
                LocalLight::point(Vec3::new(x, 0.5, z), hue, 1.0 + i as f32 * 0.1).with_range(1.2),
            );
        }
    }
}

#[test]
fn more_than_sixteen_lights_are_shaded_where_they_reach() {
    let size = (96, 32);
    for samples in [1, 4] {
        let Some(mut tiled) = engine_with(size.0, size.1, settings(samples, true)) else {
            return;
        };
        strips(tiled.scene_mut(), &[0, 1, 2]);
        let (stats, image) = frame(&mut tiled, size, FORMAT);
        assert_eq!((stats.local_lights, stats.local_lights_dropped), (48, 0));
        // Each strip as the forward loop shades it with its own 16 lights.
        let mut references = Vec::new();
        for groups in [&[][..], &[0], &[1], &[2]] {
            let mut engine = engine_with(size.0, size.1, settings(samples, false)).expect("engine");
            strips(engine.scene_mut(), groups);
            references.push(frame(&mut engine, size, FORMAT).1);
        }
        let mut expected = references[0].clone();
        let mut lit = [0; 3];
        for (p, pixel) in expected.pixels.chunks_exact_mut(4).enumerate() {
            let dark = &references[0].pixels[p * 4..p * 4 + 4];
            let strips: Vec<usize> = (0..3)
                .filter(|&k| &references[k + 1].pixels[p * 4..p * 4 + 4] != dark)
                .collect();
            assert!(strips.len() <= 1, "the strips overlap at pixel {p}");
            if let Some(&k) = strips.first() {
                pixel.copy_from_slice(&references[k + 1].pixels[p * 4..p * 4 + 4]);
                lit[k] += 1;
            }
        }
        assert!(lit.iter().all(|&n| n > 100), "{lit:?}");
        assert_same(&image, &expected, &format!("strips-{samples}x"));
    }
}

/// Draws over the whole target, without depth test, the number of lights
/// its tile lists between the tile's depths (red), at any depth (green),
/// and the number of tiled lights (blue), one unit per light. With the
/// tile's depth range when `range` is set: nearest (red) and farthest
/// (green) depth.
const PROBE_WGSL: &str = r#"
struct Probe {
    range: u32,
};

@group(1) @binding(0) var<uniform> probe: Probe;

@vertex
fn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(position.xy, 0.5, 1.0);
}

@fragment
fn fs_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    let tiles = textureDimensions(light_tiles) / vec2<u32>(5u, 1u);
    let tile = min(vec2<u32>(p.xy) / LIGHT_TILE_SIZE, tiles - vec2<u32>(1u));
    let at = vec2<u32>(tile.x * 5u, tile.y);
    if probe.range != 0u {
        let range = textureLoad(light_tiles, at + vec2<u32>(4u, 0u), 0);
        return vec4<f32>(bitcast<f32>(range.x), bitcast<f32>(range.y), 0.0, 1.0);
    }
    var counts = vec2<u32>(0u);
    for (var t = 0u; t < 4u; t++) {
        let texel = countOneBits(textureLoad(light_tiles, at + vec2<u32>(t, 0u), 0));
        let n = texel.x + texel.y + texel.z + texel.w;
        if t < 2u {
            counts.x += n;
        } else {
            counts.y += n;
        }
    }
    return vec4<f32>(
        f32(counts.x) / 255.0,
        f32(counts.y) / 255.0,
        f32(frame.local_light_count.y) / 255.0,
        1.0,
    );
}
"#;

fn probe(scene: &mut Scene, range: bool) {
    let shader = scene
        .add_shader("probe", &format!("{SHADER_PRELUDE}{PROBE_WGSL}"))
        .expect("shader");
    let mut params = [0u8; 16];
    params[0] = u8::from(range);
    let material = scene
        .add_material(
            Material::custom(shader)
                .with_params(params.to_vec())
                .with_render_state(RenderState {
                    depth_test: false,
                    depth_write: false,
                    cull: CullMode::None,
                    ..RenderState::default()
                }),
        )
        .expect("material");
    let mesh = scene
        .add_mesh(
            MeshBuilder::new()
                .positions(&[[-1.0, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]])
                .indices_u16(&[0, 1, 2])
                .build()
                .expect("mesh"),
        )
        .expect("mesh");
    let mut node = Node::new(mesh, material);
    node.cull = false;
    scene.add_node(node);
}

#[test]
fn tiles_list_only_the_lights_that_reach_them() {
    let size = (128, 96);
    for samples in [1, 4] {
        let Some(mut engine) = engine_with(size.0, size.1, settings(samples, true)) else {
            return;
        };
        let camera = Camera::default().looking_at(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, Vec3::Y);
        let scene = engine.scene_mut();
        scene.set_camera(camera);
        // A wall filling the view at z = 0.
        node(
            scene,
            primitives::plane(Vec2::splat(40.0), 1),
            Material::lit(Color::WHITE),
            Mat4::from_rotation_x(FRAC_PI_2),
        );
        // On the wall at the left; in front of the wall at the right
        // (reaching only to z = 4); behind the wall at the top (reaching
        // only to z = -2); unbounded.
        let on_wall = Vec3::new(-2.5, 0.0, 0.3);
        let in_front = Vec3::new(2.5, 0.0, 5.0);
        let behind = Vec3::new(0.0, 2.5, -3.0);
        scene.add_light(LocalLight::point(on_wall, Color::WHITE, 1.0).with_range(0.8));
        scene.add_light(LocalLight::point(in_front, Color::WHITE, 1.0).with_range(1.0));
        scene.add_light(LocalLight::point(behind, Color::WHITE, 1.0).with_range(1.0));
        scene.add_light(LocalLight::point(
            Vec3::new(0.0, 3.0, 4.0),
            Color::WHITE,
            1.0,
        ));
        probe(scene, false);
        let (stats, image) = frame(&mut engine, size, wgpu::TextureFormat::Rgba8Unorm);
        assert_eq!(stats.light_tiles, 8 * 6);
        let counts = |x: u32, y: u32| {
            let p = px(&image, x, y);
            (p[0], p[1], p[2])
        };
        let tile_of = |at: Vec3| {
            let (x, y) = project(&camera, at, size.0, size.1);
            (x / 16 * 16 + 8, y / 16 * 16 + 8)
        };
        let (x, y) = tile_of(on_wall);
        assert_eq!(
            counts(x, y),
            (2, 2, 4),
            "{samples}x: the tile under the light on the wall"
        );
        let (x, y) = tile_of(in_front);
        assert_eq!(
            counts(x, y),
            (1, 2, 4),
            "{samples}x: the tile in front of the light"
        );
        let (x, y) = tile_of(behind);
        assert_eq!(
            counts(x, y),
            (1, 2, 4),
            "{samples}x: the tile behind the light"
        );
        assert_eq!(counts(8, 8), (1, 1, 4), "{samples}x: a corner tile");
        // Most tiles list only the unbounded light.
        let only = count(&image, |p| p[0] == 1 && p[1] == 1);
        assert!(only >= 128 * 96 / 2, "{samples}x: {only}");
        assert_eq!(count(&image, |p| p[0] > p[1]), 0, "{samples}x");
    }
}

#[test]
fn tiles_hold_their_nearest_and_farthest_prepass_depth() {
    let size = (64, 32);
    let Some(mut engine) = engine_with(size.0, size.1, settings(4, true)) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(Camera::orthographic(8.0, 1.0, 11.0).looking_at(
        Vec3::new(0.0, 0.0, 10.0),
        Vec3::ZERO,
        Vec3::Y,
    ));
    scene.add_light(LocalLight::point(Vec3::ZERO, Color::WHITE, 1.0));
    // The left half: a wall at depth 0.5 (z = 4). The right half: nothing
    // but a quad at depth 0.2 (z = 7) in the bottom-right corner of its
    // top-left pixel, which covers only the last of the four samples
    // (0.625, 0.875) of the standard pattern.
    node(
        scene,
        primitives::plane(Vec2::new(8.0, 8.0), 1),
        Material::lit(Color::WHITE),
        Mat4::from_translation(Vec3::new(-4.0, 0.0, 4.0)) * Mat4::from_rotation_x(FRAC_PI_2),
    );
    // One pixel is 0.25 units, pixel (32, 0) spans x 0..0.25, y 3.75..4:
    // the quad covers 0.56..1 of it across and 0.81..0.99 down.
    node(
        scene,
        primitives::plane(Vec2::new(0.11, 0.045), 1),
        Material::lit(Color::WHITE),
        Mat4::from_translation(Vec3::new(0.195, 3.775, 7.0)) * Mat4::from_rotation_x(FRAC_PI_2),
    );
    probe(scene, true);
    let (_, image) = frame(&mut engine, size, wgpu::TextureFormat::Rgba8Unorm);
    let depth = |x: u32, y: u32| {
        let p = px(&image, x, y);
        (p[0], p[1])
    };
    // Depths 0.5 and 0.2 are 127.5 and 51 in unorm.
    assert!(
        matches!(depth(8, 8), (127 | 128, 127 | 128)),
        "{:?}",
        depth(8, 8)
    );
    assert_eq!(
        depth(40, 8),
        (51, 255),
        "a sample at depth 0.2, the rest cleared"
    );
    assert_eq!(depth(40, 24), (255, 255), "only the cleared depth");
}
