//! GPU tests of tiled lighting and the light grid: with up to 16 lights every frame matches the
//! frame without tiled lighting pixel for pixel (Lambert and PBR, point, spot, unbounded and
//! shadowed lights, blended surfaces, perspective and orthographic, with and without MSAA and a
//! depth buffer, resizes and device recovery); more lights are shaded, each where it reaches; and
//! the light grid lists every light that reaches a point, and few others.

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
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected.pixels.as_chunks::<4>().0.iter())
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
            assert_eq!(stats.light_tiles, 64 * 64, "{what}: the light grid is used");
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
    pair.frame("resized");
    pair.tiled.renderer_mut().invalidate_device();
    pair.frame("recovered");
    pair.tiled.renderer_mut().trim();
    let before = pair.tiled.renderer().scratch_growth_events();
    pair.frame("rebuilt after trim");
    let rebuilt = pair.tiled.renderer().scratch_growth_events();
    assert!(rebuilt > before);
    pair.frame("warm after trim");
    assert_eq!(pair.tiled.renderer().scratch_growth_events(), rebuilt);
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
    // Without lights, or with too few, there is no grid; it is built again
    // when they return.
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
    assert_eq!((stats.light_tiles, stats.local_lights), (0, 0));
    pair.edit(|scene| {
        scene.add_light(
            LocalLight::point(Vec3::new(1.0, -1.0, 2.0), Color::rgb(1.0, 0.5, 0.2), 4.0)
                .with_range(3.0),
        );
    });
    let stats = pair.frame("a light again");
    assert_eq!((stats.light_tiles, stats.local_lights), (0, 1));
    pair.edit(|scene| {
        for x in [-2.0, 2.0] {
            scene.add_light(
                LocalLight::point(Vec3::new(x, 1.0, 1.0), Color::rgb(0.3, 0.5, 1.0), 3.0)
                    .with_range(1.5),
            );
        }
    });
    let stats = pair.frame("three lights");
    assert_eq!((stats.light_tiles, stats.local_lights), (64 * 64, 3));
    // Off, the same.
    let mut settings = pair.tiled.renderer().settings();
    settings.tiled_lighting = false;
    pair.tiled.renderer_mut().set_settings(settings);
    assert_eq!(pair.frame("off").light_tiles, 64 * 64);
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
    assert_eq!((stats.light_tiles, stats.local_lights), (64 * 64, 11));
    assert_eq!(stats.prepass_draw_calls, 0);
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
        for (p, pixel) in expected
            .pixels
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
        {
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

#[test]
fn camera_reorder_keeps_warm_grid_identical_to_a_fresh_grid() {
    let size = (96, 32);
    let settings = RenderSettings {
        frustum_culling: false,
        ..settings(1, true)
    };
    let Some(mut engine) = engine_with(size.0, size.1, settings) else {
        return;
    };
    strips(engine.scene_mut(), &[0, 1, 2]);
    for i in 0..4096 - 48 {
        let position = Vec3::new((i % 64) as f32 - 32.0, 2.0, (i / 64) as f32 + 30.0);
        engine
            .scene_mut()
            .add_light(LocalLight::point(position, Color::RED, 5.0).with_range(0.25));
    }
    let (initial, _) = frame(&mut engine, size, FORMAT);
    assert_eq!(
        (initial.local_lights, initial.local_lights_dropped),
        (256, 3840)
    );
    assert_eq!(initial.light_tiles, 64 * 64);

    engine
        .scene_mut()
        .set_camera(Camera::orthographic(12.0, 0.1, 50.0).looking_at(
            Vec3::new(5.0, 20.0, 0.0),
            Vec3::ZERO,
            Vec3::NEG_Z,
        ));
    let (moved, actual) = frame(&mut engine, size, FORMAT);
    let (warm, repeated) = frame(&mut engine, size, FORMAT);
    assert_same(&actual, &repeated, "camera-reordered grid, repeated");
    assert_eq!(
        (moved.local_lights, moved.local_lights_dropped),
        (256, 3840)
    );
    assert_eq!(moved.light_tiles, 64 * 64);
    assert!(moved.upload_bytes >= warm.upload_bytes + 64 * 65 * 32);

    engine.renderer_mut().invalidate_device();
    let (_, fresh) = frame(&mut engine, size, FORMAT);
    assert_same(&actual, &fresh, "camera-reordered grid, fresh");
}

/// Draws, for each fragment of a surface, the number of lights its light
/// grid cell lists (red), the number that reach it (green: distance within
/// the range, or no range), the number that reach it but are not listed
/// (blue, must be 0) and the grid's cells per side (alpha), one unit each.
const PROBE_WGSL: &str = r#"
struct Out {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
};

@vertex
fn vs_main(@location(0) position: vec3<f32>, instance: InstanceInput) -> Out {
    let world = instance_model(instance) * vec4<f32>(position, 1.0);
    var out: Out;
    out.clip = frame.view_proj * world;
    out.world = world.xyz;
    return out;
}

@fragment
fn fs_main(in: Out) -> @location(0) vec4<f32> {
    let cell = light_cell(in.world);
    let total = select(local_light_count(), frame.local_light_count.y, frame.local_light_count.y > 0u);
    var listed = 0u;
    var reaching = 0u;
    var missed = 0u;
    for (var w = 0u; w < light_words(); w++) {
        let bits = light_word(cell, w);
        listed += countOneBits(bits);
        for (var b = 0u; b < 32u; b++) {
            let i = w * 32u + b;
            if i >= total {
                break;
            }
            let light = shaded_light(i);
            let range = light.position_range.w;
            if range <= 0.0 || distance(light.position_range.xyz, in.world) <= range {
                reaching += 1u;
                if (bits & (1u << b)) == 0u {
                    missed += 1u;
                }
            }
        }
    }
    return vec4<f32>(
        f32(listed) / 255.0,
        f32(reaching) / 255.0,
        f32(missed) / 255.0,
        f32(frame.local_light_count.z) / 255.0,
    );
}
"#;

/// A ground of `size` drawn with [`PROBE_WGSL`].
fn probe_ground(scene: &mut Scene, size: f32) {
    let shader = scene
        .add_shader("probe", &format!("{SHADER_PRELUDE}{PROBE_WGSL}"))
        .expect("shader");
    let material = scene
        .add_material(Material::custom(shader).with_render_state(RenderState {
            cull: CullMode::None,
            ..RenderState::default()
        }))
        .expect("material");
    let mesh = scene
        .add_mesh(primitives::plane(Vec2::splat(size), 8))
        .expect("mesh");
    scene.add_node(Node::new(mesh, material));
}

#[test]
fn the_light_grid_lists_every_light_that_reaches_a_point() {
    let size = (128, 128);
    // (lights, tiled): one texel per cell; more than 16 lights; two texels.
    for (count, tiled) in [(16, false), (60, true), (150, true)] {
        let Some(mut engine) = engine_with(size.0, size.1, settings(1, tiled)) else {
            return;
        };
        let scene = engine.scene_mut();
        scene.set_camera(Camera::orthographic(24.0, 0.1, 50.0).looking_at(
            Vec3::new(0.0, 20.0, 0.0),
            Vec3::ZERO,
            Vec3::NEG_Z,
        ));
        probe_ground(scene, 24.0);
        // Lights over the ground at several heights, ranges 1 to 3; the
        // last one unbounded.
        for i in 0..count {
            let angle = i as f32 * 2.4;
            let radius = 1.0 + (i % 9) as f32 * 1.2;
            let position = Vec3::new(
                angle.cos() * radius,
                0.2 + (i % 4) as f32 * 0.6,
                angle.sin() * radius,
            );
            let light = LocalLight::point(position, Color::WHITE, 1.0);
            scene.add_light(if i + 1 == count {
                light
            } else {
                light.with_range(1.0 + (i % 5) as f32 * 0.5)
            });
        }
        let (stats, image) = frame(&mut engine, size, wgpu::TextureFormat::Rgba8Unorm);
        let what = format!("{count} lights");
        assert_eq!(stats.local_lights as usize, count, "{what}");
        assert_eq!(stats.light_tiles, 64 * 64, "{what}");
        let mut listed = 0u64;
        let mut reaching = 0u64;
        for p in image.pixels.as_chunks::<4>().0 {
            assert_eq!(p[3], 64, "{what}: the grid is in use");
            assert_eq!(
                p[2], 0,
                "{what}: a light that reaches a point is not listed"
            );
            assert!(p[0] >= p[1], "{what}");
            listed += u64::from(p[0]);
            reaching += u64::from(p[1]);
        }
        let pixels = image.pixels.len() as u64 / 4;
        // Lights reach the ground, and each point lists few of them.
        assert!(reaching > pixels, "{what}: {reaching}");
        assert!(
            listed * 4 < pixels * count as u64,
            "{what}: {listed} listed over {pixels} pixels"
        );
    }
}
