//! GPU tests of the directional light's shadow map: a cube shadows the ground exactly where a ray
//! towards the light hits it, lit surfaces keep their unshadowed colour (no acne), casters outside
//! the camera's view still cast, nodes that do not cast leave no shadow, penumbrae are filtered,
//! shadows are off by default, and custom shaders can use the prelude's lookup.

mod common;

use common::*;
use engine_core::color::linear_to_srgb;
use engine_core::{AmbientLight, Camera, DirectionalLight, LocalLight};
use engine_render::prelude::*;
use engine_render::shader::SHADER_PRELUDE;
use engine_render::{OffscreenTarget, RenderSettings, RenderStats, ShadowSettings};

const SIZE: u32 = 64;
/// World units the camera sees across.
const VIEW: f32 = 6.0;
/// Directional light intensity and ambient intensity.
const SUN: f32 = 0.8;
const AMBIENT: f32 = 0.2;

fn shadow_engine(map: u32) -> Option<Engine> {
    let mut engine = engine_with(
        SIZE,
        SIZE,
        RenderSettings {
            sample_count: 1,
            shadow_map_size: map,
            ..RenderSettings::default()
        },
    )?;
    let scene = engine.scene_mut();
    scene.set_camera(top_camera(Vec3::ZERO, VIEW));
    // Travelling down and towards +X at 45°.
    scene.set_directional(DirectionalLight::new(
        Vec3::new(1.0, -1.0, 0.0),
        Color::WHITE,
        SUN,
    ));
    scene.set_ambient(AmbientLight::new(Color::WHITE, AMBIENT));
    scene.set_shadows(ShadowSettings {
        distance: 12.0,
        ..ShadowSettings::default()
    });
    Some(engine)
}

/// An orthographic camera looking straight down at `centre` (+X to the
/// right, -Z up the image).
fn top_camera(centre: Vec3, height: f32) -> Camera {
    Camera::orthographic(height, 0.1, 100.0).looking_at(
        centre + Vec3::new(0.0, 6.0, 0.0),
        centre,
        Vec3::NEG_Z,
    )
}

/// The ground point under pixel (x, y) of a camera from [`top_camera`].
fn ground_at(centre: Vec3, height: f32, x: u32, y: u32) -> Vec3 {
    let u = (x as f32 + 0.5) / SIZE as f32 - 0.5;
    let v = (y as f32 + 0.5) / SIZE as f32 - 0.5;
    centre + Vec3::new(u * height, 0.0, v * height)
}

/// Pixel of a ground point for a camera from [`top_camera`].
fn pixel_of(centre: Vec3, height: f32, p: Vec3) -> (u32, u32) {
    let d = (p - centre) / height + Vec3::splat(0.5);
    ((d.x * SIZE as f32) as u32, (d.z * SIZE as f32) as u32)
}

fn add(engine: &mut Engine, mesh: MeshData, material: Material, transform: Mat4) -> NodeHandle {
    let scene = engine.scene_mut();
    let mesh = scene.add_mesh(mesh).expect("mesh");
    let material = scene.add_material(material).expect("material");
    scene.add_node(Node::new(mesh, material).with_transform(transform))
}

/// A white ground plane, 12 × 12, at y = 0.
fn add_ground(engine: &mut Engine) {
    add(
        engine,
        primitives::plane(Vec2::splat(12.0), 1),
        Material::lit(Color::WHITE),
        Mat4::IDENTITY,
    );
}

/// The occluder: a 0.6 cube centred at (-0.8, 0.8, 0), spanning x -1.1..-0.5
/// and y 0.5..1.1. The light travels towards +X at 45°, so a ray from the
/// ground at x towards the light meets it for x -0.6..0.6 (and z
/// -0.3..0.3); the camera sees the part of that left of x -0.5 as the cube.
const CUBE: Vec3 = Vec3::new(-0.8, 0.8, 0.0);

fn add_cube(engine: &mut Engine, material: Material) -> NodeHandle {
    add(
        engine,
        primitives::cube(0.6),
        material,
        Mat4::from_translation(CUBE),
    )
}

fn to_byte(v: f32) -> u8 {
    (linear_to_srgb(v.clamp(0.0, 1.0)) * 255.0).round() as u8
}

/// Ground colour in full light and in shadow.
fn lit() -> u8 {
    to_byte(AMBIENT + SUN * std::f32::consts::FRAC_1_SQRT_2)
}
fn shadowed() -> u8 {
    to_byte(AMBIENT)
}

fn render_with_stats(engine: &mut Engine) -> (RenderStats, ImageData) {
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
    (stats, image)
}

/// Grey level of the ground at `p` (camera centred at the origin).
fn ground(image: &ImageData, p: Vec3) -> u8 {
    let (x, y) = pixel_of(Vec3::ZERO, VIEW, p);
    px(image, x, y)[0]
}

#[test]
fn a_cube_shadows_the_ground_where_rays_to_the_light_hit_it() {
    let Some(mut engine) = shadow_engine(1024) else {
        return;
    };
    add_ground(&mut engine);
    add_cube(&mut engine, Material::lit(Color::WHITE));
    let (stats, image) = render_with_stats(&mut engine);
    assert_eq!(stats.shadow_casters, 2);
    assert!(stats.shadow_draw_calls >= 1);
    // Every ground pixel the camera sees and the cube does not cover is lit
    // or shadowed as a ray towards the light says, away from the edges.
    let mut checked = (0, 0);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let p = ground_at(Vec3::ZERO, VIEW, x, y);
            let over_cube = (-1.15..=-0.45).contains(&p.x) && p.z.abs() <= 0.35;
            if over_cube {
                continue;
            }
            let inside = (-0.45..=0.55).contains(&p.x) && p.z.abs() <= 0.25;
            let outside = !(-0.7..=0.7).contains(&p.x) || p.z.abs() >= 0.4;
            let value = px(&image, x, y)[0];
            if inside {
                assert!(
                    value.abs_diff(shadowed()) <= 2,
                    "{p}: {value}, expected shadow"
                );
                checked.0 += 1;
            } else if outside {
                assert!(value.abs_diff(lit()) <= 2, "{p}: {value}, expected lit");
                checked.1 += 1;
            }
        }
    }
    assert!(checked.0 > 20 && checked.1 > 1000, "{checked:?}");
}

#[test]
fn shadows_are_off_by_default() {
    let Some(mut engine) = shadow_engine(0) else {
        return;
    };
    add_ground(&mut engine);
    add_cube(&mut engine, Material::lit(Color::WHITE));
    let (stats, image) = render_with_stats(&mut engine);
    assert_eq!((stats.shadow_casters, stats.shadow_draw_calls), (0, 0));
    assert_eq!(ground(&image, Vec3::new(0.1, 0.0, 0.0)), lit());
    assert_eq!(RenderSettings::default().shadow_map_size, 0);
}

#[test]
fn lit_surfaces_keep_their_colour() {
    // No occluder: with shadows on, every pixel of the plane matches the
    // unshadowed value, at 45° and at a grazing 80°.
    for (direction, n_dot_l) in [
        (Vec3::new(1.0, -1.0, 0.0), std::f32::consts::FRAC_1_SQRT_2),
        (
            Vec3::new(80f32.to_radians().sin(), -80f32.to_radians().cos(), 0.0),
            80f32.to_radians().cos(),
        ),
    ] {
        let Some(mut engine) = shadow_engine(1024) else {
            return;
        };
        engine
            .scene_mut()
            .set_directional(DirectionalLight::new(direction, Color::WHITE, SUN));
        add_ground(&mut engine);
        let image = render(&mut engine);
        let expected = to_byte(AMBIENT + SUN * n_dot_l);
        for y in 0..SIZE {
            for x in 0..SIZE {
                let value = px(&image, x, y)[0];
                assert!(
                    value.abs_diff(expected) <= 1,
                    "({x}, {y}) at {direction}: {value}, expected {expected}"
                );
            }
        }
    }
}

#[test]
fn casters_outside_the_view_still_cast() {
    let Some(mut engine) = shadow_engine(1024) else {
        return;
    };
    // A narrow view of the shadow (x -0.1..0.5), which does not include the
    // cube (x -1.1..-0.5): the camera culls it, the light does not.
    let centre = Vec3::new(0.2, 0.0, 0.0);
    engine.scene_mut().set_camera(top_camera(centre, 0.6));
    add_ground(&mut engine);
    add_cube(&mut engine, Material::lit(Color::WHITE));
    let (stats, image) = render_with_stats(&mut engine);
    assert_eq!(stats.nodes_culled, 1, "the camera culls the cube");
    assert_eq!(stats.shadow_casters, 2);
    let (x, y) = pixel_of(centre, 0.6, centre);
    assert!(
        px(&image, x, y)[0].abs_diff(shadowed()) <= 2,
        "{:?}",
        px(&image, x, y)
    );
}

#[test]
fn nodes_that_do_not_cast_leave_no_shadow() {
    for opaque_but_off in [true, false] {
        let Some(mut engine) = shadow_engine(1024) else {
            return;
        };
        add_ground(&mut engine);
        if opaque_but_off {
            let cube = add_cube(&mut engine, Material::lit(Color::WHITE));
            engine
                .scene_mut()
                .node_mut(cube)
                .expect("cube")
                .cast_shadows = false;
        } else {
            // Blended materials do not cast.
            add_cube(&mut engine, Material::lit(Color::new(1.0, 1.0, 1.0, 0.5)));
        }
        let (stats, image) = render_with_stats(&mut engine);
        assert_eq!(stats.shadow_casters, 1, "only the ground");
        assert_eq!(ground(&image, Vec3::new(0.1, 0.0, 0.0)), lit());
    }
}

#[test]
fn penumbrae_are_filtered() {
    // A 256 map over a ~15-unit box: a texel is about 0.06 units, so the
    // filtered edge spans a few 0.09-unit pixels.
    let Some(mut engine) = shadow_engine(256) else {
        return;
    };
    add_ground(&mut engine);
    add_cube(&mut engine, Material::lit(Color::WHITE));
    let image = render(&mut engine);
    // Along z = 0 from inside the shadow (x 0.1) out past its far edge
    // (x 0.6).
    let row: Vec<u8> = (0..40)
        .map(|i| ground(&image, Vec3::new(0.1 + i as f32 * 0.02, 0.0, 0.0)))
        .collect();
    let between = row
        .iter()
        .filter(|&&v| v > shadowed() + 4 && v + 4 < lit())
        .count();
    assert!(row[0].abs_diff(shadowed()) <= 2, "{row:?}");
    assert!(row[39].abs_diff(lit()) <= 2, "{row:?}");
    assert!(between >= 2, "{row:?}");
    // Monotonic from shadow to light.
    assert!(row.windows(2).all(|w| w[1] + 1 >= w[0]), "{row:?}");
}

/// A custom material that outputs the prelude's shadow lookup as grey.
const SHADOW_PROBE_WGSL: &str = "
struct VertexOutput {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
};
@vertex
fn vs_main(@location(0) position: vec3<f32>, instance: InstanceInput) -> VertexOutput {
    let world = instance_model(instance) * vec4<f32>(position, 1.0);
    var out: VertexOutput;
    out.clip = frame.view_proj * world;
    out.world = world.xyz;
    return out;
}
@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let s = directional_shadow(in.world, vec3<f32>(0.0, 1.0, 0.0));
    return encode_output(vec4<f32>(vec3<f32>(s), 1.0));
}
";

#[test]
fn custom_shaders_can_read_the_shadow() {
    let Some(mut engine) = shadow_engine(1024) else {
        return;
    };
    let shader = engine
        .scene_mut()
        .add_shader(
            "shadow-probe",
            &format!("{SHADER_PRELUDE}\n{SHADOW_PROBE_WGSL}"),
        )
        .expect("shader");
    add(
        &mut engine,
        primitives::plane(Vec2::splat(12.0), 1),
        Material::custom(shader),
        Mat4::IDENTITY,
    );
    add_cube(&mut engine, Material::lit(Color::WHITE));
    let image = render(&mut engine);
    assert!(engine.take_errors().is_empty());
    assert_eq!(ground(&image, Vec3::new(0.1, 0.0, 0.0)), 0);
    assert_eq!(ground(&image, Vec3::new(1.5, 0.0, 1.5)), 255);
}

#[test]
fn pbr_materials_receive_shadows() {
    let Some(mut engine) = shadow_engine(1024) else {
        return;
    };
    add(
        &mut engine,
        primitives::plane(Vec2::splat(12.0), 1),
        PbrMaterial {
            roughness: 1.0,
            ..PbrMaterial::new(Color::WHITE)
        }
        .into_material(),
        Mat4::IDENTITY,
    );
    add_cube(&mut engine, Material::lit(Color::WHITE));
    let image = render(&mut engine);
    let (shadow, lit) = (
        ground(&image, Vec3::new(0.1, 0.0, 0.0)),
        ground(&image, Vec3::new(1.5, 0.0, 1.5)),
    );
    // In shadow only the ambient term is left.
    assert!(shadow + 40 < lit, "shadow {shadow}, lit {lit}");
}

#[test]
fn pbr_backfaces_use_the_mapped_normal_for_shadowed_light() {
    for sample_count in [1, 4] {
        let Some(mut engine) = engine_with(
            SIZE,
            SIZE,
            RenderSettings {
                sample_count,
                shadow_map_size: 512,
                local_shadow_map_size: 512,
                ..RenderSettings::default()
            },
        ) else {
            return;
        };
        let scene = engine.scene_mut();
        scene.set_camera(top_camera(Vec3::ZERO, VIEW));
        scene.set_ambient(AmbientLight::new(Color::WHITE, AMBIENT));
        scene.set_shadows(ShadowSettings {
            distance: 12.0,
            cascades: 2,
            split_lambda: 0.0, // The ground at depth 6 is in the first blend band.
            ..ShadowSettings::default()
        });
        // The camera sees the backface, with its geometric normal flipped up.
        // The map points it down, towards the lights and the buried occluder.
        let image = ImageData::new(1, 1, PixelFormat::Rgba8Unorm, vec![128, 128, 0, 255])
            .expect("normal map");
        let normal = scene
            .add_texture(image, TextureOptions::NEAREST)
            .expect("texture");
        let mut material = PbrMaterial {
            normal_texture: Some(normal),
            roughness: 1.0,
            ..PbrMaterial::new(Color::WHITE)
        }
        .into_material();
        material.render_state.cull = CullMode::None;
        let material = scene.add_material(material).expect("material");
        let plane = scene
            .add_mesh(primitives::plane(Vec2::splat(12.0), 1))
            .expect("plane");
        scene.add_node(
            Node::new(plane, material)
                .with_cast_shadows(false)
                .with_transform(Mat4::from_rotation_x(std::f32::consts::PI)),
        );
        let cube = add(
            &mut engine,
            primitives::cube(0.6),
            Material::lit(Color::WHITE),
            Mat4::from_translation(Vec3::new(0.0, -1.5, 0.0)),
        );

        let position = Vec3::new(0.0, -3.0, 0.0);
        let point = LocalLight::point(position, Color::WHITE, 8.0).with_range(8.0);
        let spot =
            LocalLight::spot(position, Vec3::Y, Color::WHITE, 8.0, 0.35, 0.5).with_range(8.0);
        for (local, layers) in [(None, 0), (Some(point), 6), (Some(spot), 1)] {
            let scene = engine.scene_mut();
            let sun = if local.is_none() { SUN } else { 0.0 };
            scene.set_directional(DirectionalLight::new(Vec3::Y, Color::WHITE, sun));
            let light = local.map(|local| scene.add_light(local.with_shadows(true)));
            scene.set_node_visible(cube, false).expect("hide caster");
            let (_, lit) = render_with_stats(&mut engine);
            engine
                .scene_mut()
                .set_node_visible(cube, true)
                .expect("show caster");
            let (stats, shadowed) = render_with_stats(&mut engine);
            assert_eq!(stats.local_shadow_layers, layers);

            let unoccluded = ground(&lit, Vec3::ZERO);
            let shadow = ground(&shadowed, Vec3::ZERO);
            assert!(
                unoccluded.saturating_sub(shadow) > 30,
                "MSAA {sample_count}, {layers} local layers: shadow {shadow}, lit {unoccluded}"
            );
            let beside = Vec3::new(0.8, 0.0, 0.0);
            assert_eq!(ground(&shadowed, beside), ground(&lit, beside));

            if let Some(light) = light {
                engine
                    .scene_mut()
                    .remove_light(light)
                    .expect("remove light");
            }
        }
    }
}

#[test]
fn shadows_survive_device_recovery_and_map_resizes() {
    let Some(mut engine) = shadow_engine(1024) else {
        return;
    };
    add_ground(&mut engine);
    add_cube(&mut engine, Material::lit(Color::WHITE));
    let before = render(&mut engine);
    engine.recover_device().expect("recover");
    let after = render(&mut engine);
    assert_eq!(before.pixels, after.pixels);
    // A different size takes effect on the next frame; 0 turns shadows off.
    for (size, shadowed_expected) in [(512, true), (0, false), (2048, true)] {
        let mut settings = engine.renderer().settings();
        settings.shadow_map_size = size;
        engine.renderer_mut().set_settings(settings);
        let (stats, image) = render_with_stats(&mut engine);
        let value = ground(&image, Vec3::new(0.1, 0.0, 0.0));
        assert_eq!(
            value.abs_diff(shadowed()) <= 2,
            shadowed_expected,
            "{size}: {value}"
        );
        assert_eq!(stats.shadow_casters > 0, shadowed_expected);
    }
}

#[test]
fn instanced_nodes_cast_every_instance() {
    let Some(mut engine) = shadow_engine(1024) else {
        return;
    };
    add_ground(&mut engine);
    // A plain cube first, so the instanced node's records do not start at
    // the beginning of the shadow pass's instances.
    add(
        &mut engine,
        primitives::cube(0.6),
        Material::lit(Color::WHITE),
        Mat4::from_translation(CUBE + Vec3::new(0.0, 0.0, -2.0)),
    );
    let scene = engine.scene_mut();
    let mesh = scene.add_mesh(primitives::cube(0.6)).expect("mesh");
    let material = scene
        .add_material(Material::lit(Color::WHITE))
        .expect("material");
    scene.add_node(Node::new(mesh, material).with_instances(vec![
        InstanceTransform::new(Mat4::from_translation(CUBE)),
        InstanceTransform::new(Mat4::from_translation(CUBE + Vec3::new(0.0, 0.0, 2.0))),
    ]));
    let (stats, image) = render_with_stats(&mut engine);
    assert_eq!(stats.shadow_casters, 3);
    for z in [-2.0, 0.0, 2.0] {
        let value = ground(&image, Vec3::new(0.1, 0.0, z));
        assert!(value.abs_diff(shadowed()) <= 2, "z {z}: {value}");
    }
    for z in [-1.0, 1.0] {
        assert_eq!(ground(&image, Vec3::new(0.1, 0.0, z)), lit(), "z {z}");
    }
}

const WIDE: u32 = 128;

/// Renders a `WIDE` × `WIDE` frame.
fn render_wide(engine: &mut Engine) -> ImageData {
    let target = OffscreenTarget::new(
        engine.device(),
        WIDE,
        WIDE,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .expect("target");
    engine.render_to(&target).expect("render");
    let image = target
        .read_pixels(engine.device(), engine.queue())
        .expect("pixels");
    assert!(engine.take_errors().is_empty());
    image
}

/// Grey level at the pixel `p` projects to in a `WIDE` frame, and the view
/// depth of `p`; `None` near or past the frame's edges.
fn seen(engine: &Engine, image: &ImageData, p: Vec3) -> Option<(u8, f32)> {
    let camera = engine.scene().camera();
    let ndc = camera.view_projection(1.0).project_point3(p);
    if ndc.x.abs() > 0.95 || ndc.y.abs() > 0.95 || !(0.0..1.0).contains(&ndc.z) {
        return None;
    }
    let x = ((ndc.x * 0.5 + 0.5) * WIDE as f32) as u32;
    let y = ((0.5 - ndc.y * 0.5) * WIDE as f32) as u32;
    let depth = -camera.view_matrix().transform_point3(p).z;
    Some((px(image, x, y)[0], depth))
}

/// A perspective scene over a 600 × 600 ground with `cascades` cascades of
/// a 512 map out to `distance`.
fn perspective_engine(cascades: u32, distance: f32, eye: Vec3, target: Vec3) -> Option<Engine> {
    let mut engine = shadow_engine(512)?;
    let scene = engine.scene_mut();
    scene.set_camera(Camera::perspective(1.0, 0.1, 300.0).looking_at(eye, target, Vec3::Y));
    scene.set_shadows(ShadowSettings {
        distance,
        cascades,
        ..ShadowSettings::default()
    });
    add(
        &mut engine,
        primitives::plane(Vec2::splat(600.0), 1),
        Material::lit(Color::WHITE),
        Mat4::IDENTITY,
    );
    Some(engine)
}

#[test]
fn near_cascades_keep_small_shadows_sharp() {
    // A 0.25 × 0.25 bar 0.5 above the ground, 5 units from the camera,
    // shadows a 0.5-wide strip around x = 0. Spread over 200 units, one
    // 512 map has texels wider than the strip; the first of four cascades
    // has texels about a fifteenth of it.
    let mut values = Vec::new();
    for cascades in [4, 1] {
        let Some(mut engine) =
            perspective_engine(cascades, 200.0, Vec3::new(0.0, 3.0, 4.0), Vec3::ZERO)
        else {
            return;
        };
        add(
            &mut engine,
            primitives::cuboid(Vec3::new(0.25, 0.25, 2.0)),
            Material::lit(Color::WHITE),
            Mat4::from_translation(Vec3::new(-0.5, 0.5, 0.0)),
        );
        let image = render_wide(&mut engine);
        let (centre, _) = seen(&engine, &image, Vec3::ZERO).expect("visible");
        let (beside, _) = seen(&engine, &image, Vec3::new(1.5, 0.0, 0.0)).expect("visible");
        assert!(beside.abs_diff(lit()) <= 2, "{cascades} cascades: {beside}");
        values.push(centre);
    }
    assert!(values[0].abs_diff(shadowed()) <= 3, "{values:?}");
    assert!(values[1] > shadowed() + 20, "{values:?}");
}

#[test]
fn cascades_cover_the_whole_distance_without_gaps() {
    let Some(mut engine) = perspective_engine(
        4,
        50.0,
        Vec3::new(0.0, 10.0, 10.0),
        Vec3::new(0.0, 0.0, -10.0),
    ) else {
        return;
    };
    // A 1 × 1 bar along the view, from z = 20 to z = -180, 1 to 2 above the
    // ground: its shadow is the strip x -1.5..0.5.
    add(
        &mut engine,
        primitives::cuboid(Vec3::new(1.0, 1.0, 200.0)),
        Material::lit(Color::WHITE),
        Mat4::from_translation(Vec3::new(-2.0, 1.5, -80.0)),
    );
    let image = render_wide(&mut engine);
    let mut checked = [0; 3];
    for i in 0..90 {
        let z = -(i as f32);
        // The middle of the strip: shadowed up to the distance, lit beyond.
        if let Some((value, depth)) = seen(&engine, &image, Vec3::new(-0.5, 0.0, z)) {
            if depth < 48.0 {
                assert!(value.abs_diff(shadowed()) <= 3, "depth {depth}: {value}");
                checked[0] += 1;
            } else if depth > 52.0 {
                assert!(value.abs_diff(lit()) <= 2, "depth {depth}: {value}");
                checked[1] += 1;
            }
        }
        // Beside the strip: lit at every depth, across cascade boundaries.
        if let Some((value, depth)) = seen(&engine, &image, Vec3::new(4.0, 0.0, z)) {
            assert!(value.abs_diff(lit()) <= 2, "beside, depth {depth}: {value}");
            checked[2] += 1;
        }
    }
    assert!(checked.iter().all(|&n| n >= 10), "{checked:?}");
}
