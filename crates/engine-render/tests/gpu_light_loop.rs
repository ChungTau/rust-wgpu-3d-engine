//! GPU tests of the lit shaders' plain local-light loop: without tiled lighting and without local
//! light shadows, `shaders/standard.wgsl` and `shaders/pbr.wgsl` loop over `frame.local_lights`
//! directly instead of scanning light bits and looking up shadows. Every frame here is drawn twice,
//! once with the shipped shader source and once with the same source forced onto the general loop,
//! and the pixels must match exactly, across tiled lighting on and off, local shadows on and off,
//! 0, 1, 4, 16 and 20 lights (more than the 16 a frame shades without tiling), Lambert and PBR
//! surfaces, opaque and blended, with and without MSAA.

mod common;

use common::*;
use engine_render::prelude::*;
use engine_render::shader::{PBR_WGSL, STANDARD_WGSL};
use engine_render::{
    BlendMode, OffscreenTarget, PbrMaterial, RenderSettings, RenderState, RenderStats,
};

const SIZE: (u32, u32) = (80, 60);
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// Local light counts: none, one, a few, the most a frame shades without
/// tiled lighting, and more.
const COUNTS: [usize; 5] = [0, 1, 4, 16, 20];

/// The condition of the plain loop in both shaders.
const PLAIN_CONDITION: &str =
    "return frame.local_light_count.y == 0u && frame.local_shadow_params.w == 0.0;";

/// `source` with the plain loop switched off, so `shade` always takes the
/// general loop (light bits and `local_light_shadow`).
fn general_loop_only(source: &str) -> String {
    assert_eq!(
        source.matches(PLAIN_CONDITION).count(),
        1,
        "the shader no longer has the plain-loop condition this test patches"
    );
    source.replace(PLAIN_CONDITION, "return false;")
}

fn settings(sample_count: u32, tiled_lighting: bool) -> RenderSettings {
    RenderSettings {
        sample_count,
        tiled_lighting,
        local_shadow_map_size: 256,
        ..RenderSettings::default()
    }
}

/// Builds the test scene in `engine`, its lit surfaces drawn with the
/// given standard and PBR shader sources as custom shaders (so two engines
/// draw them alike: no depth prepass, no shadow casting), or with the
/// built-in shaders for `None`. A built-in cube casts the local shadows.
fn scene(engine: &mut Engine, sources: Option<(&str, &str)>) {
    let scene = engine.scene_mut();
    let (standard, pbr) = match sources {
        Some((standard, pbr)) => (
            scene
                .add_shader("standard-under-test", standard)
                .expect("standard"),
            scene.add_shader("pbr-under-test", pbr).expect("pbr"),
        ),
        None => (ShaderHandle::STANDARD, ShaderHandle::PBR),
    };
    scene.set_camera(Camera::default().looking_at(
        Vec3::new(0.0, 5.0, 7.0),
        Vec3::new(0.0, 0.3, 0.0),
        Vec3::Y,
    ));
    scene.set_ambient(engine_core::AmbientLight::new(Color::WHITE, 0.05));
    scene.set_directional(engine_core::DirectionalLight::new(
        Vec3::new(-0.3, -1.0, -0.2),
        Color::WHITE,
        0.2,
    ));
    let lit = |shader: ShaderHandle, mut material: Material| {
        material.shader = shader;
        material
    };
    // The surfaces under test do not cast (custom shaders never do; the
    // built-in ones would), so the shadows are the same with either.
    let mut add = |mesh: MeshData, material: Material, transform: Mat4| {
        let mesh = scene.add_mesh(mesh).expect("mesh");
        let material = scene.add_material(material).expect("material");
        scene.add_node(
            Node::new(mesh, material)
                .with_transform(transform)
                .with_cast_shadows(false),
        );
    };
    // Ground: Lambert on the left, PBR on the right.
    add(
        primitives::plane(Vec2::new(5.0, 10.0), 1),
        lit(standard, Material::lit(Color::rgb(0.8, 0.8, 0.8))),
        Mat4::from_translation(Vec3::new(-2.5, 0.0, 0.0)),
    );
    add(
        primitives::plane(Vec2::new(5.0, 10.0), 1),
        lit(
            pbr,
            PbrMaterial {
                roughness: 0.5,
                ..PbrMaterial::new(Color::rgb(0.7, 0.7, 0.7))
            }
            .into_material(),
        ),
        Mat4::from_translation(Vec3::new(2.5, 0.0, 0.0)),
    );
    add(
        primitives::uv_sphere(0.6, 24, 12),
        lit(standard, Material::lit(Color::rgb(0.9, 0.6, 0.4))),
        Mat4::from_translation(Vec3::new(-1.5, 0.6, 0.0)),
    );
    add(
        primitives::uv_sphere(0.6, 24, 12),
        lit(
            pbr,
            PbrMaterial {
                metallic: 0.6,
                roughness: 0.35,
                ..PbrMaterial::new(Color::rgb(0.9, 0.9, 0.9))
            }
            .into_material(),
        ),
        Mat4::from_translation(Vec3::new(1.5, 0.6, 0.0)),
    );
    // A blended, double-sided pane in front.
    add(
        primitives::plane(Vec2::new(2.0, 1.0), 1),
        lit(standard, Material::lit(Color::new(0.6, 0.8, 1.0, 0.5))).with_render_state(
            RenderState {
                blend: BlendMode::AlphaBlend,
                cull: CullMode::None,
                ..RenderState::default()
            },
        ),
        Mat4::from_translation(Vec3::new(0.0, 0.8, 2.5))
            * Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2),
    );
    // The shadow casters, built-in in every case: under light 0, one
    // shadows the Lambert ground, the other the PBR ground.
    let cube = scene.add_mesh(primitives::cube(0.5)).expect("mesh");
    let white = scene
        .add_material(Material::lit(Color::WHITE))
        .expect("material");
    for x in [-1.0, 1.0] {
        scene.add_node(
            Node::new(cube, white).with_transform(Mat4::from_translation(Vec3::new(x, 1.5, 1.0))),
        );
    }
}

/// Light `i` of the 20: a bright point light above the casters, then
/// points and spots around the centre at several heights, ranges and
/// colours, one unbounded. With `shadows`, the first three cast shadows
/// (6 + 1 + 6 layers).
fn light(i: usize, shadows: bool) -> LocalLight {
    if i == 0 {
        return LocalLight::point(Vec3::new(0.0, 2.5, 0.5), Color::WHITE, 4.0)
            .with_range(6.0)
            .with_shadows(shadows);
    }
    let angle = i as f32 * 2.4;
    let radius = 1.0 + (i % 5) as f32 * 0.7;
    let position = Vec3::new(
        angle.cos() * radius,
        1.6 + (i % 3) as f32 * 0.5,
        angle.sin() * radius,
    );
    let color = [
        Color::rgb(1.0, 0.8, 0.6),
        Color::rgb(0.5, 0.7, 1.0),
        Color::rgb(0.4, 1.0, 0.5),
        Color::rgb(1.0, 0.4, 0.8),
    ][i % 4];
    let light = if i % 5 == 1 {
        LocalLight::spot(
            position,
            Vec3::new(-position.x * 0.3, -1.0, -position.z * 0.3),
            color,
            6.0,
            0.3,
            0.6,
        )
    } else {
        LocalLight::point(position, color, 2.5)
    };
    let light = if i == 7 {
        light
    } else {
        light.with_range(2.5 + (i % 4) as f32)
    };
    light.with_shadows(shadows && i < 3)
}

fn set_lights(engine: &mut Engine, count: usize, shadows: bool) {
    let scene = engine.scene_mut();
    let handles: Vec<_> = scene.lights().map(|(h, _)| h).collect();
    for handle in handles {
        scene.remove_light(handle).expect("remove");
    }
    for i in 0..count {
        scene.add_light(light(i, shadows));
    }
}

fn frame(engine: &mut Engine) -> (RenderStats, ImageData) {
    let target = OffscreenTarget::new(engine.device(), SIZE.0, SIZE.1, FORMAT).expect("target");
    let stats = engine.render_to(&target).expect("render");
    let image = target
        .read_pixels(engine.device(), engine.queue())
        .expect("pixels");
    let errors = engine.take_errors();
    assert!(errors.is_empty(), "{errors:?}");
    (stats, image)
}

/// Pixels that differ between `a` and `b` in the left (Lambert ground)
/// and the right (PBR ground) half.
fn differing_halves(a: &ImageData, b: &ImageData) -> (usize, usize) {
    assert_eq!((a.width, a.height), (b.width, b.height));
    let mut halves = (0, 0);
    let pixels = a.pixels.chunks_exact(4).zip(b.pixels.chunks_exact(4));
    for (p, (pa, pb)) in pixels.enumerate() {
        if pa != pb {
            if (p as u32 % a.width) < a.width / 2 {
                halves.0 += 1;
            } else {
                halves.1 += 1;
            }
        }
    }
    halves
}

fn differing(a: &ImageData, b: &ImageData) -> usize {
    assert_eq!((a.width, a.height), (b.width, b.height));
    a.pixels
        .chunks_exact(4)
        .zip(b.pixels.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count()
}

#[test]
fn plain_light_loop_matches_the_general_loop() {
    let Some(mut shipped) = engine_with(SIZE.0, SIZE.1, settings(1, false)) else {
        return;
    };
    let Some(mut general) = engine_with(SIZE.0, SIZE.1, settings(1, false)) else {
        return;
    };
    scene(&mut shipped, Some((STANDARD_WGSL, PBR_WGSL)));
    let (standard, pbr) = (
        general_loop_only(STANDARD_WGSL),
        general_loop_only(PBR_WGSL),
    );
    scene(&mut general, Some((&standard, &pbr)));
    for samples in [1, 4] {
        for tiled in [false, true] {
            shipped
                .renderer_mut()
                .set_settings(settings(samples, tiled));
            general
                .renderer_mut()
                .set_settings(settings(samples, tiled));
            let mut unshadowed = Vec::new();
            for shadows in [false, true] {
                let mut unlit = None;
                for (k, count) in COUNTS.into_iter().enumerate() {
                    let what = format!("{samples}x tiled={tiled} shadows={shadows} lights={count}");
                    set_lights(&mut shipped, count, shadows);
                    set_lights(&mut general, count, shadows);
                    let (stats, image) = frame(&mut shipped);
                    let (reference_stats, reference) = frame(&mut general);
                    // The frame is what the case says it is.
                    assert_eq!(stats.sample_count, samples, "{what}");
                    assert_eq!(stats.light_tiles > 0, tiled, "{what}");
                    let shaded = if tiled { count } else { count.min(16) };
                    assert_eq!(stats.local_lights as usize, shaded, "{what}");
                    assert_eq!(
                        stats.local_shadow_layers > 0,
                        shadows && count > 0,
                        "{what}"
                    );
                    assert_eq!(
                        (stats.local_lights, stats.local_shadow_layers),
                        (
                            reference_stats.local_lights,
                            reference_stats.local_shadow_layers
                        ),
                        "{what}"
                    );
                    let n = differing(&image, &reference);
                    if n > 0 {
                        let name = what.replace([' ', '='], "-");
                        save_png(&format!("light-loop-{name}-shipped"), &image);
                        save_png(&format!("light-loop-{name}-general"), &reference);
                    }
                    assert_eq!(n, 0, "{what}: {n} pixels differ from the general loop");
                    // The lights show.
                    match &unlit {
                        None => unlit = Some(image.clone()),
                        Some(dark) => {
                            let lit = differing(&image, dark);
                            assert!(lit > 100, "{what}: only {lit} pixels lit");
                        }
                    }
                    // The local shadows show on both grounds.
                    if !shadows {
                        unshadowed.push(image.clone());
                    } else if count > 0 {
                        let (left, right) = differing_halves(&image, &unshadowed[k]);
                        assert!(left > 10 && right > 10, "{what}: shadows {left} / {right}");
                    }
                }
            }
        }
    }
}

/// The built-in shaders are the sources the pair above draws with: a
/// Lambert and a PBR surface with the built-in shaders look the same as
/// with the shipped sources as custom shaders.
#[test]
fn builtin_shaders_draw_the_shipped_sources() {
    let Some(mut builtin) = engine_with(SIZE.0, SIZE.1, settings(4, false)) else {
        return;
    };
    let Some(mut custom) = engine_with(SIZE.0, SIZE.1, settings(4, false)) else {
        return;
    };
    scene(&mut builtin, None);
    scene(&mut custom, Some((STANDARD_WGSL, PBR_WGSL)));
    for shadows in [false, true] {
        set_lights(&mut builtin, 4, shadows);
        set_lights(&mut custom, 4, shadows);
        let (_, a) = frame(&mut builtin);
        let (_, b) = frame(&mut custom);
        let n = differing(&a, &b);
        assert_eq!(n, 0, "shadows={shadows}: {n} pixels differ");
    }
}
