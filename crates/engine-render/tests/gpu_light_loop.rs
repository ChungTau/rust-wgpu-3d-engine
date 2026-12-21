//! GPU tests of the lit shaders' plain local-light loop: without tiled lighting and without local
//! light shadows, `shaders/standard.wgsl` and `shaders/pbr.wgsl` loop over `frame.local_lights`
//! directly instead of scanning light bits and looking up shadows. Every frame here is drawn twice,
//! once with the shipped shader source and once with the same source forced onto the general loop,
//! and the pixels must match exactly, across tiled lighting on and off, local shadows on and off,
//! 0, 1, 4, 16 and 20 lights (more than the 16 a frame shades without tiling), Lambert and PBR
//! surfaces, opaque and blended, with and without MSAA.
//!
//! The same pairing checks the shaders' per-fragment range test (`beyond_light_range`, which skips
//! a light before any of its maths where the fragment is beyond its range): the shipped sources
//! against the same sources with the test switched off, with ranges that reach none, part or all
//! of the scene, also with the local lights a million times brighter and no other light, so that
//! light far below one 8-bit step would show; and a deliberately broken test (a range shrunk by
//! 20%) must differ.
//!
//! And the light grid (`light_cell`, built on the CPU from the lights' ranges): the shipped
//! sources against the same sources that never read it (the counted loop, and the deprecated
//! `light_tile` in the general loop, which lists every light), for 3 to 150 lights, MSAA 1 and 4,
//! tiled lighting and local shadows on and off, amplified; a grid read eight cells off must
//! differ.

mod common;

use std::ops::Range;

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

/// The range test of both shaders and the range it tests against.
const RANGE_TEST: &str =
    "return min(dot(to_light, to_light) - reach * reach, light.position_range.w) > 0.0;";
const RANGE_REACH: &str = "let reach = light.position_range.w * 1.001;";

/// `source` with `from` (which must occur once) replaced by `to`.
fn patched(source: &str, from: &str, to: &str) -> String {
    assert_eq!(
        source.matches(from).count(),
        1,
        "the shader no longer has the line this test patches: {from}"
    );
    source.replace(from, to)
}

/// `source` without the range test: every light is shaded at every
/// fragment, as before the test existed.
fn unculled(source: &str) -> String {
    patched(source, RANGE_TEST, "return false;")
}

/// `source` with a broken range test that skips lights within the last 20%
/// of their range, where they still shine.
fn culled_too_early(source: &str) -> String {
    patched(
        source,
        RANGE_REACH,
        "let reach = light.position_range.w * 0.8;",
    )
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

/// How far the ranged lights of [`ranged_light`] reach.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Ranges {
    /// 0.2: no ranged light reaches a surface under test.
    None,
    /// 2.5 to 6: each light reaches part of the scene.
    Partial,
    /// 50: every light reaches the whole scene.
    All,
}

/// Light `i` of the 20: a bright point light above the casters, then
/// points and spots around the centre at several heights, ranges (set by
/// `ranges`) and colours, one unbounded. With `shadows`, the first three
/// cast shadows (6 + 1 + 6 layers).
fn ranged_light(i: usize, shadows: bool, ranges: Ranges) -> LocalLight {
    let range = |partial: f32| match ranges {
        Ranges::None => 0.2,
        Ranges::Partial => partial,
        Ranges::All => 50.0,
    };
    if i == 0 {
        return LocalLight::point(Vec3::new(0.0, 2.5, 0.5), Color::WHITE, 4.0)
            .with_range(range(6.0))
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
        light.with_range(range(2.5 + (i % 4) as f32))
    };
    light.with_shadows(shadows && i < 3)
}

fn set_lights(engine: &mut Engine, count: usize, shadows: bool) {
    set_ranged_lights(engine, 0..count, shadows, Ranges::Partial, 1.0);
}

/// Lights `lights` of [`ranged_light`], their intensities times `boost`.
fn set_ranged_lights(
    engine: &mut Engine,
    lights: Range<usize>,
    shadows: bool,
    ranges: Ranges,
    boost: f32,
) {
    let scene = engine.scene_mut();
    let handles: Vec<_> = scene.lights().map(|(h, _)| h).collect();
    for handle in handles {
        scene.remove_light(handle).expect("remove");
    }
    for i in lights {
        let mut light = ranged_light(i, shadows, ranges);
        light.intensity *= boost;
        scene.add_light(light);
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
    let pixels = a
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.pixels.as_chunks::<4>().0.iter());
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
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.pixels.as_chunks::<4>().0.iter())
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
                    assert_eq!(stats.light_tiles, reference_stats.light_tiles, "{what}");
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

/// Light counts of the range test: one, a few, the most a frame shades
/// without tiled lighting, and more.
const RANGE_COUNTS: [usize; 4] = [1, 4, 16, 20];

/// The local light's intensity factor of an `amplified` frame, which has
/// one local light and no ambient or directional light: where the light
/// is not saturated, near the end of its range, light down to ~1e-10 of
/// its usual intensity changes the 8-bit output (one step near black is
/// ~1.5e-4 linear).
const AMPLIFIED: f32 = 1e6;

/// Sets the ambient and directional light: none when `amplified`,
/// otherwise as [`scene`] does.
fn set_amplified(engine: &mut Engine, amplified: bool) {
    let scene = engine.scene_mut();
    let (ambient, directional) = if amplified { (0.0, 0.0) } else { (0.05, 0.2) };
    scene.set_ambient(engine_core::AmbientLight::new(Color::WHITE, ambient));
    scene.set_directional(engine_core::DirectionalLight::new(
        Vec3::new(-0.3, -1.0, -0.2),
        Color::WHITE,
        directional,
    ));
}

/// The per-fragment range test changes no pixel: the shipped sources
/// (range test on, plain or general loop as the frame allows) draw the same
/// as the sources without it, for ranges reaching none, part or all of the
/// scene, 1 to 20 lights (points, spots, one unbounded), MSAA 1 and 4,
/// tiled lighting on and off, local shadows on and off, Lambert and PBR;
/// and amplified, each of the 20 lights alone, a million times brighter,
/// so that what it adds just inside its range shows. A range test that
/// skips lights too early fails the same comparison on both the Lambert
/// and the PBR half, in every loop.
#[test]
fn light_range_test_changes_no_pixel() {
    let Some(mut shipped) = engine_with(SIZE.0, SIZE.1, settings(1, false)) else {
        return;
    };
    let Some(mut reference) = engine_with(SIZE.0, SIZE.1, settings(1, false)) else {
        return;
    };
    let Some(mut broken) = engine_with(SIZE.0, SIZE.1, settings(1, false)) else {
        return;
    };
    scene(&mut shipped, Some((STANDARD_WGSL, PBR_WGSL)));
    let (standard, pbr) = (unculled(STANDARD_WGSL), unculled(PBR_WGSL));
    scene(&mut reference, Some((&standard, &pbr)));
    let (standard, pbr) = (culled_too_early(STANDARD_WGSL), culled_too_early(PBR_WGSL));
    scene(&mut broken, Some((&standard, &pbr)));
    let cases = [
        (Ranges::None, false),
        (Ranges::Partial, false),
        (Ranges::All, false),
        (Ranges::Partial, true),
    ];
    let mut amplified_edges = 0;
    for samples in [1, 4] {
        for tiled in [false, true] {
            for shadows in [false, true] {
                for (ranges, amplified) in cases {
                    for engine in [&mut shipped, &mut reference, &mut broken] {
                        engine.renderer_mut().set_settings(settings(samples, tiled));
                        set_amplified(engine, amplified);
                    }
                    let (boost, light_sets): (f32, Vec<Range<usize>>) = if amplified {
                        (AMPLIFIED, (0..20).map(|i| i..i + 1).collect())
                    } else {
                        (1.0, RANGE_COUNTS.iter().map(|&n| 0..n).collect())
                    };
                    for lights in light_sets {
                        let what = format!(
                            "{samples}x tiled={tiled} shadows={shadows} {ranges:?} \
                             amplified={amplified} lights={lights:?}"
                        );
                        set_ranged_lights(&mut shipped, lights.clone(), shadows, ranges, boost);
                        set_ranged_lights(&mut reference, lights.clone(), shadows, ranges, boost);
                        let (stats, image) = frame(&mut shipped);
                        let (reference_stats, unculled) = frame(&mut reference);
                        assert_eq!(stats.sample_count, samples, "{what}");
                        assert_eq!(stats.light_tiles, reference_stats.light_tiles, "{what}");
                        assert_eq!(
                            (stats.local_lights, stats.local_shadow_layers),
                            (
                                reference_stats.local_lights,
                                reference_stats.local_shadow_layers
                            ),
                            "{what}"
                        );
                        let n = differing(&image, &unculled);
                        if n > 0 {
                            let name = what.replace([' ', '='], "-");
                            save_png(&format!("light-range-{name}-shipped"), &image);
                            save_png(&format!("light-range-{name}-unculled"), &unculled);
                        }
                        assert_eq!(n, 0, "{what}: {n} pixels differ without the range test");
                        if amplified {
                            // Its range ends in view: surfaces both lit to
                            // white and black (beyond the range).
                            let black = count(&image, |p| p[..3] == [0, 0, 0]);
                            let white = count(&image, |p| p[..3] == [255, 255, 255]);
                            if black > 0 && white > 0 {
                                amplified_edges += 1;
                            }
                        }
                        // The comparison sees a range test that is wrong
                        // (and that the test is in the loop the frame runs,
                        // in both shaders).
                        if ranges == Ranges::Partial && !amplified && lights == (0..4) {
                            set_ranged_lights(&mut broken, lights, shadows, ranges, boost);
                            let (_, wrong) = frame(&mut broken);
                            let (left, right) = differing_halves(&wrong, &unculled);
                            assert!(
                                left > 10 && right > 10,
                                "{what}: a broken range test changes only {left} / {right} pixels"
                            );
                        }
                    }
                }
            }
        }
    }
    // Most amplified lights end in view.
    assert!(amplified_edges > 8 * 10, "{amplified_edges} of 160");
}

/// The light grid's cell lookup in every shader, and the plain loop's
/// test for the grid.
const GRID_CELL: &str = "let x = clamp(dot(row.xyz, world_position) + row.w, 0.0, f32(size - 1u));";
const PLAIN_GRID_TEST: &str = "if frame.local_light_count.z == 0u {";
const GENERAL_CELL: &str = "let cell = fragment_light_cell(in.clip_position, in.world_position);";

/// `source` without the light grid: the counted loop over every light in
/// the plain case, every light (through the deprecated `light_tile`) in
/// the general one.
fn without_grid(source: &str) -> String {
    let source = patched(source, PLAIN_GRID_TEST, "if true {");
    patched(
        &source,
        GENERAL_CELL,
        "let cell = light_tile(in.clip_position);",
    )
}

/// `source` reading the light grid eight cells off along every axis.
fn grid_off_by_eight(source: &str) -> String {
    patched(
        source,
        GRID_CELL,
        "let x = clamp(dot(row.xyz, world_position) + row.w + 8.0, 0.0, f32(size - 1u));",
    )
}

/// Lights `lights` of [`ranged_light`] with partial ranges, light `lit`
/// `boost` times brighter and the others black (the grid is the same as
/// with all of them lit).
fn set_one_lit(engine: &mut Engine, lights: Range<usize>, shadows: bool, lit: usize, boost: f32) {
    let scene = engine.scene_mut();
    let handles: Vec<_> = scene.lights().map(|(h, _)| h).collect();
    for handle in handles {
        scene.remove_light(handle).expect("remove");
    }
    for i in lights {
        let mut light = ranged_light(i, shadows, Ranges::Partial);
        light.intensity *= if i == lit { boost } else { 0.0 };
        scene.add_light(light);
    }
}

/// Culling with the light grid changes no pixel: the shipped sources draw
/// the same as the sources that never read the grid, with 3 to 150 lights
/// (one and two 128-light texels per cell), MSAA 1 and 4, tiled lighting and
/// local shadows on and off, Lambert and PBR, and amplified: one light at
/// a time a million times brighter among 20 dark ones, no other light. A
/// grid read eight cells off differs on both the Lambert and the PBR half.
#[test]
fn light_grid_changes_no_pixel() {
    let Some(mut shipped) = engine_with(SIZE.0, SIZE.1, settings(1, false)) else {
        return;
    };
    let Some(mut reference) = engine_with(SIZE.0, SIZE.1, settings(1, false)) else {
        return;
    };
    let Some(mut broken) = engine_with(SIZE.0, SIZE.1, settings(1, false)) else {
        return;
    };
    scene(&mut shipped, Some((STANDARD_WGSL, PBR_WGSL)));
    let (standard, pbr) = (without_grid(STANDARD_WGSL), without_grid(PBR_WGSL));
    scene(&mut reference, Some((&standard, &pbr)));
    let (standard, pbr) = (
        grid_off_by_eight(STANDARD_WGSL),
        grid_off_by_eight(PBR_WGSL),
    );
    scene(&mut broken, Some((&standard, &pbr)));
    let mut culled = 0;
    let mut amplified_edges = 0;
    for samples in [1, 4] {
        for tiled in [false, true] {
            for shadows in [false, true] {
                for engine in [&mut shipped, &mut reference, &mut broken] {
                    engine.renderer_mut().set_settings(settings(samples, tiled));
                }
                let counts: &[usize] = if tiled {
                    &[3, 16, 20, 64, 150]
                } else {
                    &[3, 16]
                };
                let mut cases: Vec<(Range<usize>, Option<usize>)> =
                    counts.iter().map(|&n| (0..n, None)).collect();
                if samples == 1 {
                    cases.extend((0..20).map(|lit| (0..20, Some(lit))));
                }
                for (lights, lit) in cases {
                    let what = format!(
                        "{samples}x tiled={tiled} shadows={shadows} lights={lights:?} lit={lit:?}"
                    );
                    for engine in [&mut shipped, &mut reference] {
                        set_amplified(engine, lit.is_some());
                        match lit {
                            Some(lit) => {
                                set_one_lit(engine, lights.clone(), shadows, lit, AMPLIFIED)
                            }
                            None => set_ranged_lights(
                                engine,
                                lights.clone(),
                                shadows,
                                Ranges::Partial,
                                1.0,
                            ),
                        }
                    }
                    let (stats, image) = frame(&mut shipped);
                    let (reference_stats, expected) = frame(&mut reference);
                    let shaded = if tiled {
                        lights.len()
                    } else {
                        lights.len().min(16)
                    };
                    assert_eq!(stats.local_lights as usize, shaded, "{what}");
                    assert_eq!(stats.light_tiles, 64 * 64, "{what}: the grid is in use");
                    assert_eq!(
                        (stats.local_lights, stats.local_shadow_layers),
                        (
                            reference_stats.local_lights,
                            reference_stats.local_shadow_layers
                        ),
                        "{what}"
                    );
                    let n = differing(&image, &expected);
                    if n > 0 {
                        let name = what.replace([' ', '=', '.'], "-");
                        save_png(&format!("light-grid-{name}-shipped"), &image);
                        save_png(&format!("light-grid-{name}-ungridded"), &expected);
                    }
                    assert_eq!(n, 0, "{what}: {n} pixels differ without the grid");
                    if lit.is_some() {
                        let black = count(&image, |p| p[..3] == [0, 0, 0]);
                        let white = count(&image, |p| p[..3] == [255, 255, 255]);
                        if black > 0 && white > 0 {
                            amplified_edges += 1;
                        }
                    } else {
                        culled += 1;
                    }
                    // The comparison sees a grid read wrongly, in the loop
                    // this frame runs, in both shaders.
                    if lit.is_none() && lights.len() == 16 {
                        set_amplified(&mut broken, false);
                        set_ranged_lights(&mut broken, lights, shadows, Ranges::Partial, 1.0);
                        let (_, wrong) = frame(&mut broken);
                        let (left, right) = differing_halves(&wrong, &expected);
                        assert!(
                            left > 10 && right > 10,
                            "{what}: a grid eight cells off changes only {left} / {right} pixels"
                        );
                    }
                }
            }
        }
    }
    assert!(culled > 0);
    // Most amplified lights end in view.
    assert!(amplified_edges > 4 * 10, "{amplified_edges} of 80");
}
