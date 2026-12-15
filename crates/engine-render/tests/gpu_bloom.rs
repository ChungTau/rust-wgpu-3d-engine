//! GPU tests of bloom: off by default and without tone mapping; on a uniform field it adds exactly
//! intensity × the part above the threshold (after exposure, with the soft knee, keeping hue);
//! around a bright spot the glow is symmetric, falls off with distance and widens with the radius;
//! nothing below the threshold glows; and the chain follows the target size, MSAA and device
//! recovery.

mod common;

use common::*;
use engine_core::color::linear_to_srgb;
use engine_render::prelude::*;
use engine_render::{Bloom, RenderSettings, RenderStats, ToneMapping, MAX_BLOOM_LEVELS};

const SIZE: u32 = 64;
const MID: u32 = SIZE / 2;

fn bloom_engine(tone_mapping: ToneMapping, sample_count: u32) -> Option<Engine> {
    let mut engine = engine_with(
        SIZE,
        SIZE,
        RenderSettings {
            tone_mapping,
            sample_count,
            ..RenderSettings::default()
        },
    )?;
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    Some(engine)
}

/// An unlit square of linear `color`, `size` world units wide (the view is
/// 2 units across), at the centre.
fn square(engine: &mut Engine, color: Color, size: f32) {
    let scene = engine.scene_mut();
    let mesh = scene
        .add_mesh(primitives::quad(Vec2::splat(size)))
        .expect("mesh");
    let material = scene
        .add_material(Material::unlit(color))
        .expect("material");
    scene.add_node(Node::new(mesh, material));
}

fn render_sized(engine: &mut Engine, width: u32, height: u32) -> (RenderStats, ImageData) {
    let target = OffscreenTarget::new(
        engine.device(),
        width,
        height,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .expect("target");
    let stats = engine.render_to(&target).expect("render");
    let image = target
        .read_pixels(engine.device(), engine.queue())
        .expect("pixels");
    let errors = engine.take_errors();
    assert!(errors.is_empty(), "{errors:?}");
    (stats, image)
}

fn render_stats(engine: &mut Engine) -> (RenderStats, ImageData) {
    render_sized(engine, SIZE, SIZE)
}

fn to_bytes(c: [f32; 3]) -> [u8; 3] {
    c.map(|v| (linear_to_srgb(v.clamp(0.0, 1.0)) * 255.0).round() as u8)
}

#[track_caller]
fn assert_close(pixel: [u8; 4], expected: [f32; 3], tolerance: u8) {
    let expected = to_bytes(expected);
    assert!(
        near(pixel, expected, tolerance),
        "{pixel:?}, expected ~{expected:?}"
    );
}

fn hard(intensity: f32, threshold: f32) -> Bloom {
    Bloom {
        intensity,
        threshold,
        knee: 0.0,
        radius: 1.0,
    }
}

#[test]
fn bloom_is_off_by_default() {
    let Some(mut engine) = bloom_engine(ToneMapping::Reinhard, 1) else {
        return;
    };
    assert!(engine.scene().bloom().is_none());
    square(&mut engine, Color::rgb(20.0, 20.0, 20.0), 0.25);
    let (stats, image) = render_stats(&mut engine);
    assert_eq!(stats.bloom_levels, 0);
    assert_eq!(px(&image, MID + 12, MID), [0, 0, 0, 255]);
}

#[test]
fn a_uniform_field_gains_intensity_times_its_excess() {
    // (colour, exposure, bloom, tone mapping, expected linear output)
    let reinhard = |c: f32| c / (1.0 + c);
    let cases = [
        // 0.6 is 0.1 above the threshold: + 1 × 0.1.
        (
            [0.6, 0.6, 0.6],
            1.0,
            hard(1.0, 0.5),
            ToneMapping::Clamp,
            [0.7; 3],
        ),
        // The excess keeps the hue: (0.9, 0.3, 0.1) × (0.9 - 0.6) / 0.9.
        (
            [0.9, 0.3, 0.1],
            1.0,
            hard(1.0, 0.6),
            ToneMapping::Clamp,
            [1.0, 0.4, 0.1 + 0.1 / 3.0],
        ),
        // Exposure first: 1.0 × 0.8 = 0.8, + 0.5 × 0.3.
        (
            [1.0, 1.0, 1.0],
            0.8,
            hard(0.5, 0.5),
            ToneMapping::Reinhard,
            [reinhard(0.95); 3],
        ),
        // The soft knee below the threshold: (0.7 - 1 + 0.5)² / (4 × 0.5).
        (
            [0.7, 0.7, 0.7],
            1.0,
            Bloom {
                intensity: 1.0,
                threshold: 1.0,
                knee: 0.5,
                radius: 1.0,
            },
            ToneMapping::Clamp,
            [0.72; 3],
        ),
    ];
    for (color, exposure, bloom, tone_mapping, expected) in cases {
        let Some(mut engine) = bloom_engine(tone_mapping, 1) else {
            return;
        };
        let [r, g, b] = color;
        square(&mut engine, Color::rgb(r, g, b), 4.0);
        let scene = engine.scene_mut();
        scene.set_exposure(exposure);
        assert!(scene.set_bloom(Some(bloom)));
        let (stats, image) = render_stats(&mut engine);
        assert_eq!(stats.bloom_levels, 4);
        // The centre and a corner: the field is uniform up to the edges.
        for (x, y) in [(MID, MID), (0, 0), (SIZE - 1, SIZE - 1)] {
            let pixel = px(&image, x, y);
            assert!(
                near(pixel, to_bytes(expected), 2),
                "{color:?} at ({x}, {y}): {pixel:?}, expected ~{:?}",
                to_bytes(expected)
            );
        }
    }
}

/// Brightness of the row through the centre, from the centre rightwards.
fn glow_row(engine: &mut Engine) -> Vec<f32> {
    let (_, image) = render_stats(engine);
    (MID..SIZE)
        .map(|x| brightness(px(&image, x, MID)))
        .collect()
}

fn spot_engine(bloom: Option<Bloom>) -> Option<Engine> {
    let mut engine = bloom_engine(ToneMapping::Reinhard, 1)?;
    // 4 pixels wide.
    square(&mut engine, Color::rgb(30.0, 30.0, 30.0), 0.125);
    engine.scene_mut().set_bloom(bloom);
    Some(engine)
}

#[test]
fn glow_spreads_symmetrically_and_fades_with_distance() {
    let Some(mut engine) = spot_engine(Some(Bloom::default())) else {
        return;
    };
    let (_, image) = render_stats(&mut engine);
    // Left and right, up and down match (the spot covers pixels 30..34).
    for d in [4, 8, 14] {
        let right = brightness(px(&image, MID + 1 + d, MID));
        let left = brightness(px(&image, MID - 2 - d, MID));
        let down = brightness(px(&image, MID, MID + 1 + d));
        assert!((right - left).abs() <= 2.0, "{d}: {right} vs {left}");
        assert!((right - down).abs() <= 2.0, "{d}: {right} vs {down}");
    }
    let row = glow_row(&mut engine);
    // Lit beyond the spot, and darker further away.
    assert!(row[6] > 10.0, "{row:?}");
    assert!(row[6] > row[12] && row[12] > row[24], "{row:?}");
    assert!(row[24] > 0.0, "{row:?}");

    // Without bloom, the same pixels are black.
    let Some(mut plain) = spot_engine(None) else {
        return;
    };
    let row = glow_row(&mut plain);
    assert!(row[4..].iter().all(|&b| b == 0.0), "{row:?}");
    // Turned on after frames without it, the glow appears.
    plain.scene_mut().set_bloom(Some(Bloom::default()));
    let row = glow_row(&mut plain);
    assert!(row[6] > 10.0, "{row:?}");
}

#[test]
fn a_larger_radius_moves_the_glow_outwards() {
    let row = |radius: f32| {
        let mut engine = spot_engine(Some(Bloom {
            radius,
            intensity: 1.0,
            ..Bloom::default()
        }))?;
        Some(glow_row(&mut engine))
    };
    let (Some(narrow), Some(wide)) = (row(0.5), row(2.0)) else {
        return;
    };
    // Dimmer next to the spot, brighter far from it.
    assert!(narrow[4] > wide[4] + 15.0, "{narrow:?}\n{wide:?}");
    assert!(wide[28] > narrow[28] + 5.0, "{narrow:?}\n{wide:?}");
}

#[test]
fn nothing_below_the_threshold_glows() {
    let Some(mut engine) = bloom_engine(ToneMapping::Clamp, 1) else {
        return;
    };
    square(&mut engine, Color::rgb(0.9, 0.9, 0.9), 0.5);
    engine.scene_mut().set_bloom(Some(hard(1.0, 1.0)));
    let (stats, image) = render_stats(&mut engine);
    assert!(stats.bloom_levels > 0);
    assert_close(px(&image, MID, MID), [0.9; 3], 1);
    assert_eq!(px(&image, MID + 12, MID), [0, 0, 0, 255]);
}

#[test]
fn bloom_needs_tone_mapping() {
    let Some(mut engine) = bloom_engine(ToneMapping::None, 1) else {
        return;
    };
    square(&mut engine, Color::rgb(20.0, 20.0, 20.0), 0.25);
    engine.scene_mut().set_bloom(Some(Bloom::default()));
    let (stats, image) = render_stats(&mut engine);
    assert_eq!(stats.bloom_levels, 0);
    assert_eq!(px(&image, MID + 12, MID), [0, 0, 0, 255]);
    // Turning tone mapping on brings it in.
    let mut settings = engine.renderer().settings();
    settings.tone_mapping = ToneMapping::Reinhard;
    engine.renderer_mut().set_settings(settings);
    let (stats, image) = render_stats(&mut engine);
    assert_eq!(stats.bloom_levels, 4);
    assert!(brightness(px(&image, MID + 12, MID)) > 10.0);
}

#[test]
fn the_chain_follows_size_msaa_and_device_recovery() {
    let Some(mut engine) = bloom_engine(ToneMapping::Aces, 4) else {
        return;
    };
    square(&mut engine, Color::rgb(10.0, 6.0, 2.0), 0.25);
    engine.scene_mut().set_bloom(Some(Bloom::default()));
    let (stats, before) = render_stats(&mut engine);
    assert_eq!(stats.bloom_levels, 4);
    for (w, h, levels) in [(200, 100, 4), (2048, 2048, MAX_BLOOM_LEVELS), (3, 2, 1)] {
        let (stats, image) = render_sized(&mut engine, w, h);
        assert_eq!(stats.bloom_levels, levels, "{w}x{h}");
        if h >= 64 {
            assert!(brightness(px(&image, w / 2, h / 2)) > 200.0, "{w}x{h}");
        }
    }
    engine.recover_device().expect("recover");
    let (_, after) = render_stats(&mut engine);
    assert_eq!(before.pixels, after.pixels);
    // Removing it leaves no glow behind.
    engine.scene_mut().set_bloom(None);
    let (stats, image) = render_stats(&mut engine);
    assert_eq!(stats.bloom_levels, 0);
    assert_eq!(px(&image, MID + 12, MID), [0, 0, 0, 255]);
}

#[test]
fn invalid_blooms_are_refused() {
    let mut scene = Scene::new();
    for bad in [
        Bloom {
            intensity: -1.0,
            ..Bloom::default()
        },
        Bloom {
            threshold: f32::NAN,
            ..Bloom::default()
        },
        Bloom {
            knee: -0.1,
            ..Bloom::default()
        },
        Bloom {
            radius: 0.1,
            ..Bloom::default()
        },
        Bloom {
            radius: 5.0,
            ..Bloom::default()
        },
    ] {
        assert!(!scene.set_bloom(Some(bad)), "{bad:?}");
    }
    assert!(scene.set_bloom(Some(Bloom::default())));
    assert!(!scene.set_bloom(Some(Bloom::default())));
    assert!(scene.set_bloom(None));
}

/// Glow 12 pixels right of a bright square of `pixels × pixels` pixels
/// centred on pixel (32, 32) (its top-left corner there for even sizes),
/// each of brightness `value`.
fn square_glow(value: f32, pixels: u32) -> Option<f32> {
    let mut engine = bloom_engine(ToneMapping::Clamp, 1)?;
    let scene = engine.scene_mut();
    let texel = 2.0 / SIZE as f32;
    let mesh = scene
        .add_mesh(primitives::quad(Vec2::splat(texel * pixels as f32)))
        .expect("mesh");
    let material = scene
        .add_material(Material::unlit(Color::rgb(value, value, value)))
        .expect("material");
    let offset = if pixels % 2 == 1 { texel / 2.0 } else { 0.0 };
    scene.add_node(
        Node::new(mesh, material)
            .with_transform(Mat4::from_translation(Vec3::new(offset, -offset, 0.0))),
    );
    scene.set_bloom(Some(Bloom {
        intensity: 1.0,
        ..Bloom::default()
    }));
    let (_, image) = render_stats(&mut engine);
    assert!(brightness(px(&image, MID, MID)) > 250.0);
    Some(brightness(px(&image, MID + 12, MID)))
}

#[test]
fn single_bright_pixels_do_not_flare() {
    // The same light in one pixel or spread over 4 × 4: a linear blur makes
    // them glow alike far away, but the first level weights each 2x2 box by
    // 1 / (1 + luminance) (Karis average), so the lone pixel glows less.
    let (Some(lone), Some(spread)) = (square_glow(1600.0, 1), square_glow(100.0, 4)) else {
        return;
    };
    assert!(spread > 0.0, "{spread}");
    // Without the weights both measure about the same.
    assert!(lone + 15.0 < spread, "lone {lone}, spread {spread}");
}
