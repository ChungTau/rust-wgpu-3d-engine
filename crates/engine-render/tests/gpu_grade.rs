//! Native colour-grading output, LUT validation and fallback.

mod common;

use common::*;
use engine_core::PixelFormat;
use engine_core::color::linear_to_srgb;
use engine_core::half::f32_to_f16_bits;
use engine_render::prelude::*;
use engine_render::{ColorGradeError, ColorGradeStatus, HDR_FORMAT, ToneMapping};

fn grade_engine(mapping: ToneMapping, samples: u32) -> Option<Engine> {
    engine_with(
        9,
        7,
        RenderSettings {
            sample_count: samples,
            tone_mapping: mapping,
            ..RenderSettings::default()
        },
    )
}

fn draw(engine: &mut Engine, format: wgpu::TextureFormat) -> [u8; 4] {
    let target = OffscreenTarget::new(engine.device(), 9, 7, format).unwrap();
    engine.render_to(&target).unwrap();
    let image = target.read_pixels(engine.device(), engine.queue()).unwrap();
    assert!(engine.take_errors().is_empty());
    px(&image, 4, 3)
}

fn srgb() -> wgpu::TextureFormat {
    wgpu::TextureFormat::Rgba8UnormSrgb
}

fn as_byte(linear: f32) -> u8 {
    (linear_to_srgb(linear) * 255.0).round() as u8
}

fn lut(edge: u32, mut texel: impl FnMut(u32, u32, u32) -> [u8; 4]) -> ImageData {
    let mut rgba = Vec::new();
    for green in 0..edge {
        for blue in 0..edge {
            for red in 0..edge {
                rgba.extend(texel(red, green, blue));
            }
        }
    }
    ImageData::new(edge * edge, edge, PixelFormat::Rgba8Unorm, rgba).unwrap()
}

fn bind(scene: &mut Scene, image: ImageData) -> TextureHandle {
    let texture = scene.add_texture(image, TextureOptions::NEAREST).unwrap();
    assert!(
        scene
            .set_color_grade_lut(Some(scene.scoped(texture)))
            .unwrap()
    );
    texture
}

fn trilinear(image: &ImageData, rgb: [f32; 3]) -> [u8; 3] {
    let edge = image.height;
    let span = |color: f32| {
        let coordinate = color.clamp(0.0, 1.0) * (edge - 1) as f32;
        let first = coordinate.floor() as u32;
        let weight = coordinate.fract();
        [(first, 1.0 - weight), ((first + 1).min(edge - 1), weight)]
    };
    let [rr, gg, bb] = rgb.map(span);
    let mut rgba = [0.0; 3];
    for (red, wr) in rr {
        for (green, wg) in gg {
            for (blue, wb) in bb {
                let i = ((green * image.width + blue * edge + red) * 4) as usize;
                for (channel, sum) in rgba.iter_mut().enumerate() {
                    *sum += f32::from(image.pixels[i + channel]) / 255.0 * wr * wg * wb;
                }
            }
        }
    }
    rgba.map(as_byte)
}

#[test]
fn exposure_stops_multiply_hdr_before_the_curve_and_identity_preserves_alpha() {
    let Some(mut engine) = grade_engine(ToneMapping::Reinhard, 4) else {
        return;
    };
    engine
        .scene_mut()
        .set_clear_color(Color::new(0.25, 0.5, 1.5, 0.375));
    let mut expected = Vec::new();
    for (stops, multiplier) in [(-1.0, 0.5), (0.0, 1.0), (1.0, 2.0)] {
        assert!(engine.scene_mut().set_exposure_stops(stops));
        let out = draw(&mut engine, srgb());
        assert!(
            near(
                out,
                [0.25_f32, 0.5, 1.5].map(|c| as_byte(c * multiplier / (1.0 + c * multiplier))),
                1
            ),
            "{out:?}"
        );
        assert_eq!(out[3], 96);
        expected.push(out);
    }
    assert!(!engine.scene_mut().set_exposure_stops(f32::NAN));
    assert!(!engine.scene_mut().set_exposure_stops(20.0));
    assert_eq!(engine.scene().exposure(), 2.0);
    let identity = lut(4, |r, g, b| [r as u8 * 85, g as u8 * 85, b as u8 * 85, 0]);
    bind(engine.scene_mut(), identity);
    for (stops, ungraded) in [-1.0, 0.0, 1.0].into_iter().zip(expected) {
        engine.scene_mut().set_exposure_stops(stops);
        let grade = draw(&mut engine, srgb());
        assert!(grade.iter().zip(ungraded).all(|(a, b)| a.abs_diff(b) <= 1));
        assert_eq!(grade[3], ungraded[3]);
        assert_eq!(
            engine.renderer().color_grade_report().status,
            ColorGradeStatus::Applied
        );
        assert_eq!(engine.renderer().color_grade_report().texture_bytes, 256);
    }
    // The output path keeps the same transfer function for an unorm target.
    assert_eq!(
        draw(&mut engine, wgpu::TextureFormat::Rgba8Unorm),
        draw(&mut engine, srgb())
    );
}

#[test]
fn a_blue_strip_interpolates_between_slices_and_matches_cpu_corners() {
    let Some(mut engine) = grade_engine(ToneMapping::Clamp, 1) else {
        return;
    };
    let image = lut(4, |r, g, b| {
        [
            (b * b * 23) as u8,
            (r * 63 + g * 11) as u8,
            (g * b * 22 + r * 7) as u8,
            0,
        ]
    });
    bind(engine.scene_mut(), image.clone());
    for input in [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.375, 0.625, 0.375],
        [0.8125, 0.25, 0.5],
        [1.5, 0.5, 0.625],
    ] {
        engine
            .scene_mut()
            .set_clear_color(Color::new(input[0], input[1], input[2], 0.5));
        let out = draw(&mut engine, srgb());
        let expected = trilinear(&image, input);
        assert!(
            near(out, expected, 2),
            "{input:?}: {out:?} versus {expected:?}"
        );
        assert_eq!(out[3], 128);
    }
}

#[test]
fn exact_lut_revision_rebinds_after_revalidation_and_removal_falls_back() {
    let Some(mut engine) = grade_engine(ToneMapping::Clamp, 1) else {
        return;
    };
    engine
        .scene_mut()
        .set_clear_color(Color::new(0.25, 0.5, 0.75, 0.25));
    let output = draw(&mut engine, srgb());
    let red = bind(engine.scene_mut(), lut(2, |_, _, _| [255, 0, 0, 0]));
    assert_eq!(draw(&mut engine, srgb()), [255, 0, 0, 64]);
    engine
        .scene_mut()
        .update_texture(red, lut(2, |_, _, _| [0, 0, 255, 255]))
        .unwrap();
    assert_eq!(draw(&mut engine, srgb()), output);
    assert_eq!(
        engine.renderer().color_grade_report().status,
        ColorGradeStatus::TextureChanged
    );

    let scene = engine.scene_mut();
    assert!(scene.set_color_grade_lut(Some(scene.scoped(red))).unwrap());
    assert_eq!(draw(&mut engine, srgb()), [0, 0, 255, 64]);
    engine.renderer_mut().trim();
    assert_eq!(draw(&mut engine, srgb()), [0, 0, 255, 64]);
    engine.recover_device().unwrap();
    assert_eq!(draw(&mut engine, srgb()), [0, 0, 255, 64]);

    let scene = engine.scene_mut();
    scene.remove_texture(red).unwrap();
    let replacement = scene
        .add_texture(lut(2, |_, _, _| [0, 255, 0, 255]), TextureOptions::NEAREST)
        .unwrap();
    assert_ne!(red, replacement);
    assert_eq!(draw(&mut engine, srgb()), output);
    assert_eq!(
        engine.renderer().color_grade_report().status,
        ColorGradeStatus::TextureUnavailable
    );
}

struct OwnOutput;

impl FrameHooks for OwnOutput {
    fn intermediate_format(&self) -> Option<wgpu::TextureFormat> {
        Some(HDR_FORMAT)
    }
}

#[test]
fn owned_output_and_disabled_tone_mapping_bypass_lut_work() {
    let Some(mut engine) = grade_engine(ToneMapping::None, 1) else {
        return;
    };
    engine
        .scene_mut()
        .set_clear_color(Color::new(0.25, 0.5, 0.75, 0.25));
    bind(engine.scene_mut(), lut(2, |_, _, _| [255, 0, 0, 255]));
    assert_ne!(draw(&mut engine, srgb()), [255, 0, 0, 64]);
    let disabled = engine.renderer().color_grade_report();
    assert_eq!(
        (disabled.status, disabled.texture_bytes),
        (ColorGradeStatus::ToneMappingDisabled, 0)
    );
    engine.renderer_mut().set_settings(RenderSettings {
        sample_count: 1,
        tone_mapping: ToneMapping::Clamp,
        ..RenderSettings::default()
    });
    engine.set_hooks(Box::new(OwnOutput));
    draw(&mut engine, srgb());
    let owned = engine.renderer().color_grade_report();
    assert_eq!(
        (owned.status, owned.texture_bytes),
        (ColorGradeStatus::CustomOutput, 0)
    );
}

fn float_lut(color: [f32; 4]) -> ImageData {
    ImageData::new(
        4,
        2,
        PixelFormat::Rgba16Float,
        (0..8)
            .flat_map(|_| {
                color
                    .into_iter()
                    .flat_map(|c| f32_to_f16_bits(c).to_le_bytes())
            })
            .collect(),
    )
    .unwrap()
}

#[test]
fn lut_validation_rejects_foreign_invalid_and_nonfinite_data() {
    let mut scene = Scene::new();
    let scopes = Scene::new();
    let valid = scene
        .add_texture(lut(2, |_, _, _| [10, 20, 30, 40]), TextureOptions::NEAREST)
        .unwrap();
    assert_eq!(
        scene.set_color_grade_lut(Some(scopes.scoped(valid))),
        Err(ColorGradeError::StaleTexture)
    );
    assert!(
        scene
            .set_color_grade_lut(Some(scene.scoped(valid)))
            .unwrap()
    );
    let bad_shape = ImageData::new(4, 3, PixelFormat::Rgba8Unorm, vec![0; 48]).unwrap();
    let bad_format = ImageData::new(4, 2, PixelFormat::Rgba8UnormSrgb, vec![0; 32]).unwrap();
    for (img, opts, error) in [
        (
            bad_shape,
            TextureOptions::NEAREST,
            ColorGradeError::InvalidShape,
        ),
        (
            bad_format,
            TextureOptions::NEAREST,
            ColorGradeError::InvalidFormat,
        ),
        (
            lut(2, |_, _, _| [0; 4]),
            TextureOptions::default(),
            ColorGradeError::InvalidShape,
        ),
        (
            float_lut([f32::INFINITY, 0.0, 1.0, 1.0]),
            TextureOptions::NEAREST,
            ColorGradeError::InvalidTexels,
        ),
        (
            float_lut([0.0, 0.0, 1.5, 1.0]),
            TextureOptions::NEAREST,
            ColorGradeError::InvalidTexels,
        ),
    ] {
        let handle = scene.add_texture(img, opts).unwrap();
        assert_eq!(
            scene.set_color_grade_lut(Some(scene.scoped(handle))),
            Err(error)
        );
        assert_eq!(scene.color_grade_lut(), Some(scene.scoped(valid)));
    }
}

#[test]
fn a_floating_point_strip_uses_the_ordinary_scene_texture_inventory() {
    let Some(mut engine) = grade_engine(ToneMapping::Clamp, 1) else {
        return;
    };
    engine
        .scene_mut()
        .set_clear_color(Color::new(0.125, 0.25, 0.5, 0.875));
    let image = float_lut([0.5, 0.25, 0.125, 0.0]);
    bind(engine.scene_mut(), image);
    let pixel = draw(&mut engine, srgb());
    assert!(near(pixel, [0.5, 0.25, 0.125].map(as_byte), 1));
    assert!(pixel[3].abs_diff(223) <= 1);
    assert_eq!(engine.renderer().color_grade_report().texture_bytes, 64);
    use engine_render::TextureOwner;
    let inventory = engine.sample_resource_inventory();
    let unique = inventory
        .textures
        .iter()
        .filter(|texture| {
            texture.owner == TextureOwner::Scene
                && texture.size.width == 4
                && texture.size.height == 2
                && texture.bytes == Some(64)
        })
        .count();
    assert_eq!(unique, 1);
}
