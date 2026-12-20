//! GPU tests of HDR rendering and tone mapping: the clamp mapping reproduces direct rendering,
//! every curve matches a CPU reference on sRGB and UNORM outputs, colours above 1 keep detail
//! only with a curve, hooks see the floating-point scene colour, and device recovery rebuilds the
//! pass.

mod common;

use common::*;
use engine_core::color::linear_to_srgb;
use engine_render::prelude::*;
use engine_render::{FrameHooks, HDR_FORMAT, RenderSettings, ToneMapping};

const SIZE: u32 = 16;

fn tone_engine(tone_mapping: ToneMapping) -> Option<Engine> {
    engine_with(
        SIZE,
        SIZE,
        RenderSettings {
            tone_mapping,
            ..RenderSettings::default()
        },
    )
}

/// One unlit quad of linear `color` filling the view.
fn fill(engine: &mut Engine, color: Color) {
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    let mesh = scene
        .add_mesh(primitives::quad(Vec2::splat(4.0)))
        .expect("mesh");
    let material = scene
        .add_material(Material::unlit(color))
        .expect("material");
    scene.add_node(Node::new(mesh, material));
}

/// The centre pixel rendered into a new target of `format`.
fn centre(engine: &mut Engine, format: wgpu::TextureFormat) -> [u8; 4] {
    let target = OffscreenTarget::new(engine.device(), SIZE, SIZE, format).expect("target");
    engine.render_to(&target).expect("render");
    let image = target
        .read_pixels(engine.device(), engine.queue())
        .expect("pixels");
    let errors = engine.take_errors();
    assert!(errors.is_empty(), "{errors:?}");
    px(&image, SIZE / 2, SIZE / 2)
}

// CPU references of the WGSL curves.

fn reinhard(c: f32) -> f32 {
    c / (1.0 + c)
}

fn aces(c: f32) -> f32 {
    let c = c * 0.6;
    ((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)).clamp(0.0, 1.0)
}

fn neutral(color: [f32; 3]) -> [f32; 3] {
    let start = 0.8 - 0.04;
    let desaturation = 0.15;
    let x = color[0].min(color[1]).min(color[2]);
    let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
    let mut c = color.map(|v| v - offset);
    let peak = c[0].max(c[1]).max(c[2]);
    if peak < start {
        return c.map(|v| v.clamp(0.0, 1.0));
    }
    let d = 1.0 - start;
    let new_peak = 1.0 - d * d / (peak + d - start);
    c = c.map(|v| v * new_peak / peak);
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    c.map(|v| (v + (new_peak - v) * g).clamp(0.0, 1.0))
}

fn reference(mapping: ToneMapping, color: [f32; 3]) -> [f32; 3] {
    match mapping {
        ToneMapping::None | ToneMapping::Clamp => color.map(|v| v.clamp(0.0, 1.0)),
        ToneMapping::Reinhard => color.map(reinhard),
        ToneMapping::Aces => color.map(aces),
        ToneMapping::Neutral => neutral(color),
    }
}

fn to_bytes(linear: [f32; 3]) -> [u8; 3] {
    linear.map(|v| (linear_to_srgb(v) * 255.0).round() as u8)
}

#[test]
fn clamp_mapping_matches_direct_rendering() {
    let color = Color::rgb(0.1, 0.5, 0.9);
    for format in [
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Rgba8Unorm,
    ] {
        let Some(mut direct) = tone_engine(ToneMapping::None) else {
            return;
        };
        let Some(mut mapped) = tone_engine(ToneMapping::Clamp) else {
            return;
        };
        fill(&mut direct, color);
        fill(&mut mapped, color);
        let (a, b) = (centre(&mut direct, format), centre(&mut mapped, format));
        assert!(near(a, [b[0], b[1], b[2]], 1), "{format:?}: {a:?} vs {b:?}");
    }
}

#[test]
fn curves_match_a_cpu_reference() {
    let linear = [4.0, 1.0, 0.25];
    let exposure = 1.5;
    let exposed = linear.map(|v| v * exposure);
    for mapping in [
        ToneMapping::Clamp,
        ToneMapping::Reinhard,
        ToneMapping::Aces,
        ToneMapping::Neutral,
    ] {
        let Some(mut engine) = tone_engine(mapping) else {
            return;
        };
        fill(&mut engine, Color::rgb(linear[0], linear[1], linear[2]));
        assert!(engine.scene_mut().set_exposure(exposure));
        let expected = to_bytes(reference(mapping, exposed));
        for format in [
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureFormat::Rgba8Unorm,
        ] {
            let pixel = centre(&mut engine, format);
            assert!(
                near(pixel, expected, 2),
                "{mapping:?} {format:?}: {pixel:?}, expected ~{expected:?}"
            );
            assert_eq!(pixel[3], 255);
        }
    }
}

#[test]
fn bright_colours_keep_detail_only_with_a_curve() {
    let bright = Color::rgb(4.0, 2.0, 1.0);
    let Some(mut direct) = tone_engine(ToneMapping::None) else {
        return;
    };
    fill(&mut direct, bright);
    let clipped = centre(&mut direct, wgpu::TextureFormat::Rgba8UnormSrgb);
    assert_eq!(&clipped[..3], &[255, 255, 255], "{clipped:?}");

    let Some(mut mapped) = tone_engine(ToneMapping::Reinhard) else {
        return;
    };
    fill(&mut mapped, bright);
    let kept = centre(&mut mapped, wgpu::TextureFormat::Rgba8UnormSrgb);
    assert!(
        kept[0] > kept[1] && kept[1] > kept[2] && kept[0] < 255,
        "{kept:?}"
    );
}

#[derive(Default)]
struct Probe {
    intermediate: Option<wgpu::TextureFormat>,
    seen: Vec<(wgpu::TextureFormat, wgpu::TextureFormat)>,
}

impl FrameHooks for Probe {
    fn intermediate_format(&self) -> Option<wgpu::TextureFormat> {
        self.intermediate
    }

    fn after_main_pass(&mut self, ctx: &mut FrameContext<'_>) {
        self.seen.push((ctx.scene_color_format, ctx.output_format));
    }
}

#[test]
fn hooks_see_the_hdr_scene_colour() {
    let Some(mut engine) = tone_engine(ToneMapping::Aces) else {
        return;
    };
    fill(&mut engine, Color::rgb(0.5, 0.5, 0.5));
    engine.set_hooks(Box::new(Probe::default()));
    let target = OffscreenTarget::new(
        engine.device(),
        SIZE,
        SIZE,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .expect("target");
    let stats = engine.render_to(&target).expect("render");
    assert_eq!(stats.sample_count, engine.sample_count());
    assert!(stats.sample_count > 1, "MSAA resolves into the HDR texture");
    let probe = engine.hooks_mut::<Probe>().expect("probe");
    assert_eq!(
        probe.seen,
        vec![(HDR_FORMAT, wgpu::TextureFormat::Rgba8UnormSrgb)]
    );

    // Hooks with an intermediate format of their own keep it: the output is theirs.
    engine.set_hooks(Box::new(Probe {
        intermediate: Some(wgpu::TextureFormat::Rgba8Unorm),
        seen: Vec::new(),
    }));
    engine.render_to(&target).expect("render");
    let probe = engine.hooks_mut::<Probe>().expect("probe");
    assert_eq!(
        probe.seen,
        vec![(
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8UnormSrgb
        )]
    );
}

#[test]
fn tone_mapping_survives_device_recovery() {
    let Some(mut engine) = tone_engine(ToneMapping::Reinhard) else {
        return;
    };
    fill(&mut engine, Color::rgb(3.0, 1.0, 0.5));
    let before = centre(&mut engine, wgpu::TextureFormat::Rgba8UnormSrgb);
    engine.recover_device().expect("recover");
    let after = centre(&mut engine, wgpu::TextureFormat::Rgba8UnormSrgb);
    assert_eq!(before, after);
    assert_eq!(
        &before[..3],
        &to_bytes(reference(ToneMapping::Reinhard, [3.0, 1.0, 0.5]))
    );
}
