//! Mobile AO and bloom quality options, tested with real GPU prepass depth and readback.

mod common;

use common::*;
use engine_core::{AmbientLight, Camera, DirectionalLight};
use engine_render::prelude::*;
use engine_render::shader::SHADER_PRELUDE;
use engine_render::{
    AmbientOcclusion, Bloom, FramePass, FrameResource, MAX_BLOOM_LEVELS, PostProcessQuality,
    RenderStats, ResourceBudget, SsaoResolution, TextureOwner, ToneMapping,
};

const CREASE: Vec3 = Vec3::new(0.0, 0.0, 0.56);
const OPEN: Vec3 = Vec3::new(1.6, 0.0, 1.2);

fn camera(orthographic: bool) -> Camera {
    let camera = if orthographic {
        Camera::orthographic(4.0, 0.1, 50.0)
    } else {
        Camera::default()
    };
    camera.looking_at(Vec3::new(0.0, 2.5, 3.5), Vec3::new(0.0, 0.3, 0.0), Vec3::Y)
}

fn setup_ao(samples: u32, orthographic: bool) -> Option<Engine> {
    let mut engine = engine_with(
        95,
        63,
        RenderSettings {
            sample_count: samples,
            ..RenderSettings::default()
        },
    )?;
    let scene = engine.scene_mut();
    scene.set_camera(camera(orthographic));
    scene.set_directional(DirectionalLight::new(Vec3::NEG_Y, Color::WHITE, 0.0));
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.6));
    engine.renderer_mut().set_frame_diagnostics_enabled(true);
    Some(engine)
}

fn add(engine: &mut Engine, mesh: MeshData, material: Material, transform: Mat4) {
    let scene = engine.scene_mut();
    let mesh = scene.add_mesh(mesh).unwrap();
    let material = scene.add_material(material).unwrap();
    scene.add_node(Node::new(mesh, material).with_transform(transform));
}

fn populate(engine: &mut Engine) {
    add(
        engine,
        primitives::plane(Vec2::splat(12.0), 1),
        Material::lit(Color::WHITE),
        Mat4::IDENTITY,
    );
    add(
        engine,
        primitives::cube(1.0),
        Material::lit(Color::WHITE),
        Mat4::from_translation(Vec3::Y * 0.5),
    );
}

fn draw(engine: &mut Engine, width: u32, height: u32) -> (ImageData, RenderStats) {
    let output = OffscreenTarget::new(
        engine.device(),
        width,
        height,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .unwrap();
    let stats = engine.render_to(&output).unwrap();
    let image = output.read_pixels(engine.device(), engine.queue()).unwrap();
    let errors = engine.take_errors();
    assert!(errors.is_empty(), "{errors:?}");
    (image, stats)
}

fn at(engine: &Engine, image: &ImageData, point: Vec3) -> [u8; 4] {
    let (x, y) = project(engine.scene().camera(), point, image.width, image.height);
    px(image, x, y)
}

fn quality(engine: &mut Engine, ao: SsaoResolution, bloom: u32) {
    engine
        .renderer_mut()
        .set_post_process_quality(PostProcessQuality {
            ambient_occlusion: ao,
            bloom_max_levels: bloom,
        });
}

#[test]
fn half_resolution_saves_raw_bytes_and_keeps_creases_on_odd_viewports() {
    for (samples, ortho) in [(1, false), (4, false), (1, true), (4, true)] {
        let Some(mut engine) = setup_ao(samples, ortho) else {
            return;
        };
        populate(&mut engine);
        let (off, _) = draw(&mut engine, 95, 63);
        engine
            .scene_mut()
            .set_ambient_occlusion(Some(AmbientOcclusion::default()));

        let (full, stats) = draw(&mut engine, 95, 63);
        assert_eq!(stats.sample_count, samples);
        assert_eq!(stats.ambient_occlusion_passes, 2);
        let full_work = engine
            .renderer()
            .post_process_report()
            .ambient_occlusion
            .unwrap();
        assert_eq!(full_work.resolution, SsaoResolution::Full);
        assert_eq!(
            (full_work.raw_bytes, full_work.output_bytes),
            (23_940, 23_940)
        );
        let diagnostics = engine.renderer().frame_diagnostics().unwrap();
        let blur = diagnostics
            .passes()
            .iter()
            .find(|pass| pass.kind == FramePass::AmbientOcclusionBlur)
            .unwrap();
        assert!(!blur.reads.contains(FrameResource::Depth));

        quality(&mut engine, SsaoResolution::Half, MAX_BLOOM_LEVELS);
        let (half, stats) = draw(&mut engine, 95, 63);
        assert_eq!(stats.ambient_occlusion_passes, 2);
        let half_work = engine
            .renderer()
            .post_process_report()
            .ambient_occlusion
            .unwrap();
        assert_eq!(half_work.depth_extent, [95, 63]);
        assert_eq!(half_work.raw_extent, [48, 32]);
        assert_eq!(half_work.output_extent, [95, 63]);
        assert_eq!(
            (half_work.raw_bytes, half_work.output_bytes),
            (6_144, 23_940)
        );
        let inventory = engine.sample_resource_inventory();
        let mut bytes: Vec<_> = inventory
            .textures
            .iter()
            .filter(|t| t.owner == TextureOwner::AmbientOcclusion)
            .map(|t| t.bytes.unwrap())
            .collect();
        bytes.sort_unstable();
        assert_eq!(bytes, [6_144, 23_940]);

        let diagnostics = engine.renderer().frame_diagnostics().unwrap();
        let blur = diagnostics
            .passes()
            .iter()
            .find(|pass| pass.kind == FramePass::AmbientOcclusionBlur)
            .unwrap();
        assert!(blur.reads.contains(FrameResource::Depth));
        assert!(blur.reads.contains(FrameResource::RawAmbientOcclusion));
        let crease = [
            at(&engine, &off, CREASE),
            at(&engine, &full, CREASE),
            at(&engine, &half, CREASE),
        ];
        assert!(
            brightness(crease[2]) < brightness(crease[0]) * 0.95,
            "{samples}x, ortho={ortho}: {crease:?}"
        );
        assert_eq!(at(&engine, &half, OPEN), at(&engine, &off, OPEN));
        println!("{samples}x ortho={ortho} depth crease no AO/full/half = {crease:?}");

        quality(&mut engine, SsaoResolution::Full, MAX_BLOOM_LEVELS);
        assert_eq!(draw(&mut engine, 95, 63).0.pixels, full.pixels);
    }
}

#[test]
fn a_near_surface_over_the_crease_receives_no_back_surface_visibility() {
    let Some(mut engine) = setup_ao(1, false) else {
        return;
    };
    populate(&mut engine);
    let toward = (camera(false).position() - CREASE).normalize();
    let position = CREASE + toward * 1.6;
    add(
        &mut engine,
        primitives::plane(Vec2::new(0.7, 0.13), 1),
        Material::lit(Color::rgb(0.5, 0.5, 1.0)),
        Mat4::from_translation(position)
            * Mat4::from_quat(Quat::from_rotation_arc(Vec3::Y, toward)),
    );
    let (off, _) = draw(&mut engine, 95, 63);
    quality(&mut engine, SsaoResolution::Half, MAX_BLOOM_LEVELS);
    engine
        .scene_mut()
        .set_ambient_occlusion(Some(AmbientOcclusion::default()));
    let (half, _) = draw(&mut engine, 95, 63);
    let mut foreground = 0;
    for (old, new) in off
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(half.pixels.as_chunks::<4>().0)
    {
        if u16::from(old[2]) > u16::from(old[0]) + 40 {
            foreground += 1;
            assert!(
                old.iter().zip(new).all(|(a, b)| a.abs_diff(*b) <= 1),
                "{old:?} -> {new:?}"
            );
        }
    }
    assert!(foreground >= 20, "covered foreground pixels: {foreground}");
}

const PROBE: &str = "
@vertex
fn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(position.xy, 0.0, 1.0);
}
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let sample = textureLoad(ambient_occlusion_map, vec2<i32>(frag.xy), 0);
    let valid = select(0.0, 1.0, sample.g >= 0.0);
    return encode_output(vec4<f32>(sample.r, valid, 0.0, 1.0));
}
";

#[test]
fn partial_footprints_and_the_invalid_background_marker_survive_resize_and_trim() {
    let Some(mut engine) = setup_ao(4, true) else {
        return;
    };
    engine.scene_mut().set_camera(ortho_camera());
    quality(&mut engine, SsaoResolution::Half, MAX_BLOOM_LEVELS);
    engine
        .scene_mut()
        .set_ambient_occlusion(Some(AmbientOcclusion::default()));
    let probe = engine
        .scene_mut()
        .add_shader("AO texture probe", &format!("{SHADER_PRELUDE}\n{PROBE}"))
        .unwrap();
    add(
        &mut engine,
        primitives::quad(Vec2::splat(2.0)),
        Material::custom(probe),
        Mat4::IDENTITY,
    );
    // Orthographic width = 2 × aspect; on a five-by-three output this
    // covers the partial bottom-right footprint, next to clear depth.
    add(
        &mut engine,
        primitives::quad(Vec2::splat(0.7)),
        Material::lit(Color::WHITE),
        Mat4::from_translation(Vec3::new(4.0 / 3.0, -2.0 / 3.0, 0.0)),
    );
    let (odd, _) = draw(&mut engine, 5, 3);
    assert_eq!(px(&odd, 4, 2), [255, 255, 0, 255], "partial footprint");
    assert_eq!(px(&odd, 3, 2), [255, 0, 0, 255], "clear neighbor");
    assert_eq!(px(&odd, 4, 1), [255, 0, 0, 255], "clear neighbor");
    let odd_work = engine
        .renderer()
        .post_process_report()
        .ambient_occlusion
        .unwrap();
    assert_eq!(odd_work.raw_extent, [3, 2]);

    let (tiny, _) = draw(&mut engine, 1, 1);
    assert_eq!(px(&tiny, 0, 0), [255, 0, 0, 255]);
    add(
        &mut engine,
        primitives::quad(Vec2::splat(1.9)),
        Material::lit(Color::WHITE),
        Mat4::IDENTITY,
    );
    let (tiny, _) = draw(&mut engine, 1, 1);
    assert_eq!(
        px(&tiny, 0, 0),
        [255, 255, 0, 255],
        "single covered pixel has a finite result"
    );
    let tiny_work = engine
        .renderer()
        .post_process_report()
        .ambient_occlusion
        .unwrap();
    assert_eq!(
        (
            tiny_work.raw_extent,
            tiny_work.raw_bytes,
            tiny_work.output_bytes
        ),
        ([1, 1], 4, 4)
    );
    engine.renderer_mut().trim();
    assert_eq!(draw(&mut engine, 1, 1).0.pixels, tiny.pixels);
    engine.recover_device().unwrap();
    assert_eq!(draw(&mut engine, 1, 1).0.pixels, tiny.pixels);
}

#[test]
fn bloom_caps_existing_mips_and_reports_allocated_bytes_and_passes() {
    let Some(mut engine) = engine_with(
        128,
        128,
        RenderSettings {
            sample_count: 1,
            tone_mapping: ToneMapping::Reinhard,
            ..RenderSettings::default()
        },
    ) else {
        return;
    };
    engine.scene_mut().set_camera(ortho_camera());
    add(
        &mut engine,
        primitives::quad(Vec2::splat(0.24)),
        Material::unlit(Color::rgb(8.0, 4.0, 3.0)),
        Mat4::IDENTITY,
    );
    engine.renderer_mut().set_frame_diagnostics_enabled(true);
    let (off, _) = draw(&mut engine, 128, 128);
    assert!(engine.renderer().post_process_report().bloom.is_none());
    engine.scene_mut().set_bloom(Some(Bloom {
        intensity: 0.8,
        ..Bloom::default()
    }));
    let mut full = None;
    for (requested, expected, bytes) in [
        (MAX_BLOOM_LEVELS, 5, 43648),
        (2, 2, 40960),
        (0, 1, 32768),
        (u32::MAX, 5, 43648),
    ] {
        quality(&mut engine, SsaoResolution::Full, requested);
        let (image, stats) = draw(&mut engine, 128, 128);
        assert_eq!(stats.bloom_levels, expected);
        let work = engine.renderer().post_process_report().bloom.unwrap();
        assert_eq!(
            (work.base_extent, work.levels, work.texture_bytes),
            ([64, 64], expected, bytes)
        );
        let frame = engine.renderer().frame_diagnostics().unwrap();
        let passes = frame
            .passes()
            .iter()
            .filter(|pass| {
                matches!(
                    pass.kind,
                    FramePass::BloomPrefilter
                        | FramePass::BloomDownsample
                        | FramePass::BloomUpsample
                )
            })
            .map(|pass| pass.count)
            .sum::<u32>();
        assert_eq!(passes, 2 * expected - 1);
        let inventory = engine.sample_resource_inventory();
        assert!(
            inventory
                .textures
                .iter()
                .any(|t| t.owner == TextureOwner::PostProcessing
                    && t.mip_levels == expected
                    && t.size.width == 64
                    && t.bytes == Some(bytes))
        );
        assert_ne!(image.pixels, off.pixels);
        if requested == MAX_BLOOM_LEVELS {
            full = Some(image.pixels);
        } else if requested == u32::MAX {
            assert_eq!(Some(image.pixels), full);
        }
    }
    quality(&mut engine, SsaoResolution::Full, 2);
    let (small, stats) = draw(&mut engine, 1, 1);
    assert_eq!(stats.bloom_levels, 1);
    assert_eq!(
        engine
            .renderer()
            .post_process_report()
            .bloom
            .unwrap()
            .texture_bytes,
        8
    );
    engine.renderer_mut().trim();
    assert_eq!(draw(&mut engine, 1, 1).0.pixels, small.pixels);
}

fn budget_for_current_work(engine: &mut Engine) -> u64 {
    engine
        .device()
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let inventory = engine.sample_resource_inventory();
    inventory.ordinary.gpu
        - inventory
            .textures
            .iter()
            .filter(|t| t.owner == TextureOwner::Offscreen)
            .filter_map(|t| t.bytes)
            .sum::<u64>()
}

#[test]
fn the_gpu_budget_admits_stable_half_ao_and_rejects_overlapping_full_targets() {
    let Some(mut engine) = setup_ao(1, false) else {
        return;
    };
    populate(&mut engine);
    quality(&mut engine, SsaoResolution::Half, MAX_BLOOM_LEVELS);
    engine
        .scene_mut()
        .set_ambient_occlusion(Some(AmbientOcclusion::default()));
    let (half, _) = draw(&mut engine, 95, 63);
    let budget = budget_for_current_work(&mut engine);
    engine.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(budget),
        ..ResourceBudget::default()
    });
    assert_eq!(draw(&mut engine, 95, 63).0.pixels, half.pixels);

    quality(&mut engine, SsaoResolution::Full, MAX_BLOOM_LEVELS);
    let output =
        OffscreenTarget::new(engine.device(), 95, 63, wgpu::TextureFormat::Rgba8UnormSrgb).unwrap();
    assert!(engine.render_to(&output).is_err());
    assert!(engine.renderer().resource_budget_violation().is_some());
    assert!(
        engine
            .renderer()
            .post_process_report()
            .ambient_occlusion
            .is_none()
    );
    let mut after: Vec<_> = engine
        .sample_resource_inventory()
        .textures
        .iter()
        .filter(|t| t.owner == TextureOwner::AmbientOcclusion)
        .filter_map(|t| t.bytes)
        .collect();
    after.sort_unstable();
    assert_eq!(after, [6_144, 23_940]);

    quality(&mut engine, SsaoResolution::Half, MAX_BLOOM_LEVELS);
    assert_eq!(draw(&mut engine, 95, 63).0.pixels, half.pixels);
    engine.set_resource_budget(ResourceBudget::default());
    quality(&mut engine, SsaoResolution::Full, MAX_BLOOM_LEVELS);
    draw(&mut engine, 95, 63);
    assert_eq!(
        engine
            .renderer()
            .post_process_report()
            .ambient_occlusion
            .unwrap()
            .raw_bytes,
        23_940
    );
}

#[test]
fn a_bloom_chain_growth_is_refused_before_allocation_under_the_current_cap() {
    let Some(mut engine) = engine_with(
        128,
        128,
        RenderSettings {
            sample_count: 1,
            tone_mapping: ToneMapping::Reinhard,
            ..RenderSettings::default()
        },
    ) else {
        return;
    };
    engine.scene_mut().set_camera(ortho_camera());
    engine.scene_mut().set_bloom(Some(Bloom::default()));
    add(
        &mut engine,
        primitives::quad(Vec2::splat(0.4)),
        Material::unlit(Color::rgb(6.0, 2.0, 1.0)),
        Mat4::IDENTITY,
    );
    quality(&mut engine, SsaoResolution::Full, 2);
    let (capped, _) = draw(&mut engine, 128, 128);
    let cap = budget_for_current_work(&mut engine);
    engine.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(cap),
        ..ResourceBudget::default()
    });
    assert_eq!(draw(&mut engine, 128, 128).0.pixels, capped.pixels);

    quality(&mut engine, SsaoResolution::Full, MAX_BLOOM_LEVELS);
    let out = OffscreenTarget::new(
        engine.device(),
        128,
        128,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .unwrap();
    assert!(engine.render_to(&out).is_err());
    assert_eq!(
        engine.renderer().resource_budget_violation().unwrap().limit,
        engine_render::BudgetLimit::RendererGpu
    );
    assert!(engine.renderer().post_process_report().bloom.is_none());
    let chains: Vec<_> = engine
        .sample_resource_inventory()
        .textures
        .into_iter()
        .filter(|t| t.owner == TextureOwner::PostProcessing && t.size.width == 64)
        .map(|t| (t.mip_levels, t.bytes.unwrap()))
        .collect();
    assert_eq!(chains, [(2, 40960)]);

    quality(&mut engine, SsaoResolution::Full, 2);
    assert_eq!(draw(&mut engine, 128, 128).0.pixels, capped.pixels);
    engine.set_resource_budget(ResourceBudget::default());
    quality(&mut engine, SsaoResolution::Full, MAX_BLOOM_LEVELS);
    assert_eq!(draw(&mut engine, 128, 128).1.bloom_levels, 5);
}
