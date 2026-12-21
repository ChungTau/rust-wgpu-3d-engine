//! Compares the built-in schedule with work recorded on a headless GPU.

mod common;

use common::*;
use engine_core::SkyGradient;
use engine_render::prelude::*;
use engine_render::{
    AmbientOcclusion, AttachmentLoad, Bloom, Environment, EnvironmentSource, FeatureStatus,
    FrameDiagnostics, FramePass, FrameResource, RenderStats, ToneMapping,
};

const SIZE: u32 = 64;

fn scene(settings: RenderSettings) -> Option<Engine> {
    let mut engine = engine_with(SIZE, SIZE, settings)?;
    let scene = engine.scene_mut();
    scene.set_camera(front_camera());
    let cube = scene.add_mesh(primitives::cube(1.0)).unwrap();
    let material = scene.add_material(Material::lit(Color::WHITE)).unwrap();
    scene.add_node(Node::new(cube, material));
    Some(engine)
}

fn frame(engine: &mut Engine) -> RenderStats {
    let target = OffscreenTarget::new(
        engine.device(),
        SIZE,
        SIZE,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .unwrap();
    let stats = engine.render_to(&target).unwrap();
    let errors = engine.take_errors();
    assert!(errors.is_empty(), "{errors:?}");
    stats
}

fn diagnostics(engine: &Engine) -> &FrameDiagnostics {
    let diagnostics = engine.renderer().frame_diagnostics().unwrap();
    assert!(diagnostics.passes_complete());
    diagnostics
}

#[test]
fn disabled_forward_and_msaa_resolve() {
    let Some(mut engine) = scene(RenderSettings::default()) else {
        return;
    };
    frame(&mut engine);
    assert!(engine.renderer().frame_diagnostics().is_none());
    engine.renderer_mut().set_frame_diagnostics_enabled(true);
    let stats = frame(&mut engine);
    let diagnostics = diagnostics(&engine);
    assert_eq!(diagnostics.extent, [SIZE; 2]);
    assert_eq!(diagnostics.upload_bytes, stats.upload_bytes);
    assert_eq!(diagnostics.upload_writes, 2, "instances and globals");
    assert_eq!(diagnostics.features.sample_count, stats.sample_count);
    assert_eq!(diagnostics.work.draws, 1);
    assert_eq!(diagnostics.work.pipeline_binds, 1);
    assert_eq!(diagnostics.work.bind_group_calls, 3);
    assert_eq!(diagnostics.work.dispatches, 0);
    assert_eq!(diagnostics.passes().len(), 1);
    assert_eq!(diagnostics.passes()[0].kind, FramePass::Forward);
    let color = diagnostics.passes()[0].attachments().next().unwrap();
    assert_eq!(color.load, AttachmentLoad::Clear);
    if stats.sample_count > 1 {
        assert_eq!(color.resource, FrameResource::MultisampleColor);
        assert_eq!(color.resolve, Some(FrameResource::Output));
        assert_eq!(color.store, wgpu::StoreOp::Discard);
    } else {
        assert_eq!(color.resource, FrameResource::Output);
        assert_eq!(color.resolve, None);
        assert_eq!(color.store, wgpu::StoreOp::Store);
    }
    let depth = diagnostics.passes()[0].attachments().nth(1).unwrap();
    assert_eq!(depth.resource, FrameResource::Depth);
    assert_eq!(depth.load, AttachmentLoad::Clear);
    assert_eq!(depth.store, wgpu::StoreOp::Discard);
    assert_eq!(diagnostics.lifetime(FrameResource::Output).unwrap().last, 0);
    engine.renderer_mut().set_frame_diagnostics_enabled(false);
    assert!(engine.renderer().frame_diagnostics().is_none());
}

#[test]
fn environment_shadows_ssao_and_bloom_have_ordered_lifetimes() {
    let Some(mut engine) = scene(RenderSettings {
        sample_count: 1,
        shadow_map_size: 128,
        local_shadow_map_size: 128,
        tone_mapping: ToneMapping::Aces,
        ..RenderSettings::default()
    }) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_directional(DirectionalLight::new(Vec3::NEG_Y, Color::WHITE, 1.0));
    scene.add_light(
        LocalLight::point(Vec3::new(0.0, 2.0, 0.0), Color::WHITE, 8.0).with_shadows(true),
    );
    assert!(scene.set_ambient_occlusion(Some(AmbientOcclusion::default())));
    assert!(scene.set_bloom(Some(Bloom::default())));
    assert!(scene.set_environment(Some(Environment {
        cube_size: 16,
        skybox: true,
        ..Environment::new(EnvironmentSource::Gradient(SkyGradient::uniform(
            Color::WHITE
        )))
    })));
    engine.renderer_mut().set_frame_diagnostics_enabled(true);
    let stats = frame(&mut engine);
    let diagnostics = diagnostics(&engine);
    let kinds: Vec<_> = diagnostics.passes().iter().map(|pass| pass.kind).collect();
    assert_eq!(
        kinds,
        [
            FramePass::EnvironmentConvert,
            FramePass::EnvironmentDownsample,
            FramePass::EnvironmentPrefilter,
            FramePass::DirectionalShadows,
            FramePass::LocalShadows,
            FramePass::DepthPrepass,
            FramePass::AmbientOcclusion,
            FramePass::AmbientOcclusionBlur,
            FramePass::Forward,
            FramePass::BloomPrefilter,
            FramePass::BloomDownsample,
            FramePass::BloomUpsample,
            FramePass::ToneMap,
        ],
    );
    assert_eq!(diagnostics.passes()[0].count, 6);
    assert_eq!(diagnostics.passes()[1].count, 24);
    assert_eq!(diagnostics.passes()[3].work.draws, stats.shadow_draw_calls);
    assert_eq!(
        diagnostics.passes()[4].work.draws,
        stats.local_shadow_draw_calls
    );
    assert_eq!(diagnostics.passes()[4].count, 6);
    assert_eq!(diagnostics.passes()[5].work.draws, stats.prepass_draw_calls);
    let main = &diagnostics.passes()[8];
    let depth = main.attachments().last().unwrap();
    assert_eq!(
        (depth.load, depth.store),
        (AttachmentLoad::Load, wgpu::StoreOp::Discard)
    );
    assert!(main.reads.contains(FrameResource::DirectionalShadow));
    assert!(main.reads.contains(FrameResource::LocalShadow));
    assert!(main.reads.contains(FrameResource::AmbientOcclusion));
    assert!(main.reads.contains(FrameResource::EnvironmentSky));
    assert_eq!(diagnostics.passes()[9].count, 1);
    assert_eq!(diagnostics.passes()[10].count, stats.bloom_levels - 1);
    assert_eq!(diagnostics.passes()[11].count, stats.bloom_levels - 1);
    assert_eq!(diagnostics.lifetime(FrameResource::Depth).unwrap().first, 5);
    assert_eq!(diagnostics.lifetime(FrameResource::Depth).unwrap().last, 8);
    assert_eq!(
        diagnostics
            .lifetime(FrameResource::SceneColor)
            .unwrap()
            .first,
        8
    );
    assert_eq!(
        diagnostics
            .lifetime(FrameResource::SceneColor)
            .unwrap()
            .last,
        12
    );
    assert_eq!(
        diagnostics.work.draws,
        diagnostics
            .passes()
            .iter()
            .map(|pass| pass.work.draws)
            .sum::<u32>()
    );

    let cached = frame(&mut engine);
    assert_eq!(cached.environment_bakes, 0);
    assert_eq!(
        engine.renderer().frame_diagnostics().unwrap().passes()[0].kind,
        FramePass::DirectionalShadows,
    );
    assert!(cached.upload_bytes < stats.upload_bytes);
}

#[test]
fn compute_dispatches_follow_work_and_fallback() {
    let Some(mut engine) = scene(RenderSettings {
        sample_count: 1,
        occlusion_culling: true,
        ..RenderSettings::default()
    }) else {
        return;
    };
    engine.renderer_mut().set_frame_diagnostics_enabled(true);
    let stats = frame(&mut engine);
    let diagnostics = diagnostics(&engine);
    let kinds: Vec<_> = diagnostics.passes().iter().map(|pass| pass.kind).collect();
    if diagnostics.features.occlusion_culling.is_effective() {
        assert_eq!(
            kinds,
            [
                FramePass::OcclusionFirst,
                FramePass::DepthPrepass,
                FramePass::DepthPyramid,
                FramePass::OcclusionSecond,
                FramePass::DepthPrepassSecond,
                FramePass::Forward,
            ],
        );
        assert_eq!(stats.occlusion_tested_instances, 1);
        assert_eq!(diagnostics.passes()[2].count, 1);
        let pyramid_dispatches = diagnostics.passes()[2].work.dispatches;
        assert!(pyramid_dispatches > 1);
        assert!(
            diagnostics.passes()[2]
                .reads
                .contains(FrameResource::DepthPyramid)
        );
        assert_eq!(diagnostics.work.dispatches, 2 + pyramid_dispatches);
        assert!(
            diagnostics.passes()[5]
                .reads
                .contains(FrameResource::CurrentOcclusion)
        );
    } else {
        assert_eq!(kinds, [FramePass::Forward]);
        assert_eq!(
            diagnostics.features.occlusion_culling,
            FeatureStatus::UnsupportedDevice
        );
        assert_eq!(diagnostics.work.dispatches, 0);
    }

    let settings = RenderSettings {
        depth_format: None,
        ..engine.renderer().settings()
    };
    engine.renderer_mut().set_settings(settings);
    frame(&mut engine);
    let diagnostics = engine.renderer().frame_diagnostics().unwrap();
    assert_eq!(
        diagnostics.features.occlusion_culling,
        FeatureStatus::NoDepthBuffer
    );
    assert_eq!(diagnostics.work.dispatches, 0);
    assert_eq!(diagnostics.passes().len(), 1);
    assert!(diagnostics.lifetime(FrameResource::Depth).is_none());
}
