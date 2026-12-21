#![cfg(test)]

use engine_core::glam::{Mat4, Vec2, Vec3};
use engine_core::{
    AmbientLight, Camera, Color, DirectionalLight, ImageData, PixelFormat, primitives,
};
use engine_render::{
    InstanceTransform, MeshUsage, OffscreenTarget, ProfileError, ProfileFrameStage,
    RendererCapabilities, RendererProfile, ShadowDrawState, TextureOptions,
};

use super::super::tests::metal;
use super::ScenePainter;
use crate::painter::PaintFrame;
use crate::time::Nanos;
use crate::{MaskMaterialSpec, Painter, PbrMaterialSpec, ScenePainterConfig};

#[test]
fn apple_profile_rejects_unproven_gpu_retirement_without_applying_other_fields() {
    let (mut painter, mut client) = ScenePainter::new(ScenePainterConfig::default());
    let mut changed = RendererProfile::default();
    changed.policy.settings.sample_count = 1;
    changed.budget.renderer_gpu_bytes = Some(8 << 20);
    changed.streaming.upload_budget = Some(1024);
    let revision = client.set_renderer_profile(changed).unwrap();
    assert!(client.render_diagnostics().unwrap().is_pending());
    painter.service();
    let report = client.render_diagnostics().unwrap();
    assert_eq!(report.requested_revision, revision);
    assert_eq!(report.refusal, Some(ProfileError::UnprovenGpuRetirement));
    assert!(report.applied_revision.is_none());
    assert!(report.frame.is_none() && report.capabilities.is_none());
    assert_eq!(painter.settings, ScenePainterConfig::default().render);
    assert_eq!(painter.upload_budget, None);
}

#[test]
fn refused_first_profile_reports_device_capabilities_without_frame_evidence() {
    let Some((device, queue)) = metal() else {
        return;
    };
    let (mut painter, mut client) = ScenePainter::new(ScenePainterConfig::default());
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let target = OffscreenTarget::new(&device, 24, 24, format).unwrap();
    let generation = engine_render::ext::next_generation();
    let paint = |painter: &mut ScenePainter, time| {
        let mut commands = Vec::new();
        let mut frame = PaintFrame::new(
            &device,
            generation,
            target.frame_target().color_view,
            format,
            (24, 24),
            1.0,
            Nanos(time),
            &mut commands,
        );
        painter.encode(&mut frame).unwrap();
        painter.upload_with(|uploads| uploads.flush(&queue));
        queue.submit(commands).expect("Metal submission");
    };
    paint(&mut painter, 1);
    assert!(client.render_diagnostics().is_none());

    let mut profile = RendererProfile::default();
    profile.budget.renderer_gpu_bytes = Some(8 << 20);
    let revision = client.set_renderer_profile(profile).unwrap();
    painter.service();
    let check = |capabilities| {
        let report = client.render_diagnostics().unwrap();
        assert_eq!(report.requested_revision, revision);
        assert_eq!(report.refusal, Some(ProfileError::UnprovenGpuRetirement));
        assert!(report.applied_revision.is_none() && report.frame.is_none());
        assert_eq!(report.capabilities, capabilities);
        assert_eq!(client.renderer_capabilities(), capabilities);
    };
    check(None);
    paint(&mut painter, 2);
    let capabilities = Some(RendererCapabilities::from_device(&device, false));
    check(capabilities);

    painter.device_lost();
    check(None);
    paint(&mut painter, 3);
    check(capabilities);
    assert!(client.poll_error().is_none());
}

#[test]
fn apple_profile_preserves_upload_and_command_order() {
    let (mut painter, mut client) = ScenePainter::new(ScenePainterConfig::default());
    let mut profile = RendererProfile::default();
    profile.streaming.upload_budget = Some(32);
    profile.streaming.deferred_limit = Some(128);
    profile.policy.settings.shadow_map_size = 512;
    profile.policy.shadows.cascades = 1;
    let first = client.create_buffer(vec![0; 8]).unwrap();
    let revision = client.set_renderer_profile(profile).unwrap();
    let later = client.create_buffer(vec![0; 8]).unwrap();
    painter.service();
    assert!(painter.inbox().buffer_handle(first).is_some());
    assert!(painter.inbox().buffer_handle(later).is_none());
    assert_eq!(painter.deferred_limit, 128);
    assert_eq!(painter.inbox().scene().shadows().cascades, 1);
    assert_eq!(painter.settings.shadow_map_size, 512);
    assert_eq!(
        client.render_diagnostics().unwrap().applied_revision,
        Some(revision)
    );
}

#[test]
fn typed_masks_and_pbr_draw_on_metal_and_report_only_host_admission() {
    let Some((device, queue)) = metal() else {
        return;
    };
    let (mut painter, mut client) = ScenePainter::new(ScenePainterConfig::default());
    let mut profile = RendererProfile::default();
    profile.policy.settings.sample_count = 1;
    profile.policy.settings.shadow_map_size = 1024;
    profile.policy.shadows.distance = 12.0;
    profile.policy.shadows.cascades = 1;
    client.set_renderer_profile(profile).unwrap();
    client
        .set_camera(Camera::orthographic(2.4, 0.1, 30.0).looking_at(
            Vec3::Y * 6.0,
            Vec3::ZERO,
            Vec3::NEG_Z,
        ))
        .unwrap();
    client
        .set_ambient_light(AmbientLight::new(Color::WHITE, 0.08))
        .unwrap();
    client
        .set_directional_light(DirectionalLight::new(
            Vec3::new(1.0, -1.0, 0.0),
            Color::WHITE,
            1.2,
        ))
        .unwrap();
    let floor = client
        .create_mesh(primitives::plane(Vec2::splat(8.0), 1), MeshUsage::Static)
        .unwrap();
    let pbr = client
        .create_pbr_material(PbrMaterialSpec {
            metallic: 0.15,
            roughness: 0.65,
            ..PbrMaterialSpec::new(Color::WHITE)
        })
        .unwrap();
    let floor_node = client.create_node(floor, pbr, Mat4::IDENTITY).unwrap();
    client.set_node_casts_shadows(floor_node, false).unwrap();

    let texture = client
        .create_texture(
            ImageData::new(
                2,
                2,
                PixelFormat::Rgba8UnormSrgb,
                vec![
                    255, 255, 255, 255, 255, 255, 255, 0, 255, 255, 255, 0, 255, 255, 255, 255,
                ],
            )
            .unwrap(),
            TextureOptions::NEAREST,
        )
        .unwrap();
    let mask = client
        .create_mask_material(MaskMaterialSpec {
            texture: Some(texture),
            ..MaskMaterialSpec::new(Color::WHITE, 0.5)
        })
        .unwrap();
    let caster = client
        .create_mesh(primitives::plane(Vec2::splat(1.2), 1), MeshUsage::Static)
        .unwrap();
    let caster = client.create_node(caster, mask, Mat4::IDENTITY).unwrap();
    client
        .set_node_instances(
            caster,
            Some(vec![InstanceTransform::new(Mat4::from_translation(
                Vec3::new(-2.0, 2.0, 0.0),
            ))]),
        )
        .unwrap();

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let target = OffscreenTarget::new(&device, 96, 96, format).unwrap();
    let generation = engine_render::ext::next_generation();
    let render = |painter: &mut ScenePainter, client: &crate::SceneClient, timestamp| {
        assert!(painter.wants_frame());
        let mut commands = Vec::new();
        let mut frame = PaintFrame::new(
            &device,
            generation,
            target.frame_target().color_view,
            format,
            (96, 96),
            1.0,
            Nanos(timestamp),
            &mut commands,
        );
        painter.encode(&mut frame).unwrap();
        let before_upload = client.render_diagnostics().unwrap();
        assert!(before_upload.frame.is_none() || timestamp > 1);
        painter.upload_with(|uploads| uploads.flush(&queue));
        let report = client.render_diagnostics().unwrap();
        assert!(!report.capabilities.unwrap().ordinary_gpu_retirement);
        let frame = report.frame.unwrap();
        assert_eq!(frame.stage, ProfileFrameStage::Admitted);
        assert_eq!(frame.actual_presentation_ns, None);
        assert!(!frame.streaming_attached);
        queue.submit(commands).expect("Metal submission");
        assert!(client.poll_error().is_none());
        (frame, target.read_pixels(&device, &queue).unwrap())
    };
    let (first, masked) = render(&mut painter, &client, 1);
    assert_eq!(first.shadows[0].state, ShadowDrawState::Recorded);
    assert_eq!(first.shadows[0].recorded_size, Some(1024));
    assert_eq!(first.shadows[0].draw_calls, 1);

    client.set_node_casts_shadows(caster, false).unwrap();
    let (control, clear) = render(&mut painter, &client, 2);
    assert_eq!(control.shadows[0].state, ShadowDrawState::NoDrawEvidence);
    let red = |image: &ImageData, x: usize, y: usize| image.pixels[(y * 96 + x) * 4];
    assert!(u16::from(red(&masked, 34, 34)) + 12 < u16::from(red(&clear, 34, 34)));
    assert_eq!(red(&masked, 62, 34), red(&clear, 62, 34));

    let material = painter.inbox().material_handle(pbr).unwrap();
    let factors = painter
        .inbox()
        .scene()
        .material(material)
        .unwrap()
        .pbr_params()
        .unwrap();
    assert_eq!((factors.metallic, factors.roughness), (0.15, 0.65));
    client.set_material_color(pbr, Color::RED).unwrap();
    let (_, recolored) = render(&mut painter, &client, 3);
    assert_ne!(clear.pixels, recolored.pixels);
    let factors = painter
        .inbox()
        .scene()
        .material(material)
        .unwrap()
        .pbr_params()
        .unwrap();
    assert_eq!((factors.metallic, factors.roughness), (0.15, 0.65));
    assert_eq!(factors.base_color, Color::RED.to_array());
    assert!(client.is_idle() && !painter.wants_frame());
    client.set_frame_hooks(None);
    assert!(client.render_diagnostics().unwrap().is_pending());
    let (_, fresh) = render(&mut painter, &client, 4);
    assert_eq!(fresh.pixels, recolored.pixels);
    painter.device_lost();
    let pending = client.render_diagnostics().unwrap();
    assert!(pending.is_pending() && pending.capabilities.is_none());
}

#[test]
fn apple_post_request_validates_before_queueing_and_preserves_legacy_controls() {
    use engine_render::{Bloom, ProfilePostSettings};

    let (mut painter, mut client) = ScenePainter::new(ScenePainterConfig::default());
    let manual = Bloom::default();
    painter.inbox.scene_mut().set_bloom(Some(manual));
    painter.inbox.scene_mut().set_exposure(0.75);
    let ordinary = RendererProfile::default();
    let initial = client.set_renderer_profile(ordinary).unwrap();
    painter.service();
    assert_eq!(painter.inbox.scene().bloom(), Some(&manual));
    assert_eq!(painter.inbox.scene().exposure(), 0.75);

    let explicit = RendererProfile {
        post: Some(ProfilePostSettings {
            exposure: 0.0,
            ..ProfilePostSettings::default()
        }),
        ..ordinary
    };
    let mut invalid = explicit;
    invalid.post.as_mut().unwrap().quality.bloom_max_levels = 0;
    assert!(client.set_renderer_profile(invalid).is_err());
    assert_eq!(
        client.render_diagnostics().unwrap().requested_revision,
        initial
    );
    let revision = client.set_renderer_profile(explicit).unwrap();
    assert_eq!(revision, initial + 1);
    painter.service();
    assert_eq!(painter.inbox.scene().exposure(), 0.0);
    assert!(painter.inbox.scene().bloom().is_none());

    let mut refused = ordinary;
    refused.budget.renderer_gpu_bytes = Some(1);
    client.set_renderer_profile(refused).unwrap();
    painter.service();
    let refusal = client.render_diagnostics().unwrap();
    assert_eq!(refusal.applied_revision, Some(revision));
    assert_eq!(refusal.refusal, Some(ProfileError::UnprovenGpuRetirement));
    assert_eq!(painter.inbox.scene().exposure(), 0.0);

    client.set_renderer_profile(ordinary).unwrap();
    painter.service();
    assert_eq!(painter.inbox.scene().exposure(), 1.0);
    assert!(painter.inbox.scene().bloom().is_none());

    client.set_queue_limit(0);
    client.set_renderer_profile(explicit).unwrap();
    assert!(client.set_renderer_profile(ordinary).is_err());
    painter.service();
    assert!(client.set_renderer_profile(ordinary).is_ok());
}

#[test]
fn apple_post_work_matches_pixels_and_admission_on_metal() {
    use engine_render::{
        AmbientOcclusion, Bloom, FeatureStatus, FrameHooks, ProfilePostSettings, SsaoResolution,
        ToneMapping,
    };

    struct OwnsOutput;
    impl FrameHooks for OwnsOutput {
        fn intermediate_format(&self) -> Option<wgpu::TextureFormat> {
            Some(wgpu::TextureFormat::Rgba16Float)
        }
    }

    let Some((device, queue)) = metal() else {
        return;
    };
    let (mut painter, mut client) = ScenePainter::new(ScenePainterConfig::default());
    let (width, height) = (97, 65);
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let target = OffscreenTarget::new(&device, width, height, format).unwrap();
    let generation = engine_render::ext::next_generation();
    let encode = |painter: &mut ScenePainter| {
        let mut commands = Vec::new();
        let mut frame = PaintFrame::new(
            &device,
            generation,
            target.frame_target().color_view,
            format,
            (width, height),
            1.0,
            Nanos(1),
            &mut commands,
        );
        assert!(painter.wants_frame());
        painter.encode(&mut frame).unwrap();
        commands
    };
    let draw = |painter: &mut ScenePainter, client: &crate::SceneClient| {
        let commands = encode(painter);
        assert!(client.render_diagnostics().unwrap().frame.is_none());
        painter.upload_with(|uploads| uploads.flush(&queue));
        let frame = client.render_diagnostics().unwrap().frame.unwrap();
        assert_eq!(frame.stage, ProfileFrameStage::Admitted);
        queue.submit(commands).unwrap();
        assert!(client.poll_error().is_none());
        (frame, target.read_pixels(&device, &queue).unwrap())
    };
    let mut profile = RendererProfile::default();
    profile.policy.settings.sample_count = 1;
    profile.policy.settings.tone_mapping = ToneMapping::Clamp;
    client.set_clear_color(Color::rgb(0.4, 0.2, 0.1)).unwrap();
    client
        .set_camera(Camera::orthographic(2.0, 0.1, 20.0).looking_at(
            Vec3::Z * 5.0,
            Vec3::ZERO,
            Vec3::Y,
        ))
        .unwrap();
    client.set_renderer_profile(profile).unwrap();
    let (full, baseline) = draw(&mut painter, &client);
    assert_eq!(full.configured_exposure, 1.0);

    let mut post = ProfilePostSettings {
        quality: engine_render::PostProcessQuality {
            ambient_occlusion: SsaoResolution::Half,
            bloom_max_levels: 2,
        },
        bloom: None,
        exposure: 0.5,
    };
    profile.post = Some(post);
    let revision = client.set_renderer_profile(profile).unwrap();
    let (half, dimmed) = draw(&mut painter, &client);
    assert_eq!(half.configured_exposure, 0.5);
    assert_eq!(half.features.unwrap().tone_mapping, FeatureStatus::On);
    assert!(half.post_work.ambient_occlusion.is_none());
    let red = |image: &ImageData, x: u32, y: u32| image.pixels[((y * width + x) * 4) as usize];
    assert!(u16::from(red(&dimmed, 1, 1)) + 25 < u16::from(red(&baseline, 1, 1)));

    let bright = client
        .create_material(crate::MaterialSpec::unlit(Color::rgb(8.0, 4.0, 3.0)))
        .unwrap();
    let quad = client
        .create_mesh(primitives::quad(Vec2::splat(0.24)), MeshUsage::Static)
        .unwrap();
    client.create_node(quad, bright, Mat4::IDENTITY).unwrap();
    client
        .set_ambient_occlusion(Some(AmbientOcclusion::default()))
        .unwrap();
    assert!(client.render_diagnostics().unwrap().is_pending());
    drop(encode(&mut painter));
    painter.frame_dropped();
    assert!(client.render_diagnostics().unwrap().is_pending());
    let (ao, dark) = draw(&mut painter, &client);
    let ao_work = ao.post_work.ambient_occlusion.unwrap();
    assert_eq!(
        client.render_diagnostics().unwrap().applied_revision,
        Some(revision)
    );
    assert_eq!(ao_work.resolution, SsaoResolution::Half);
    assert_eq!(ao_work.raw_extent, [49, 33]);
    assert_eq!(ao_work.output_extent, [97, 65]);
    assert!(ao.post_work.bloom.is_none());

    post.bloom = Some(Bloom {
        intensity: 1.0,
        threshold: 0.8,
        ..Bloom::default()
    });
    profile.post = Some(post);
    client.set_renderer_profile(profile).unwrap();
    let (bloom, glowing) = draw(&mut painter, &client);
    let work = bloom.post_work.bloom.unwrap();
    assert_eq!(work.levels, 2);
    assert!(
        glowing
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dark.pixels.as_chunks::<4>().0)
            .filter(|(on, off)| i32::from(on[0]) - i32::from(off[0]) > 4)
            .count()
            > 20
    );

    painter.device_lost();
    assert!(client.render_diagnostics().unwrap().is_pending());
    let (recreated, _) = draw(&mut painter, &client);
    assert_eq!(recreated.post_work, bloom.post_work);
    assert_eq!(recreated.configured_exposure, 0.5);

    let mut disabled = profile;
    disabled.policy.settings.depth_format = None;
    disabled.policy.settings.tone_mapping = ToneMapping::None;
    client.set_renderer_profile(disabled).unwrap();
    let (fallback, _) = draw(&mut painter, &client);
    let status = fallback.features.unwrap();
    assert_eq!(status.ambient_occlusion, FeatureStatus::NoDepthBuffer);
    assert_eq!(status.bloom, FeatureStatus::MissingPrerequisite);
    assert_eq!(
        fallback.post_work,
        engine_render::PostProcessReport::default()
    );
    assert_eq!(fallback.configured_exposure, 0.5);

    client.set_renderer_profile(profile).unwrap();
    client.set_frame_hooks(Some(Box::new(OwnsOutput)));
    let (hooked, _) = draw(&mut painter, &client);
    assert_eq!(
        hooked.features.unwrap().tone_mapping,
        FeatureStatus::Overridden
    );
    assert!(hooked.post_work.bloom.is_none());
    client.set_frame_hooks(None);
    profile.post = None;
    client.set_renderer_profile(profile).unwrap();
    let (reset, _) = draw(&mut painter, &client);
    assert_eq!(reset.configured_exposure, 1.0);
    assert_eq!(
        reset.post_work.ambient_occlusion.unwrap().raw_extent,
        [97, 65]
    );
    assert!(reset.post_work.bloom.is_none());
}

#[path = "profile_tests/static_unlit.rs"]
mod static_unlit;
