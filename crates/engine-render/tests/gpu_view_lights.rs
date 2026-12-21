//! Differential Metal rendering and fallback tests for view-space lighting.

mod common;

use common::{engine_with, render};
use engine_render::prelude::*;
use engine_render::{
    BlendMode, ForwardLightingFallback, ForwardLightingMode, ForwardLightingReport, FramePass,
    FrameResource, NoHooks, OffscreenTarget, PbrMaterial, RenderFeatures, RenderSettings,
    RenderState, shader::SHADER_PRELUDE,
};

const SIZE: (u32, u32) = (257, 193);

fn camera(x: f32) -> Camera {
    Camera::perspective(1.1, 0.4, 95.0).looking_at(
        Vec3::new(x, 1.7, 8.0),
        Vec3::new(0.0, 0.0, -2.0),
        Vec3::Y,
    )
}

fn panel(scene: &mut Scene, z: f32, material: Material) {
    let mesh = scene
        .add_mesh(primitives::plane(Vec2::new(19.0, 15.0), 1))
        .expect("panel mesh");
    let material = scene.add_material(material).expect("panel material");
    scene.add_node(Node::new(mesh, material).with_transform(
        Mat4::from_translation(Vec3::new(0.0, 0.0, z))
            * Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2),
    ));
}

fn install(scene: &mut Scene, count: u32, dense: bool) {
    scene.set_camera(camera(0.0));
    scene.set_ambient(engine_core::AmbientLight::new(Color::WHITE, 0.04));
    panel(
        scene,
        -6.0,
        PbrMaterial::new(Color::rgb(0.45, 0.38, 0.42)).into_material(),
    );
    panel(
        scene,
        2.3,
        Material::lit(Color::new(0.3, 0.45, 0.6, 0.28)).with_render_state(RenderState {
            cull: CullMode::None,
            blend: BlendMode::AlphaBlend,
            ..RenderState::default()
        }),
    );
    for i in 0..count {
        let x = ((i * 37) % 31) as f32 * 0.37 - 5.5;
        let y = ((i * 13) % 23) as f32 * 0.3 - 3.3;
        let z = ((i * 17) % 21) as f32 * 0.44 - 4.8;
        let light = LocalLight::point(
            Vec3::new(x, y, z),
            Color::rgb(0.1 + y.abs() * 0.2, 0.4, 0.8 - x.abs() * 0.07),
            2.4,
        );
        let light = if dense {
            light.with_range(45.0)
        } else if i % 17 == 0 {
            light // Unbounded.
        } else {
            light.with_range(2.2 + (i % 11) as f32 * 0.37)
        };
        scene.add_light(light);
    }
    scene.add_light(
        LocalLight::spot(
            Vec3::new(0.0, 1.0, 4.0),
            -Vec3::Z,
            Color::rgb(1.0, 0.8, 0.7),
            3.0,
            0.3,
            0.6,
        )
        .with_range(20.0)
        .with_shadows(true),
    );
    scene.add_light(LocalLight::point(Vec3::new(0.0, 1.7, 8.1), Color::WHITE, 1.0).with_range(1.0));
    scene
        .add_light(LocalLight::point(Vec3::new(0.0, 3.0, 16.0), Color::WHITE, 1.0).with_range(1.0));
}

fn report(engine: &Engine) -> ForwardLightingReport {
    engine
        .renderer()
        .forward_lighting_report()
        .expect("lighting report")
}

#[test]
fn view_masks_match_exhaustive_pixels_and_track_real_work() {
    for (samples, prepass, count, dense) in [
        (1, false, 13, false),
        (1, true, 61, false),
        (4, false, 253, false),
        (4, true, 260, true),
    ] {
        let Some(mut engine) = engine_with(
            SIZE.0,
            SIZE.1,
            RenderSettings {
                sample_count: samples,
                depth_prepass: prepass,
                frustum_culling: false,
                local_shadow_map_size: 128,
                ..RenderSettings::default()
            },
        ) else {
            return;
        };
        engine.renderer_mut().set_frame_diagnostics_enabled(true);
        install(engine.scene_mut(), count, dense);
        let mut reference = Vec::new();
        engine.set_forward_lighting_mode(ForwardLightingMode::Exhaustive);
        for x in [0.0, 2.8] {
            engine.scene_mut().set_camera(camera(x));
            let image = render(&mut engine);
            assert_ne!(common::px(&image, 129, 96), common::px(&image, 0, 0));
            reference.push(image.pixels);
        }
        for mode in [ForwardLightingMode::ViewCpu, ForwardLightingMode::ViewGpu] {
            engine.set_forward_lighting_mode(mode);
            assert!(engine.renderer().forward_lighting_report().is_none());
            for (pose, x) in [0.0, 2.8].into_iter().enumerate() {
                engine.scene_mut().set_camera(camera(x));
                for static_repeat in [false, true] {
                    let image = render(&mut engine);
                    assert_eq!(
                        image
                            .pixels
                            .iter()
                            .zip(&reference[pose])
                            .filter(|(a, b)| a != b)
                            .count(),
                        0,
                        "{mode:?} {samples}x prepass={prepass} count={count} pose={pose}",
                    );
                    let lighting = report(&engine);
                    assert_eq!(lighting.effective, mode, "{lighting:?}");
                    assert_eq!(lighting.fallback, None);
                    assert_eq!(lighting.input_lights, count + 3);
                    assert_eq!(lighting.selected_lights, (count + 3).min(256));
                    assert_eq!(lighting.excluded_by_cap, (count + 3).saturating_sub(256));
                    assert_eq!(lighting.view_cells, 5 * 4 * 16);
                    assert!(lighting.view_memberships > 0);
                    assert_eq!(
                        lighting.view_mask_bytes,
                        u64::from(lighting.view_cells)
                            * 16
                            * u64::from(lighting.selected_lights.div_ceil(128))
                    );
                    assert_eq!(lighting.view_bounds_rebuilt, !static_repeat);
                    assert_eq!(lighting.view_upload_bytes != 0, !static_repeat);
                    let dispatch = mode == ForwardLightingMode::ViewGpu && !static_repeat;
                    assert_eq!(lighting.view_dispatches, u32::from(dispatch));
                    assert!(
                        engine
                            .effective_features()
                            .unwrap()
                            .effective()
                            .contains(RenderFeatures::TILED_LIGHTING)
                    );
                    let diagnostics = engine.renderer().frame_diagnostics().unwrap();
                    assert!(diagnostics.passes_complete());
                    let passes = diagnostics.passes();
                    assert_eq!(
                        passes
                            .iter()
                            .any(|pass| pass.kind == FramePass::DepthPrepass),
                        prepass
                    );
                    assert_eq!(
                        passes
                            .iter()
                            .any(|pass| pass.kind == FramePass::ViewLightMasks
                                && pass.writes.contains(FrameResource::LocalLightMask)),
                        dispatch
                    );
                    assert!(passes.iter().any(|pass| pass.kind == FramePass::Forward
                        && pass.reads.contains(FrameResource::LocalLightMask)));
                    assert!(engine.take_errors().is_empty());
                }
            }
        }
    }
}

#[test]
fn view_requests_fall_back_for_orthographic_and_custom_shaders() {
    let Some(mut engine) = engine_with(SIZE.0, SIZE.1, RenderSettings::default()) else {
        return;
    };
    let scene = engine.scene_mut();
    install(scene, 30, false);
    scene.set_camera(common::ortho_camera());
    engine.set_forward_lighting_mode(ForwardLightingMode::ViewGpu);
    let image = render(&mut engine);
    assert_eq!(
        report(&engine).fallback,
        Some(ForwardLightingFallback::UnsupportedProjection)
    );
    engine.set_forward_lighting_mode(ForwardLightingMode::Exhaustive);
    assert_eq!(image.pixels, render(&mut engine).pixels);

    let scene = engine.scene_mut();
    scene.set_camera(camera(0.0));
    let source = format!(
        "{SHADER_PRELUDE}\n{}",
        r#"
@vertex fn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return frame.view_proj * vec4<f32>(position, 1.0);
}
@fragment fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 0.0, 0.2, 1.0);
}
"#
    );
    let shader = scene.add_shader("application shader", &source).unwrap();
    panel(scene, 0.0, Material::custom(shader));
    engine.set_forward_lighting_mode(ForwardLightingMode::ViewCpu);
    render(&mut engine);
    assert_eq!(
        report(&engine).fallback,
        Some(ForwardLightingFallback::SharedShaderInterface)
    );
    assert!(engine.take_errors().is_empty());
}

#[test]
fn raw_renderer_reencodes_after_uploads_flush_without_frame_submission() {
    let Some(context) = common::context() else {
        return;
    };
    let device = context.device();
    let mut scene = Scene::new();
    install(&mut scene, 16, false);
    let target = OffscreenTarget::new(device, SIZE.0, SIZE.1, wgpu::TextureFormat::Rgba8UnormSrgb)
        .expect("target");
    let mut renderer = Renderer::new(device, RenderSettings::default());
    let mut uploads = UploadQueue::new();
    renderer.set_forward_lighting_mode(ForwardLightingMode::ViewGpu);
    for submit in [false, true, true] {
        let frame = renderer
            .encode(
                device,
                &mut scene,
                &target.frame_target(),
                &mut NoHooks,
                &mut uploads,
            )
            .expect("record frame");
        let report = renderer.forward_lighting_report().unwrap();
        assert_eq!(report.effective, ForwardLightingMode::ViewGpu, "{report:?}");
        assert_eq!(report.view_dispatches, 1);
        uploads.flush(context.queue());
        if submit {
            assert!(context.queue().submit([frame.commands]).is_some());
        }
    }
}
