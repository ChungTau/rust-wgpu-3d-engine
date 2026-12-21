//! Real pixel checks for optional PBR glass, normal variance and height fog.

mod common;

use std::sync::Arc;

use common::*;
use engine_core::color::linear_to_srgb;
use engine_core::{AmbientLight, DirectionalLight, MeshBuilder, SkyGradient};
use engine_render::baked::{BakedAsset, BakedAssetData, ProbeBox, ReflectionProbe};
use engine_render::prelude::*;
use engine_render::{
    BudgetLimit, Environment, EnvironmentSource, GlassRefraction, HeightFog, RefractionStatus,
    ResourceBudget, SpecularAa, SurfaceEffects, SurfaceFallback, SurfaceStatus, TextureOwner,
    ThinGlass,
};

const SIZE: u32 = 65;
const MID: u32 = SIZE / 2;

fn setup(samples: u32) -> Option<Engine> {
    let mut engine = engine_with(
        SIZE,
        SIZE,
        RenderSettings {
            sample_count: samples,
            ..Default::default()
        },
    )?;
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.0));
    scene.set_directional(DirectionalLight::new(Vec3::NEG_Z, Color::WHITE, 0.0));
    Some(engine)
}

fn add(
    scene: &mut Scene,
    mesh: MeshData,
    material: Material,
    model: Mat4,
) -> (NodeHandle, MaterialHandle) {
    let mesh = scene.add_mesh(mesh).unwrap();
    let material = scene.add_material(material).unwrap();
    let node = scene.add_node(Node::new(mesh, material).with_transform(model));
    (node, material)
}

fn quad(scene: &mut Scene, material: Material, transform: Mat4) -> (NodeHandle, MaterialHandle) {
    add(
        scene,
        primitives::quad(Vec2::splat(2.0)),
        material,
        transform,
    )
}

fn glass_material(alpha: f32) -> Material {
    let mut material = PbrMaterial {
        roughness: 0.045,
        ..PbrMaterial::new(Color::new(1.0, 1.0, 1.0, alpha))
    }
    .into_material();
    material.render_state.cull = CullMode::None;
    material
}

fn enable_glass(
    engine: &mut Engine,
    material: MaterialHandle,
    ior: f32,
    refraction: GlassRefraction,
) {
    let scene = engine.scene_mut();
    scene
        .set_thin_glass(
            scene.scoped(material),
            Some(ThinGlass {
                index_of_refraction: ior,
                refraction,
            }),
        )
        .unwrap();
}

fn sky(scene: &mut Scene, rgb: Vec3) {
    scene.set_environment(Some(Environment {
        source: EnvironmentSource::Gradient(SkyGradient::uniform(Color::rgb(rgb.x, rgb.y, rgb.z))),
        intensity: 1.0,
        skybox: false,
        cube_size: 16,
    }));
}

fn probes(scene: &mut Scene, faces: [Vec3; 6]) {
    let bounds = ProbeBox {
        id: 1,
        min: Vec3::splat(-3.0),
        max: Vec3::splat(3.0),
        center: Vec3::ZERO,
        priority: 0,
        fade_distance: 0.0,
    };
    let texels: Vec<_> = [16, 4, 1]
        .into_iter()
        .flat_map(|pixels| {
            faces
                .into_iter()
                .flat_map(move |rgb| std::iter::repeat_n(rgb, pixels))
        })
        .collect();
    let probe = ReflectionProbe {
        bounds,
        size: 4,
        texels: std::array::from_fn(|_| texels.clone()),
    };
    let asset = BakedAsset::new(BakedAssetData {
        atlas_size: [64, 64],
        atlas: std::array::from_fn(|_| vec![Vec3::ZERO; 64 * 64]),
        placements: Vec::new(),
        sh_grid: None,
        probes: vec![probe],
    })
    .unwrap();
    scene.set_baked_lighting_asset(Some(Arc::new(asset)));
}

fn encoded(rgb: Vec3) -> [u8; 3] {
    rgb.to_array()
        .map(|c| (linear_to_srgb(c) * 255.0).round() as u8)
}

fn check(engine: &mut Engine, expected: Vec3, tolerance: u8) {
    let image = render(engine);
    assert_px(&image, MID, MID, encoded(expected), tolerance);
    let errors = engine.take_errors();
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn glass_fresnel_is_sorted_and_depth_tested_with_global_ibl() {
    let Some(mut engine) = setup(4) else { return };
    #[cfg(target_os = "macos")]
    assert_eq!(
        engine.context().adapter_info().backend,
        wgpu::Backend::Metal
    );
    sky(engine.scene_mut(), Vec3::ONE);
    let (node, material) = quad(engine.scene_mut(), glass_material(0.5), Mat4::IDENTITY);
    enable_glass(&mut engine, material, 1.5, GlassRefraction::None);
    check(&mut engine, Vec3::splat(0.02), 3);

    let pipelines = engine.sample_resource_inventory().pipelines.successful;
    enable_glass(&mut engine, material, 1.0, GlassRefraction::None);
    check(&mut engine, Vec3::ZERO, 0);
    assert_eq!(
        engine.sample_resource_inventory().pipelines.successful,
        pipelines
    );
    enable_glass(&mut engine, material, 1.5, GlassRefraction::None);

    let angle = 75_f32.to_radians();
    engine
        .scene_mut()
        .set_node_transform(node, Mat4::from_rotation_y(angle))
        .unwrap();
    let fresnel = 0.04 + 0.96 * (1.0 - angle.cos()).powi(5);
    check(&mut engine, Vec3::splat(0.5 * fresnel), 4);
    let report = engine.renderer().surface_effects_report(material).unwrap();
    assert_eq!(report.glass, SurfaceStatus::Applied);
    assert!(!report.local_glass_probes);

    // Two overlapping glass layers in front of an opaque object blend back
    // to front. The opaque cover then moves in front and must win depth.
    engine
        .scene_mut()
        .set_node_transform(node, Mat4::from_translation(Vec3::Z * 0.25))
        .unwrap();
    let (_, far) = quad(
        engine.scene_mut(),
        glass_material(0.5),
        Mat4::from_translation(Vec3::NEG_Z * 0.25),
    );
    enable_glass(&mut engine, far, 1.5, GlassRefraction::None);
    let (cover, _) = quad(
        engine.scene_mut(),
        Material::unlit(Color::GREEN),
        Mat4::from_translation(Vec3::NEG_Z),
    );
    check(&mut engine, Vec3::new(0.0396, 1.0, 0.0396), 4);
    engine
        .scene_mut()
        .set_node_transform(cover, Mat4::from_translation(Vec3::Z))
        .unwrap();
    check(&mut engine, Vec3::Y, 0);
}

#[test]
fn box_probes_reflect_and_refract_with_tir_and_report_no_scene_color_copy() {
    let Some(mut engine) = setup(1) else { return };
    let scene = engine.scene_mut();
    probes(
        scene,
        [Vec3::X, Vec3::X, Vec3::X, Vec3::X, Vec3::X, Vec3::Z],
    );
    let (node, material) = quad(scene, glass_material(0.5), Mat4::IDENTITY);
    enable_glass(&mut engine, material, 1.5, GlassRefraction::Environment);
    check(&mut engine, Vec3::new(0.02, 0.0, 0.48), 4);
    let report = engine.renderer().surface_effects_report(material).unwrap();
    assert_eq!(report.refraction, RefractionStatus::Environment);
    assert!(report.local_glass_probes && report.samples_transmission);
    let inventory = engine.sample_resource_inventory();
    assert!(
        inventory
            .textures
            .iter()
            .any(|t| t.owner == TextureOwner::BakedLighting
                && t.size.width == 1
                && t.size.depth_or_array_layers == 3)
    );
    assert!(
        !inventory
            .textures
            .iter()
            .any(|t| t.owner == TextureOwner::BakedLighting && t.size.width == 64)
    );

    enable_glass(&mut engine, material, 1.5, GlassRefraction::SceneColor);
    check(&mut engine, Vec3::new(0.02, 0.0, 0.48), 4);
    let report = engine.renderer().surface_effects_report(material).unwrap();
    assert_eq!(report.refraction, RefractionStatus::SceneColorUnsupported);
    assert!(report.samples_transmission);

    // The camera sees the back of the pane at incidence sixty degrees.
    // Air–glass ratio 1.5 gives total internal reflection at this angle.
    let turn = Mat4::from_rotation_y(120_f32.to_radians());
    engine.scene_mut().set_node_transform(node, turn).unwrap();
    let normal = -turn.transform_vector3(Vec3::Z);
    let ray = Vec3::NEG_Z - 2.0 * Vec3::NEG_Z.dot(normal) * normal;
    let probes = engine.scene().baked_lighting_asset().unwrap();
    let perfect_reflection = probes.reflection(
        Vec3::ZERO,
        ray,
        0.045,
        engine.scene().baked_lighting_time(),
        Vec3::ZERO,
    );
    assert!(perfect_reflection.x > 0.95 && perfect_reflection.z < 0.02);
    check(&mut engine, perfect_reflection * 0.5, 4);

    // Remove probe coverage by moving the live pane beyond its box while
    // leaving its image in frame. The global green environment takes over.
    sky(engine.scene_mut(), Vec3::Y * 0.75);
    engine
        .scene_mut()
        .set_camera(Camera::orthographic(2.0, 0.1, 100.0).looking_at(
            Vec3::new(8.0, 0.0, 5.0),
            Vec3::X * 8.0,
            Vec3::Y,
        ));
    engine
        .scene_mut()
        .set_node_transform(node, Mat4::from_translation(Vec3::X * 8.0))
        .unwrap();
    check(&mut engine, Vec3::Y * 0.375, 4);
}

#[test]
fn height_fog_integrates_horizontal_and_sloped_rays_and_preserves_alpha() {
    let Some(mut engine) = setup(1) else { return };
    let scene = engine.scene_mut();
    scene.set_clear_color(Color::TRANSPARENT);
    let (_, material) = quad(
        scene,
        Material::lit(Color::new(0.0, 0.0, 0.0, 0.5)),
        Mat4::IDENTITY,
    );
    let original = render(&mut engine);
    let alpha = px(&original, MID, MID)[3];
    assert!((126..=129).contains(&alpha));
    let fog = HeightFog {
        color: Color::WHITE,
        density: 0.2,
        falloff: 0.5,
        reference_height: 0.0,
    };
    engine
        .scene_mut()
        .set_surface_effects(SurfaceEffects {
            height_fog: Some(fog),
            ..Default::default()
        })
        .unwrap();
    check(&mut engine, Vec3::splat((1.0 - (-1.0_f32).exp()) * 0.5), 3);
    assert_eq!(px(&render(&mut engine), MID, MID)[3], alpha);

    let eye = Vec3::new(0.0, 3.0, 4.0);
    engine.scene_mut().set_camera(
        Camera::perspective(40_f32.to_radians(), 0.1, 20.0).looking_at(eye, Vec3::ZERO, Vec3::Y),
    );
    let integral = 5.0 * fog.density * (1.0 - (-1.5_f32).exp()) / 1.5;
    check(&mut engine, Vec3::splat((1.0 - (-integral).exp()) * 0.5), 4);
    let report = engine.renderer().surface_effects_report(material).unwrap();
    assert_eq!(report.height_fog, SurfaceStatus::Applied);

    // The in-scattered contribution must be premultiplied for the
    // premultiplied alpha blend state, producing the same visible result.
    let mut premultiplied = engine.scene().material(material).unwrap().render_state;
    premultiplied.blend = BlendMode::Premultiplied;
    engine
        .scene_mut()
        .set_material_render_state(material, premultiplied)
        .unwrap();
    check(&mut engine, Vec3::splat((1.0 - (-integral).exp()) * 0.5), 4);
    assert_eq!(px(&render(&mut engine), MID, MID)[3], alpha);

    engine
        .scene_mut()
        .set_surface_effects(SurfaceEffects::default())
        .unwrap();
    assert_eq!(px(&render(&mut engine), MID, MID), px(&original, MID, MID));
    assert_eq!(engine.renderer().surface_effects_report(material), None);
}

#[test]
fn specular_aa_bounds_the_highlight_and_alpha_cutoff_keeps_coverage() {
    let Some(mut engine) = setup(1) else { return };
    let scene = engine.scene_mut();
    scene.set_directional(DirectionalLight::new(Vec3::NEG_Z, Color::WHITE, 0.001));
    let extent = 1.0;
    let mesh = MeshBuilder::new()
        .positions(&[
            [-extent, -extent, 0.0],
            [extent, -extent, 0.0],
            [extent, extent, 0.0],
            [-extent, extent, 0.0],
        ])
        .normals(&[
            [-0.8, 0.0, 0.6],
            [0.8, 0.0, 0.6],
            [0.8, 0.0, 0.6],
            [-0.8, 0.0, 0.6],
        ])
        .colors(&[
            [1.0, 1.0, 1.0, 0.1],
            [1.0; 4],
            [1.0; 4],
            [1.0, 1.0, 1.0, 0.1],
        ])
        .indices_u16(&[0, 1, 2, 0, 2, 3])
        .build()
        .unwrap();
    let material = PbrMaterial {
        metallic: 1.0,
        roughness: 0.12,
        alpha_cutoff: 0.3,
        ..PbrMaterial::new(Color::WHITE)
    }
    .into_material();
    let (_, handle) = add(scene, mesh, material, Mat4::IDENTITY);
    let ordinary = render(&mut engine);
    let aa = SpecularAa {
        strength: 8.0,
        max_variance: 0.2,
    };
    engine
        .scene_mut()
        .set_surface_effects(SurfaceEffects {
            specular_aa: Some(aa),
            height_fog: None,
        })
        .unwrap();
    let antialiased = render(&mut engine);
    let a = px(&ordinary, MID, MID);
    let b = px(&antialiased, MID, MID);
    assert!(a[0] > 110 && b[0] + 45 < a[0], "{a:?} -> {b:?}");
    assert_eq!(a[3], b[3]);
    assert_eq!(px(&antialiased, 4, MID), px(&ordinary, 4, MID));
    assert_eq!(
        engine
            .renderer()
            .surface_effects_report(handle)
            .unwrap()
            .specular_aa,
        SurfaceStatus::Applied
    );

    // Each control is independent. Turning off antialiasing recovers the
    // original high point, then adding fog changes only the composed color.
    engine
        .scene_mut()
        .set_surface_effects(SurfaceEffects::default())
        .unwrap();
    assert_eq!(render(&mut engine).pixels, ordinary.pixels);
    engine
        .scene_mut()
        .set_surface_effects(SurfaceEffects {
            specular_aa: Some(aa),
            height_fog: Some(HeightFog {
                color: Color::BLUE,
                density: 0.1,
                falloff: 0.0,
                reference_height: 0.0,
            }),
        })
        .unwrap();
    let combined = render(&mut engine);
    let pixel = px(&combined, MID, MID);
    assert!(pixel[0] < b[0] && pixel[2] > b[2] + 75, "{pixel:?}");
    assert_eq!(pixel[3], a[3]);
    assert!(engine.take_errors().is_empty());
}

#[test]
fn verified_baked_atlas_can_add_height_fog_without_replacing_its_irradiance() {
    use engine_render::baked::{
        AtlasChart, BakedPlacement, BakedReceiver, MeshSource, Uv1Corner, Uv1Triangle,
    };
    let Some(mut engine) = setup(1) else { return };
    let scene = engine.scene_mut();
    let mesh = primitives::quad(Vec2::splat(2.0));
    let source = MeshSource::of(3, 1, &mesh).unwrap();
    let uv = [
        Vec2::new(0.25, 0.75),
        Vec2::splat(0.75),
        Vec2::new(0.75, 0.25),
        Vec2::splat(0.25),
    ];
    let triangles = mesh
        .triangles()
        .map(|triangle| Uv1Triangle {
            chart: 0,
            corners: triangle.map(|v| Uv1Corner {
                source_vertex: v,
                uv: uv[v as usize],
            }),
        })
        .collect();
    scene.set_baked_lighting_asset(Some(Arc::new(
        BakedAsset::new(BakedAssetData {
            atlas_size: [4, 4],
            atlas: std::array::from_fn(|_| vec![Vec3::X * 0.5; 16]),
            placements: vec![BakedPlacement {
                id: 4,
                source,
                world_from_local: Mat4::IDENTITY,
                charts: vec![AtlasChart {
                    origin: [1, 1],
                    size: [2, 2],
                    padding: 1,
                }],
                triangles,
            }],
            sh_grid: None,
            probes: Vec::new(),
        })
        .unwrap(),
    )));
    let (node, _) = add(scene, mesh, Material::pbr(Color::WHITE), Mat4::IDENTITY);
    let installed = scene
        .install_baked_receiver(
            scene.scoped(node),
            BakedReceiver::Atlas {
                placement: 4,
                source,
            },
        )
        .unwrap();
    check(&mut engine, Vec3::X * 0.5, 2);
    engine
        .scene_mut()
        .set_surface_effects(SurfaceEffects {
            height_fog: Some(HeightFog {
                color: Color::BLUE,
                density: 0.2,
                falloff: 0.0,
                reference_height: 0.0,
            }),
            ..Default::default()
        })
        .unwrap();
    let transmitted = (-1.0_f32).exp();
    check(
        &mut engine,
        Vec3::X * (0.5 * transmitted) + Vec3::Z * (1.0 - transmitted),
        3,
    );
    assert_eq!(
        engine
            .renderer()
            .surface_effects_report(installed.material)
            .unwrap()
            .height_fog,
        SurfaceStatus::Applied
    );
    assert_eq!(
        engine.renderer().baked_lighting_status(installed.material),
        Some(engine_render::baked::BakedLightingStatus::Atlas)
    );
}

#[test]
fn unsupported_material_and_oit_requests_report_and_budget_refuses_unplanned_gpu() {
    let Some(mut engine) = setup(1) else { return };
    let (_, unlit) = quad(
        engine.scene_mut(),
        Material::unlit(Color::GREEN),
        Mat4::IDENTITY,
    );
    let initial = render(&mut engine);
    let scene = engine.scene_mut();
    scene
        .set_thin_glass(scene.scoped(unlit), Some(ThinGlass::default()))
        .unwrap();
    scene
        .set_surface_effects(SurfaceEffects {
            specular_aa: Some(SpecularAa::default()),
            height_fog: Some(HeightFog {
                color: Color::WHITE,
                density: 0.5,
                falloff: 0.1,
                reference_height: 0.0,
            }),
        })
        .unwrap();
    assert_eq!(render(&mut engine).pixels, initial.pixels);
    let report = engine.renderer().surface_effects_report(unlit).unwrap();
    assert_eq!(
        report.height_fog,
        SurfaceStatus::Fallback(SurfaceFallback::ShaderCoverage)
    );
    assert_eq!(
        report.specular_aa,
        SurfaceStatus::Fallback(SurfaceFallback::ShaderCoverage)
    );
    assert_eq!(
        report.glass,
        SurfaceStatus::Fallback(SurfaceFallback::ShaderCoverage)
    );

    let (_, glass) = quad(
        engine.scene_mut(),
        glass_material(0.5),
        Mat4::from_translation(Vec3::Z),
    );
    enable_glass(&mut engine, glass, 1.5, GlassRefraction::SceneColor);
    let mut settings = engine.renderer().settings();
    settings.order_independent_transparency = true;
    engine.renderer_mut().set_settings(settings);
    render(&mut engine);
    let report = engine.renderer().surface_effects_report(glass).unwrap();
    assert_eq!(
        report.glass,
        SurfaceStatus::Fallback(SurfaceFallback::RequiresSortedDepth)
    );
    assert_eq!(report.height_fog, SurfaceStatus::Applied);
    assert_eq!(report.refraction, RefractionStatus::SceneColorUnsupported);
    assert!(!report.samples_transmission);
    assert!(engine.take_errors().is_empty());

    engine.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(u64::MAX),
        ..Default::default()
    });
    assert!(engine.render_to_image(SIZE, SIZE).is_err());
    let violation = engine.renderer().resource_budget_violation().unwrap();
    assert_eq!(violation.limit, BudgetLimit::Unsupported);
    assert_eq!(
        violation.operation,
        "GPU allocation plan for optional surface effects"
    );
}
