//! Metal replay tests for portable material pipeline manifests.

mod common;

use std::sync::Arc;
use std::time::Instant;

use common::*;
use engine_core::{AmbientLight, LocalLight, StandardVertex, VertexSemantic};
use engine_render::prelude::*;
use engine_render::{
    DecalProjector, ForwardLightingMode, MeshDecalHandle, NoHooks, PipelineCapture,
    PipelineManifest, PipelinePriority, PipelineWarmup, RawBindGroup, ResourceBudget, UploadQueue,
};

const SIZE: u32 = 33;
const MID: u32 = SIZE / 2;
const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8UnormSrgb;

fn settings(samples: u32) -> RenderSettings {
    RenderSettings {
        sample_count: samples,
        ..Default::default()
    }
}

fn overlap(scene: &mut Scene) -> [NodeHandle; 2] {
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    scene.set_ambient(AmbientLight::new(Color::WHITE, 1.0));
    let mesh = scene.add_mesh(primitives::quad(Vec2::splat(2.0))).unwrap();
    let red = scene.add_material(Material::unlit(Color::RED)).unwrap();
    let green = scene.add_material(Material::lit(Color::GREEN)).unwrap();
    [red, green].map(|material| scene.add_node(Node::new(mesh, material)))
}

fn reversed_manifest(engine: &mut Engine, red: NodeHandle) -> PipelineManifest {
    engine
        .renderer_mut()
        .begin_pipeline_capture(PipelineCapture::default());
    // Observe the green pipeline first, the reverse of normal render order.
    engine.scene_mut().set_node_visible(red, false).unwrap();
    render(engine);
    engine
        .renderer_mut()
        .set_pipeline_capture_priority(PipelinePriority::Likely);
    engine.scene_mut().set_node_visible(red, true).unwrap();
    render(engine);
    let manifest = engine.renderer_mut().take_pipeline_manifest().unwrap();
    assert_eq!(manifest.descriptors().len(), 2);
    assert_eq!(manifest.descriptors()[0].shader_name(), "standard");
    assert_eq!(
        manifest.descriptors()[0].priority(),
        PipelinePriority::Required
    );
    assert_eq!(manifest.descriptors()[1].shader_name(), "unlit");
    assert_eq!(
        manifest.descriptors()[1].priority(),
        PipelinePriority::Likely
    );
    assert_eq!(manifest.descriptors()[0].target().samples, 1);
    assert!(
        manifest.descriptors()[0]
            .vertex_layout()
            .find(VertexSemantic::Position)
            .is_some()
    );
    manifest
}

#[test]
fn cold_warm_and_steady_replay_preserve_same_depth_order_and_count_real_creation() {
    let Some(mut capture) = engine_with(SIZE, SIZE, settings(1)) else {
        return;
    };
    #[cfg(target_os = "macos")]
    assert_eq!(
        capture.context().adapter_info().backend,
        wgpu::Backend::Metal
    );
    let [red, _] = overlap(capture.scene_mut());
    let manifest = reversed_manifest(&mut capture, red);

    let mut cold = engine_with(SIZE, SIZE, settings(1)).unwrap();
    overlap(cold.scene_mut());
    cold.renderer_mut().set_compile_threads(4);
    cold.renderer_mut().set_pipeline_measurement(true);
    let start = Instant::now();
    let expected = render(&mut cold);
    let cold_wall = start.elapsed();
    let cold_calls = cold.renderer().pipeline_creation_counts().unwrap();
    assert_eq!(cold_calls.material, 2);
    assert_eq!(cold.renderer().pipeline_warmup_counts().misses, 2);
    assert_eq!(capture.renderer().pipeline_creation_counts(), None);
    assert!(px(&expected, MID, MID)[1] > 200);

    let mut warm = engine_with(SIZE, SIZE, settings(1)).unwrap();
    // Deliberately reallocate unrelated scene handles before recreating the
    // same recipes. A portable manifest must not rely on those indices.
    warm.scene_mut().add_mesh(primitives::cube(1.0)).unwrap();
    warm.scene_mut()
        .add_material(Material::pbr(Color::WHITE))
        .unwrap();
    overlap(warm.scene_mut());
    warm.renderer_mut().set_compile_threads(4);
    warm.renderer_mut().set_pipeline_measurement(true);
    let start = Instant::now();
    let prep = warm
        .prepare_pipeline_manifest(&manifest, PipelineWarmup::default())
        .unwrap();
    let prep_wall = start.elapsed();
    assert_eq!(prep.prepared, 2);
    assert_eq!(prep.creation.material, 2);
    assert_eq!(prep.creation.shadow, 0);
    assert!(prep.failures.is_empty());
    assert!(prep.resource_upload_batch);
    assert_eq!(warm.renderer().pipeline_warmup_counts().resident, 2);
    let inventory = warm.sample_resource_inventory();
    assert_eq!(inventory.pipelines.successful, 0);
    assert_eq!(inventory.pipelines.prepared, 2);
    let before = warm.renderer().pipeline_creation_counts().unwrap();
    let start = Instant::now();
    let first = render(&mut warm);
    let warm_wall = start.elapsed();
    let first_calls = warm
        .renderer()
        .pipeline_creation_counts()
        .unwrap()
        .since(before);
    assert_eq!(first_calls.material, 0);
    assert_eq!(warm.renderer().pipeline_warmup_counts().hits, 2);
    assert_eq!(warm.renderer().pipeline_warmup_counts().misses, 0);
    assert_eq!(warm.renderer().pipeline_warmup_counts().resident, 0);
    assert_eq!(first.pixels, expected.pixels);
    let start = Instant::now();
    let steady = render(&mut warm);
    let steady_wall = start.elapsed();
    assert_eq!(steady.pixels, expected.pixels);
    assert_eq!(warm.renderer().pipeline_creation_counts().unwrap(), before);
    assert!(warm.take_errors().is_empty() && cold.take_errors().is_empty());
    eprintln!(
        "cold={cold_wall:?} warmup={prep_wall:?} first_warmed={warm_wall:?} steady={steady_wall:?} creations={}/{}/{}",
        cold_calls.material, prep.creation.material, first_calls.material
    );
}

#[test]
fn bounded_preparation_defers_and_speculation_yields_to_required_work() {
    let Some(mut observer) = engine_with(SIZE, SIZE, settings(1)) else {
        return;
    };
    let [red, green] = overlap(observer.scene_mut());
    let full = reversed_manifest(&mut observer, red);
    let one = PipelineWarmup { jobs: 1, cached: 1 };
    let mut warm = engine_with(SIZE, SIZE, settings(1)).unwrap();
    overlap(warm.scene_mut());
    let report = warm.prepare_pipeline_manifest(&full, one).unwrap();
    assert_eq!((report.prepared, report.deferred), (1, 1));
    let report = warm.prepare_pipeline_manifest(&full, one).unwrap();
    assert_eq!(
        (report.cached, report.deferred, report.creation.material),
        (1, 1, 0)
    );
    render(&mut warm);
    let usage = warm.renderer().pipeline_warmup_counts();
    assert_eq!((usage.hits, usage.misses), (1, 1));

    observer.scene_mut().set_node_visible(green, false).unwrap();
    observer
        .renderer_mut()
        .begin_pipeline_capture(PipelineCapture::default());
    observer
        .renderer_mut()
        .set_pipeline_capture_priority(PipelinePriority::Likely);
    render(&mut observer);
    let speculative = observer.renderer_mut().take_pipeline_manifest().unwrap();
    let mut limited = engine_with(SIZE, SIZE, settings(1)).unwrap();
    overlap(limited.scene_mut());
    limited.set_resource_budget(ResourceBudget {
        material_pipelines: Some(1),
        ..Default::default()
    });
    assert_eq!(
        limited
            .prepare_pipeline_manifest(&speculative, one)
            .unwrap()
            .prepared,
        1
    );
    let report = limited.prepare_pipeline_manifest(&full, one).unwrap();
    assert_eq!(report.prepared, 1);
    assert_eq!(report.deferred, 1);
    assert_eq!(limited.renderer().pipeline_warmup_counts().evictions, 1);
    assert_eq!(limited.renderer().pipeline_warmup_counts().resident, 1);
    assert!(limited.render_to_image(SIZE, SIZE).is_err());
}

const CUSTOM_SOURCE: &str = r#"
@vertex fn vs_main(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(p.xy * 0.7, 0.3, 1.0);
}
@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }
"#;

fn custom(
    scene: &mut Scene,
    source: &str,
    material: impl FnOnce(ShaderHandle) -> Material,
) -> (ShaderHandle, MaterialHandle) {
    let shader = scene.add_shader("isolated custom", source).unwrap();
    let material = scene.add_material(material(shader)).unwrap();
    let mesh = scene.add_mesh(primitives::quad(Vec2::splat(2.0))).unwrap();
    scene.add_node(Node::new(mesh, material));
    (shader, material)
}

fn collect(engine: &mut Engine, config: PipelineCapture) -> PipelineManifest {
    engine.renderer_mut().begin_pipeline_capture(config);
    render(engine);
    engine.renderer_mut().take_pipeline_manifest().unwrap()
}

fn decal_fixture(scene: &mut Scene) -> (NodeHandle, MeshDecalHandle) {
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let quad = MeshData::from_standard_vertices(
        [
            [-0.9, -0.9, 0.0],
            [0.9, -0.9, 0.0],
            [0.9, 0.9, 0.0],
            [-0.9, -0.9, 0.0],
            [0.9, 0.9, 0.0],
            [-0.9, 0.9, 0.0],
        ]
        .into_iter()
        .map(|p| StandardVertex::new(p, [0.0, 0.0, 1.0], [0.0; 2], [1.0; 4]))
        .collect(),
        None,
    )
    .unwrap();
    let mesh = scene.add_mesh(quad).unwrap();
    let receiver = scene
        .add_material(Material::unlit(Color::rgb(0.1, 0.1, 0.1)))
        .unwrap();
    let receiver = scene.add_node(Node::new(mesh, receiver));
    // Use the same vertex layout and render state as the projected decal.
    let ordinary = scene
        .add_material(
            Material::unlit(Color::new(0.0, 0.0, 1.0, 0.5)).with_blend(BlendMode::AlphaBlend),
        )
        .unwrap();
    let transform = Mat4::from_scale_rotation_translation(
        Vec3::splat(0.23),
        Quat::IDENTITY,
        Vec3::new(0.58, 0.0, 0.2),
    );
    scene.add_node(Node::new(mesh, ordinary).with_transform(transform));
    let decal = scene
        .project_mesh_decal(
            scene.scoped(receiver),
            DecalProjector::new(Mat4::from_scale(Vec3::splat(0.3))),
            Color::new(1.0, 0.0, 0.0, 0.5),
            None,
        )
        .unwrap()
        .unwrap();
    (receiver, decal)
}

fn check_decal_replay(make: impl Fn() -> Option<Engine>, oit: bool) -> Option<PipelineManifest> {
    let mut cold = make()?;
    #[cfg(target_os = "macos")]
    assert_eq!(cold.context().adapter_info().backend, wgpu::Backend::Metal);
    decal_fixture(cold.scene_mut());
    cold.renderer_mut()
        .begin_pipeline_capture(PipelineCapture::default());
    let expected = render(&mut cold);
    assert!(cold.take_errors().is_empty());
    assert_eq!(
        cold.renderer()
            .effective_features()
            .unwrap()
            .order_independent_transparency
            .is_effective(),
        oit
    );
    let (x, y) = project(&ortho_camera(), Vec3::new(0.58, 0.0, 0.0), SIZE, SIZE);
    assert!(px(&expected, MID, MID)[0] > 150, "red decal");
    assert!(px(&expected, x, y)[2] > 150, "blue ordinary blend");

    let manifest = cold.renderer_mut().take_pipeline_manifest().unwrap();
    let blend: Vec<_> = manifest
        .descriptors()
        .iter()
        .filter(|d| d.render_state().blend == BlendMode::AlphaBlend)
        .collect();
    assert_eq!(blend.len(), 1 + usize::from(oit));
    assert!(blend.iter().all(|d| d.target().oit == oit));
    if oit {
        let (a, b) = (blend[0], blend[1]);
        assert_eq!(a.render_state(), b.render_state());
        assert_eq!(a.vertex_layout(), b.vertex_layout());
        assert_eq!(a.index_format(), b.index_format());
        assert_ne!(a.is_forced_sorted_alpha(), b.is_forced_sorted_alpha());
    } else {
        assert!(!blend[0].is_forced_sorted_alpha());
    }

    let mut warm = make().unwrap();
    // Portability must not rely on the scene's material allocation order.
    warm.scene_mut()
        .add_material(Material::pbr(Color::WHITE))
        .unwrap();
    decal_fixture(warm.scene_mut());
    warm.renderer_mut().set_pipeline_measurement(true);
    let preparation = warm
        .prepare_pipeline_manifest(&manifest, PipelineWarmup::default())
        .unwrap();
    let expected_count = 2 + usize::from(oit);
    assert_eq!(preparation.prepared, expected_count);
    assert_eq!(preparation.stale, 0);
    assert!(
        preparation.failures.is_empty(),
        "{:?}",
        preparation.failures
    );
    let counts = warm.renderer().pipeline_creation_counts().unwrap();
    assert_eq!(render(&mut warm).pixels, expected.pixels);
    assert!(warm.take_errors().is_empty());
    assert_eq!(
        warm.renderer()
            .pipeline_creation_counts()
            .unwrap()
            .since(counts)
            .material,
        0
    );
    let usage = warm.renderer().pipeline_warmup_counts();
    assert_eq!((usage.hits, usage.misses), (expected_count as u64, 0));
    Some(manifest)
}

#[test]
fn decals_share_the_sorted_color_recipe_on_the_default_path() {
    check_decal_replay(|| engine_with(SIZE, SIZE, settings(1)), false);
}

#[cfg(all(feature = "experimental-metal", target_vendor = "apple"))]
#[test]
fn oit_decal_replay_distinguishes_and_retires_the_forced_sorted_recipe() {
    let make = || {
        let gpu = GpuConfig {
            passthrough_shaders: true,
            ..Default::default()
        };
        let config = EngineConfig {
            render: RenderSettings {
                order_independent_transparency: true,
                ..settings(1)
            },
            headless_size: (SIZE, SIZE),
            ..Default::default()
        };
        engine_from(&gpu, config)
    };
    let Some(manifest) = check_decal_replay(make, true) else {
        return;
    };
    let mut retired = make().unwrap();
    let (_, decal) = decal_fixture(retired.scene_mut());
    let preparation = retired
        .prepare_pipeline_manifest(&manifest, PipelineWarmup::default())
        .unwrap();
    assert_eq!(preparation.prepared, 3);
    assert_eq!(retired.renderer().pipeline_warmup_counts().resident, 3);
    retired.scene_mut().remove_mesh_decal(decal).unwrap();
    let preparation = retired
        .prepare_pipeline_manifest(&manifest, PipelineWarmup::default())
        .unwrap();
    assert_eq!((preparation.stale, preparation.cached), (1, 2));
    assert_eq!(retired.renderer().pipeline_warmup_counts().resident, 2);
    let image = render(&mut retired);
    assert!(retired.take_errors().is_empty());
    let center = px(&image, MID, MID);
    assert_eq!(center[0], center[1], "removed decal must not draw");
    assert_eq!(retired.renderer().pipeline_warmup_counts().hits, 2);

    let mut hidden = make().unwrap();
    let (hidden_receiver, _) = decal_fixture(hidden.scene_mut());
    hidden
        .scene_mut()
        .set_node_visible(hidden_receiver, false)
        .unwrap();
    let preparation = hidden
        .prepare_pipeline_manifest(&manifest, PipelineWarmup::default())
        .unwrap();
    assert_eq!((preparation.stale, preparation.prepared), (1, 2));
}

#[test]
fn scene_shader_target_trim_and_device_changes_retire_device_local_warm_entries() {
    let Some(mut observer) = engine_with(SIZE, SIZE, settings(1)) else {
        return;
    };
    custom(observer.scene_mut(), CUSTOM_SOURCE, Material::custom);
    let manifest = collect(&mut observer, PipelineCapture::default());
    let mut warm = engine_with(SIZE, SIZE, settings(1)).unwrap();
    let (shader, material) = custom(warm.scene_mut(), CUSTOM_SOURCE, Material::custom);
    let first = warm
        .prepare_pipeline_manifest(&manifest, PipelineWarmup::default())
        .unwrap();
    assert_eq!(first.prepared, 1);
    warm.renderer_mut().trim();
    assert_eq!(warm.renderer().pipeline_warmup_counts().resident, 0);
    assert_eq!(
        warm.prepare_pipeline_manifest(&manifest, PipelineWarmup::default())
            .unwrap()
            .prepared,
        1
    );
    warm.recover_device().unwrap();
    assert_eq!(warm.renderer().pipeline_warmup_counts().resident, 0);
    assert_eq!(
        warm.prepare_pipeline_manifest(&manifest, PipelineWarmup::default())
            .unwrap()
            .prepared,
        1
    );

    warm.renderer_mut().set_settings(settings(4));
    assert_eq!(warm.renderer().pipeline_warmup_counts().resident, 0);
    let report = warm
        .prepare_pipeline_manifest(&manifest, PipelineWarmup::default())
        .unwrap();
    assert_eq!((report.stale, report.creation.material), (1, 0));
    warm.renderer_mut().set_settings(settings(1));
    assert_eq!(
        warm.prepare_pipeline_manifest(&manifest, PipelineWarmup::default())
            .unwrap()
            .prepared,
        1
    );
    let scene = warm.scene_mut();
    scene.remove_shader(shader).unwrap();
    let different = CUSTOM_SOURCE.replace("1.0, 0.0, 0.0, 1.0", "0.0, 1.0, 0.0, 1.0");
    let shader = scene.add_shader("isolated custom", &different).unwrap();
    scene
        .set_material(material, Material::custom(shader))
        .unwrap();
    let report = warm
        .prepare_pipeline_manifest(&manifest, PipelineWarmup::default())
        .unwrap();
    assert_eq!((report.stale, report.creation.material), (1, 0));
    assert_eq!(warm.renderer().pipeline_warmup_counts().resident, 0);
    warm.renderer_mut().set_pipeline_measurement(true);
    let image = render(&mut warm);
    assert_px(&image, MID, MID, [0, 255, 0], 1);
    assert_eq!(
        warm.renderer().pipeline_creation_counts().unwrap().material,
        1
    );
    assert!(warm.take_errors().is_empty());
}

#[test]
fn layout_validation_failures_and_application_bindings_are_never_successes() {
    let Some(mut observer) = engine_with(SIZE, SIZE, settings(1)) else {
        return;
    };
    let bad = CUSTOM_SOURCE
        .replace("p: vec3<f32>", "p: vec3<u32>")
        .replace("p.xy * 0.7", "vec2<f32>(p.xy) * 0.7");
    custom(observer.scene_mut(), &bad, Material::custom);
    let manifest = collect(&mut observer, PipelineCapture::default());
    assert_eq!(manifest.descriptors().len(), 1);
    assert!(!observer.take_errors().is_empty());
    let mut warm = engine_with(SIZE, SIZE, settings(1)).unwrap();
    custom(warm.scene_mut(), &bad, Material::custom);
    let failed = warm
        .prepare_pipeline_manifest(&manifest, PipelineWarmup::default())
        .unwrap();
    assert_eq!(
        (
            failed.prepared,
            failed.creation.material,
            failed.failures.len()
        ),
        (0, 0, 1)
    );
    assert_eq!(warm.renderer().pipeline_warmup_counts().resident, 0);
    assert!(failed.failures[0].1.to_string().contains("shader reads"));

    let mut raw = engine_with(SIZE, SIZE, settings(1)).unwrap();
    let device = raw.device();
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[],
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[],
    });
    custom(raw.scene_mut(), CUSTOM_SOURCE, |shader| {
        Material::custom(shader)
            .with_raw_bind_group(RawBindGroup::new(Arc::new(layout), Arc::new(group)))
    });
    let manifest = collect(&mut raw, PipelineCapture::default());
    assert_eq!(manifest.descriptors().len(), 0);
    assert!(manifest.unsupported_candidates() > 0);
    assert_px(&render(&mut raw), MID, MID, [255, 0, 0], 1);
}

#[test]
fn capture_bounds_lod_lookahead_and_separates_feature_shadow_compute_creation() {
    let Some(mut engine) = engine_with(
        SIZE,
        SIZE,
        RenderSettings {
            depth_prepass: true,
            shadow_map_size: 128,
            tone_mapping: ToneMapping::Aces,
            ..settings(1)
        },
    ) else {
        return;
    };
    engine.set_forward_lighting_mode(ForwardLightingMode::ViewGpu);
    let scene = engine.scene_mut();
    scene.set_camera(front_camera());
    scene.add_light(LocalLight::point(Vec3::new(0.0, 1.0, 1.0), Color::WHITE, 1.0).with_range(3.0));
    let mesh = scene.add_mesh(primitives::quad(Vec2::splat(2.0))).unwrap();
    let coarse = scene
        .add_mesh(
            primitives::quad(Vec2::splat(2.0))
                .with_tangent_attribute()
                .unwrap(),
        )
        .unwrap();
    let material = scene.add_material(Material::pbr(Color::WHITE)).unwrap();
    scene.add_node(
        Node::new(mesh, material).with_lod(Lod::new(vec![LodLevel::new(coarse, 10.0)]).unwrap()),
    );
    engine.renderer_mut().set_pipeline_measurement(true);
    let manifest = collect(
        &mut engine,
        PipelineCapture {
            max_descriptors: 4,
            lod_lookahead: 1,
        },
    );
    let keys = manifest.descriptors();
    assert_eq!(keys.len(), 4);
    assert!(
        keys[..2]
            .iter()
            .all(|p| p.priority() == PipelinePriority::Required)
    );
    assert!(
        keys[2..]
            .iter()
            .all(|p| p.priority() == PipelinePriority::Likely)
    );
    assert_eq!(keys.iter().filter(|p| p.is_depth_prepass()).count(), 2);
    let calls = engine.renderer().pipeline_creation_counts().unwrap();
    assert_eq!(calls.material, 2);
    assert!(
        calls.shadow > 0 && calls.feature_render > 0 && calls.compute > 0,
        "{calls:?}"
    );
    assert!(engine.take_errors().is_empty());
}

#[test]
fn standalone_preparation_keeps_explicit_upload_ownership_and_rolls_back_on_discard() {
    let Some(mut observer) = engine_with(SIZE, SIZE, settings(1)) else {
        return;
    };
    let [red, _] = overlap(observer.scene_mut());
    let manifest = reversed_manifest(&mut observer, red);
    let context = context().unwrap();
    let device = context.device();
    let mut renderer = Renderer::new(device, settings(1));
    let mut scene = Scene::new();
    overlap(&mut scene);
    let mut uploads = UploadQueue::new();
    renderer.set_resource_budget(ResourceBudget {
        renderer_gpu_bytes: Some(u64::MAX),
        ..Default::default()
    });
    assert!(
        renderer
            .prepare_pipeline_manifest(
                device,
                &mut scene,
                &mut uploads,
                &manifest,
                PipelineWarmup::default()
            )
            .is_err()
    );
    assert!(uploads.is_empty());
    assert_eq!(renderer.pipeline_warmup_counts().resident, 0);
    renderer.set_resource_budget(ResourceBudget::default());
    let report = renderer
        .prepare_pipeline_manifest(
            device,
            &mut scene,
            &mut uploads,
            &manifest,
            PipelineWarmup::default(),
        )
        .unwrap();
    assert!(report.resource_upload_batch);
    assert!(matches!(
        renderer.prepare_pipeline_manifest(
            device,
            &mut scene,
            &mut uploads,
            &manifest,
            PipelineWarmup::default()
        ),
        Err(RenderError::PendingUploads)
    ));
    uploads.discard();
    let target = OffscreenTarget::new(device, SIZE, SIZE, COLOR).unwrap();
    let frame = renderer
        .encode(
            device,
            &mut scene,
            &target.frame_target(),
            &mut NoHooks,
            &mut uploads,
        )
        .unwrap();
    assert_eq!(renderer.pipeline_warmup_counts().resident, 0);
    assert_eq!(renderer.pipeline_warmup_counts().hits, 0);
    assert_eq!(renderer.pipeline_warmup_counts().evictions, 2);
    uploads.flush(context.queue());
    context.queue().submit([frame.commands]);
    assert!(renderer.take_errors().is_empty());
}

#[test]
fn private_surface_variants_are_exact_and_default_targets_remain_unmodified() {
    use engine_render::{HeightFog, SurfaceEffects};
    let Some(mut observer) = engine_with(SIZE, SIZE, settings(1)) else {
        return;
    };
    let shape = |scene: &mut Scene| {
        scene.set_camera(ortho_camera());
        scene.set_ambient(AmbientLight::new(Color::WHITE, 0.0));
        let mesh = scene.add_mesh(primitives::quad(Vec2::splat(2.0))).unwrap();
        let material = scene.add_material(Material::pbr(Color::BLACK)).unwrap();
        scene.add_node(Node::new(mesh, material));
    };
    let fog = SurfaceEffects {
        height_fog: Some(HeightFog {
            color: Color::BLUE,
            density: 0.3,
            falloff: 0.0,
            reference_height: 0.0,
        }),
        ..Default::default()
    };
    shape(observer.scene_mut());
    observer.scene_mut().set_surface_effects(fog).unwrap();
    let manifest = collect(&mut observer, PipelineCapture::default());
    assert_eq!(manifest.descriptors().len(), 1);
    let expected = render(&mut observer);

    let mut warm = engine_with(SIZE, SIZE, settings(1)).unwrap();
    shape(warm.scene_mut());
    let stale = warm
        .prepare_pipeline_manifest(&manifest, PipelineWarmup::default())
        .unwrap();
    assert_eq!((stale.stale, stale.creation.material), (1, 0));
    warm.scene_mut().set_surface_effects(fog).unwrap();
    warm.renderer_mut().set_pipeline_measurement(true);
    let report = warm
        .prepare_pipeline_manifest(&manifest, PipelineWarmup::default())
        .unwrap();
    assert_eq!((report.prepared, report.creation.material), (1, 1));
    let actual = render(&mut warm);
    assert_eq!(actual.pixels, expected.pixels);
    assert_eq!(warm.renderer().pipeline_warmup_counts().hits, 1);
    assert_eq!(
        warm.renderer().pipeline_creation_counts().unwrap().material,
        1
    );
    assert!(warm.take_errors().is_empty());
}
