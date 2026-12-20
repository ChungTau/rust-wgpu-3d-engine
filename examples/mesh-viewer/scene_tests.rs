use super::*;

#[test]
fn viewer_reuses_precise_bounds_and_rests_on_ground() {
    let mesh = Arc::new(primitives::triangle());
    let shear_and_reflection = Mat4::from_cols(
        Vec3::new(-2.0, 0.25, 0.0).extend(0.0),
        Vec3::new(0.7, 0.75, 0.0).extend(0.0),
        Vec3::Z.extend(0.0),
        Vec3::ZERO.extend(1.0),
    );
    let linear = Mat4::from_rotation_z(-0.9) * shear_and_reflection;
    let mut parts: Vec<_> = (0..100)
        .map(|i| {
            let mut part = ModelPrimitive::new(Arc::clone(&mesh));
            part.transform = linear;
            part.transform.w_axis = Vec3::new(i as f32 * 0.1, -0.04 * i as f32, 0.2).extend(1.0);
            part
        })
        .collect();

    // The true extrema matter here: using a transformed local AABB would
    // put the triangle above the floor.
    let first = &parts[0];
    assert!(
        first.bounds().min.y
            < first
                .mesh
                .bounds_transformed(&first.transform)
                .unwrap()
                .min
                .y
    );
    let mut rotated = parts[0].clone();
    rotated.transform = Mat4::from_rotation_x(0.8) * rotated.transform;
    parts.push(rotated);
    let mut distinct = parts[0].clone();
    distinct.mesh = Arc::new((*mesh).clone());
    parts.push(distinct);

    for (count, expected_scans) in [(1, 1), (100, 1), (102, 3)] {
        let mut scans = 0;
        let actual = item_bounds(&parts[..count], |mesh, transform| {
            scans += 1;
            mesh.bounds_transformed(transform)
        });
        let reference = parts[..count]
            .iter()
            .filter_map(|part| part.mesh.bounds_transformed(&part.transform))
            .reduce(|a, b| a.union(&b));
        assert_eq!(actual, reference);
        assert_eq!(scans, expected_scans);
    }
    let reference = parts.iter().fold(Aabb::EMPTY, |bounds, part| {
        bounds.union(&part.mesh.bounds_transformed(&part.transform).unwrap())
    });
    let rest = rest_on_ground(&reference);
    let transforms: Vec<_> = parts.iter().map(|part| rest * part.transform).collect();
    let mut scene = Scene::new();
    let item = MeshViewer::add_item(&mut scene, "triangle", parts, |_| {
        Material::unlit(engine_core::Color::WHITE)
    })
    .unwrap();
    assert_eq!(item.bounds, reference.transformed(&rest));
    assert!(item.bounds.min.y.abs() < 1e-6);
    assert_eq!(scene.mesh_count(), 2);
    assert_eq!(scene.material_count(), 2);
    for (node, transform) in item.nodes.into_iter().zip(transforms) {
        assert_eq!(scene.node(node).unwrap().transform, transform);
    }
}

#[cfg(feature = "gltf")]
mod gltf {
    use super::*;
    use engine_core::{
        AlphaMode, Color, GltfLoader, ImageData, MaterialDesc, ModelData, ModelLoader,
        VertexSemantic,
    };
    use engine_render::{
        EngineConfig, GpuConfig, GpuError, OffscreenTarget, RenderError, RenderSettings,
        RenderStats,
    };

    fn headless() -> Option<Engine> {
        let config = EngineConfig {
            render: RenderSettings {
                sample_count: 1,
                ..RenderSettings::default()
            },
            ..EngineConfig::default()
        };
        match Engine::new_headless(&GpuConfig::default(), config) {
            Ok(engine) => {
                let info = engine.context().adapter_info();
                eprintln!(
                    "mesh-viewer: backend={:?}, adapter={}",
                    info.backend, info.name
                );
                Some(engine)
            }
            Err(error @ RenderError::Gpu(GpuError::NoAdapter(_) | GpuError::RequestDevice(_)))
                if std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") =>
            {
                eprintln!("SKIPPED (no GPU adapter): {error}");
                None
            }
            Err(error) => panic!("headless engine: {error}"),
        }
    }

    #[test]
    fn gltf_100_instances_upload_one_mesh_and_draw_once() {
        const MODEL: &str = r#"{
            "asset": {"version": "2.0"},
            "nodes": [$NODES],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "buffers": [{"byteLength": 36, "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA"}],
            "bufferViews": [{"buffer": 0, "byteLength": 36}],
            "accessors": [{"bufferView": 0, "type": "VEC3", "componentType": 5126,
                           "count": 3, "min": [0, 0, 0], "max": [1, 1, 0]}]
        }"#;
        let Some(mut engine) = headless() else {
            return;
        };

        let nodes = (0..100)
            .map(|i| {
                let (x, y) = (i % 10, i / 10);
                format!(r#"{{"mesh": 0, "translation": [0.{x}, 0.{y}, 0]}}"#)
            })
            .collect::<Vec<_>>()
            .join(",");
        let model = GltfLoader
            .load(MODEL.replace("$NODES", &nodes).as_bytes())
            .unwrap();
        let (_, baseline, baseline_image) =
            render_model(&mut engine, distinct_materials(model.clone()));
        let baseline_materials = engine.renderer().resource_counts().materials;
        let (item, stats, image) = render_model(&mut engine, model);
        let counts = engine.renderer().resource_counts();
        assert_eq!(
            (baseline_materials, counts.materials, counts.meshes),
            (100, 1, 1)
        );
        assert_eq!(
            (baseline.draw_calls, stats.draw_calls, stats.instances),
            (100, 1, 100)
        );
        assert_eq!(image, baseline_image);
        let scene = engine.scene();
        let first = scene.node(item.nodes[0]).unwrap();
        let last = scene.node(item.nodes[99]).unwrap();
        assert_eq!(first.mesh, last.mesh);
        assert_eq!(first.material, last.material);
        assert_ne!(first.transform, last.transform);
        assert_eq!((scene.mesh_count(), scene.material_count()), (1, 1));
        assert_ne!(image.get_pixel(24, 40), image.get_pixel(0, 0));
        eprintln!(
            "mesh-viewer 100 nodes: GPU materials {baseline_materials} -> {}, main draws {} -> {}, identical {} pixels",
            counts.materials,
            baseline.draw_calls,
            stats.draw_calls,
            image.width * image.height,
        );
    }

    fn render_model(engine: &mut Engine, model: ModelData) -> (Item, RenderStats, ImageData) {
        let scene = engine.scene_mut();
        *scene = Scene::new();
        let item = MeshViewer::add_model(scene, "quads", model).unwrap();
        let look_at = item.bounds.center();
        scene.set_camera(Camera::orthographic(3.0, 0.1, 20.0).looking_at(
            look_at + Vec3::Z * 4.0,
            look_at,
            Vec3::Y,
        ));
        scene.set_clear_color(Color::BLACK);
        for &node in &item.nodes {
            scene.set_node_visible(node, true).unwrap();
        }
        let target = OffscreenTarget::new(
            engine.context().device(),
            64,
            64,
            engine.config().headless_format,
        )
        .unwrap();
        let stats = engine.render_to(&target).unwrap();
        let image = target
            .read_pixels(engine.context().device(), engine.context().queue())
            .unwrap();
        assert!(engine.take_errors().is_empty());
        (item, stats, image)
    }

    // Assign each primitive an independent copy of its original description,
    // reproducing the material identity and creation order of the old importer.
    fn distinct_materials(mut model: ModelData) -> ModelData {
        let descriptions = std::mem::take(&mut model.materials);
        for part in &mut model.primitives {
            let desc = part
                .material
                .map(|i| descriptions[i].clone())
                .unwrap_or_default();
            part.material = Some(model.materials.len());
            model.materials.push(desc);
        }
        model
    }

    #[test]
    fn material_sharing_reduces_draws_and_preserves_sorted_alpha() {
        let Some(mut engine) = headless() else {
            return;
        };
        let mesh = Arc::new(primitives::quad(Vec2::splat(0.75)));
        let model = ModelData {
            primitives: [
                (-0.8, -0.8, 0.0, None),
                (0.8, -0.8, 0.0, None),
                (-0.8, 0.8, 0.0, Some(0)),
                (0.8, 0.8, 0.0, Some(0)),
                // Sorted alpha must composite red, red, blue, red, even at
                // equal view depth. The leading red nodes can batch.
                (0.0, 0.0, 0.2, Some(1)),
                (0.0, 0.0, 0.2, Some(1)),
                (0.0, 0.0, 0.2, Some(2)),
                (0.0, 0.0, 0.2, Some(1)),
                (0.0, 0.0, 0.4, Some(3)),
            ]
            .map(|(x, y, z, material)| {
                let mut part = ModelPrimitive::new(Arc::clone(&mesh));
                part.material = material;
                part.transform = Mat4::from_translation(Vec3::new(x, y, z));
                part
            })
            .into(),
            materials: vec![
                MaterialDesc::default(),
                MaterialDesc {
                    alpha_mode: AlphaMode::Blend,
                    base_color: Color::new(0.0, 0.0, 0.0, 0.5),
                    emissive: Color::RED,
                    ..MaterialDesc::default()
                },
                MaterialDesc {
                    alpha_mode: AlphaMode::Blend,
                    base_color: Color::new(0.0, 0.0, 0.0, 0.5),
                    emissive: Color::BLUE,
                    ..MaterialDesc::default()
                },
                MaterialDesc {
                    alpha_mode: AlphaMode::Mask(0.5),
                    base_color_texture: Some(0),
                    emissive: Color::GREEN,
                    ..MaterialDesc::default()
                },
            ],
            images: vec![ImageData::solid(Color::new(1.0, 1.0, 1.0, 0.3), 1, 1).unwrap()],
        };
        let (reference, baseline_stats, baseline_image) =
            render_model(&mut engine, distinct_materials(model.clone()));
        let baseline_materials = engine.renderer().resource_counts().materials;
        let (item, stats, image) = render_model(&mut engine, model);
        let counts = engine.renderer().resource_counts();
        let scene = engine.scene_mut();
        let materials: Vec<_> = item
            .nodes
            .iter()
            .map(|&node| scene.node(node).unwrap().material)
            .collect();
        assert_eq!(item.bounds, reference.bounds);
        assert_eq!(materials[0], materials[1]);
        assert_eq!(materials[2], materials[3]);
        assert_ne!(materials[0], materials[2]);
        assert_eq!(scene.material(materials[0]), scene.material(materials[2]));
        assert_eq!(materials[4], materials[5]);
        assert_ne!(materials[4], materials[7]);
        assert_ne!(materials[4], materials[6]);
        assert_eq!(scene.material_count(), 6);
        assert_eq!(
            (baseline_materials, counts.materials, counts.meshes),
            (9, 6, 1)
        );
        assert_eq!(baseline_stats.instances, 9);
        assert_eq!(stats.instances, 9);
        assert_eq!((baseline_stats.draw_calls, stats.draw_calls), (9, 6));
        assert_eq!(image, baseline_image);
        let [red, green, blue, _] = image.get_pixel(32, 32).unwrap();
        assert!(red > blue && blue > green, "{red}, {green}, {blue}");
        eprintln!(
            "mesh-viewer: GPU materials {baseline_materials} -> {}, main draws {} -> {}, identical {} pixels",
            counts.materials,
            baseline_stats.draw_calls,
            stats.draw_calls,
            image.width * image.height,
        );
    }

    #[test]
    fn material_sharing_preserves_exact_opaque_depth_ties() {
        let Some(mut engine) = headless() else {
            return;
        };
        let mesh = Arc::new(primitives::quad(Vec2::ONE));
        let alternating_materials = ModelData {
            primitives: [0, 1, 0]
                .map(|material| {
                    let mut part = ModelPrimitive::new(Arc::clone(&mesh));
                    part.material = Some(material);
                    part
                })
                .into(),
            materials: [Color::RED, Color::BLUE]
                .map(|emissive| MaterialDesc {
                    base_color: Color::BLACK,
                    emissive,
                    ..MaterialDesc::default()
                })
                .into(),
            ..ModelData::default()
        };

        let colored_quad = |color: Color| {
            let mut mesh = primitives::quad(Vec2::ONE);
            mesh.write_attribute(VertexSemantic::Color(0), 0, &[color; 4])
                .unwrap();
            Arc::new(mesh)
        };
        let red = colored_quad(Color::RED);
        let blue = colored_quad(Color::BLUE);
        let alternating_meshes = ModelData {
            primitives: [Arc::clone(&red), blue, red]
                .map(ModelPrimitive::new)
                .into(),
            ..ModelData::default()
        };
        for model in [alternating_materials, alternating_meshes] {
            let (_, baseline_stats, baseline) =
                render_model(&mut engine, distinct_materials(model.clone()));
            let (_, stats, shared) = render_model(&mut engine, model);
            assert_eq!(engine.scene().material_count(), 3);
            assert_eq!((baseline_stats.draw_calls, stats.draw_calls), (3, 3));
            assert_eq!(shared, baseline);
            let pixel = shared.get_pixel(32, 32).unwrap();
            assert!(pixel[0] > pixel[2], "{pixel:?}");
        }
    }
}
