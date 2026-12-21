//! CPU source/cook checks and ordinary Metal GPU HLOD comparison.

use std::time::Duration;

use engine_core::glam::{Mat4, Vec3};
use engine_render::streaming::{
    geometry::{CityOptions, CityPlacement, CityPlan},
    manifest::{AssetKey, Limits},
};
use engine_render::{Engine, EngineConfig, FrameOutcome, GpuConfig, GpuError, RenderError, Scene};

#[path = "../examples/city_hlod/fixture.rs"]
mod fixture;

const OPTIONS: CityOptions = CityOptions {
    cell_size: 16.0,
    max_bytes: 8 * 1024 * 1024,
    max_group_elements: 1024,
};

#[test]
fn cooked_city_preserves_shared_sources_bounds_and_exact_window() {
    for seam in [false, true] {
        let mut scene = Scene::new();
        let nodes = fixture::populate(&mut scene, seam);
        let original = scene.mesh(scene.node(nodes[0]).unwrap().mesh).unwrap();
        let plan = CityPlan::compile(fixture::ASSET, &scene, OPTIONS).unwrap();
        let [group] = plan.groups() else {
            panic!("expected one matching group")
        };
        assert_eq!(
            group.sources(),
            &[
                CityPlacement { node: 0, mesh: 0 },
                CityPlacement { node: 1, mesh: 0 },
                CityPlacement { node: 2, mesh: 0 }
            ]
        );
        assert_eq!(
            group.fine().triangle_count(),
            original.triangle_count() * nodes.len()
        );
        assert!(group.proxy().triangle_count() < group.fine().triangle_count());
        assert_eq!(group.fine().bounds(), group.proxy().bounds());
        let point = Vec3::new(3.0, 3.5, 0.0);
        let positions: Vec<_> = group.proxy().positions().collect();
        assert!(
            group.proxy().triangles().all(|tri| {
                let [a, b, c] = tri.map(|i| positions[i as usize]);
                (b - a).cross(point - a).z < 0.0
                    || (c - b).cross(point - b).z < 0.0
                    || (a - c).cross(point - c).z < 0.0
            }),
            "window filled"
        );
        let bytes = plan.encode(Limits::default()).unwrap();
        let again = CityPlan::compile(fixture::ASSET, &scene, OPTIONS)
            .unwrap()
            .encode(Limits::default())
            .unwrap();
        assert_eq!(bytes, again);
        assert!(
            CityPlan::decode(
                &bytes,
                AssetKey {
                    revision: 2,
                    ..fixture::ASSET
                },
                OPTIONS,
                Limits::default()
            )
            .is_err()
        );
        assert!(
            CityPlan::decode(
                &bytes[..bytes.len() - 1],
                fixture::ASSET,
                OPTIONS,
                Limits::default()
            )
            .is_err()
        );
        let mut corrupt = bytes.clone();
        let changed = corrupt.len() - 12;
        corrupt[changed] ^= 0x80;
        assert!(CityPlan::decode(&corrupt, fixture::ASSET, OPTIONS, Limits::default()).is_err());
        let decoded = CityPlan::decode(&bytes, fixture::ASSET, OPTIONS, Limits::default()).unwrap();
        assert_eq!(decoded.groups()[0].proxy(), group.proxy());
        assert_eq!(decoded.encode(Limits::default()).unwrap(), bytes);
    }
}

#[test]
fn overlap_mirror_and_budget_leave_originals() {
    let mut scene = Scene::new();
    let [a, b, c] = fixture::populate(&mut scene, false);
    let transform = scene.node(b).unwrap().transform;
    scene.set_node_transform(a, transform).unwrap();
    assert!(
        CityPlan::compile(fixture::ASSET, &scene, OPTIONS)
            .unwrap()
            .groups()
            .is_empty()
    );
    scene
        .set_node_transform(a, Mat4::from_translation(Vec3::new(1.0, 1.0, 0.0)))
        .unwrap();
    scene
        .set_node_transform(
            c,
            Mat4::from_scale_rotation_translation(
                Vec3::new(-1.0, 1.0, 1.0),
                engine_core::glam::Quat::IDENTITY,
                Vec3::new(15.0, 1.0, 0.0),
            ),
        )
        .unwrap();
    let plan = CityPlan::compile(fixture::ASSET, &scene, OPTIONS).unwrap();
    assert_eq!(plan.groups()[0].sources().len(), 2);
    let limited = CityOptions {
        max_bytes: 100,
        ..OPTIONS
    };
    assert!(CityPlan::compile(fixture::ASSET, &scene, limited).is_err());
    assert_eq!(scene.node_count(), 3);
    assert_eq!(scene.mesh_count(), 1);
}

#[test]
fn gpu_city_install_matches_source_and_restores_after_edits() {
    let config = EngineConfig {
        headless_size: (256, 144),
        mode: engine_render::RenderMode::Continuous,
        ..EngineConfig::default()
    };
    let mut engine = match Engine::new_headless(&GpuConfig::default(), config) {
        Ok(engine) => engine,
        Err(RenderError::Gpu(GpuError::NoAdapter(_) | GpuError::RequestDevice(_)))
            if std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") =>
        {
            return;
        }
        Err(error) => panic!("{error}"),
    };
    #[cfg(target_os = "macos")]
    assert_eq!(
        engine.context().adapter_info().backend,
        wgpu::Backend::Metal
    );
    let [a, b, c] = fixture::populate(engine.scene_mut(), true);
    let scene = engine.scene_mut();
    let duplicate = scene.mesh(scene.node(c).unwrap().mesh).unwrap().clone();
    let distinct = scene.add_mesh(duplicate).unwrap();
    scene.set_node_mesh(c, distinct).unwrap();
    let plan = CityPlan::compile(fixture::ASSET, engine.scene(), OPTIONS).unwrap();
    let group = &plan.groups()[0];
    let threshold = group.distance();
    let distances = [5.0, threshold + 0.1, threshold - 0.1, threshold * 0.9];
    let reference = distances.map(|distance| {
        engine.scene_mut().set_camera(fixture::camera(distance));
        let FrameOutcome::Rendered(stats) = engine.render_frame(Duration::ZERO).unwrap() else {
            panic!("no reference frame")
        };
        assert_eq!(stats.draw_calls, 2);
        assert_eq!(stats.triangles, group.fine().triangle_count() as u64);
        engine.read_headless_pixels().unwrap()
    });
    let mut install = plan.stage(&mut engine).unwrap();
    assert!(!install.is_active());
    assert_eq!(engine.scene().node_count(), 4);
    let FrameOutcome::Rendered(staged) = install.render_frame(&mut engine, Duration::ZERO).unwrap()
    else {
        panic!("no staged frame")
    };
    assert_eq!(staged.nodes_drawn, 3);
    engine.context().wait_idle().unwrap();
    let mut max_error = 0;
    for (i, (distance, expected)) in distances.into_iter().zip(&reference).enumerate() {
        engine.scene_mut().set_camera(fixture::camera(distance));
        let FrameOutcome::Rendered(stats) = install
            .render_frame(&mut engine, Duration::from_millis(i as u64 + 1))
            .unwrap()
        else {
            panic!("no city frame")
        };
        let actual = engine.read_headless_pixels().unwrap();
        assert!(install.is_active());
        assert_eq!(stats.nodes_drawn, 1);
        assert_eq!(stats.draw_calls, 1);
        let use_proxy = i == 1 || i == 2;
        assert_eq!(
            stats.nodes_lod_reduced != 0,
            use_proxy,
            "distance={distance}"
        );
        let expected_tris = if use_proxy {
            group.proxy()
        } else {
            group.fine()
        };
        assert_eq!(stats.triangles, expected_tris.triangle_count() as u64);
        max_error = max_error.max(
            actual
                .pixels
                .iter()
                .zip(&expected.pixels)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap(),
        );
    }
    assert!(max_error <= 1, "largest RGBA byte difference: {max_error}");
    eprintln!(
        "city pixel max error={max_error} fine={} proxy={} sidecar_bytes={}",
        group.fine().triangle_count(),
        group.proxy().triangle_count(),
        plan.encode(Limits::default()).unwrap().len()
    );
    let active = engine
        .scene()
        .nodes()
        .find_map(|(_, node)| node.lod.as_ref())
        .unwrap();
    let proxy = active.levels()[0].mesh;
    engine.scene_mut().remove_mesh(proxy).unwrap();
    let FrameOutcome::Rendered(eviction) = install
        .render_frame(&mut engine, Duration::from_millis(7))
        .unwrap()
    else {
        panic!("no eviction fallback frame")
    };
    assert_eq!(eviction.nodes_drawn, 3);
    assert!(!install.is_active());

    let mut install = plan.stage(&mut engine).unwrap();
    install
        .render_frame(&mut engine, Duration::from_millis(8))
        .unwrap();
    engine.context().wait_idle().unwrap();
    install
        .render_frame(&mut engine, Duration::from_millis(9))
        .unwrap();
    assert!(install.is_active());
    engine.renderer_mut().invalidate_device();
    let FrameOutcome::Rendered(reset) = install
        .render_frame(&mut engine, Duration::from_millis(10))
        .unwrap()
    else {
        panic!("no device fallback frame")
    };
    assert_eq!(reset.nodes_drawn, 3);
    assert!(!install.is_active());

    let mut install = plan.stage(&mut engine).unwrap();
    install
        .render_frame(&mut engine, Duration::from_millis(11))
        .unwrap();
    engine.context().wait_idle().unwrap();
    install
        .render_frame(&mut engine, Duration::from_millis(12))
        .unwrap();
    assert!(install.is_active());
    engine.scene_mut().set_node_visible(a, false).unwrap();
    engine
        .scene_mut()
        .set_node_transform(b, Mat4::from_translation(Vec3::new(7.0, 1.0, 0.0)))
        .unwrap();
    engine.scene_mut().remove_node(c).unwrap();
    let replacement = engine
        .scene()
        .node(b)
        .unwrap()
        .clone()
        .with_instances(Vec::new());
    let replacement = engine.scene_mut().add_node(replacement);
    let FrameOutcome::Rendered(stats) = install
        .render_frame(&mut engine, Duration::from_millis(13))
        .unwrap()
    else {
        panic!("no fallback frame")
    };
    assert!(!install.is_active());
    assert_eq!(stats.nodes_drawn, 1);
    assert!(!engine.scene().node(a).unwrap().visible);
    assert!(engine.scene().node(b).unwrap().instances.is_none());
    assert_eq!(
        engine.scene().node(replacement).unwrap().instances,
        Some(Vec::new())
    );
    assert_eq!(engine.scene().mesh_count(), 2);
    assert!(plan.stage(&mut engine).is_err());
    assert_eq!(engine.scene().node_count(), 3);
    assert!(engine.take_errors().is_empty());
}
