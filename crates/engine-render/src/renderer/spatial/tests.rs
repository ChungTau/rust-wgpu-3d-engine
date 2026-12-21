#![cfg(test)]

use super::*;
use crate::pipeline::TargetKey;
use crate::renderer::frame_encoding::FrameView;
use crate::renderer::mirrors::PagedMesh;
use crate::renderer::shadows::{ShadowMap, collect_casters};
use crate::{
    GpuConfig, GpuContext, InstanceTransform, Lod, Material, MeshHandle, NoHooks, OffscreenTarget,
    RenderSettings, RenderStats, UploadQueue,
};
use engine_core::glam::Mat4;
use engine_core::{Camera, Color, primitives};

fn camera(x: f32) -> Camera {
    Camera::orthographic(8.0, 0.1, 32.0).looking_at(
        Vec3::new(x, 0.0, 10.0),
        Vec3::new(x, 0.0, 0.0),
        Vec3::Y,
    )
}

#[test]
fn unions_and_leaves_match_direct_tests_in_draw_sequence() {
    let mut spatial = StaticIndex::default();
    let mut leaves = Vec::new();
    for seq in 0..1307u32 {
        let position = Vec3::new(
            (seq.wrapping_mul(131) % 73) as f32 - 36.0,
            (seq.wrapping_mul(61) % 43) as f32 - 21.0,
            -((seq.wrapping_mul(79) % 29) as f32),
        );
        let seq_bounds = Aabb::from_center_half_extents(position, Vec3::splat(0.5));
        spatial.bounds.push(seq_bounds);
        spatial
            .handles
            .push(NodeHandle::from_raw_parts(seq * 2 + 1, 7));
        leaves.push(Leaf::new(seq, seq_bounds));
    }
    spatial
        .fallback
        .resize(spatial.bounds.len().div_ceil(64), 0);
    spatial.visible.resize(spatial.fallback.len(), 0);
    for chunk in leaves.chunks_mut(300) {
        let root = spatial.spans.len();
        spatial.roots.push(root);
        spatial.subdivide(chunk, spatial.order.len());
        spatial.scene_union = spatial.scene_union.union(&spatial.unions[root]);
        spatial.order.extend(chunk.iter().map(|leaf| leaf.seq));
    }

    for camera in [camera(-12.0), camera(1.5), camera(15.0), Camera::default()] {
        let frustum = Frustum::from_view_projection(&camera.view_projection(1.0));
        spatial.query(Some(&frustum));
        let (culled, actual) = spatial.candidates(Some(&frustum)).unwrap();
        let expected: Vec<_> = spatial
            .bounds
            .iter()
            .enumerate()
            .filter_map(|(seq, bounds)| frustum.intersects_aabb(bounds).then_some(seq as u32))
            .collect();
        assert_eq!(culled as usize, spatial.bounds.len() - expected.len());
        let actual = actual.map(
            |Candidate {
                 seq,
                 handle,
                 bounds,
             }| {
                assert_eq!(handle.index(), seq * 2 + 1);
                assert_eq!(handle.generation(), 7);
                assert_eq!(bounds, Some(spatial.bounds[seq as usize]));
                seq
            },
        );
        assert!(actual.eq(expected));
    }

    let overflow = Frustum::from_view_projection(&(Mat4::IDENTITY * f32::MAX));
    spatial.query(Some(&overflow));
    assert!(spatial.candidates(Some(&overflow)).is_none());
    let nan = Frustum::from_view_projection(&(Mat4::IDENTITY * f32::NAN));
    spatial.query(Some(&nan));
    assert!(spatial.candidates(Some(&nan)).is_none());
}

fn gpu() -> Option<GpuContext> {
    match GpuContext::new_headless(&GpuConfig::default()) {
        Ok(gpu) => {
            #[cfg(target_os = "macos")]
            assert_eq!(gpu.adapter_info().backend, wgpu::Backend::Metal);
            Some(gpu)
        }
        Err(error) => {
            assert_ne!(
                std::env::var("W3D_REQUIRE_GPU").as_deref(),
                Ok("1"),
                "W3D_REQUIRE_GPU=1 but no GPU is available: {error}"
            );
            eprintln!("SKIPPED (no GPU adapter): {error}");
            None
        }
    }
}

fn sync(renderer: &mut Renderer, gpu: &GpuContext, scene: &mut Scene) {
    let mut uploads = UploadQueue::new();
    renderer.ensure_core(gpu.device(), &mut uploads);
    renderer.sync_resources(gpu.device(), scene, &mut uploads);
    uploads.flush(gpu.queue());
}

fn set_paged(renderer: &mut Renderer, mesh: MeshHandle) {
    let layout = renderer.mirrors.meshes[mesh.index() as usize]
        .take()
        .unwrap()
        .mesh_layout;
    renderer.mirrors.paged_meshes.insert(
        mesh.index(),
        PagedMesh {
            handle: mesh,
            layout,
            asset_revision: 1,
        },
    );
}

const CUSTOM_SHADER: &str = r#"
@vertex
fn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(position.xy, 0.5, 1.0);
}
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0);
}
"#;

#[test]
fn mixed_draws_keep_original_order_stats_and_hidden_lod_history() {
    let Some(gpu) = gpu() else { return };
    let mut scene = Scene::new();
    let mesh = scene.add_mesh(primitives::cube(1.0)).unwrap();
    let dynamic = scene
        .add_mesh_with(primitives::cube(1.0), MeshUsage::Dynamic)
        .unwrap();
    let paged = scene.add_mesh(primitives::cube(1.0)).unwrap();
    let stale_mesh = scene.add_mesh(primitives::cube(1.0)).unwrap();
    scene.remove_mesh(stale_mesh).unwrap();
    let material = scene.add_material(Material::lit(Color::WHITE)).unwrap();
    let unavailable = scene.add_material(Material::unlit(Color::WHITE)).unwrap();
    let stale_material = scene.add_material(Material::unlit(Color::WHITE)).unwrap();
    scene.remove_material(stale_material).unwrap();
    let shader = scene
        .add_shader("camera-independent", CUSTOM_SHADER)
        .unwrap();
    let custom = scene.add_material(Material::custom(shader)).unwrap();
    assert_eq!(stale_material.index(), custom.index());
    assert_ne!(stale_material.generation(), custom.generation());
    let visible = Node::new(mesh, material);
    let offscreen = visible
        .clone()
        .with_transform(Mat4::from_translation(Vec3::X * 100.0));
    let discarded = scene.add_node(visible.clone());
    let hole = scene.add_node(visible.clone());
    scene.remove_node(discarded).unwrap();
    let recycled = scene.add_node(offscreen.clone());
    assert_eq!(discarded.index(), recycled.index());
    assert_ne!(discarded.generation(), recycled.generation());
    scene.remove_node(hole).unwrap();
    let fallback_nodes = [
        Node {
            material: custom,
            ..offscreen.clone()
        },
        Node {
            material: unavailable,
            ..offscreen.clone()
        },
        Node {
            material: stale_material,
            ..offscreen.clone()
        },
        Node {
            mesh: paged,
            ..offscreen.clone()
        },
        Node {
            mesh: stale_mesh,
            ..offscreen.clone()
        },
        offscreen
            .clone()
            .with_instances(vec![InstanceTransform::new(Mat4::IDENTITY)]),
        offscreen.clone().with_cull(false),
        offscreen
            .clone()
            .with_lod(Lod::new(vec![]).unwrap().with_cull_distance(20.0).unwrap()),
    ]
    .map(|node| scene.add_node(node));
    let hidden_lod = scene.add_node(
        visible
            .clone()
            .with_visible(false)
            .with_lod(Lod::new(vec![]).unwrap().with_cull_distance(20.0).unwrap()),
    );
    let mut projective = visible.clone();
    projective.transform.x_axis.w = 1.0;
    let projective = scene.add_node(projective);
    let dynamic = scene.add_node(Node {
        mesh: dynamic,
        ..offscreen.clone()
    });
    for i in 0..SLOTS_PER_FRAME + MIN_NODES {
        scene.add_node(if i % 137 == 0 {
            visible.clone()
        } else {
            offscreen.clone()
        });
    }
    // Leave a real hole earlier than the final visible node, after all insertions.
    scene.remove_node(fallback_nodes[3]).unwrap();
    let tail_paged = scene.add_node(Node {
        mesh: paged,
        ..offscreen
    });
    let hole = scene.add_node(visible);
    let tail = scene.add_node(Node::new(mesh, material));
    scene.remove_node(hole).unwrap();

    let mut baseline = Renderer::new(gpu.device(), RenderSettings::default());
    let mut indexed = Renderer::new(gpu.device(), RenderSettings::default());
    for renderer in [&mut baseline, &mut indexed] {
        sync(renderer, &gpu, &mut scene);
        set_paged(renderer, paged);
        renderer.mirrors.materials[unavailable.index() as usize]
            .as_mut()
            .unwrap()
            .gpu = None;
    }
    let target = TargetKey {
        color: wgpu::TextureFormat::Rgba8UnormSrgb,
        depth: Some(wgpu::TextureFormat::Depth32Float),
        samples: 1,
        oit: false,
    };
    let first = FrameView::new(&camera(0.0), 1.0, true);
    indexed.prepare_spatial(&scene, first.frustum.as_ref());
    assert!(
        indexed
            .static_index
            .candidates(first.frustum.as_ref())
            .is_none()
    );

    indexed.prepare_spatial(&scene, first.frustum.as_ref());
    assert_eq!(indexed.static_index.next_slot, SLOTS_PER_FRAME);
    assert!(
        indexed
            .static_index
            .candidates(first.frustum.as_ref())
            .is_none()
    );

    for (x, cull) in [(0.0, true), (100.0, true), (0.0, false)] {
        scene.set_camera(camera(x));
        let view = FrameView::new(scene.camera(), 1.0, cull);
        indexed.prepare_spatial(&scene, view.frustum.as_ref());
        if cull {
            let (culled, candidates) = indexed
                .static_index
                .candidates(view.frustum.as_ref())
                .unwrap();
            assert!(culled > 0);
            let candidates: Vec<_> = candidates.collect();
            for handle in [
                fallback_nodes[0],
                fallback_nodes[1],
                fallback_nodes[2],
                fallback_nodes[4],
                fallback_nodes[5],
                fallback_nodes[6],
                fallback_nodes[7],
                tail_paged,
                projective,
                dynamic,
            ] {
                assert!(
                    candidates
                        .iter()
                        .any(|candidate| candidate.handle == handle && candidate.bounds.is_none())
                );
            }
            assert!(
                !candidates.iter().any(
                    |candidate| candidate.handle == hidden_lod || candidate.handle == discarded
                )
            );
            if x == 0.0 {
                let candidate = candidates
                    .iter()
                    .find(|candidate| candidate.handle == tail)
                    .unwrap();
                assert_ne!(candidate.seq, tail.index());
            }
        } else {
            assert!(indexed.static_index.candidates(None).is_none());
        }
        let mut expected = RenderStats::default();
        let mut actual = RenderStats::default();
        baseline.select_lods(&scene);
        indexed.select_lods(&scene);
        let reference = baseline.build_draws(
            gpu.device(),
            &scene,
            target,
            &view,
            true,
            None,
            &mut expected,
        );
        let optimized =
            indexed.build_draws(gpu.device(), &scene, target, &view, true, None, &mut actual);
        assert!(reference.is_ok());
        assert!(optimized.is_ok());
        assert_eq!(actual, expected);
        assert_eq!(indexed.draws, baseline.draws);
        if x == 0.0 && cull {
            assert!(
                !indexed
                    .draws
                    .iter()
                    .any(|draw| draw.node == recycled.index())
            );
            let light_view = Frustum::from_view_projection(&camera(100.0).view_projection(1.0));
            let mut map = ShadowMap::new(gpu.device(), 32, 1, 1);
            let mut shadow_draws = Vec::new();
            collect_casters(
                gpu.device(),
                &scene,
                &indexed.mirrors,
                &indexed.pipelines,
                indexed.core.as_ref().unwrap(),
                &indexed.lod_levels,
                None,
                &mut map,
                &[light_view],
                &mut shadow_draws,
            )
            .unwrap();
            assert!(
                shadow_draws
                    .iter()
                    .any(|draw| draw.node == recycled.index())
            );
        }
        assert_eq!(
            indexed.lod_levels[hidden_lod.index() as usize],
            baseline.lod_levels[hidden_lod.index() as usize]
        );
        assert!(indexed.lod_levels[hidden_lod.index() as usize].is_some());
    }
    assert!(indexed.take_errors().is_empty());
    assert!(baseline.take_errors().is_empty());
    assert!(gpu.errors().take().is_empty());
}

#[test]
fn changes_rollback_scene_device_and_trim_reenter_the_draw_scan() {
    let Some(gpu) = gpu() else { return };
    let mut scene = Scene::new();
    scene.set_camera(camera(0.0));
    let mesh = scene.add_mesh(primitives::cube(1.0)).unwrap();
    let material = scene.add_material(Material::lit(Color::WHITE)).unwrap();
    let base = Node::new(mesh, material).with_transform(Mat4::from_translation(Vec3::X * 100.0));
    for _ in 0..MIN_NODES {
        scene.add_node(base.clone());
    }
    let changed = scene.add_node(base.clone());
    let mut renderer = Renderer::new(gpu.device(), RenderSettings::default());
    let target =
        OffscreenTarget::new(gpu.device(), 32, 32, wgpu::TextureFormat::Rgba8UnormSrgb).unwrap();
    let render = |renderer: &mut Renderer, scene: &mut Scene, commit: bool| {
        let mut uploads = UploadQueue::new();
        let encoded = renderer
            .encode(
                gpu.device(),
                scene,
                &target.frame_target(),
                &mut NoHooks,
                &mut uploads,
            )
            .unwrap();
        if commit {
            uploads.flush(gpu.queue());
            gpu.queue().submit([encoded.commands]);
        } else {
            uploads.discard();
        }
        assert!(renderer.take_errors().is_empty());
        encoded.stats
    };

    assert_eq!(
        render(&mut renderer, &mut scene, false).nodes_culled as usize,
        MIN_NODES + 1
    );
    render(&mut renderer, &mut scene, true);
    assert!(
        !renderer.static_index.built,
        "discarded upload invalidated the warming stamp"
    );
    render(&mut renderer, &mut scene, true);
    assert!(renderer.static_index.built);
    scene.set_node_transform(changed, Mat4::IDENTITY).unwrap();
    let view = FrameView::new(scene.camera(), 1.0, true);
    let mut stats = RenderStats::default();
    let recorded = renderer.build_draws(
        gpu.device(),
        &scene,
        TargetKey {
            color: wgpu::TextureFormat::Rgba8UnormSrgb,
            depth: Some(wgpu::TextureFormat::Depth32Float),
            samples: 1,
            oit: false,
        },
        &view,
        true,
        None,
        &mut stats,
    );
    assert!(recorded.is_ok());
    assert_eq!(stats.nodes_drawn, 1);
    assert_eq!(renderer.draws[0].node, changed.index());
    assert_eq!(render(&mut renderer, &mut scene, true).nodes_drawn, 1);
    assert!(!renderer.static_index.built);
    render(&mut renderer, &mut scene, true);
    assert!(renderer.static_index.built);
    scene.replace_mesh(mesh, primitives::cube(1.5)).unwrap();
    render(&mut renderer, &mut scene, true);
    assert!(!renderer.static_index.built);
    render(&mut renderer, &mut scene, true);
    assert!(renderer.static_index.built);

    renderer.mirrors.resource_sync_incomplete = true;
    render(&mut renderer, &mut scene, true);
    assert!(!renderer.static_index.built);
    renderer.mirrors.resource_sync_incomplete = false;
    render(&mut renderer, &mut scene, true);
    render(&mut renderer, &mut scene, true);
    assert!(renderer.static_index.built);

    renderer.trim();
    assert_eq!(renderer.static_index.handles.capacity(), 0);
    render(&mut renderer, &mut scene, true);
    assert!(!renderer.static_index.built);
    render(&mut renderer, &mut scene, true);
    assert!(renderer.static_index.built);
    renderer.invalidate_device();
    assert!(!renderer.static_index.built);
    render(&mut renderer, &mut scene, true);
    render(&mut renderer, &mut scene, true);
    assert!(renderer.static_index.built);

    let mut other = Scene::new();
    render(&mut renderer, &mut other, true);
    assert!(!renderer.static_index.built);
    assert!(gpu.errors().take().is_empty());
}
