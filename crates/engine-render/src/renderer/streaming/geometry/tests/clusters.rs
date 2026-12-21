#![cfg(test)]

use engine_core::{MaterialDesc, MeshData, StandardVertex};

use super::*;
use crate::scene::InstanceTransform;
use crate::streaming::cluster::{ClusterMode, ClusterOptions, ClusterReason};
use crate::streaming::manifest::{
    Material as CookedMaterial, MaterialBindings, Sampler, TextureBinding,
};
use crate::streaming::texture::TextureState;

pub(super) fn cooked_pbr_quad() -> Arc<[u8]> {
    cooked_pbr_mesh(primitives::quad(Vec2::splat(1.2)))
}

fn cooked_pbr_mesh(mesh: MeshData) -> Arc<[u8]> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let model = ModelData {
        primitives: vec![ModelPrimitive {
            mesh: Arc::new(mesh),
            material: Some(0),
            transform: Mat4::IDENTITY,
            name: None,
        }],
        materials: vec![MaterialDesc {
            roughness: 0.4,
            metallic: 0.15,
            ..MaterialDesc::default()
        }],
        images: Vec::new(),
    };
    let limits = GeometryLimits {
        max_page_bytes: 340,
        ..GeometryLimits::default()
    };
    let compiled = GeometryCompiler::compile(KEY, &model, &[], limits).unwrap();
    let format = TextureFormat::Rgba8UnormSrgb;
    let variant = KEY.variant(0);
    let rgba = [
        236, 39, 65, 255, 70, 255, 192, 255, 18, 81, 215, 255, 218, 186, 45, 255,
    ];
    let mip = [132, 125, 128, 255];
    let blob = ktx2::write(format, 2, 2, &[&rgba, &mip], limits.manifest.ktx2).unwrap();
    let pages = ktx2::File::parse(&blob, limits.manifest.ktx2)
        .unwrap()
        .pack_pages(variant)
        .unwrap();
    let manifest = AssetManifest {
        key: KEY,
        geometry: Some(compiled.reference()),
        materials: vec![CookedMaterial {
            source_index: Some(0),
            factors: model.materials[0].clone(),
            bindings: MaterialBindings {
                base_color: Some(TextureBinding {
                    texture: 0,
                    tex_coord: 0,
                    sampler: Sampler::default(),
                }),
                ..MaterialBindings::default()
            },
        }],
        textures: vec![CookedTexture {
            name: Some("cluster PBR base color".into()),
            role: TextureRole::BaseColor,
            transfer: Transfer::Srgb,
            source_precision: SourcePrecision::Unorm(8),
            source_dimensions: [2; 2],
            target_dimensions: [2; 2],
            has_alpha: false,
            alpha_cutoff: None,
            exact_height: false,
            signed_hdr: false,
            environment_sh: None,
            preferred: Vec::new(),
            fallback: TextureVariant {
                key: variant,
                encoding: TextureEncoding::native(format, Decode::Direct, Sampling::Filtering),
                blob_len: blob.len() as u64,
                base_dimensions: [2; 2],
                tail_base: 0,
            },
        }],
    };
    let mut writer = PackWriter::new(PackLimits::default());
    let manifest_page = manifest.encode_page(limits.manifest).unwrap();
    manifest_page.push_to(&mut writer).unwrap();
    compiled.append_to(&mut writer).unwrap();
    writer.push_blob(&blob, &pages).unwrap();
    let file = std::env::temp_dir().join(format!(
        "w3d-r9-cluster-pbr-{}-{}.pack",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed),
    ));
    writer.finish(&file).unwrap();
    let data = std::fs::read(&file).unwrap();
    std::fs::remove_file(file).unwrap();
    data.into()
}

#[test]
fn indirect_consumes_the_live_two_page_pbr_draw_and_preserves_placement_order() {
    let Some(mut engine) = engine() else { return };
    engine.renderer_mut().set_settings(RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    });
    engine
        .scene_mut()
        .set_camera(Camera::orthographic(2.0, 0.1, 10.0).looking_at(
            Vec3::Z * 3.0,
            Vec3::ZERO,
            Vec3::Y,
        ));
    let (installed, _hub) = load_pack(
        &mut engine,
        cooked_pbr_quad(),
        SessionLimits {
            // The ordinary draw, readback and cluster work fit without a
            // prepass. Four extra page reads make the cluster delta overflow.
            max_uses: 15,
            ..SessionLimits::default()
        },
    );
    let node = engine.scene().resolve(installed.nodes()[0]).unwrap();
    engine
        .scene_mut()
        .set_node_keyed_instances(
            node,
            vec![
                (
                    4,
                    InstanceTransform::new(Mat4::IDENTITY).with_tint(Color::rgb(0.95, 0.5, 0.6)),
                ),
                (
                    9,
                    InstanceTransform::new(Mat4::IDENTITY).with_tint(Color::rgb(0.4, 1.0, 0.7)),
                ),
                (
                    6,
                    InstanceTransform::new(Mat4::from_translation(Vec3::X * 4.0)),
                ),
            ],
        )
        .unwrap();

    let start = Instant::now();
    loop {
        engine.service_streaming(64, 1 << 20);
        engine.render_to_image(64, 64).unwrap();
        if engine
            .geometry_info(installed.meshes()[0])
            .is_some_and(|info| info.active_pages == 2)
            && engine
                .resident_info(installed.textures()[0])
                .is_some_and(|info| info.state == TextureState::Resident)
        {
            break;
        }
        wait(start, "real PBR pages and native base color");
    }
    let direct = engine.render_to_image(64, 64).unwrap().pixels;
    assert!(
        direct
            .as_chunks::<4>()
            .0
            .iter()
            .any(|rgba| rgba[0] > 60 && rgba[1] > 20)
    );
    let texture = engine
        .resident_info(installed.textures()[0])
        .unwrap()
        .image
        .expect("native R7 base color");

    for mode in [ClusterMode::CpuOracle, ClusterMode::Indirect] {
        engine
            .set_cluster_options(ClusterOptions::new(mode))
            .unwrap();
        let actual = engine.render_to_image(64, 64).unwrap().pixels;
        let stats = engine
            .cluster_stats()
            .expect("presented cluster diagnostics");
        assert_eq!(
            (stats.effective, stats.reason),
            (mode, ClusterReason::None),
            "{stats:?}"
        );
        assert_eq!(
            (stats.placements, stats.page_reads, stats.resident_slots),
            (3, 2, 6)
        );
        match mode {
            ClusterMode::CpuOracle => assert_eq!(stats.oracle_retained, Some(4)),
            ClusterMode::Indirect => {
                assert_eq!(
                    (stats.workgroups, stats.indirect_calls, stats.argument_bytes),
                    (1, 6, 120)
                );
            }
            _ => unreachable!(),
        }
        assert_eq!(actual, direct, "full frame in {mode:?}");
        if mode == ClusterMode::Indirect {
            let warmed = engine.render_to_image(64, 64).unwrap();
            let warmed_stats = engine.cluster_stats().unwrap();
            assert_eq!(warmed.pixels, direct);
            assert!(warmed_stats.table_cache_hit, "{warmed_stats:?}");
            assert_eq!(warmed_stats.table_bytes_uploaded, 0);

            let unrelated = crate::Scene::default();
            assert!(!engine.renderer_mut().unbind_cooked(&unrelated, &installed));
            assert_eq!(engine.render_to_image(64, 64).unwrap().pixels, direct);
            let still_warm = engine.cluster_stats().unwrap();
            assert!(still_warm.table_cache_hit);
            assert_eq!(still_warm.table_bytes_uploaded, 0);
        }

        assert_eq!(
            engine
                .resident_info(installed.textures()[0])
                .unwrap()
                .image
                .as_ref(),
            Some(&texture),
        );
    }

    engine.renderer_mut().set_settings(RenderSettings {
        sample_count: 1,
        depth_prepass: true,
        ..RenderSettings::default()
    });
    let refused = engine.render_to_image(64, 64).unwrap();
    let stats = engine.cluster_stats().unwrap();
    assert_eq!(
        (stats.effective, stats.reason),
        (ClusterMode::Direct, ClusterReason::ReceiptCapacity),
        "{stats:?}"
    );
    assert_eq!((stats.workgroups, stats.indirect_calls), (0, 0));
    assert_eq!(refused.pixels, direct);
    assert_eq!(
        engine
            .geometry_info(installed.meshes()[0])
            .unwrap()
            .active_pages,
        2
    );

    engine.renderer_mut().set_settings(RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    });
    let recovered = engine.render_to_image(64, 64).unwrap();
    assert_eq!(
        engine.cluster_stats().unwrap().effective,
        ClusterMode::Indirect
    );
    assert_eq!(recovered.pixels, direct);
    let small = ClusterOptions::new(ClusterMode::Indirect)
        .with_limits(5, 1, 16 << 20)
        .unwrap();
    engine.set_cluster_options(small).unwrap();
    let refused = engine.render_to_image(64, 64).unwrap();
    let stats = engine.cluster_stats().unwrap();
    assert_eq!(
        (stats.effective, stats.reason),
        (ClusterMode::Direct, ClusterReason::Limit)
    );
    assert_eq!((stats.workgroups, stats.indirect_calls), (0, 0));
    assert_eq!(refused.pixels, direct);
    engine
        .set_cluster_options(ClusterOptions::new(ClusterMode::Indirect))
        .unwrap();
    engine.render_to_image(64, 64).unwrap();
    engine.render_to_image(64, 64).unwrap();
    let accepted = engine.cluster_stats().unwrap();
    assert!(accepted.table_cache_hit && accepted.table_gpu_bytes != 0);
    engine.scene_mut().remove_cooked(&installed).unwrap();
    engine.service_streaming(64, 1 << 20);
    assert_eq!(
        engine.streaming_stats().unwrap().device,
        crate::streaming::Cost::default()
    );
    assert_eq!(engine.cluster_stats().unwrap().frame, accepted.frame);
    assert!(engine.take_errors().is_empty());
}

#[test]
fn compact_indirect_retains_frozen_fallback_order_and_retires_scratch() {
    let positions = [0.0, -3.0, 0.2, 0.35];
    let vertices = positions
        .into_iter()
        .flat_map(|x| {
            [[x - 0.4, -0.4, 0.0], [x + 0.4, -0.4, 0.0], [x, 0.5, 0.0]]
                .into_iter()
                .map(|position| {
                    StandardVertex::new(position, [0.0, 0.0, 1.0], [0.5, 0.5], [1.0; 4])
                })
        })
        .collect();
    let pack = cooked_pbr_mesh(MeshData::from_standard_vertices(vertices, None).unwrap());
    for (max_uses, expected_reason) in [
        (21, ClusterReason::ReceiptCapacity),
        (128, ClusterReason::None),
    ] {
        let Some(mut engine) = engine() else { return };
        engine.renderer_mut().set_settings(RenderSettings {
            sample_count: 1,
            ..RenderSettings::default()
        });
        engine
            .scene_mut()
            .set_camera(Camera::orthographic(2.0, 0.1, 10.0).looking_at(
                Vec3::Z * 3.0,
                Vec3::ZERO,
                Vec3::Y,
            ));
        let (installed, _hub) = load_pack_with_slabs(
            &mut engine,
            pack.clone(),
            SessionLimits {
                max_uses,
                ..SessionLimits::default()
            },
            true,
        );
        let node = engine.scene().resolve(installed.nodes()[0]).unwrap();
        engine
            .scene_mut()
            .set_node_keyed_instances(
                node,
                vec![
                    (
                        3,
                        InstanceTransform::new(Mat4::IDENTITY).with_tint(Color::rgb(0.9, 0.2, 0.3)),
                    ),
                    (
                        4,
                        InstanceTransform::new(Mat4::IDENTITY).with_tint(Color::rgb(0.3, 0.4, 1.0)),
                    ),
                    (
                        5,
                        InstanceTransform::new(Mat4::from_translation(Vec3::Y * 4.0)),
                    ),
                ],
            )
            .unwrap();
        let start = Instant::now();
        loop {
            engine.service_streaming(64, 1 << 20);
            engine.render_to_image(64, 64).unwrap();
            if engine
                .geometry_info(installed.meshes()[0])
                .is_some_and(|info| info.active_pages == 4)
                && engine
                    .resident_info(installed.textures()[0])
                    .is_some_and(|info| info.state == TextureState::Resident)
            {
                break;
            }
            wait(start, "four compact geometry pages and texture");
        }
        let oracle = ClusterOptions::new(ClusterMode::CpuOracle);
        engine.set_cluster_options(oracle).unwrap();
        let expected = engine.render_to_image(64, 64).unwrap().pixels;
        assert!(
            expected
                .as_chunks::<4>()
                .0
                .iter()
                .any(|pixel| pixel[0] > 60)
        );
        let fixed = ClusterOptions::new(ClusterMode::Indirect);
        engine.set_cluster_options(fixed).unwrap();
        assert_eq!(engine.render_to_image(64, 64).unwrap().pixels, expected);
        let legacy = engine.cluster_stats().unwrap();
        assert_eq!(legacy.effective, ClusterMode::Indirect, "{legacy:?}");
        assert_eq!(
            (
                legacy.indirect_calls,
                legacy.compact_calls,
                legacy.compact_index_bytes
            ),
            (12, 0, 0)
        );
        assert_eq!(legacy.compact_reason, ClusterReason::Disabled);

        engine
            .set_cluster_options(fixed.with_slab_compaction(true))
            .unwrap();
        assert_eq!(engine.render_to_image(64, 64).unwrap().pixels, expected);
        let stats = engine.cluster_stats().unwrap();
        assert_eq!(stats.effective, ClusterMode::Indirect, "{stats:?}");
        assert_eq!(stats.compact_reason, expected_reason, "{stats:?}");
        assert_eq!(stats.argument_records, legacy.argument_records);
        assert_eq!(stats.argument_bytes, legacy.argument_bytes);
        assert_eq!(stats.triangle_upper_bound, legacy.triangle_upper_bound);
        if expected_reason == ClusterReason::None {
            assert_eq!(stats.indirect_calls, 6);
            assert_eq!(stats.compact_calls, 6);
            assert_eq!(stats.compact_index_bytes, 144);
            assert_eq!(stats.compact_argument_bytes, 120);
            let frozen_charge = legacy.table_bytes_built
                + legacy.table_gpu_bytes
                + legacy.table_bytes_uploaded
                + legacy.output_gpu_bytes;
            let limited = fixed
                .with_slab_compaction(true)
                .with_limits(1024, 1, frozen_charge)
                .unwrap();
            engine.set_cluster_options(limited).unwrap();
            assert_eq!(engine.render_to_image(64, 64).unwrap().pixels, expected);
            let limited = engine.cluster_stats().unwrap();
            assert_eq!(limited.effective, ClusterMode::Indirect, "{limited:?}");
            assert_eq!(limited.compact_reason, ClusterReason::Limit, "{limited:?}");

            engine
                .set_cluster_options(fixed.with_slab_compaction(true))
                .unwrap();
            engine
                .set_visibility_mode(crate::visibility::VisibilityMode::Visibility)
                .unwrap();
            assert_eq!(engine.render_to_image(64, 64).unwrap().pixels, expected);
            let fallback = engine.cluster_stats().unwrap();
            assert_eq!(fallback.indirect_calls, legacy.indirect_calls);
            assert_eq!(fallback.compact_reason, ClusterReason::IncompatibleFrame);
            assert_eq!(fallback.compact_index_bytes, 0);
        } else {
            assert_eq!(stats.indirect_calls, legacy.indirect_calls);
            assert_eq!(stats.compact_index_bytes, 0);
        }
        engine.scene_mut().remove_cooked(&installed).unwrap();
        engine.service_streaming(64, 1 << 20);
        assert_eq!(engine.streaming_stats().unwrap().device, Cost::default());
        assert!(engine.take_errors().is_empty());
    }
}

fn motion_camera(x: f32) -> Camera {
    let center = Vec3::X * x;
    Camera::orthographic(2.0, 0.1, 10.0).looking_at(center + Vec3::Z * 3.0, center, Vec3::Y)
}

fn settle_motion_fixture(engine: &mut Engine, installed: &CookedInstance) {
    let start = Instant::now();
    loop {
        engine.service_streaming(64, 1 << 20);
        engine.render_to_image(64, 64).unwrap();
        if engine
            .geometry_info(installed.meshes()[0])
            .is_some_and(|info| info.active_pages == 2)
            && engine
                .resident_info(installed.textures()[0])
                .is_some_and(|info| info.state == TextureState::Resident)
        {
            return;
        }
        wait(start, "motion fixture pages and texture");
    }
}

#[test]
fn indirect_motion_reuses_the_table_but_refreshes_view_and_rebuilds_for_data_changes() {
    let Some(mut engine) = engine() else { return };
    engine.renderer_mut().set_settings(RenderSettings {
        sample_count: 4,
        depth_prepass: true,
        ..RenderSettings::default()
    });
    engine.scene_mut().set_camera(motion_camera(0.0));
    let (installed, _hub) = load_pack(&mut engine, cooked_pbr_quad(), SessionLimits::default());
    settle_motion_fixture(&mut engine, &installed);
    let node = engine.scene().resolve(installed.nodes()[0]).unwrap();

    let indirect = ClusterOptions::new(ClusterMode::Indirect);
    engine.set_cluster_options(indirect).unwrap();
    let center = engine.render_to_image(64, 64).unwrap();
    let cold = engine.cluster_stats().unwrap();
    assert_eq!(cold.effective, ClusterMode::Indirect);
    assert!(cold.table_bytes_built > 0 && cold.table_bytes_uploaded > 0);
    assert!(!cold.table_cache_hit);

    engine.scene_mut().set_camera(motion_camera(0.35));
    let shifted = engine.render_to_image(64, 64).unwrap();
    let reused = engine.cluster_stats().unwrap();
    assert!(reused.table_cache_hit, "{reused:?}");
    assert_eq!(
        (reused.table_bytes_built, reused.table_bytes_uploaded),
        (0, 0)
    );
    assert_eq!(reused.cut_epoch, cold.cut_epoch);
    assert_eq!(reused.argument_records, cold.argument_records);
    assert_eq!(reused.readback_gpu_bytes, 0);
    assert!(reused.observation.is_none());
    assert_ne!(reused.frame, cold.frame);
    assert_ne!(shifted.pixels, center.pixels);
    engine.set_cluster_options(indirect).unwrap();
    assert_eq!(
        engine.render_to_image(64, 64).unwrap().pixels,
        shifted.pixels
    );

    for tint in [Color::rgb(0.7, 0.4, 0.9), Color::rgb(0.4, 0.8, 0.9)] {
        engine.scene_mut().set_node_tint(node, tint).unwrap();
        let actual = engine.render_to_image(64, 64).unwrap();
        let rebuilt = engine.cluster_stats().unwrap();
        assert_eq!(rebuilt.effective, ClusterMode::Indirect);
        assert!(!rebuilt.table_cache_hit && rebuilt.table_bytes_uploaded > 0);
        assert_eq!(rebuilt.argument_records, cold.argument_records);
        assert_ne!(actual.pixels, shifted.pixels);
        engine.set_cluster_options(indirect).unwrap();
        assert_eq!(
            engine.render_to_image(64, 64).unwrap().pixels,
            actual.pixels
        );
    }

    engine.trim();
    engine.scene_mut().set_camera(motion_camera(-0.35));
    engine.render_to_image(64, 64).unwrap();
    let trimmed = engine.cluster_stats().unwrap();
    assert!(!trimmed.table_cache_hit, "{trimmed:?}");
    engine.scene_mut().remove_cooked(&installed).unwrap();
    engine.service_streaming(64, 1 << 20);
    assert_eq!(engine.streaming_stats().unwrap().device, Cost::default());
    assert!(engine.take_errors().is_empty());
}

#[test]
fn indirect_motion_rejects_same_count_different_frustum_membership() {
    let Some(mut engine) = engine() else { return };
    engine.renderer_mut().set_settings(RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    });
    engine.scene_mut().set_camera(motion_camera(-2.0));
    let (installed, _hub) = load_pack(&mut engine, cooked_pbr_quad(), SessionLimits::default());
    let left = engine.scene().resolve(installed.nodes()[0]).unwrap();
    engine
        .scene_mut()
        .set_node_transform(left, Mat4::from_translation(Vec3::X * -2.0))
        .unwrap();
    let mut right = engine.scene().node(left).unwrap().clone();
    right.transform = Mat4::from_translation(Vec3::X * 2.0);
    right.tint = Color::rgb(0.25, 0.8, 0.45);
    let right = engine.scene_mut().add_node(right);
    settle_motion_fixture(&mut engine, &installed);

    let indirect = ClusterOptions::new(ClusterMode::Indirect);
    engine.set_cluster_options(indirect).unwrap();
    let left_image = engine.render_to_image(64, 64).unwrap();
    let left_stats = engine.cluster_stats().unwrap();
    assert_eq!(left_stats.placements, 1);
    assert_eq!(left_stats.effective, ClusterMode::Indirect);
    let revision = engine.scene().instance_data_revision();

    engine.scene_mut().set_camera(motion_camera(2.0));
    let right_image = engine.render_to_image(64, 64).unwrap();
    let right_stats = engine.cluster_stats().unwrap();
    assert_eq!(engine.scene().instance_data_revision(), revision);
    assert_eq!(right_stats.cut_epoch, left_stats.cut_epoch);
    assert_eq!(right_stats.placements, left_stats.placements);
    assert_eq!(right_stats.cluster_batches, left_stats.cluster_batches);
    assert_eq!(right_stats.direct_batches, left_stats.direct_batches);
    assert!(!right_stats.table_cache_hit && right_stats.table_bytes_uploaded > 0);
    assert_ne!(right_image.pixels, left_image.pixels);

    engine.set_cluster_options(indirect).unwrap();
    assert_eq!(
        engine.render_to_image(64, 64).unwrap().pixels,
        right_image.pixels
    );
    engine.scene_mut().remove_node(right).unwrap();
    engine.scene_mut().remove_cooked(&installed).unwrap();
    engine.service_streaming(64, 1 << 20);
    assert_eq!(engine.streaming_stats().unwrap().device, Cost::default());
    assert!(engine.take_errors().is_empty());
}

#[test]
fn indirect_motion_reculls_reused_placements_with_the_current_frustum() {
    let Some(mut engine) = engine() else { return };
    engine.renderer_mut().set_settings(RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    });
    engine.scene_mut().set_camera(motion_camera(-2.0));
    let (installed, _hub) = load_pack(&mut engine, cooked_pbr_quad(), SessionLimits::default());
    let node = engine.scene().resolve(installed.nodes()[0]).unwrap();
    // Keep both placements in one CPU batch. The GPU must switch which one survives.
    engine
        .scene_mut()
        .set_node_keyed_instances(
            node,
            vec![
                (
                    3,
                    InstanceTransform::new(Mat4::from_translation(Vec3::X * -2.0))
                        .with_tint(Color::rgb(1.0, 0.3, 0.4)),
                ),
                (
                    4,
                    InstanceTransform::new(Mat4::from_translation(Vec3::X * 2.0))
                        .with_tint(Color::rgb(0.3, 0.8, 1.0)),
                ),
            ],
        )
        .unwrap();
    settle_motion_fixture(&mut engine, &installed);

    let oracle = ClusterOptions::new(ClusterMode::CpuOracle);
    let indirect = ClusterOptions::new(ClusterMode::Indirect);
    engine.set_cluster_options(oracle).unwrap();
    let left_reference = engine.render_to_image(64, 64).unwrap();
    let left_oracle = engine.cluster_stats().unwrap();
    assert_eq!(left_oracle.effective, ClusterMode::CpuOracle);
    assert_eq!(left_oracle.oracle_retained, Some(2));

    engine.set_cluster_options(indirect).unwrap();
    assert_eq!(
        engine.render_to_image(64, 64).unwrap().pixels,
        left_reference.pixels
    );
    let cold = engine.cluster_stats().unwrap();
    assert_eq!(cold.effective, ClusterMode::Indirect);
    assert_eq!((cold.placements, cold.resident_slots), (2, 4));
    assert!(!cold.table_cache_hit && cold.table_bytes_uploaded > 0);

    engine.scene_mut().set_camera(motion_camera(2.0));
    let reused_image = engine.render_to_image(64, 64).unwrap();
    let reused = engine.cluster_stats().unwrap();
    assert_eq!(reused.effective, ClusterMode::Indirect);
    assert!(reused.table_cache_hit, "{reused:?}");
    assert_eq!(
        (reused.table_bytes_built, reused.table_bytes_uploaded),
        (0, 0)
    );
    assert_eq!((reused.placements, reused.resident_slots), (2, 4));
    assert_eq!(reused.readback_gpu_bytes, 0);

    engine.set_cluster_options(oracle).unwrap();
    let right_reference = engine.render_to_image(64, 64).unwrap();
    let right_oracle = engine.cluster_stats().unwrap();
    assert_eq!(right_oracle.effective, ClusterMode::CpuOracle);
    assert_eq!(right_oracle.oracle_retained, Some(2));
    assert_ne!(left_reference.pixels, right_reference.pixels);
    for image in [&left_reference, &right_reference] {
        let (pixels, _) = image.pixels.as_chunks::<4>();
        assert_ne!(
            pixels[0],
            pixels[32 * 64 + 32],
            "expected a foreground quad"
        );
    }

    engine.set_cluster_options(indirect).unwrap();
    let rebuilt_image = engine.render_to_image(64, 64).unwrap();
    let rebuilt = engine.cluster_stats().unwrap();
    assert_eq!(rebuilt.effective, ClusterMode::Indirect);
    assert!(!rebuilt.table_cache_hit && rebuilt.table_bytes_uploaded > 0);

    assert!(
        reused_image.pixels == right_reference.pixels,
        "cache hit lost the newly visible placement"
    );
    assert!(
        reused_image.pixels == rebuilt_image.pixels,
        "cache hit differed from a fresh indirect table"
    );
    assert!(engine.take_errors().is_empty());
}
