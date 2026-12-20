#![cfg(test)]

use engine_core::MaterialDesc;

use super::*;
use crate::scene::InstanceTransform;
use crate::streaming::cluster::{ClusterMode, ClusterOptions, ClusterReason};
use crate::streaming::manifest::{
    Material as CookedMaterial, MaterialBindings, Sampler, TextureBinding,
};
use crate::streaming::texture::TextureState;

fn cooked_pbr_quad() -> Arc<[u8]> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let model = ModelData {
        primitives: vec![ModelPrimitive {
            mesh: Arc::new(primitives::quad(Vec2::splat(1.2))),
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
