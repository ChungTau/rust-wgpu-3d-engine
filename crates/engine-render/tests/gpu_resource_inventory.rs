//! Logical snapshots from actual engine objects and the upload queue.

mod common;

use common::*;
use engine_render::prelude::*;
use engine_render::{TextureOptions, TextureOwner, ToneMapping};

#[test]
fn inventory_reports_actual_targets_and_never_counts_attachment_views_twice() {
    let Some(mut engine) = engine_with(
        16,
        16,
        RenderSettings {
            tone_mapping: ToneMapping::Aces,
            depth_prepass: true,
            ..RenderSettings::default()
        },
    ) else {
        return;
    };
    let cold = engine.sample_resource_inventory();
    assert_eq!(cold.textures.len(), 1);
    assert_eq!(cold.textures[0].owner, TextureOwner::Offscreen);
    assert_eq!(cold.ordinary.gpu, 1024);
    let mesh = engine.scene_mut().add_mesh(primitives::cube(1.0)).unwrap();
    let texture = engine
        .scene_mut()
        .add_texture(
            engine_core::ImageData::new(1, 1, engine_core::PixelFormat::Rgba8Unorm, vec![255; 4])
                .unwrap(),
            TextureOptions::default(),
        )
        .unwrap();
    let material = engine
        .scene_mut()
        .add_material(Material::lit(Color::WHITE).with_texture(0, texture))
        .unwrap();
    engine.scene_mut().add_node(Node::new(mesh, material));
    engine.render_to_image(32, 32).unwrap();
    let warm = engine.sample_resource_inventory();
    assert_eq!(
        warm.textures
            .iter()
            .filter(|row| row.owner == TextureOwner::Offscreen)
            .count(),
        2
    );
    assert_eq!(
        warm.textures
            .iter()
            .filter(
                |row| row.owner == TextureOwner::Attachment && row.format.is_depth_stencil_format()
            )
            .count(),
        1
    );
    assert_eq!(
        warm.textures
            .iter()
            .filter(|row| row.owner == TextureOwner::Scene)
            .count(),
        1
    );
    assert_eq!(warm.uploads.pending_ordinary_bytes, 0);
    assert!(warm.uploads.last_flush.bytes > 0);
    assert!(
        warm.ordinary.gpu
            > warm
                .textures
                .iter()
                .filter_map(|row| row.bytes)
                .sum::<u64>()
    );
    assert!(warm.pipelines.successful >= 2);
    assert!(warm.scene_cpu_bytes > 0);
    engine.trim();
    let trimmed = engine.sample_resource_inventory();
    assert!(trimmed.ordinary.gpu < warm.ordinary.gpu);
    assert_eq!(trimmed.sampled_peak.samples, 3);
    assert_eq!(trimmed.sampled_peak.categories.gpu, warm.ordinary.gpu);
}
