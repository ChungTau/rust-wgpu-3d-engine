//! Ordered fan inference keeps source geometry, mesh sharing and placements.

use std::sync::Arc;

use engine_core::glam::{Mat4, Vec3};
use engine_core::{Indices, MaterialDesc, MeshData, ModelData, ModelPrimitive, StandardVertex};
use engine_render::streaming::geometry::{
    AuthoredLevel, GeometryCompiler, GeometryIndex, GeometryLimits,
};
use engine_render::streaming::manifest::AssetKey;
use engine_render::streaming::{FileSource, Pack, PackLimits, PackWriter, SourceId};

const KEY: AssetKey = AssetKey {
    asset: 331,
    revision: 1,
};

fn model(reversed: bool, seam: bool, degenerate: bool) -> ModelData {
    let positions = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, if degenerate { 0.0 } else { 2.0 }, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.5, 0.0],
    ];
    let vertices = positions
        .into_iter()
        .enumerate()
        .take(if seam { 5 } else { 4 })
        .map(|(i, position)| {
            StandardVertex::new(
                position,
                [0.0, 0.0, 1.0],
                [position[0], if i == 4 { 1.0 } else { position[1] }],
                [1.0; 4],
            )
        })
        .collect();
    let second = if seam {
        [1, 2, 4]
    } else if reversed {
        [1, 3, 2]
    } else {
        [1, 2, 3]
    };
    let indices = [[0, 1, 3], second, [2, 0, 3]]
        .into_iter()
        .flatten()
        .collect();
    let mesh =
        Arc::new(MeshData::from_standard_vertices(vertices, Some(Indices::U16(indices))).unwrap());
    ModelData {
        primitives: vec![
            ModelPrimitive {
                mesh: Arc::clone(&mesh),
                material: Some(0),
                transform: Mat4::IDENTITY,
                name: Some(String::from("first")),
            },
            ModelPrimitive {
                mesh,
                material: Some(1),
                transform: Mat4::from_translation(Vec3::X * 3.0),
                name: Some(String::from("shared")),
            },
        ],
        materials: vec![MaterialDesc::default(), MaterialDesc::default()],
        ..ModelData::default()
    }
}

#[test]
fn inferred_levels_verify_against_the_original_finest_mesh() {
    let model = model(false, false, false);
    let limits = GeometryLimits::default();
    let (compiled, inferred) = GeometryCompiler::compile_automatic(KEY, &model, limits).unwrap();
    let [(coarse, splits)] = inferred.as_slice() else {
        panic!("expected one inferred level")
    };
    assert!(Arc::ptr_eq(
        &coarse.primitives[0].mesh,
        &coarse.primitives[1].mesh
    ));
    assert_eq!(coarse.primitives[0].mesh.vertex_count, 3);
    assert_eq!(
        coarse.primitives[1].transform,
        model.primitives[1].transform
    );
    assert_eq!(coarse.primitives[1].material, Some(1));
    assert_eq!(splits[0].children, [vec![0, 1, 2]]);
    let path = std::env::temp_dir().join(format!("w3d-automatic-{}.pack", std::process::id()));
    let mut writer = PackWriter::new(PackLimits::default());
    compiled.append_to(&mut writer).unwrap();
    writer.finish(&path).unwrap();
    let source = Arc::new(
        FileSource::open(
            SourceId {
                namespace: 331,
                version: 1,
            },
            &path,
        )
        .unwrap(),
    );
    let pack = Pack::open(source, PackLimits::default()).unwrap();
    std::fs::remove_file(path).unwrap();
    let index = GeometryIndex::read(&pack, KEY, compiled.reference(), limits).unwrap();
    assert_eq!(index.levels(), 2);
    index
        .verify_against(
            &pack,
            &model,
            &[AuthoredLevel {
                model: coarse,
                splits,
            }],
            limits,
        )
        .unwrap();
}

#[test]
fn reversed_degenerate_and_attribute_seam_fans_keep_the_original_level() {
    for (reversed, seam, degenerate) in [
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        let model = model(reversed, seam, degenerate);
        let (automatic, inferred) =
            GeometryCompiler::compile_automatic(KEY, &model, GeometryLimits::default()).unwrap();
        let original =
            GeometryCompiler::compile(KEY, &model, &[], GeometryLimits::default()).unwrap();
        assert!(inferred.is_empty());
        assert_eq!(automatic.reference(), original.reference());
    }
}
