#![cfg(test)]

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use engine_core::math::Mat4;
use engine_core::mesh::StandardVertex;
use engine_core::{Indices, MeshData, ModelData, ModelPrimitive};

use super::super::manifest::AssetKey;
use super::super::{MemorySource, Pack, PackLimits, PackWriter, PageSpec, SourceId};
use super::{
    AuthoredLevel, CompiledGeometry, Error, GeometryCompiler, GeometryIndex, GeometryLimits,
    GeometryPage, GeometryWitness, MeshSplits, PAGE_PAYLOAD,
};

pub(super) const ASSET: AssetKey = AssetKey {
    asset: 94,
    revision: 21,
};
const SOURCE: SourceId = SourceId {
    namespace: 362,
    version: 1,
};

pub(super) fn compile() -> CompiledGeometry {
    let position = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.5, 0.5, 0.25],
    ];
    let model = |count, indices| {
        let vertices = position[..count]
            .iter()
            .copied()
            .map(|xyz| StandardVertex::new(xyz, [0.0, 0.0, 1.0], [xyz[0], xyz[1]], [1.0; 4]))
            .collect();
        let mesh = MeshData::from_standard_vertices(vertices, Some(Indices::U32(indices))).unwrap();
        ModelData {
            primitives: vec![ModelPrimitive {
                mesh: Arc::new(mesh),
                material: None,
                transform: Mat4::IDENTITY,
                name: None,
            }],
            ..ModelData::default()
        }
    };
    let coarse = model(3, vec![0, 1, 2]);
    let fine = model(4, vec![0, 1, 3, 1, 2, 3, 2, 0, 3]);
    let splits = [MeshSplits {
        mesh: 0,
        children: vec![vec![0, 1, 2]],
    }];
    let levels = [AuthoredLevel {
        model: &coarse,
        splits: &splits,
    }];
    GeometryCompiler::compile(ASSET, &fine, &levels, GeometryLimits::default()).unwrap()
}

struct Temporary(PathBuf);

impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn pack(compiled: &CompiledGeometry, source: SourceId, orphan: bool) -> Pack {
    static ID: AtomicU32 = AtomicU32::new(0);
    let path = Temporary(std::env::temp_dir().join(format!(
        "w3d-authored-proof-{}-{}.pack",
        std::process::id(),
        ID.fetch_add(1, Ordering::Relaxed),
    )));
    let mut writer = PackWriter::new(PackLimits::default());
    compiled.append_to(&mut writer).unwrap();
    let extra = [1u8];
    let orphan_spec = [PageSpec {
        payload: PAGE_PAYLOAD,
        ..PageSpec::whole(super::key(ASSET, 99), 1)
    }];
    if orphan {
        writer.push_blob(&extra, &orphan_spec).unwrap();
    }
    writer.finish(&path.0).unwrap();
    let bytes = std::fs::read(&path.0).unwrap();
    Pack::open(
        Arc::new(MemorySource::new(source, bytes.into())),
        PackLimits::default(),
    )
    .unwrap()
}

fn witness(pack: &Pack, index: &GeometryIndex, part: u32) -> GeometryWitness {
    let mut page = GeometryPage::read(pack, index, part).unwrap();
    page.take_witness()
}

#[test]
fn complete_sibling_proof_rejects_missing_reused_foreign_and_altered_parts() {
    let compiled = compile();
    let reference = compiled.reference();
    let limits = GeometryLimits::default();
    let owned = pack(&compiled, SOURCE, false);
    let index = GeometryIndex::read(&owned, ASSET, reference, limits).unwrap();
    assert_eq!(index.nodes().len(), 3);
    assert_eq!(index.pages().len(), 3);
    let root = witness(&owned, &index, 1);
    let mut page = GeometryPage::read(&owned, &index, 2).unwrap();
    let left = page.take_witness();
    let taken = page.take_witness();
    let _ = page.into_upload();
    let right = witness(&owned, &index, 3);
    assert!(left.retained_bytes() > 0);
    assert_eq!(taken.retained_bytes(), 0);
    assert!(index.sibling_capture_bytes(0).unwrap() > 0);
    index
        .validate_siblings(0, &[(3, &right), (1, &root), (2, &left)])
        .unwrap();
    assert!(
        index
            .validate_siblings(0, &[(1, &root), (2, &left)])
            .is_err()
    );
    assert!(
        index
            .validate_siblings(0, &[(1, &root), (2, &left), (2, &left)])
            .is_err()
    );
    assert!(
        index
            .validate_siblings(0, &[(1, &root), (2, &taken), (3, &right)])
            .is_err()
    );
    assert!(
        index
            .validate_siblings(0, &[(1, &root), (2, &right), (3, &left)])
            .is_err()
    );
    assert!(
        index
            .validate_siblings(1, &[(1, &root), (2, &left), (3, &right)])
            .is_err()
    );

    let foreign = pack(
        &compiled,
        SourceId {
            version: 2,
            ..SOURCE
        },
        false,
    );
    let foreign_index = GeometryIndex::read(&foreign, ASSET, reference, limits).unwrap();
    let other = witness(&foreign, &foreign_index, 2);
    assert!(matches!(
        index.validate_siblings(0, &[(1, &root), (2, &other), (3, &right)]),
        Err(Error::Directory(_))
    ));

    let mut altered = witness(&owned, &index, 1);
    altered.data.as_mut().unwrap().marks[0] &= !4;
    assert!(
        index
            .validate_siblings(0, &[(1, &altered), (2, &left), (3, &right)])
            .is_err()
    );
}

#[test]
fn index_preflight_is_lazy_and_full_verify_rejects_unreferenced_geometry() {
    let compiled = compile();
    let pack = pack(&compiled, SOURCE, true);
    let index = GeometryIndex::read(
        &pack,
        ASSET,
        compiled.reference(),
        GeometryLimits::default(),
    )
    .unwrap();
    assert!(matches!(index.verify(&pack), Err(Error::Directory(key)) if key.part == 99));
}
