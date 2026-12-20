use std::sync::Arc;

use engine_core::math::{Mat4, Vec3};
use engine_core::mesh::StandardVertex;
use engine_core::{Indices, MeshData, ModelData};
use engine_render::streaming::geometry::{
    AuthoredLevel, GeometryCompiler, GeometryIndex, GeometryLimits, GeometryPage, MeshSplits,
};
use engine_render::streaming::manifest::Error;

use super::fixture::*;

fn vertex(position: [f32; 3]) -> StandardVertex {
    StandardVertex::new(
        position,
        [0.0, 0.0, 1.0],
        [position[0] * 0.125, position[1] * 0.5],
        [0.2, 0.4, 0.6, 1.0],
    )
}

fn mesh(positions: &[[f32; 3]], indices: Vec<u32>) -> MeshData {
    MeshData::from_standard_vertices(
        positions.iter().copied().map(vertex).collect(),
        Some(Indices::U32(indices)),
    )
    .unwrap()
}

pub(super) struct Levels {
    coarse: ModelData,
    middle: ModelData,
    fine: ModelData,
    first_splits: Vec<MeshSplits>,
    next_splits: Vec<MeshSplits>,
}

impl Levels {
    pub(super) fn new(height: f32) -> Self {
        let xy = [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            [1.0, 1.0, height],
            [1.25, 0.25, height * 1.5],
        ];
        let model = |mesh| ModelData {
            primitives: vec![placement(Arc::new(mesh))],
            ..ModelData::default()
        };
        Self {
            coarse: model(mesh(&xy[..3], vec![0, 1, 2])),
            middle: model(mesh(&xy[..4], vec![0, 1, 3, 1, 2, 3, 2, 0, 3])),
            fine: model(mesh(&xy, vec![0, 1, 4, 1, 3, 4, 3, 0, 4, 1, 2, 3, 2, 0, 3])),
            first_splits: vec![MeshSplits {
                mesh: 0,
                children: vec![vec![0, 1, 2]],
            }],
            next_splits: vec![MeshSplits {
                mesh: 0,
                children: vec![vec![0, 1, 2], vec![3], vec![4]],
            }],
        }
    }

    fn authored(&self) -> [AuthoredLevel<'_>; 2] {
        [
            AuthoredLevel {
                model: &self.coarse,
                splits: &self.first_splits,
            },
            AuthoredLevel {
                model: &self.middle,
                splits: &self.next_splits,
            },
        ]
    }

    pub(super) fn fixture(&self) -> Fixture {
        let mut limits = GeometryLimits::default();
        limits.max_page_bytes = 330;
        Fixture::for_levels(self.fine.clone(), &self.authored(), limits)
    }

    fn compile(&self, limits: GeometryLimits) -> Result<(), Error> {
        GeometryCompiler::compile(ASSET, &self.fine, &self.authored(), limits).map(|_| ())
    }
}

#[test]
fn authored_roundtrip_uses_breadth_first_nodes_and_exact_source_triangles_at_every_level() {
    let levels = Levels::new(0.5);
    let fixture = levels.fixture();
    let reference = fixture.manifest.geometry.unwrap();
    let source = Arc::new(Probe::new(fixture.packed()));
    let pack = open(source.clone());
    let index = GeometryIndex::read(&pack, ASSET, reference, fixture.limits).unwrap();
    assert_eq!(source.reads(), 3);
    assert_eq!(index.levels(), 3);
    assert_eq!(index.roots(0), Some(0..1));
    assert_eq!(index.nodes()[0].children, 1..3);
    assert_eq!(index.nodes()[1].children, 3..5);
    assert_eq!(index.nodes()[2].children, 5..6);
    assert_eq!(index.node_level(6), None);
    assert_eq!(index.pages().len(), 9);
    assert_eq!(index.nodes()[1].parts.len(), 2);
    assert_eq!(index.meshes()[0].info.vertex_count, 5);
    assert_eq!(index.meshes()[0].info.index_count, 15);
    assert_eq!(index.nodes()[0].bounds.max.z, 0.75);
    assert!(index.nodes()[0].error > index.nodes()[1].error);
    assert!(index.nodes()[1].error >= 0.75);
    let sources = [&levels.coarse, &levels.middle, &levels.fine];
    let mut observed = [0u32; 3];
    for (node, row) in index.nodes().iter().enumerate() {
        let level = index.node_level(node as u32).unwrap() as usize;
        let expected = &sources[level].primitives[0].mesh;
        let stride = expected.layout.stride as usize;
        let all_triangles = expected.triangles().collect::<Vec<_>>();
        for part in row.parts.clone() {
            let page = GeometryPage::read(&pack, &index, part).unwrap();
            let offsets = page.source_vertices().to_vec();
            let ordinals = page.source_triangles().to_vec();
            let (bytes, _) = page.into_upload();
            let (vertices, indices) =
                bytes.split_at(index.pages()[part as usize - 1].vertex_bytes as usize);
            for (&id, bytes) in offsets.iter().zip(vertices.chunks_exact(stride)) {
                assert_eq!(
                    bytes,
                    endian_words(&expected.vertex_data[id as usize * stride..][..stride])
                );
            }
            for (&id, tri) in ordinals.iter().zip(indices.as_chunks::<12>().0.iter()) {
                assert_eq!(id, observed[level]);
                observed[level] += 1;
                let remap = [0, 4, 8].map(|offset| {
                    offsets
                        [u32::from_le_bytes(tri[offset..offset + 4].try_into().unwrap()) as usize]
                });
                assert_eq!(remap, all_triangles[id as usize]);
            }
        }
    }
    assert_eq!(observed, [1, 3, 5]);
    index
        .verify_against(&pack, &levels.fine, &levels.authored(), fixture.limits)
        .unwrap();
    let mut modified = levels.fine.clone();
    let mesh = Arc::make_mut(&mut modified.primitives[0].mesh);
    mesh.vertex_data[32..36].copy_from_slice(&0.75f32.to_ne_bytes());
    assert!(matches!(
        index.verify_against(&pack, &modified, &levels.authored(), fixture.limits),
        Err(Error::Invalid("geometry source vertex mismatch"))
    ));

    let mismatched = [MeshSplits {
        mesh: 0,
        children: vec![vec![0]],
    }];
    let mut authored = levels.authored();
    authored[0].splits = &mismatched;
    assert!(matches!(
        index.verify_against(&pack, &levels.fine, &authored, fixture.limits),
        Err(Error::Invalid("geometry source split arity mismatch"))
    ));

    let (_hub, consumer, wake) = subscribe(Arc::new(Probe::new(fixture.packed())));
    let address = engine_render::streaming::ResourceKey {
        source: SOURCE,
        key: reference.page_key(ASSET),
    };
    let lease = request(&consumer, &wake, address);
    let leased =
        GeometryIndex::from_lease(SOURCE, ASSET, reference, fixture.limits, &lease, |key| {
            consumer.entry(key)
        })
        .unwrap();
    assert_eq!(leased.levels(), index.levels());
    for row in leased.pages() {
        let lease = request(&consumer, &wake, row.key);
        let page =
            GeometryPage::from_lease(&leased, row.key.key.part, &lease, |key| consumer.entry(key))
                .unwrap();
        assert!(page.source_triangles().len() as u32 * 3 == row.index_count);
    }
}

#[test]
fn flat_authored_fans_and_identity_children_need_zero_error() {
    let fixture = Levels::new(0.0).fixture();
    let pack = open(Arc::new(Probe::new(fixture.packed())));
    let index = GeometryIndex::read(
        &pack,
        ASSET,
        fixture.manifest.geometry.unwrap(),
        fixture.limits,
    )
    .unwrap();
    assert!(index.nodes().iter().all(|node| node.error == 0.0));
    index.verify(&pack).unwrap();

    let model = fixture.model;
    let children = model.primitives[0].mesh.triangle_count();
    let splits = [MeshSplits {
        mesh: 0,
        children: (0..children as u32).map(|id| vec![id]).collect(),
    }];
    let levels = [AuthoredLevel {
        model: &model,
        splits: &splits,
    }];
    let fixture = Fixture::for_levels(model.clone(), &levels, GeometryLimits::default());
    let pack = open(Arc::new(Probe::new(fixture.packed())));
    let index = GeometryIndex::read(
        &pack,
        ASSET,
        fixture.manifest.geometry.unwrap(),
        fixture.limits,
    )
    .unwrap();
    assert!(index.nodes().iter().all(|node| node.error == 0.0));
    index.verify(&pack).unwrap();
}

#[test]
fn compiler_refuses_holes_boundary_edits_folded_winding_and_scope_changes() {
    let limits = GeometryLimits::default();
    let mut inputs = Levels::new(0.5);
    inputs.first_splits[0].children[0] = vec![0, 1, 1];
    assert!(matches!(
        inputs.compile(limits),
        Err(Error::Invalid(
            "authored geometry split child order or coverage"
        ))
    ));
    let mut inputs = Levels::new(0.5);
    inputs.first_splits[0].children[0] = vec![1, 0, 2];
    assert!(inputs.compile(limits).is_err());
    let mut inputs = Levels::new(0.5);
    inputs.first_splits[0].children[0] = vec![0, 1];
    assert!(matches!(
        inputs.compile(limits),
        Err(Error::Invalid("authored geometry split arity"))
    ));
    let mut inputs = Levels::new(0.5);
    inputs.first_splits[0].children.clear();
    assert!(inputs.compile(limits).is_err());

    let mut inputs = Levels::new(0.5);
    let coarse = Arc::make_mut(&mut inputs.coarse.primitives[0].mesh);
    coarse.vertex_data[12..16].copy_from_slice(&0.25f32.to_ne_bytes());
    assert!(matches!(
        inputs.compile(limits),
        Err(Error::Invalid("authored fan edge AB"))
    ));
    let mut inputs = Levels::new(0.5);
    let middle = Arc::make_mut(&mut inputs.middle.primitives[0].mesh);
    middle.vertex_data[3 * 48 + 4..3 * 48 + 8].copy_from_slice(&(-0.25f32).to_ne_bytes());
    assert!(matches!(
        inputs.compile(limits),
        Err(Error::Invalid("authored fan interior or winding"))
    ));
    let mut inputs = Levels::new(0.5);
    let middle = Arc::make_mut(&mut inputs.middle.primitives[0].mesh);
    middle.vertex_data[3 * 48 + 4..3 * 48 + 8].copy_from_slice(&0.0f32.to_ne_bytes());
    assert!(matches!(
        inputs.compile(limits),
        Err(Error::Invalid("authored fan interior or winding"))
    ));
    let mut inputs = Levels::new(0.5);
    let middle = Arc::make_mut(&mut inputs.middle.primitives[0].mesh);
    middle.indices = Some(Indices::U32(vec![1, 0, 3, 1, 2, 3, 2, 0, 3]));
    assert!(inputs.compile(limits).is_err());
    let mut inputs = Levels::new(0.5);
    let coarse = Arc::make_mut(&mut inputs.coarse.primitives[0].mesh);
    coarse.vertex_data[2 * 48 + 4..2 * 48 + 8].copy_from_slice(&0.0f32.to_ne_bytes());
    assert!(matches!(
        inputs.compile(limits),
        Err(Error::Invalid("degenerate authored geometry chart"))
    ));
    let mut inputs = Levels::new(0.5);
    inputs.coarse.primitives[0].transform = Mat4::from_translation(Vec3::X);
    assert!(matches!(
        inputs.compile(limits),
        Err(Error::Invalid(
            "authored geometry changed placements or mesh sharing"
        ))
    ));
    let mut inputs = Levels::new(0.5);
    inputs
        .coarse
        .materials
        .push(engine_core::MaterialDesc::default());
    assert!(matches!(
        inputs.compile(limits),
        Err(Error::Invalid("authored geometry changed materials"))
    ));
}

#[test]
fn group_caps_are_enforced_before_content_reads_and_recomputed_crc_cannot_certify_a_fan() {
    let levels = Levels::new(0.5);
    let fixture = levels.fixture();
    let reference = fixture.manifest.geometry.unwrap();
    let mut limits = fixture.limits;
    limits.max_sibling_bytes = 100;
    assert!(matches!(
        levels.compile(limits),
        Err(Error::Limit("geometry sibling proof bytes"))
    ));
    let source = Arc::new(Probe::new(fixture.packed()));
    let pack = open(source.clone());
    assert!(matches!(
        GeometryIndex::read(&pack, ASSET, reference, limits),
        Err(Error::Limit("geometry sibling proof bytes"))
    ));
    assert_eq!(source.reads(), 3);
    limits.max_sibling_bytes = fixture.limits.max_sibling_bytes;
    limits.max_depth = 2;
    assert!(levels.compile(limits).is_err());
    assert!(GeometryIndex::read(&pack, ASSET, reference, limits).is_err());

    let bad = repack(&fixture, 2, |bytes, _| {
        poke(bytes, 92 + 52 + 12, 0.125f32.to_bits())
    });
    let pack = open(Arc::new(Probe::new(bad)));
    let index = GeometryIndex::read(&pack, ASSET, reference, fixture.limits).unwrap();
    assert!(GeometryPage::read(&pack, &index, 1).is_ok());
    assert!(GeometryPage::read(&pack, &index, 2).is_ok());
    assert!(matches!(
        index.verify(&pack),
        Err(Error::Invalid("authored fan edge AB"))
    ));

    let bad = repack_all(&fixture, |part, bytes, _| {
        if part == 0 {
            let first_node = 48 + 56 + 73;
            poke(bytes, first_node + 28, 1.0f32.to_bits());
        } else if part == 1 {
            let end = bytes.len();
            poke(bytes, end - 4, 1.0f32.to_bits());
        }
    });
    let pack = open(Arc::new(Probe::new(bad)));
    let index = GeometryIndex::read(&pack, ASSET, reference, fixture.limits).unwrap();
    assert!(matches!(
        index.verify(&pack),
        Err(Error::Invalid("understated authored geometry error"))
    ));

    let bad = repack(&fixture, 1, |bytes, _| {
        let end = bytes.len();
        bytes[end - 5] &= !4;
    });
    let pack = open(Arc::new(Probe::new(bad)));
    let index = GeometryIndex::read(&pack, ASSET, reference, fixture.limits).unwrap();
    assert!(matches!(
        index.verify(&pack),
        Err(Error::Invalid("authored triangle correspondence"))
    ));
}
