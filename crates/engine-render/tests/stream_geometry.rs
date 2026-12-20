//! Kind 5 paged geometry, authenticated parts and independent source reconstruction.

use std::sync::Arc;

use engine_core::math::{Mat4, Vec3};
use engine_core::{AlphaMode, IndexFormat, Indices, MeshData, PrimitiveTopology};
use engine_render::streaming::geometry::{
    GeometryCompiler, GeometryIndex, GeometryLimits, GeometryPage, INDEX_PAYLOAD, PAGE_PAYLOAD,
};
use engine_render::streaming::manifest::{AssetManifest, Error, Geometry, GeometryRef};
use engine_render::streaming::{PackError, PageSpec, PayloadMeta, ResourceKey};

#[path = "stream_geometry/authored.rs"]
mod authored;
#[path = "stream_geometry/fixture.rs"]
mod fixture;
use fixture::*;

#[test]
fn file_and_memory_index_reads_do_not_fetch_content_and_preserve_source_order() {
    let fixture = Fixture::new();
    let bytes = fixture.packed();
    assert_eq!(bytes, fixture.packed());
    let source = Arc::new(Probe::new(bytes));
    let pack = open(source.clone());
    let manifest = AssetManifest::read(&pack, ASSET, fixture.limits.manifest).unwrap();
    manifest
        .preflight(fixture.limits.manifest, |key| pack.entry(key).copied())
        .unwrap();
    assert_eq!(manifest, fixture.manifest);
    let reference = manifest.geometry.unwrap();
    let index_entry = pack.entry(reference.page_key(ASSET)).unwrap();
    assert_eq!(index_entry.payload, INDEX_PAYLOAD);
    assert!(
        reference
            .read(&pack, ASSET, fixture.limits.manifest)
            .is_err()
    );
    let index = GeometryIndex::read(&pack, ASSET, reference, fixture.limits).unwrap();
    assert_eq!(source.reads(), 4); // Header, directory, manifest, failed V1 reads no bytes, index.
    let reads = source.ranges();
    assert!(!index.pages().iter().any(|page| {
        let entry = pack.entry(page.key.key).unwrap();
        reads.iter().any(|&(offset, _)| offset == entry.offset)
    }));
    assert!(
        index.retained_bytes()
            <= GeometryIndex::capture_bytes(reference.bytes, fixture.limits).unwrap()
    );
    assert_eq!(index.meshes().len(), 3);
    assert_eq!(
        index
            .primitives()
            .iter()
            .map(|p| p.mesh)
            .collect::<Vec<_>>(),
        [0, 0, 1, 2]
    );
    assert_eq!(index.primitives()[1].material, Some(1));
    assert_eq!(
        index.primitives()[1].transform,
        fixture.model.primitives[1].transform
    );
    assert_eq!(
        index.primitives()[1].name.as_deref(),
        Some("shared masked placement")
    );
    assert_eq!(
        index.meshes()[0].info.index_format,
        Some(IndexFormat::Uint32)
    );
    assert_eq!(
        index.meshes()[1].info.index_format,
        Some(IndexFormat::Uint16)
    );
    assert_eq!(index.meshes()[2].info.index_format, None);
    assert_eq!(index.roots(0), Some(0..2));
    assert_eq!(index.roots(1), Some(2..3));
    assert_eq!(index.roots(2), Some(3..4));
    assert_eq!(index.roots(3), None);
    assert_eq!(index.pages().len(), 4);
    assert!(
        index
            .nodes()
            .iter()
            .all(|node| node.error == 0.0 && node.children == (0..0))
    );
    for row in index.pages() {
        let entry = pack.entry(row.key.key).unwrap();
        assert_eq!(entry.payload, PAGE_PAYLOAD);
        assert_eq!(entry.stored, row.stored);
        assert_eq!(pack.parent(entry.key), None);
        assert_eq!(pack.dependencies(entry.key), Some(&[][..]));
    }
    verify_source(&pack, &index, &fixture.model);
    assert_eq!(source.reads(), reads.len() + index.pages().len());

    let path = write_fixture(&fixture);
    let pack = open(Arc::new(
        engine_render::streaming::FileSource::open(SOURCE, &path.0).unwrap(),
    ));
    let index = GeometryIndex::read(&pack, ASSET, reference, fixture.limits).unwrap();
    verify_source(&pack, &index, &fixture.model);
}

#[test]
fn lease_roundtrip_checks_source_part_receipt_and_same_directory() {
    let fixture = Fixture::new();
    let reference = fixture.manifest.geometry.unwrap();
    let source = Arc::new(Probe::new(fixture.packed()));
    let (hub, consumer, wake) = subscribe(source.clone());
    let index_address = ResourceKey {
        source: SOURCE,
        key: reference.page_key(ASSET),
    };
    let baseline_read_bytes = hub.stats().read_bytes;
    let lease = request(&consumer, &wake, index_address);
    let index =
        GeometryIndex::from_lease(SOURCE, ASSET, reference, fixture.limits, &lease, |key| {
            consumer.entry(key)
        })
        .unwrap();
    assert_eq!(source.reads(), 3);
    assert_eq!(
        hub.stats().read_bytes - baseline_read_bytes,
        reference.bytes
    );
    let mut other_source = SOURCE;
    other_source.version += 1;
    assert!(matches!(
        GeometryIndex::from_lease(
            other_source,
            ASSET,
            reference,
            fixture.limits,
            &lease,
            |key| consumer.entry(key)
        ),
        Err(Error::Directory(_)),
    ));
    assert!(matches!(
        GeometryIndex::from_lease(SOURCE, ASSET, reference, fixture.limits, &lease, |_| None),
        Err(Error::Directory(_)),
    ));
    for row in index.pages() {
        assert!(consumer.parent(row.key).is_none());
        assert!(consumer.dependency(row.key, 0).is_none());
    }
    let address = index.pages()[1].key;
    let page = request(&consumer, &wake, address);
    let decoded = GeometryPage::from_lease(&index, 2, &page, |key| consumer.entry(key)).unwrap();
    assert_eq!(decoded.source_triangles(), &[1]);
    assert_eq!(decoded.source_vertices(), &[3, 4, 5]);
    assert!(matches!(
        GeometryPage::from_lease(&index, 1, &page, |key| consumer.entry(key)),
        Err(Error::Directory(_))
    ));
    assert!(matches!(
        GeometryPage::from_lease(&index, 2, &page, |_| Some(lease.entry())),
        Err(Error::Directory(_))
    ));
    assert!(matches!(
        GeometryPage::from_lease(&index, 2, &lease, |key| consumer.entry(key)),
        Err(Error::Directory(_))
    ));
    assert_eq!(
        source.ranges().last(),
        Some(&(page.entry().offset, page.bytes().len()))
    );
    assert_eq!(
        hub.stats().read_bytes - baseline_read_bytes,
        reference.bytes + page.entry().stored
    );

    // A caller reusing a source ID cannot switch to a different directory when
    // requesting a part. The index retains the exact entry including its CRC.
    let changed = repack(&fixture, 2, |body, _| poke(body, 156, 0.125f32.to_bits()));
    let (_other_hub, different, wake) = subscribe(Arc::new(Probe::new(changed)));
    let other_page = request(&different, &wake, address);
    assert!(matches!(
        GeometryPage::from_lease(&index, 2, &other_page, |key| different.entry(key)),
        Err(Error::Directory(_)),
    ));
}

#[test]
fn malformed_index_with_valid_crc_refuses_invalid_graph_counts_and_directory() {
    let fixture = Fixture::new();
    let original = fixture.packed();
    let reference = fixture.manifest.geometry.unwrap();
    let first_part = reference.bytes as usize - 4 * 32;
    let first_node = first_part - 4 * 48;
    let first_mesh = 48;
    let first_placement = first_mesh + 3 * 56;
    let vectors = [
        ("signature", 0, 0),
        ("asset", 8, ASSET.asset as u32 + 1),
        ("revision", 16, ASSET.revision as u32 + 1),
        ("encoded part", 24, 1),
        ("reserved flags", 28, 4),
        ("mesh count", 32, u32::MAX),
        ("root range", first_mesh + 48, 1),
        (
            "placement transform overflow",
            first_placement + 9,
            f32::MAX.to_bits(),
        ),
        (
            "nonaffine transform",
            first_placement + 21,
            1.0f32.to_bits(),
        ),
        ("node mesh", first_node, 2),
        ("node nonfinite bound", first_node + 4, f32::NAN.to_bits()),
        ("node error", first_node + 28, f32::INFINITY.to_bits()),
        ("child before parent", first_node + 32, 1),
        ("discontinuous part", first_node + 40, 2),
        ("part owner", first_part, 2),
        ("part length", first_part + 4, u32::MAX),
        ("fractional vertex record", first_part + 12, 191),
        ("empty part", first_part + 20, 0),
        ("meshlet count overflow", first_part + 24, u32::MAX),
        ("source triangle order", first_part + 28, 1),
    ];
    for (name, offset, value) in vectors {
        let bad = repack(&fixture, 0, |body, _| poke(body, offset, value));
        let pack = open(Arc::new(Probe::new(bad)));
        assert!(
            GeometryIndex::read(&pack, ASSET, reference, fixture.limits).is_err(),
            "accepted {name}",
        );
    }
    for part in [0, 1] {
        let bad = repack(&fixture, part, |_, spec| {
            spec.parent = Some(ASSET.manifest_key());
        });
        let pack = open(Arc::new(Probe::new(bad)));
        assert!(matches!(
            GeometryIndex::read(&pack, ASSET, reference, fixture.limits),
            Err(Error::Directory(_))
        ));
    }
    let dependencies = [ASSET.manifest_key()];
    let bad = repack(&fixture, 2, |_, spec| spec.dependencies = &dependencies);
    let pack = open(Arc::new(Probe::new(bad)));
    assert!(matches!(
        GeometryIndex::read(&pack, ASSET, reference, fixture.limits),
        Err(Error::Directory(_))
    ));
    let wrong_layout = repack(&fixture, 1, |_, spec| spec.payload = INDEX_PAYLOAD);
    let pack = open(Arc::new(Probe::new(wrong_layout)));
    assert!(matches!(
        GeometryIndex::read(&pack, ASSET, reference, fixture.limits),
        Err(Error::Directory(_))
    ));
    let wrong_layout = repack(&fixture, 0, |_, spec| spec.payload = PAGE_PAYLOAD);
    let pack = open(Arc::new(Probe::new(wrong_layout)));
    assert!(matches!(
        fixture
            .manifest
            .preflight(fixture.limits.manifest, |key| pack.entry(key).copied()),
        Err(Error::Directory(_)),
    ));

    let pack = open(Arc::new(Probe::new(original)));
    let mut impossible = reference;
    impossible.part = 1;
    assert!(
        GeometryIndex::check_entry(
            ASSET,
            impossible,
            pack.entry(reference.page_key(ASSET)).unwrap(),
            fixture.limits.manifest,
        )
        .is_err()
    );
}

#[test]
fn malformed_parts_with_valid_crc_refuse_slack_out_of_range_and_bad_attributes() {
    let fixture = Fixture::new();
    let reference = fixture.manifest.geometry.unwrap();
    let vertex = 92 + 52;
    let element = vertex + 3 * 64;
    let remap = element + 3 * 4;
    let vectors = [
        ("signature", 0, 0),
        ("foreign part", 24, 2),
        ("reserved flags", 28, 8),
        ("foreign mesh", 32, 2),
        ("foreign node", 36, 1),
        ("bad stride", 40, 48),
        ("bad vertex total", 44, 4),
        ("bad page bounds", 56, f32::NEG_INFINITY.to_bits()),
        ("bad meshlet bounds", 92, (-1.0f32).to_bits()),
        ("UV span", 124, f32::NAN.to_bits()),
        ("slack vertex range", 128, 1),
        ("empty meshlet", 140, 0),
        ("bad tangent", vertex + 48, f32::NAN.to_bits()),
        ("index outside meshlet", element, 3),
        ("unused meshlet vertex", element + 4, 0),
        ("source ID out of range", remap, 999),
        ("duplicate source ID", remap + 4, 0),
        ("wrong triangle ordinal", remap + 12, 1),
    ];
    for (name, offset, word) in vectors {
        let bad = repack(&fixture, 1, |body, _| poke(body, offset, word));
        let pack = open(Arc::new(Probe::new(bad)));
        let index = GeometryIndex::read(&pack, ASSET, reference, fixture.limits).unwrap();
        assert!(
            GeometryPage::read(&pack, &index, 1).is_err(),
            "accepted {name}"
        );
    }
    let mut corrupt = fixture.packed();
    let pack = open(Arc::new(Probe::new(corrupt.clone())));
    let entry = pack
        .entry(GeometryRef { part: 1, bytes: 0 }.page_key(ASSET))
        .unwrap();
    corrupt[entry.offset as usize] ^= 0x3a;
    let pack = open(Arc::new(Probe::new(corrupt)));
    let index = GeometryIndex::read(&pack, ASSET, reference, fixture.limits).unwrap();
    assert!(matches!(
        GeometryPage::read(&pack, &index, 1),
        Err(Error::Pack(PackError::PayloadChecksum(_)))
    ));
    assert!(GeometryPage::read(&pack, &index, 2).is_ok());
    assert!(GeometryPage::read(&pack, &index, 0).is_err());
    assert!(GeometryPage::read(&pack, &index, 5).is_err());
}

#[test]
fn configured_limits_and_unsupported_inputs_are_refused() {
    let fixture = Fixture::new();
    let reference = fixture.manifest.geometry.unwrap();
    for edit in [
        (|l: &mut GeometryLimits| l.max_index_bytes = 100) as fn(&mut GeometryLimits),
        |l| l.max_page_bytes = 200,
        |l| l.max_pages = 3,
        |l| l.max_nodes = 3,
        |l| l.max_meshlets = 3,
        |l| l.max_depth = 0,
        |l| l.manifest.max_label_bytes = 2,
        |l| l.manifest.max_primitives = 2,
    ] {
        let mut limits = fixture.limits;
        edit(&mut limits);
        assert!(GeometryCompiler::compile(ASSET, &fixture.model, &[], limits).is_err());
        let pack = open(Arc::new(Probe::new(fixture.packed())));
        assert!(GeometryIndex::read(&pack, ASSET, reference, limits).is_err());
    }
    let mut limits = fixture.limits;
    limits.max_compile_bytes = 300;
    assert!(matches!(
        GeometryCompiler::compile(ASSET, &fixture.model, &[], limits),
        Err(Error::Limit("geometry compiler memory")),
    ));
    let mut invalid = fixture.model.clone();
    invalid.materials[0].alpha_mode = AlphaMode::Blend;
    assert!(GeometryCompiler::compile(ASSET, &invalid, &[], fixture.limits).is_err());
    let mut invalid = fixture.model.clone();
    invalid.primitives[1].transform = Mat4::from_translation(Vec3::splat(f32::INFINITY));
    assert!(GeometryCompiler::compile(ASSET, &invalid, &[], fixture.limits).is_err());
    let mut invalid = fixture.model.clone();
    let source = Arc::make_mut(&mut invalid.primitives[0].mesh);
    source.indices = Some(Indices::U32(vec![0, 1, 2]));
    assert!(matches!(
        GeometryCompiler::compile(ASSET, &invalid, &[], fixture.limits),
        Err(Error::Invalid("unused source vertices in paged geometry"))
    ));
    let mut invalid = fixture.model.clone();
    Arc::make_mut(&mut invalid.primitives[2].mesh).topology = PrimitiveTopology::TriangleStrip;
    assert!(GeometryCompiler::compile(ASSET, &invalid, &[], fixture.limits).is_err());
}

#[test]
fn meshlet_vertex_and_triangle_caps_keep_exact_order_across_boundaries() {
    let vertices = (0..65)
        .map(|i| vertex(i as f32, (i % 3) as f32, i))
        .collect();
    let mut indices = [0, 1, 2].repeat(126);
    indices.extend(0..63);
    indices.extend([63, 0, 1, 64, 63, 1]);
    let mesh = MeshData::from_standard_vertices(vertices, Some(Indices::U32(indices))).unwrap();
    let fixture = Fixture::for_mesh(mesh);
    let pack = open(Arc::new(Probe::new(fixture.packed())));
    let index = GeometryIndex::read(
        &pack,
        ASSET,
        fixture.manifest.geometry.unwrap(),
        fixture.limits,
    )
    .unwrap();
    let page = GeometryPage::read(&pack, &index, 1).unwrap();
    assert_eq!(index.pages().len(), 1);
    assert_eq!(
        page.meshlets()
            .iter()
            .map(|m| (m.vertex_count, m.index_count / 3))
            .collect::<Vec<_>>(),
        [(3, 126), (64, 22), (3, 1)],
    );
    verify_source(&pack, &index, &fixture.model);
}

#[test]
fn legacy_layout_one_keeps_its_exact_bytes_and_nonzero_part() {
    let fixture = Fixture::for_mesh(standard_triangle(None));
    let geometry = Geometry::from_model(&fixture.model, fixture.limits.manifest).unwrap();
    let part = 7;
    let expected = legacy_expected(&fixture.model, part);
    let bytes = geometry
        .encode(ASSET, part, fixture.limits.manifest)
        .unwrap();
    assert_eq!(bytes, expected);
    let reference = GeometryRef {
        part,
        bytes: bytes.len() as u64,
    };
    let spec = PageSpec {
        payload: PayloadMeta {
            layout: 1,
            ..PayloadMeta::BYTES
        },
        ..PageSpec::whole(reference.page_key(ASSET), reference.bytes)
    };
    let mut manifest = fixture.manifest;
    manifest.geometry = Some(reference);
    let encoded = manifest.encode_page(fixture.limits.manifest).unwrap();
    let path = TempPath::new();
    let mut writer = pack_writer();
    encoded.push_to(&mut writer).unwrap();
    let specs = [spec];
    writer.push_blob(&bytes, &specs).unwrap();
    writer.finish(&path.0).unwrap();
    let pack = open(Arc::new(Probe::new(std::fs::read(&path.0).unwrap())));
    manifest
        .preflight(fixture.limits.manifest, |key| pack.entry(key).copied())
        .unwrap();
    assert!(GeometryIndex::read(&pack, ASSET, reference, fixture.limits).is_err());
    let decoded = reference
        .read(&pack, ASSET, fixture.limits.manifest)
        .unwrap();
    assert_eq!(decoded.meshes()[0], fixture.model.primitives[0].mesh);
    assert_eq!(
        decoded
            .encode(ASSET, part, fixture.limits.manifest)
            .unwrap(),
        expected
    );
}
