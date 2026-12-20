//! Desktop acceptance checks against compiler output and separately lit source geometry.

#[path = "stream_geometry_runtime/fixture.rs"]
mod fixture;
#[path = "stream_geometry_runtime/image.rs"]
mod image;
#[path = "../examples/geometry_streaming/oracle.rs"]
mod oracle;
#[path = "../examples/cooked_streaming/trace.rs"]
mod trace;

use std::collections::BTreeSet;
use std::sync::Arc;

use engine_core::math::{Mat4, Vec3};
use engine_core::mesh::StandardVertex;
use engine_core::{
    Indices, MaterialDesc, MeshData, ModelData, VertexAttribute, VertexFormat, VertexSemantic,
};
use engine_render::streaming::geometry::{AuthoredLevel, GeometryLimits, MeshSplits};
use engine_render::streaming::manifest::GEOMETRY_KIND;
use engine_render::streaming::{FileSource, Key, Pack, PackLimits};

use fixture::{ASSET, Cooked, model};
use oracle::{inspect_page, projected_error, read_index, select_cut, validate_cut};

fn records(positions: &[[f32; 3]], indices: Option<Indices>, tangent: bool) -> MeshData {
    let vertices = positions
        .iter()
        .copied()
        .enumerate()
        .map(|(i, [x, y, z])| {
            let seam = if i < 3 { 0.0 } else { 0.125 };
            StandardVertex::new(
                [x, y, z],
                [0.0, 0.0, 1.0],
                [x * 0.25 + seam, y * 0.375],
                [0.25, seam, z.abs() * 0.5, 1.0],
            )
        })
        .collect();
    let mut mesh = MeshData::from_standard_vertices(vertices, indices).unwrap();
    if tangent {
        let mut extended = Vec::new();
        for (i, record) in mesh.vertex_data.as_chunks::<48>().0.iter().enumerate() {
            extended.extend_from_slice(record);
            for value in [1.0f32, 0.0, 0.0, if i < 3 { 1.0 } else { -1.0 }] {
                extended.extend_from_slice(&value.to_ne_bytes());
            }
        }
        mesh.layout.attributes.push(VertexAttribute {
            semantic: VertexSemantic::Tangent,
            format: VertexFormat::Float32x4,
            offset: 48,
            shader_location: 4,
        });
        mesh.layout.stride = 64;
        mesh.vertex_data = extended;
    }
    mesh
}

fn assert_remap(page: &oracle::InspectedPage, mesh: &MeshData) {
    let stride = mesh.layout.stride as usize;
    for (&source, actual) in page
        .vertex_remap
        .iter()
        .zip(page.vertex_bytes.chunks_exact(stride))
    {
        let start = source as usize * stride;
        for (original, uploaded) in mesh.vertex_data[start..start + stride]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(actual.as_chunks::<4>().0)
        {
            assert_eq!(u32::from_ne_bytes(*original), u32::from_le_bytes(*uploaded),);
        }
    }
    let source_triangles = mesh.triangles().collect::<Vec<_>>();
    for (actual, &source) in page
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .zip(&page.triangle_remap)
    {
        let indices = [actual[0], actual[1], actual[2]];
        assert_eq!(
            indices.map(|local| page.vertex_remap[local as usize]),
            source_triangles[source as usize],
            "source triangle {source} winding or remap",
        );
    }
}

#[test]
fn compiler_upload_preserves_all_source_records_and_triangle_order_across_draw_ranges() {
    let positions = [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ];
    let mut many = [0, 1, 2].repeat(126);
    many.extend([3, 4, 5, 2, 0, 1]);
    let meshes = [
        Arc::new(records(&positions, Some(Indices::U32(many)), true)),
        Arc::new(records(
            &positions,
            Some(Indices::U16(vec![2, 0, 1, 5, 3, 4])),
            false,
        )),
        Arc::new(records(&positions, None, false)),
    ];
    let mut source = model(meshes[0].clone());
    source.materials = vec![
        MaterialDesc::default(),
        MaterialDesc {
            alpha_mode: engine_core::AlphaMode::Mask(0.38),
            ..MaterialDesc::default()
        },
    ];
    let template = source.primitives[0].clone();
    source.primitives[0].material = Some(0);
    source.primitives.push(engine_core::ModelPrimitive {
        material: Some(1),
        transform: Mat4::from_scale(Vec3::new(-1.0, 2.0, 1.0)),
        ..template.clone()
    });
    source
        .primitives
        .extend(meshes[1..].iter().map(|mesh| engine_core::ModelPrimitive {
            mesh: mesh.clone(),
            ..template.clone()
        }));
    let cooked = Cooked::write(&source, &[], GeometryLimits::default());
    let pack = cooked.open_file();
    let (asset, index) = read_index(&pack).unwrap();
    assert_eq!(asset, ASSET);
    assert_eq!(index.meshes().len(), 3);
    assert_eq!(index.primitives().len(), source.primitives.len());
    for (packed, authored) in index.primitives().iter().zip(&source.primitives) {
        assert!(Arc::ptr_eq(&meshes[packed.mesh as usize], &authored.mesh));
        assert_eq!(packed.material, authored.material.map(|m| m as u32));
        assert_eq!(packed.transform, authored.transform);
        assert_eq!(packed.name, authored.name);
    }
    let mut meshlet_sizes = Vec::new();
    for (mesh_id, mesh) in meshes.iter().enumerate() {
        let mut source_ordinals = Vec::new();
        let mut seen_vertices = BTreeSet::new();
        for node in index.roots(mesh_id as u32).unwrap() {
            for part in index.nodes()[node as usize].parts.clone() {
                let page = inspect_page(&pack, &index, part).unwrap();
                assert_remap(&page, mesh);
                source_ordinals.extend(page.triangle_remap.iter().copied());
                seen_vertices.extend(page.vertex_remap.iter().copied());
                if mesh_id == 0 {
                    meshlet_sizes.extend(page.ranges.iter().map(|r| r.len() / 3));
                }
            }
        }
        assert_eq!(
            source_ordinals,
            (0..mesh.triangle_count() as u32).collect::<Vec<_>>()
        );
        assert_eq!(
            seen_vertices,
            (0..mesh.vertex_count).collect::<BTreeSet<_>>()
        );
    }
    assert_eq!(meshlet_sizes, [126, 2]);
}

fn authored(height: f32) -> (ModelData, ModelData) {
    let positions = [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [-0.35, -0.35, height],
    ];
    let coarse = model(Arc::new(records(
        &positions[..3],
        Some(Indices::U16(vec![0, 1, 2])),
        false,
    )));
    let fine = model(Arc::new(records(
        &positions,
        Some(Indices::U16(vec![0, 1, 3, 1, 2, 3, 2, 0, 3])),
        false,
    )));
    (coarse, fine)
}

fn cook_authored(coarse: &ModelData, fine: &ModelData) -> Cooked {
    let mut limits = GeometryLimits::default();
    limits.max_page_bytes = 330;
    Cooked::write(
        fine,
        &[AuthoredLevel {
            model: coarse,
            splits: &[MeshSplits {
                mesh: 0,
                children: vec![vec![0, 1, 2]],
            }],
        }],
        limits,
    )
}

#[test]
fn real_parts_only_replace_parent_after_all_siblings_are_available() {
    let (coarse, fine) = authored(0.6);
    let cooked = cook_authored(&coarse, &fine);
    let pack = cooked.open_file();
    let (_, index) = read_index(&pack).unwrap();
    let root = &index.nodes()[0];
    let parent = root.parts.clone().collect::<Vec<_>>();
    let children = root
        .children
        .clone()
        .flat_map(|child| index.nodes()[child as usize].parts.clone())
        .collect::<Vec<_>>();
    assert_eq!((parent.len(), children.len()), (1, 3));
    let mut resident = BTreeSet::new();
    assert!(
        select_cut(&index, 0, &resident, |_, _| true)
            .unwrap()
            .is_empty()
    );
    for part in &parent {
        assert_remap(
            &inspect_page(&pack, &index, *part).unwrap(),
            &coarse.primitives[0].mesh,
        );
        resident.insert(*part);
    }
    assert_eq!(
        select_cut(&index, 0, &resident, |_, _| true).unwrap(),
        parent
    );
    for (i, &part) in children.iter().rev().enumerate() {
        assert_remap(
            &inspect_page(&pack, &index, part).unwrap(),
            &fine.primitives[0].mesh,
        );
        resident.insert(part);
        let cut = select_cut(&index, 0, &resident, |_, _| true).unwrap();
        assert_eq!(
            &cut,
            if i + 1 == children.len() {
                &children
            } else {
                &parent
            }
        );
    }
    assert!(validate_cut(&index, 0, &children[..2]).is_err());
    assert!(validate_cut(&index, 0, &[parent[0], children[1]]).is_err());
    assert!(validate_cut(&index, 0, &[parent[0], parent[0]]).is_err());
    assert!(validate_cut(&index, 0, &[parent[0], 999]).is_err());
    assert_eq!(
        select_cut(&index, 0, &resident, |_, _| false).unwrap(),
        parent
    );
}

#[test]
fn projected_error_changes_the_complete_cut_and_preserves_hysteresis_band() {
    let (coarse, fine) = authored(0.6);
    let cooked = cook_authored(&coarse, &fine);
    let pack = cooked.open_file();
    let (_, index) = read_index(&pack).unwrap();
    let root = &index.nodes()[0];
    let extent = [160, 90];
    let projection = engine_core::Camera::perspective(1.0, 0.1, 500.0)
        .projection
        .matrix(160.0 / 90.0);
    let error_at = |distance: f32| {
        let view = Mat4::from_translation(Vec3::new(0.0, 0.0, -distance));
        projected_error(root, view, projection, extent, Some(0.1), 1.0)
    };
    let approx = |actual: f64, expected: f64| assert!((actual - expected).abs() <= 1e-10);
    let ortho = engine_core::Camera::orthographic(4.0, 0.1, 500.0)
        .projection
        .matrix(2.0);
    approx(
        projected_error(root, Mat4::IDENTITY, ortho, extent, None, 1.0),
        f64::from(root.error) * 22.5,
    );
    assert_eq!(error_at(0.4), f64::INFINITY);
    let resident = index
        .nodes()
        .iter()
        .flat_map(|node| node.parts.clone())
        .collect();
    let mut refined = false;
    let mut switches = 0;
    for (distance, expected_triangles) in [
        (180.0, 1),
        (3.0, 3),
        (36.0, 3),
        (38.0, 3),
        (180.0, 1),
        (3.0, 3),
    ] {
        let pixels = error_at(distance);
        let next = if refined { pixels >= 1.0 } else { pixels > 2.0 };
        switches += usize::from(next != refined);
        refined = next;
        let parts = select_cut(&index, 0, &resident, |_, _| refined).unwrap();
        let triangles = parts
            .iter()
            .map(|part| index.pages()[*part as usize - 1].index_count / 3)
            .sum::<u32>();
        assert_eq!(
            triangles, expected_triangles,
            "distance {distance}: {pixels} pixels"
        );
        if distance == 36.0 || distance == 38.0 {
            assert!((1.0..=2.0).contains(&pixels));
        }
    }
    assert_eq!(switches, 3);
}

#[test]
fn authenticated_index_inspection_reads_no_geometry_content() {
    let (coarse, fine) = authored(0.6);
    let cooked = cook_authored(&coarse, &fine);
    let backing = FileSource::open(fixture::SOURCE, &cooked.pack).unwrap();
    let (observed, log) = trace::ObservedSource::new(backing);
    let pack = Pack::open(Arc::new(observed), PackLimits::default()).unwrap();
    let (asset, index) = read_index(&pack).unwrap();

    let body_ranges = (1..=index.pages().len() as u32)
        .map(|part| {
            let entry = pack
                .entry(Key {
                    asset: asset.asset,
                    revision: asset.revision,
                    kind: GEOMETRY_KIND,
                    variant: 0,
                    part,
                })
                .unwrap();
            entry.offset..entry.offset + entry.stored
        })
        .collect::<Vec<_>>();
    let before = log.snapshot();
    assert!(!before.is_empty());
    assert!(before.iter().all(|read| {
        read.result.is_ok()
            && body_ranges
                .iter()
                .all(|body| read.range.end <= body.start || body.end <= read.range.start)
    }));
    inspect_page(&pack, &index, 2).unwrap();
    let after = log.snapshot();
    assert_eq!(after.len(), before.len() + 1);
    assert_eq!(after.last().unwrap().range, body_ranges[1]);
}

#[test]
fn wider_shadow_view_and_mirrored_placement_hold_shared_detail_until_cleared() {
    let (coarse, fine) = authored(0.6);
    let cooked = cook_authored(&coarse, &fine);
    let pack = cooked.open_file();
    let (_, index) = read_index(&pack).unwrap();
    let root = &index.nodes()[0];
    let resident = index
        .nodes()
        .iter()
        .flat_map(|node| node.parts.clone())
        .collect();

    let camera_extent = [160, 90];
    let camera = engine_core::Camera::perspective(1.0, 0.1, 500.0)
        .projection
        .matrix(160.0 / 90.0);
    let camera_view = Mat4::from_translation(Vec3::new(4.0, 0.0, -180.0));

    // This orthographic auxiliary view has asymmetric pixel scales and sees a
    // reflected, 3x-stretched placement of the same logical mesh.
    let shadow_extent = [192, 48];
    let shadow = engine_core::Camera::orthographic(70.0, 0.1, 500.0)
        .projection
        .matrix(0.5);
    let mirror = Mat4::from_scale(Vec3::new(-3.0, 1.0, 2.0));
    let camera_error = projected_error(root, camera_view, camera, camera_extent, Some(0.1), 1.0);
    let shadow_error = projected_error(root, mirror, shadow, shadow_extent, None, 1.0);
    assert!(camera_error < 1.0);
    assert!(shadow_error > 2.0);
    let horizontal = f64::from(root.error) * 3.0 * 192.0 * f64::from(shadow.x_axis.x) / 2.0;
    assert!((shadow_error - horizontal).abs() <= 1e-10);
    let evaluate = |errors: &[f64], refined: bool| {
        let worst = errors.iter().copied().fold(0.0, f64::max);
        select_cut(&index, 0, &resident, |_, _| {
            worst > 2.0 || refined && worst >= 1.0
        })
        .unwrap()
    };
    assert_eq!(evaluate(&[camera_error, shadow_error], false).len(), 3);
    assert_eq!(evaluate(&[shadow_error, camera_error], true).len(), 3);
    assert_eq!(
        evaluate(&[camera_error], true),
        root.parts.clone().collect::<Vec<_>>()
    );
}

#[test]
fn flat_detail_walk_reaches_a_fan_below_identity_and_skips_identity_only_tails() {
    let (coarse, fine) = authored(0.0);
    let cooked = Cooked::write(
        &fine,
        &[
            AuthoredLevel {
                model: &coarse,
                splits: &[MeshSplits {
                    mesh: 0,
                    children: vec![vec![0]],
                }],
            },
            AuthoredLevel {
                model: &coarse,
                splits: &[MeshSplits {
                    mesh: 0,
                    children: vec![vec![0, 1, 2]],
                }],
            },
            AuthoredLevel {
                model: &fine,
                splits: &[MeshSplits {
                    mesh: 0,
                    children: vec![vec![0], vec![1], vec![2]],
                }],
            },
        ],
        GeometryLimits::default(),
    );
    let pack = cooked.open_file();
    let (_, index) = read_index(&pack).unwrap();
    assert_eq!(index.levels(), 4);
    assert!(index.nodes().iter().all(|node| node.error == 0.0));
    let sizes = oracle::demand_sizes(&index);
    let root_id = index.roots(0).unwrap().start;
    let root = &index.nodes()[root_id as usize];
    let fan_id = root.children.start;
    let fan = &index.nodes()[fan_id as usize];
    // The source positions span a 2 × 2 square in their enclosing flat box.
    let diagonal = 8.0_f64.sqrt();
    for (id, demand) in sizes.iter().copied().enumerate() {
        assert_eq!(
            demand,
            if [root_id, fan_id].contains(&(id as u32)) {
                diagonal
            } else {
                0.0
            }
        );
    }
    let all = index
        .nodes()
        .iter()
        .flat_map(|node| node.parts.clone())
        .collect();
    let expected = fan
        .children
        .clone()
        .flat_map(|id| index.nodes()[id as usize].parts.clone())
        .collect::<Vec<_>>();
    let perspective = engine_core::Camera::perspective(1.0, 0.15, 1000.0)
        .projection
        .matrix(2.0);
    let ortho = engine_core::Camera::orthographic(80.0, 0.15, 1000.0)
        .projection
        .matrix(2.0);
    let view = |depth: f32| Mat4::from_translation(Vec3::new(0.25, 0.75, -depth));
    let extent = [160, 80];
    let pixels = |node: &engine_render::streaming::geometry::GeometryNode,
                  size: f64,
                  projection: Mat4,
                  transform,
                  near,
                  bias| {
        oracle::projected_size(node, size, transform, projection, extent, near, bias)
    };
    let near_plane = pixels(root, diagonal, perspective, view(0.14), Some(0.15), 1.0);
    assert_eq!(near_plane, f64::INFINITY);
    let mut refined = false;
    for (projection, transform, near, bias, refine) in [
        (perspective, view(500.0), Some(0.15), 1.0, false),
        (perspective, view(3.0), Some(0.15), 1.0, true),
        (
            ortho,
            Mat4::from_scale(Vec3::new(-2.0, 1.0, 1.0)),
            None,
            0.25,
            true,
        ),
        (ortho, Mat4::IDENTITY, None, 0.1, false),
    ] {
        let demand = pixels(root, diagonal, projection, transform, near, bias);
        refined = demand > 2.0 || refined && demand >= 1.0;
        assert_eq!(refined, refine);
        let cut = select_cut(&index, 0, &all, |id, node| {
            let demand = pixels(node, sizes[id as usize], projection, transform, near, bias);
            demand > 2.0 || refine && demand >= 1.0
        })
        .unwrap();
        if refine {
            assert_eq!(cut, expected);
        } else {
            assert_eq!(cut, root.parts.clone().collect::<Vec<_>>());
        }
    }
}
