#![cfg(test)]

use super::*;
use engine_core::math::Vec3;

fn sample(perspective: bool) -> GeometrySample {
    GeometrySample {
        view: 0,
        mesh: MeshHandle::from_raw_parts(2, 3),
        node: NodeHandle::from_raw_parts(4, 5),
        instance: 6,
        placement: None,
        population_revision: None,
        model: Mat4::IDENTITY,
        view_matrix: Mat4::IDENTITY,
        projection: Mat4::IDENTITY,
        extent: [800, 600],
        perspective,
        near: 0.1,
        bias: 1.0,
        color: true,
    }
}

fn at(x: f32, depth: f32) -> Aabb {
    let p = Vec3::new(x, 0.0, -depth);
    Aabb::new(p, p)
}

#[test]
fn projection_covers_asymmetric_lateral_near_and_orthographic_cases() {
    let perspective = Projection::new(sample(true)).unwrap();
    let error = |x, depth| Projection::error(Some(&perspective), at(x, depth), 1.0);
    assert_eq!(error(0.0, 8.0), 50.0);
    assert_eq!(error(8.0, 8.0), 50.0 * 2.0_f64.sqrt());
    assert!(error(0.0, 0.05).is_infinite());
    assert!(error(0.0, -1.0).is_infinite());
    assert_eq!(Projection::error(None, at(0.0, 0.0), 0.0), 0.0);

    let orthographic = Projection::new(sample(false)).unwrap();
    assert_eq!(
        Projection::error(Some(&orthographic), at(24.0, -8.0), 1.0),
        400.0
    );
}

#[test]
fn shear_and_reflection_bound_every_tested_axis_and_pair() {
    let mut placement = sample(false);
    placement.model = Mat4::from_cols_array(&[
        -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.5, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]);
    let projection = Projection::new(placement).unwrap();
    let stroke = Projection::error(Some(&projection), at(0.0, 1.0), 1.0) / 400.0;
    for x in -2..=2 {
        for y in -2..=2 {
            for z in -2..=2 {
                let axis = Vec3::new(x as f32, y as f32, z as f32);
                if axis != Vec3::ZERO {
                    assert!(
                        f64::from(placement.model.transform_vector3(axis.normalize()).length())
                            <= stroke
                    );
                }
            }
        }
    }
}

#[test]
fn view_planes_preserve_complete_output_until_the_new_epoch_is_accepted() {
    let mut demand = DemandNode::default();
    demand.accumulate(0, 1, 0.5, true);
    demand.accumulate(0, 1, 4.0, true);
    demand.accumulate(0, 1, 1.0, true);
    demand.accumulate(1, 2, 1.5, true);

    assert_eq!(demand.pixels(0, 1, true), 4.0);
    assert_eq!(demand.pixels(1, 2, true), 1.5);
    demand.accumulate(1, 2, 15.0, false);
    assert_eq!(demand.pixels(1, 2, false), 15.0);
    assert_eq!(demand.pixels(1, 2, true), 1.5);
    assert_eq!(demand.pixels(0, 3, true), 0.0);
    assert!(should_refine(false, demand.pixels(0, 1, true)));
    assert!(should_refine(true, demand.pixels(1, 2, true)));
    assert!(!should_refine(false, demand.pixels(1, 2, true)));
    assert!(!should_refine(true, 0.99));
    assert!(!should_refine(false, 2.0));
}

#[test]
fn cut_walk_keeps_the_parent_until_the_entire_replacement_is_ready() {
    let node = |children, parts| GeometryNode {
        mesh: 0,
        bounds: at(0.0, 8.0),
        error: 1.0,
        children,
        parts,
    };
    let nodes = [
        node(1..3, 1..3),
        node(3..5, 3..4),
        node(0..0, 4..5),
        node(0..0, 5..6),
        node(0..0, 6..7),
    ];
    let mut scratch = Vec::with_capacity(nodes.len());
    for (complete, inner, want) in [
        (false, false, vec![1, 2]),
        (true, false, vec![3, 4]),
        (true, true, vec![5, 6, 4]),
    ] {
        let mut selected = Vec::new();
        walk_cut(
            &nodes,
            0..1,
            &mut scratch,
            |id, _| if id == 0 { complete } else { inner },
            |_, node| {
                selected.extend(node.parts.clone());
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(selected, want);
    }
    assert!(matches!(
        walk_cut(&nodes, 0..1, &mut Vec::new(), |_, _| true, |_, _| Ok(())),
        Err(SessionError::Capacity)
    ));
}

#[test]
fn appearance_split_classification_crosses_identity_edges_and_multipart_nodes() {
    use super::super::{key, proof_tests::ASSET};
    use crate::streaming::SourceId;

    let node = |children, parts| GeometryNode {
        mesh: 0,
        bounds: at(0.0, 8.0),
        error: 0.0,
        children,
        parts,
    };
    let nodes = [
        node(1..2, 1..3),
        node(2..4, 3..4),
        node(4..5, 4..5),
        node(0..0, 5..6),
        node(0..0, 6..7),
    ];
    let part = |index: usize, index_count| GeometryPart {
        key: ResourceKey {
            source: SourceId {
                namespace: 1,
                version: 1,
            },
            key: key(ASSET, index as u32 + 1),
        },
        node: index.saturating_sub(1) as u32,
        stored: 0,
        capture_bytes: 0,
        vertex_bytes: 0,
        index_count,
        meshlets: 0,
    };
    let mut parts = [3, 6, 9, 9, 6, 9]
        .into_iter()
        .enumerate()
        .map(|(index, count)| part(index, count))
        .collect::<Vec<_>>();
    let classify = |parts: &[GeometryPart]| {
        let mut split = [false; 5];
        for (id, node) in nodes.iter().enumerate().rev() {
            split[id] = has_split_below(node, &nodes, parts, |child| split[child as usize]);
        }
        split
    };
    assert_eq!(classify(&parts), [true, true, false, false, false]);
    parts[3].index_count = 3;
    parts[5].index_count = 3;
    assert_eq!(classify(&parts), [false; 5]);
    parts[4].index_count = 3;
    assert_eq!(classify(&parts), [true, true, false, false, false]);
}

#[test]
fn flat_split_demand_uses_its_footprint_and_keeps_tiny_positional_error_exact() {
    let mut branch = GeometryNode {
        mesh: 0,
        bounds: Aabb::new(Vec3::new(0.0, 0.0, -8.0), Vec3::new(3.0, 4.0, -8.0)),
        error: 0.0,
        children: 1..2,
        parts: 1..2,
    };
    let orthographic = Projection::new(sample(false)).unwrap();
    let perspective = Projection::new(sample(true)).unwrap();
    assert_eq!(
        Projection::demand(Some(&orthographic), &branch, true),
        2000.0
    );
    assert_eq!(
        Projection::demand(Some(&perspective), &branch, true),
        250.0 * 1.0_f64.hypot((3.0_f64 / 8.0).hypot(4.0 / 8.0))
    );
    assert_eq!(Projection::demand(None, &branch, false), 0.0);
    assert!(Projection::demand(None, &branch, true).is_infinite());

    let shear = Mat4::from_cols_array(&[
        -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.5, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]);
    let transformed = Projection::new(GeometrySample {
        model: shear,
        ..sample(false)
    })
    .unwrap();
    assert!(Projection::demand(Some(&transformed), &branch, true) >= 2000.0);

    branch.bounds.max.z = 0.0;
    assert!(Projection::demand(Some(&perspective), &branch, true).is_infinite());
    branch.bounds = Aabb::new(Vec3::splat(-f32::MAX), Vec3::splat(f32::MAX));
    let pixels = Projection::demand(Some(&orthographic), &branch, true);
    assert!(pixels.is_finite() && pixels > f64::from(f32::MAX));
    branch.bounds = Aabb::EMPTY;
    assert!(Projection::demand(Some(&orthographic), &branch, true).is_infinite());
    branch.bounds = at(0.0, 8.0);
    assert!(Projection::demand(Some(&orthographic), &branch, true).is_infinite());
    branch.error = f32::from_bits(1);
    assert_eq!(
        Projection::demand(Some(&orthographic), &branch, true),
        f64::from(branch.error) * 400.0
    );
    branch.children = 0..0;
    assert_eq!(Projection::demand(None, &branch, true), 0.0);
}
