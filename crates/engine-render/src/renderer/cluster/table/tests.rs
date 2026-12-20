#![cfg(test)]

use super::*;
use crate::draw_list;

fn draw(node: u32, material: u32, instances: u32) -> DrawItem {
    DrawItem {
        key: 0,
        seq: node,
        pipeline: 1,
        material,
        mesh: 1,
        node,
        instances,
        blended: false,
        immediates: false,
        prepass: Some(2),
        cull: false,
    }
}

#[test]
fn batch_walk_keeps_absolute_placements_across_ineligible_batches() {
    let draws = [draw(7, 0, 2), draw(9, 1, 3), draw(2, 1, 1), draw(8, 3, 2)];
    let mut batches: Vec<_> = draw_list::batches(&draws).collect();
    let mut visited = Vec::new();
    walk(
        &draws,
        &batches,
        &[false, true, true],
        |at, batch, draws| {
            visited.push((at, batch.first_instance, draws));
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(visited, [(1, 2, 1..3), (2, 6, 3..4)]);

    batches[1].first_instance += 1;
    assert_eq!(
        walk(&draws, &batches, &[false, true, true], |_, _, _| Ok(())),
        Err(ClusterReason::StaleInput)
    );
}

#[test]
fn resident_slot_products_fail_closed_before_allocation() {
    assert_eq!(add_slots(1, 16, 4, 65), Ok(65));
    assert_eq!(add_slots(1, 16, 4, 64), Err(ClusterReason::Limit));
    assert_eq!(
        add_slots(0, usize::MAX, 2, u32::MAX),
        Err(ClusterReason::Limit)
    );
    assert_eq!(
        add_slots(u32::MAX, 1, 1, u32::MAX),
        Err(ClusterReason::Limit)
    );
    assert_eq!(
        array_bytes::<ResidentSlot>(usize::MAX),
        Err(ClusterReason::Limit)
    );
}

#[test]
fn page_layout_preserves_the_only_two_cooked_vertex_shapes() {
    let standard = VertexLayout::standard();
    assert_eq!(
        PageVertexLayout::resolve(&standard),
        Some(PageVertexLayout::Standard)
    );
    assert_eq!(PageVertexLayout::Standard.stride(), standard.stride);
    assert_eq!(
        PageVertexLayout::Standard.attributes(),
        standard.attributes.as_slice()
    );

    let mut tangent = standard.clone();
    tangent.stride = 64;
    tangent.attributes.push(VertexAttribute {
        semantic: VertexSemantic::Tangent,
        format: VertexFormat::Float32x4,
        offset: 48,
        shader_location: VertexSemantic::Tangent.standard_location().unwrap(),
    });
    assert_eq!(
        PageVertexLayout::resolve(&tangent),
        Some(PageVertexLayout::WithTangent)
    );
    assert_eq!(PageVertexLayout::WithTangent.stride(), tangent.stride);
    assert_eq!(
        PageVertexLayout::WithTangent.attributes(),
        tangent.attributes.as_slice()
    );

    let mut padding_only = standard;
    padding_only.stride = 64;
    let mut short_stride = tangent.clone();
    short_stride.stride = 48;
    let mut shifted_tangent = tangent.clone();
    shifted_tangent.attributes[4].offset = 44;
    let mut moved_attribute = tangent.clone();
    moved_attribute.attributes[3].shader_location = 5;
    let mut wrong_format = tangent;
    wrong_format.attributes[4].format = VertexFormat::Float32x3;
    for invalid in [
        padding_only,
        short_stride,
        shifted_tangent,
        moved_attribute,
        wrong_format,
    ] {
        assert_eq!(PageVertexLayout::resolve(&invalid), None);
    }
}
