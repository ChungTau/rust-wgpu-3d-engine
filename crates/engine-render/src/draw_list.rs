//! Draw-list sorting and batching (pure CPU logic).
//!
//! Opaque draws come first: depth masks (depth written, no colour) before
//! every other opaque draw, then by pipeline → material → mesh so state
//! changes are minimised; blended draws follow, sorted back to front.
//! After sorting, neighbours with the same pipeline, material and mesh are
//! merged into one instanced draw (their instance records are written
//! contiguously in sorted order). A node with its own immediate data is
//! never merged with other nodes, since the data is set once per draw.

/// One drawable before batching.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DrawItem {
    /// Sort key (see [`opaque_key`] / [`blended_key`]).
    pub key: u64,
    /// Tie-breaker for a deterministic order (the node's position in the
    /// scene).
    pub seq: u32,
    /// Index into the renderer's pipeline table.
    pub pipeline: u32,
    /// Material slot index.
    pub material: u32,
    /// Mesh slot index.
    pub mesh: u32,
    /// Node slot index (source of the instance data).
    pub node: u32,
    /// Number of instances this item draws.
    pub instances: u32,
    /// Whether the item is alpha blended.
    pub blended: bool,
    /// Whether the node has its own immediate data.
    pub immediates: bool,
    /// The depth-only pipeline drawing the item in the depth prepass, if
    /// it is drawn there.
    pub prepass: Option<u32>,
    /// Whether occlusion culling may test the item's instances (its
    /// bounds are known and it is in the prepass).
    pub cull: bool,
}

/// One draw call after batching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Batch {
    pub pipeline: u32,
    pub material: u32,
    pub mesh: u32,
    pub first_instance: u32,
    pub instance_count: u32,
    /// Node slot index whose immediate data this draw uses, if any.
    pub immediates: Option<u32>,
    /// The depth-only pipeline of the depth prepass, if the draw is in it.
    pub prepass: Option<u32>,
    /// Whether occlusion culling may test the draw's instances.
    pub cull: bool,
}

const FIELD_BITS: u32 = 21;
const FIELD_MAX: u64 = (1 << FIELD_BITS) - 1;
/// The pipeline field of a state key: one bit less than the others, for
/// [`NOT_MASK_BIT`].
const PIPELINE_BITS: u32 = 20;
const PIPELINE_MAX: u64 = (1 << PIPELINE_BITS) - 1;
const BLENDED_BIT: u64 = 1 << 63;
/// Set for every opaque draw that is not a depth mask, so masks come first.
const NOT_MASK_BIT: u64 = 1 << 62;

/// `pipeline (20 bits) | material (21) | mesh (21)`, each saturating.
fn state_bits(pipeline: u32, material: u32, mesh: u32) -> u64 {
    let f = |v: u32| u64::from(v).min(FIELD_MAX);
    (u64::from(pipeline).min(PIPELINE_MAX) << (2 * FIELD_BITS))
        | (f(material) << FIELD_BITS)
        | f(mesh)
}

/// Key of an opaque draw: `0 | not a mask | pipeline | material | mesh`.
/// A depth mask (`mask`: depth written, no colour) sorts before every other
/// opaque draw, so it occludes them whatever the insertion order and
/// whether or not the depth prepass runs.
pub(crate) fn opaque_key(pipeline: u32, material: u32, mesh: u32, mask: bool) -> u64 {
    let not_mask = if mask { 0 } else { NOT_MASK_BIT };
    not_mask | state_bits(pipeline, material, mesh)
}

/// Maps an `f32` to a `u32` with the same ordering.
fn ordered_bits(v: f32) -> u32 {
    let bits = if v.is_nan() { f32::INFINITY } else { v }.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}

/// Key of a blended draw: `1 | far-to-near distance | pipeline`, so blended
/// draws follow every opaque draw and the farthest is drawn first.
pub(crate) fn blended_key(distance: f32, pipeline: u32) -> u64 {
    let far_first = !ordered_bits(distance);
    BLENDED_BIT | (u64::from(far_first) << 21) | u64::from(pipeline).min(FIELD_MAX)
}

/// Key of a blended draw whose order does not matter (order-independent
/// transparency): `1 | pipeline | material | mesh`, after every opaque draw
/// and grouped by state like them, so equal draws merge.
pub(crate) fn unordered_blended_key(pipeline: u32, material: u32, mesh: u32) -> u64 {
    BLENDED_BIT | state_bits(pipeline, material, mesh)
}

/// Sorts in place (no allocation). Among draws with equal keys, nodes
/// without immediate data come first so they can merge.
pub(crate) fn sort(items: &mut [DrawItem]) {
    items.sort_unstable_by_key(|d| (d.key, d.immediates, d.seq));
}

/// Iterates over the batches of a sorted list. Instance ranges are assigned
/// in list order starting at 0.
pub(crate) fn batches(items: &[DrawItem]) -> impl Iterator<Item = Batch> + '_ {
    let mut i = 0;
    let mut next_instance = 0u32;
    std::iter::from_fn(move || {
        let first = items.get(i)?;
        let mut batch = Batch {
            pipeline: first.pipeline,
            material: first.material,
            mesh: first.mesh,
            first_instance: next_instance,
            instance_count: first.instances,
            immediates: first.immediates.then_some(first.node),
            prepass: first.prepass,
            cull: first.cull,
        };
        i += 1;
        while let Some(next) = items.get(i) {
            if next.pipeline != batch.pipeline
                || next.material != batch.material
                || next.mesh != batch.mesh
                || next.blended != first.blended
                || next.prepass != first.prepass
                || next.cull != first.cull
                || first.immediates
                || next.immediates
            {
                break;
            }
            batch.instance_count += next.instances;
            i += 1;
        }
        next_instance += batch.instance_count;
        Some(batch)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opaque(seq: u32, pipeline: u32, material: u32, mesh: u32) -> DrawItem {
        DrawItem {
            key: opaque_key(pipeline, material, mesh, false),
            seq,
            pipeline,
            material,
            mesh,
            node: seq,
            instances: 1,
            blended: false,
            immediates: false,
            prepass: None,
            cull: false,
        }
    }

    fn blended(seq: u32, distance: f32) -> DrawItem {
        DrawItem {
            key: blended_key(distance, 0),
            seq,
            pipeline: 0,
            material: 9,
            mesh: 9,
            node: seq,
            instances: 1,
            blended: true,
            immediates: false,
            prepass: None,
            cull: false,
        }
    }

    #[test]
    fn ordered_bits_preserve_order() {
        let values = [-1e9f32, -2.0, -0.5, 0.0, 0.25, 3.0, 1e9];
        for pair in values.windows(2) {
            assert!(ordered_bits(pair[0]) < ordered_bits(pair[1]), "{pair:?}");
        }
    }

    #[test]
    fn opaque_first_sorted_by_state_then_blended_back_to_front() {
        let mut items = vec![
            blended(0, 1.0),
            opaque(1, 2, 0, 0),
            blended(2, 10.0),
            opaque(3, 1, 5, 3),
            opaque(4, 1, 2, 7),
            blended(3, 5.0),
            opaque(5, 1, 2, 1),
        ];
        sort(&mut items);
        let order: Vec<u32> = items.iter().map(|d| d.seq).collect();
        // Opaque by (pipeline, material, mesh), then blended far → near.
        assert_eq!(order, vec![5, 4, 3, 1, 2, 3, 0]);
        assert!(items[..4].iter().all(|d| !d.blended));
        assert!(items[4..].iter().all(|d| d.blended));
    }

    #[test]
    fn equal_neighbours_merge_into_instanced_batches() {
        let mut items = vec![
            opaque(0, 0, 1, 1),
            opaque(1, 0, 1, 1),
            DrawItem {
                instances: 5,
                ..opaque(2, 0, 1, 1)
            },
            opaque(3, 0, 1, 2),
            opaque(4, 1, 1, 2),
        ];
        sort(&mut items);
        let batches: Vec<Batch> = batches(&items).collect();
        assert_eq!(batches.len(), 3);
        assert_eq!(
            (batches[0].first_instance, batches[0].instance_count),
            (0, 7)
        );
        assert_eq!(
            (batches[1].first_instance, batches[1].instance_count),
            (7, 1)
        );
        assert_eq!(
            (batches[2].first_instance, batches[2].instance_count),
            (8, 1)
        );
        assert_eq!(batches[2].pipeline, 1);
    }

    #[test]
    fn nodes_with_immediates_draw_alone() {
        let with = |seq: u32, instances: u32| DrawItem {
            immediates: true,
            instances,
            ..opaque(seq, 0, 1, 1)
        };
        let mut items = vec![
            opaque(0, 0, 1, 1),
            with(1, 3),
            opaque(2, 0, 1, 1),
            with(3, 1),
            opaque(4, 0, 1, 1),
        ];
        sort(&mut items);
        let batches: Vec<Batch> = batches(&items).collect();
        let shape: Vec<(u32, u32, Option<u32>)> = batches
            .iter()
            .map(|b| (b.first_instance, b.instance_count, b.immediates))
            .collect();
        // Same state everywhere: the plain nodes sort first and merge,
        // every node with immediates is its own draw, and its three
        // instances stay in one.
        assert_eq!(shape, vec![(0, 3, None), (3, 3, Some(1)), (6, 1, Some(3))]);
        let plain: Vec<DrawItem> = (0..4).map(|s| opaque(s, 0, 1, 1)).collect();
        assert_eq!(super::batches(&plain).count(), 1);
    }

    #[test]
    fn unordered_blended_draws_group_by_state_and_merge() {
        let item = |seq: u32, pipeline: u32, material: u32| DrawItem {
            key: unordered_blended_key(pipeline, material, 0),
            pipeline,
            material,
            mesh: 0,
            ..blended(seq, 0.0)
        };
        let mut items = vec![
            item(0, 2, 1),
            opaque(1, 3, 0, 0),
            item(2, 1, 0),
            item(3, 2, 1),
        ];
        sort(&mut items);
        let seqs: Vec<u32> = items.iter().map(|d| d.seq).collect();
        assert_eq!(seqs, [1, 2, 0, 3], "opaque first, then by state");
        let batches: Vec<Batch> = batches(&items).collect();
        assert_eq!(batches.len(), 3);
        assert_eq!(batches[2].instance_count, 2);
    }

    #[test]
    fn blended_and_opaque_never_merge() {
        let mut a = opaque(0, 0, 9, 9);
        a.key = opaque_key(0, 9, 9, false);
        let b = blended(1, 1.0);
        let items = vec![a, b];
        assert_eq!(batches(&items).count(), 2);
        assert_eq!(batches(&[]).count(), 0);
    }

    #[test]
    fn keys_saturate_instead_of_overflowing() {
        assert_eq!(
            (opaque_key(u32::MAX, 0, 0, false) >> 42) & PIPELINE_MAX,
            PIPELINE_MAX
        );
        assert_eq!(
            opaque_key(0, u32::MAX, 0, false) >> 21 & FIELD_MAX,
            FIELD_MAX
        );
        for mask in [false, true] {
            let key = opaque_key(u32::MAX, u32::MAX, u32::MAX, mask);
            assert!(key < BLENDED_BIT);
            assert_eq!(key & NOT_MASK_BIT != 0, !mask);
        }
        assert!(blended_key(f32::NAN, 0) & BLENDED_BIT != 0);
        let unordered = unordered_blended_key(u32::MAX, u32::MAX, u32::MAX);
        assert!(unordered & BLENDED_BIT != 0);
        assert!(unordered > opaque_key(u32::MAX, u32::MAX, u32::MAX, false));
    }

    #[test]
    fn depth_masks_sort_before_other_opaque_draws() {
        let mask = |seq: u32, pipeline: u32, material: u32| DrawItem {
            key: opaque_key(pipeline, material, 0, true),
            ..opaque(seq, pipeline, material, 0)
        };
        // Masks of a later pipeline and material than every other opaque
        // draw, added last.
        let mut items = vec![
            blended(0, 1.0),
            opaque(1, 0, 0, 0),
            opaque(2, 3, 1, 0),
            mask(3, 9, 7),
            mask(4, 8, 6),
        ];
        sort(&mut items);
        let order: Vec<u32> = items.iter().map(|d| d.seq).collect();
        assert_eq!(order, [4, 3, 1, 2, 0], "masks, other opaque draws, blended");
        // Equal masks still merge.
        let mut masks = vec![mask(0, 2, 2), opaque(1, 0, 0, 0), mask(2, 2, 2)];
        sort(&mut masks);
        let batches: Vec<Batch> = batches(&masks).collect();
        assert_eq!(batches.len(), 2);
        assert_eq!((batches[0].material, batches[0].instance_count), (2, 2));
    }
}
