//! Draw-list sorting and batching (pure CPU logic).
//!
//! Opaque draws come first: depth masks (depth written, no colour) before
//! every other opaque draw, then by pipeline → material → mesh so state
//! changes are minimised; blended draws follow, sorted back to front.
//! After sorting, neighbours with the same pipeline, material and mesh are
//! merged into one instanced draw (their instance records are written
//! contiguously in sorted order). A node with its own immediate data is
//! never merged with other nodes, since the data is set once per draw.

use std::cell::Cell;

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

thread_local! {
    /// Whether this thread encodes with the reference implementations
    /// ([`set_reference`]).
    static REFERENCE: Cell<bool> = const { Cell::new(false) };
}

/// Makes this thread sort draws and lay out shadow casters with the
/// reference implementations: [`sort_reference`] and one shadow record per
/// caster and layer. Only for differential tests
/// (`Renderer::set_reference_draw_streams`).
pub(crate) fn set_reference(enabled: bool) {
    REFERENCE.with(|r| r.set(enabled));
}

/// Whether [`set_reference`] is on for this thread.
pub(crate) fn reference() -> bool {
    REFERENCE.with(Cell::get)
}

/// Sorts in place by `(key, immediates, seq)` (no allocation in the steady
/// state). Among draws with equal keys, nodes without immediate data come
/// first so they can merge.
///
/// The position in `items` stands in for `seq`, which is the same order
/// when `seq` strictly increases along `items` (as `build_draws` pushes
/// them): the list is sorted stably by `key | immediates` with
/// [`sort_stable_by_key`]. Any other list is sorted by [`sort_reference`].
/// Either way the result is the order of [`sort_reference`]. `scratch` is
/// the caller's, kept between frames.
pub(crate) fn sort(items: &mut [DrawItem], scratch: &mut SortScratch<DrawItem>) {
    if reference() {
        sort_reference(items);
        return;
    }
    sort_with(items, scratch);
}

/// The comparison sort [`sort`] must match.
pub(crate) fn sort_reference(items: &mut [DrawItem]) {
    items.sort_unstable_by_key(|d| (d.key, d.immediates, d.seq));
}

/// The 65-bit sort key `key | immediates` of an item.
fn sort_key(item: &DrawItem) -> u128 {
    (u128::from(item.key) << 1) | u128::from(item.immediates)
}

/// [`sort`] with its scratch.
fn sort_with(items: &mut [DrawItem], scratch: &mut SortScratch<DrawItem>) {
    let mut previous: Option<u32> = None;
    let ascending = items.iter().all(|item| {
        let ascending = previous.is_none_or(|p| p < item.seq);
        previous = Some(item.seq);
        ascending
    });
    if ascending {
        sort_stable_by_key(items, sort_key, scratch);
    } else {
        sort_reference(items);
    }
}

/// Buffers [`sort_stable_by_key`] reuses: compact keys and the radix
/// sort's other buffer of each width, and the items in sorted order.
pub(crate) struct SortScratch<T> {
    narrow: (Vec<u64>, Vec<u64>),
    wide: (Vec<u128>, Vec<u128>),
    items: Vec<T>,
}

impl<T> SortScratch<T> {
    pub(crate) const fn new() -> Self {
        Self {
            narrow: (Vec::new(), Vec::new()),
            wide: (Vec::new(), Vec::new()),
            items: Vec::new(),
        }
    }

    pub(crate) fn inventory(&self, collector: &mut crate::renderer::budget::Collector) {
        collector.vec(&self.narrow.0);
        collector.vec(&self.narrow.1);
        collector.vec(&self.wide.0);
        collector.vec(&self.wide.1);
        collector.vec(&self.items);
    }

    /// The capacities of the buffers, to tell whether any grew.
    pub(crate) fn capacities(&self) -> [usize; 5] {
        [
            self.narrow.0.capacity(),
            self.narrow.1.capacity(),
            self.wide.0.capacity(),
            self.wide.1.capacity(),
            self.items.capacity(),
        ]
    }
}

/// A compact key: the item's position in its low 32 bits, the bits of its
/// sort key that differ between items above them.
trait CompactKey: Copy + Ord + Default {
    /// Byte `digit` of the sort key.
    fn digit(self, digit: u32) -> usize;
    /// The position.
    fn position(self) -> usize;
}

impl CompactKey for u64 {
    fn digit(self, digit: u32) -> usize {
        ((self >> (32 + 8 * digit)) & 0xFF) as usize
    }
    fn position(self) -> usize {
        self as u32 as usize
    }
}

impl CompactKey for u128 {
    fn digit(self, digit: u32) -> usize {
        ((self >> (32 + 8 * digit)) & 0xFF) as usize
    }
    fn position(self) -> usize {
        self as u32 as usize
    }
}

/// Widest sort key [`sort_stable_by_key`] takes, in bits.
pub(crate) const MAX_SORT_KEY_BITS: u32 = 96;

/// Sorts by at most this many bytes of the sort key with a radix sort;
/// keys that differ in more bytes are sorted by comparison.
const MAX_RADIX_DIGITS: usize = 5;

/// Sorts `items` stably by `key` (below 2^[`MAX_SORT_KEY_BITS`]), with no
/// allocation in the steady state.
///
/// Sorts compact keys `key | position` (8 or 16 bytes) and then moves each
/// item once, instead of moving the items while sorting. Bits equal in
/// every key are left out of the compact keys; keys that differ in few
/// bytes (few pipelines, materials and meshes) are sorted by a radix sort
/// over those bytes.
pub(crate) fn sort_stable_by_key<T: Copy>(
    items: &mut [T],
    key: impl Fn(&T) -> u128,
    scratch: &mut SortScratch<T>,
) {
    if items.len() < 2 {
        return;
    }
    // Bits of the keys set in any key and in every key.
    let (mut any, mut every) = (0u128, u128::MAX);
    for item in items.iter() {
        let key = key(item);
        any |= key;
        every &= key;
    }
    let varying = any ^ every;
    if varying == 0 {
        // Equal keys: already in order.
        return;
    }
    // The bits that differ, from the lowest to the highest: comparing them
    // compares the whole keys.
    let low = varying.trailing_zeros();
    let width = 128 - varying.leading_zeros() - low;
    if width > MAX_SORT_KEY_BITS || items.len() > u32::MAX as usize {
        items.sort_by_key(key);
        return;
    }
    let window = |item: &T| (key(item) >> low) & ((1u128 << width) - 1);
    let SortScratch {
        narrow,
        wide,
        items: sorted,
    } = scratch;
    if width <= 32 {
        narrow.0.clear();
        narrow.0.extend(
            items
                .iter()
                .enumerate()
                .map(|(position, item)| ((window(item) as u64) << 32) | position as u64),
        );
        sort_compact(items, varying >> low, narrow, sorted);
    } else {
        wide.0.clear();
        wide.0.extend(
            items
                .iter()
                .enumerate()
                .map(|(position, item)| (window(item) << 32) | position as u128),
        );
        sort_compact(items, varying >> low, wide, sorted);
    }
}

/// Sorts the compact keys in `buffer` (one per item, in order) and moves
/// the items into their order. `varying`: the bits of the sort keys that
/// differ.
fn sort_compact<T: Copy, K: CompactKey>(
    items: &mut [T],
    varying: u128,
    (buffer, spare): &mut (Vec<K>, Vec<K>),
    sorted: &mut Vec<T>,
) {
    let n = buffer.len();
    // The bytes of the sort keys that differ.
    let mut digits = [0u32; MAX_RADIX_DIGITS];
    let mut count = 0;
    for digit in 0..u128::BITS.div_ceil(8) {
        if (varying >> (8 * digit)) & 0xFF != 0 {
            if let Some(d) = digits.get_mut(count) {
                *d = digit;
            }
            count += 1;
        }
    }
    let order: &[K] = if count <= MAX_RADIX_DIGITS {
        if spare.len() < n {
            spare.resize(n, K::default());
        }
        radix_sort(buffer, &mut spare[..n], &digits[..count])
    } else {
        // Positions make every key distinct: the order is stable.
        buffer.sort_unstable();
        buffer
    };
    sorted.clear();
    sorted.extend(order.iter().map(|k| items[k.position()]));
    items.copy_from_slice(sorted);
}

/// Stable least-significant-digit radix sort of compact keys by the bytes
/// `digits` (ascending) of their sort key: keys equal in those bytes keep
/// their order. `spare` (as long as `keys`) is the other buffer; returns
/// the one holding the result.
fn radix_sort<'a, K: CompactKey>(
    mut keys: &'a mut [K],
    mut spare: &'a mut [K],
    digits: &[u32],
) -> &'a [K] {
    let mut counts = [[0u32; 256]; MAX_RADIX_DIGITS];
    for key in keys.iter() {
        for (count, digit) in counts.iter_mut().zip(digits) {
            count[key.digit(*digit)] += 1;
        }
    }
    for (count, digit) in counts.iter_mut().zip(digits) {
        let mut next = 0;
        for c in count.iter_mut() {
            let here = *c;
            *c = next;
            next += here;
        }
        for key in keys.iter() {
            let slot = &mut count[key.digit(*digit)];
            spare[*slot as usize] = *key;
            *slot += 1;
        }
        std::mem::swap(&mut keys, &mut spare);
    }
    keys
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

#[derive(Default)]
pub(crate) struct BatchSummary {
    pub(crate) instances: u64,
    pub(crate) has_prepass: bool,
}

/// Rebuilds a reusable list for render passes that need to visit the same
/// batches in the same order.
pub(crate) fn collect_batches(items: &[DrawItem], collected: &mut Vec<Batch>) -> BatchSummary {
    let mut summary = BatchSummary::default();
    collected.clear();
    collected.extend(batches(items).inspect(|batch| {
        summary.instances += u64::from(batch.instance_count);
        summary.has_prepass |= batch.prepass.is_some();
    }));
    summary
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    thread_local! {
        static SCRATCH: RefCell<SortScratch<DrawItem>> = const { RefCell::new(SortScratch::new()) };
    }

    /// [`super::sort`] with one scratch reused by every call of the test
    /// (as a renderer reuses its own).
    fn sort(items: &mut [DrawItem]) {
        SCRATCH.with(|scratch| super::sort(items, &mut scratch.borrow_mut()));
    }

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

    /// A small deterministic generator (xorshift64*).
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn below(&mut self, n: u64) -> u32 {
            (self.next() % n) as u32
        }
    }

    /// `n` draws of every kind (opaque, depth masks, blended at few
    /// distinct distances, order-independent; with and without immediate
    /// data) from few pipelines, materials and meshes, so many keys are
    /// equal, with strictly increasing `seq` (gaps included).
    fn random_draws(rng: &mut Rng, n: usize) -> Vec<DrawItem> {
        random_draws_of(rng, n, 6, 5, 4)
    }

    /// [`random_draws`] of the first `kinds` of: depth mask, blended,
    /// order-independent, opaque (three times as likely); with immediate
    /// data one time in `immediates`, from `pipelines` pipelines.
    fn random_draws_of(
        rng: &mut Rng,
        n: usize,
        kinds: u64,
        immediates: u64,
        pipelines: u64,
    ) -> Vec<DrawItem> {
        let mut seq = 0;
        (0..n)
            .map(|i| {
                seq += 1 + rng.below(3);
                let (pipeline, material, mesh) = (rng.below(pipelines), rng.below(5), rng.below(3));
                let kind = match kinds {
                    1 => 3,
                    k => rng.below(k),
                };
                let (key, blended) = match kind {
                    0 => (opaque_key(pipeline, material, mesh, true), false),
                    1 => (blended_key(rng.below(4) as f32 - 1.5, pipeline), true),
                    2 => (unordered_blended_key(pipeline, material, mesh), true),
                    _ => (opaque_key(pipeline, material, mesh, false), false),
                };
                DrawItem {
                    key,
                    seq,
                    pipeline,
                    material,
                    mesh,
                    node: i as u32,
                    instances: 1 + rng.below(3),
                    blended,
                    immediates: rng.below(immediates) == 0,
                    prepass: (rng.below(2) == 0).then_some(pipeline),
                    cull: rng.below(2) == 0,
                }
            })
            .collect()
    }

    /// Which way [`sort_with`] sorts `items`: (narrow keys, radix sort).
    fn path(items: &[DrawItem]) -> (bool, bool) {
        let (any, every) = items.iter().fold((0, u128::MAX), |(a, e), d| {
            (a | sort_key(d), e & sort_key(d))
        });
        let varying = any ^ every;
        if varying == 0 {
            return (true, true);
        }
        let low = varying.trailing_zeros();
        let width = 128 - varying.leading_zeros() - low;
        let digits = (0..16)
            .filter(|d| (varying >> low) >> (8 * d) & 0xFF != 0)
            .count();
        (width <= 32, digits <= MAX_RADIX_DIGITS)
    }

    #[test]
    fn compact_sort_matches_the_comparison_sort() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut paths = std::collections::HashMap::new();
        for round in 0..600 {
            let n = match round {
                0 => 0,
                1 => 1,
                2 => 2,
                _ => rng.below(400) as usize,
            };
            // Opaque only (one pipeline); with depth masks; blended; every
            // kind.
            let (kinds, immediates, pipelines) = match round % 4 {
                0 => (1, 4, 1),
                1 => (4, 5, 4),
                2 => (2, 1000, 4),
                _ => (6, 5, 4),
            };
            let mut draws = random_draws_of(&mut rng, n, kinds, immediates, pipelines);
            match round % 8 {
                // Opaque draws and depth masks only.
                1 => draws.retain(|d| !d.blended),
                // Blended only.
                2 => draws.retain(|d| d.blended),
                _ => {}
            }
            *paths.entry(path(&draws)).or_insert(0) += 1;
            let mut compact = draws.clone();
            let mut reference = draws.clone();
            sort(&mut compact);
            sort_reference(&mut reference);
            assert_eq!(compact, reference, "round {round}, {n} draws");
            let a: Vec<Batch> = batches(&compact).collect();
            let b: Vec<Batch> = batches(&reference).collect();
            assert_eq!(a, b, "round {round}");
        }
        // Narrow keys sorted by radix, wide keys by radix and by
        // comparison were all covered.
        for p in [(true, true), (false, true), (false, false)] {
            assert!(paths.get(&p).copied().unwrap_or(0) >= 20, "{paths:?}");
        }
        // Already sorted and reversed inputs (long cycles and fixed points).
        let mut sorted = random_draws(&mut rng, 1000);
        sort_reference(&mut sorted);
        for (seq, item) in sorted.iter_mut().enumerate() {
            item.seq = seq as u32;
        }
        let mut again = sorted.clone();
        sort(&mut again);
        assert_eq!(again, sorted);
        let mut reversed: Vec<DrawItem> = sorted.iter().rev().copied().collect();
        for (seq, item) in reversed.iter_mut().enumerate() {
            item.seq = seq as u32;
        }
        let mut expected = reversed.clone();
        sort_reference(&mut expected);
        sort(&mut reversed);
        assert_eq!(reversed, expected);
    }

    #[test]
    fn the_compact_sort_is_stable_for_any_key_up_to_96_bits() {
        let mut rng = Rng(42);
        let mut scratch = SortScratch::new();
        for round in 0..400u64 {
            let n = rng.below(300) as usize;
            // Few distinct values in few bytes, up to many in all 96 bits.
            let bits: u32 = [3, 8, 20, 33, 64, 96][(round % 6) as usize];
            let spread = |rng: &mut Rng| {
                let v = (u128::from(rng.next()) << 64) | u128::from(rng.next());
                let v = v & ((1u128 << bits) - 1);
                if round % 2 == 0 {
                    // A handful of values.
                    v & !((1u128 << bits.saturating_sub(2)) - 1)
                } else {
                    v
                }
            };
            let base = (u128::from(rng.next()) << 32) & ((1u128 << 96) - 1);
            let items: Vec<(u128, usize)> = (0..n).map(|i| (base ^ spread(&mut rng), i)).collect();
            let mut compact = items.clone();
            let mut expected = items;
            sort_stable_by_key(&mut compact, |item| item.0, &mut scratch);
            expected.sort_by_key(|item| item.0);
            assert_eq!(compact, expected, "round {round}");
        }
    }

    #[test]
    fn lists_without_increasing_seq_fall_back_to_the_comparison_sort() {
        let mut rng = Rng(7);
        for _ in 0..50 {
            let mut draws = random_draws(&mut rng, 200);
            // Shuffle the seqs, with repeats.
            for item in &mut draws {
                item.seq = rng.below(150);
            }
            let mut compact = draws.clone();
            let mut reference = draws;
            sort(&mut compact);
            sort_reference(&mut reference);
            let key = |d: &DrawItem| (d.key, d.immediates, d.seq);
            assert_eq!(
                compact.iter().map(key).collect::<Vec<_>>(),
                reference.iter().map(key).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn the_reference_switch_is_per_thread() {
        set_reference(true);
        assert!(reference());
        std::thread::spawn(|| assert!(!reference()))
            .join()
            .expect("thread");
        set_reference(false);
        assert!(!reference());
    }
}
