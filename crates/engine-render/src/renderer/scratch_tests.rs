#![cfg(test)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use engine_core::glam::Vec3;
use engine_core::{Color, LocalLight};

use super::{light_grid, lights, local_shadows};
use crate::draw_list::{self, DrawItem};
use crate::handle::Slots;
use crate::uniforms::{LocalLightRecord, MAX_LOCAL_LIGHTS, MAX_TILED_LIGHTS};

thread_local! {
    static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
}

fn record(ptr: *mut u8) -> *mut u8 {
    if !ptr.is_null() {
        let _ = ALLOCATIONS.try_with(|count| {
            if let Some(n) = count.get() {
                count.set(Some(n.saturating_add(1)));
            }
        });
    }
    ptr
}

struct CountingAllocator;

// SAFETY: These methods forward the allocator contracts and use
// allocation-free thread-local bookkeeping to count successful requests.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: Same contract as System::alloc.
        record(unsafe { System.alloc(layout) })
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: Same contract as System::alloc_zeroed.
        record(unsafe { System.alloc_zeroed(layout) })
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: The caller supplies a live allocation from System.
        record(unsafe { System.realloc(ptr, layout, size) })
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: The caller supplies a live allocation from System.
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[cfg(test)]
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// Counts allocations and reallocations on this thread around a synchronous
/// CPU helper. GPU recording and unrelated tests are outside the window.
pub(super) fn count_allocations<T>(run: impl FnOnce() -> T) -> (T, usize) {
    ALLOCATIONS.with(|count| {
        assert!(count.replace(Some(0)).is_none());
        let result = run();
        let allocations = count.take().unwrap();
        (result, allocations)
    })
}

#[test]
fn warm_draw_batch_collection_allocates_nothing() {
    let mut batches = Vec::new();
    for count in [0, 1, 24, 1000, 1, 0] {
        let draws: Vec<_> = (0..2 * count)
            .map(|seq| DrawItem {
                key: draw_list::opaque_key(0, 0, seq / 2, false),
                seq,
                pipeline: 0,
                material: 0,
                mesh: seq / 2,
                node: seq,
                instances: 1 + seq % 2,
                blended: false,
                immediates: false,
                prepass: None,
                cull: false,
            })
            .collect();
        let before = batches.capacity();
        let (_, allocations) =
            count_allocations(|| draw_list::collect_batches(black_box(&draws), &mut batches));
        assert_eq!(allocations > 0, count as usize > before);
        let (_, allocations) =
            count_allocations(|| draw_list::collect_batches(black_box(&draws), &mut batches));
        assert_eq!(allocations, 0, "{count} warmed batches");
        assert_eq!(batches.len(), count as usize);
        for (i, batch) in (0..count).zip(&batches) {
            assert_eq!(
                (batch.mesh, batch.first_instance, batch.instance_count),
                (i, i * 3, 3)
            );
        }
    }
}

#[test]
fn warm_light_selection_allocates_nothing_and_matches_stable_order() {
    let mut lights = Slots::default();
    let mut selection = lights::Selection::default();
    let (_, empty) =
        count_allocations(|| selection.select(&lights, None, Vec3::ZERO, MAX_LOCAL_LIGHTS));
    assert_eq!(empty, 0);

    // Use tied distances and a deleted/reused slot. The reference sorts
    // by distance alone, stably, starting in scene slot order.
    let light = |i: u32| {
        let x = ((i * 577) % 127) as f32;
        LocalLight::point(Vec3::X * x, Color::WHITE, i as f32).with_range(2.0)
    };
    let (slot, generation) = lights.insert(light(0));
    for i in 1..4096 {
        lights.insert(light(i));
    }
    lights.remove(slot, generation).unwrap();
    assert_eq!(lights.insert(light(4096)).0, slot);

    let (_, cold) =
        count_allocations(|| selection.select(&lights, None, Vec3::ZERO, MAX_TILED_LIGHTS));
    assert!(cold > 0);
    for (camera, max) in [
        (Vec3::ZERO, MAX_TILED_LIGHTS),
        (Vec3::X * 64.0, MAX_LOCAL_LIGHTS),
        (Vec3::X * 126.0, MAX_TILED_LIGHTS),
    ] {
        let mut reference: Vec<_> = lights.iter().map(|(_, _, light)| *light).collect();
        let distance =
            |light: &LocalLight| (light.position.distance(camera) - light.range).max(0.0);
        reference.sort_by(|a, b| distance(a).total_cmp(&distance(b)));

        let (_, allocations) =
            count_allocations(|| selection.select(black_box(&lights), None, camera, max));
        assert_eq!(allocations, 0);
        assert_eq!(selection.dropped, (reference.len() - max) as u32);
        assert_eq!(selection.culled, 0);
        assert_eq!(selection.lights, reference[..max]);
        assert!(
            selection
                .records
                .iter()
                .copied()
                .eq(reference[..max].iter().map(LocalLightRecord::new))
        );
    }

    let capacities = selection.capacities();
    let empty_scene = Slots::default();
    let (_, allocations) =
        count_allocations(|| selection.select(&empty_scene, None, Vec3::ZERO, MAX_LOCAL_LIGHTS));
    assert_eq!(allocations, 0);
    assert_eq!(selection.capacities(), capacities);
    assert!(selection.records.is_empty() && selection.lights.is_empty());
    assert_eq!((selection.dropped, selection.culled), (0, 0));
}

#[test]
fn light_grid_cache_hits_allocate_nothing() {
    let mut grid = light_grid::LightGrid::default();
    let (empty, allocations) = count_allocations(|| {
        grid.cache_layout(&[], None);
        grid.cached_layout(&[])
    });
    assert_eq!(empty, Some(None));
    assert_eq!(allocations, 0);

    let mut records: Vec<_> = (0..MAX_TILED_LIGHTS)
        .map(|i| {
            let position = Vec3::new((i % 16) as f32 * 2.0, 0.0, (i / 16) as f32 * 2.0);
            LocalLightRecord::new(&LocalLight::point(position, Color::WHITE, 1.0).with_range(0.5))
        })
        .collect();
    let layout = light_grid::build(&records).expect("valid grid").layout;
    assert_eq!(grid.cached_layout(&records), None);
    let (_, allocations) = count_allocations(|| grid.cache_layout(&records, Some(layout)));
    assert!(allocations > 0);
    let (hit, allocations) = count_allocations(|| grid.cached_layout(black_box(&records)));
    assert_eq!(hit, Some(Some(layout)));
    assert_eq!(allocations, 0);

    records.swap(0, MAX_TILED_LIGHTS - 1);
    assert_eq!(grid.cached_layout(&records), None);
    let (hit, allocations) = count_allocations(|| {
        grid.cache_layout(&records, Some(layout));
        grid.cached_layout(black_box(&records))
    });
    assert_eq!(hit, Some(Some(layout)));
    assert_eq!(allocations, 0);
    assert_eq!(grid.cached_layout(&records[..MAX_TILED_LIGHTS - 1]), None);

    grid.trim();
    assert_eq!(grid.capacities(), [0, 0, 0, 0]);
    assert_eq!(grid.cached_layout(&records), None);
}

#[test]
fn warm_light_grid_rebuilds_masks_without_allocating_after_reorder() {
    let mut records: Vec<_> = (0..MAX_TILED_LIGHTS)
        .map(|i| {
            let position = Vec3::new((i % 16) as f32 * 4.0, 0.0, (i / 16) as f32 * 4.0);
            LocalLightRecord::new(&LocalLight::point(position, Color::WHITE, 1.0).with_range(0.5))
        })
        .collect();
    let mut masks = Vec::new();
    light_grid::build_into(&records, &mut masks).expect("warm two-texel grid");
    let original = masks.clone();
    records.reverse();
    for count in [256, 129, 128, 0, 129, 256] {
        let records = &records[..count];
        let (layout, allocations) =
            count_allocations(|| light_grid::build_into(black_box(records), &mut masks));
        assert_eq!(allocations, 0, "{count} lights");
        if count == 0 {
            assert_eq!(layout, None);
            assert!(masks.is_empty());
        } else {
            let fresh = light_grid::build(records).expect("fresh masks");
            assert_eq!(layout, Some(fresh.layout));
            assert_eq!(masks, fresh.texels);
        }
    }
    assert_ne!(masks, original, "mask bits must follow record order");
}

#[test]
fn local_shadow_layer_planning_allocates_nothing() {
    let point = LocalLight::point(Vec3::ZERO, Color::WHITE, 1.0).with_shadows(true);
    let spot =
        LocalLight::spot(Vec3::ZERO, Vec3::NEG_Y, Color::WHITE, 1.0, 0.0, 0.5).with_shadows(true);
    let lights = [point, point, spot, spot, spot, spot];
    let (plan, allocations) =
        count_allocations(|| local_shadows::plan(black_box(&lights), 512, 1.0, 1.0));
    assert_eq!(allocations, 0);
    assert_eq!(plan.unwrap().view_proj().len(), 16);
}
