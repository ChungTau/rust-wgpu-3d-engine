//! Choosing the local lights a frame shades with.

use engine_core::glam::Vec3;
use engine_core::{BoundingSphere, Frustum, LocalLight};

use crate::handle::Slots;
use crate::uniforms::LocalLightRecord;

/// The frame's chosen lights and the scratch used to select them.
#[derive(Debug, Default)]
pub(super) struct Selection {
    /// Distance and scene slot. Slot order breaks distance ties.
    candidates: Vec<(f32, u32)>,
    /// The records, nearest first.
    pub records: Vec<LocalLightRecord>,
    /// The lights of `records`, in the same order.
    pub lights: Vec<LocalLight>,
    /// Lights left out because more than the maximum could reach the view.
    pub dropped: u32,
    /// Lights left out because their range ends outside the view.
    pub culled: u32,
}

impl Selection {
    /// Picks the lights to shade with: lights with a non-finite field are
    /// ignored, lights with a range are culled against `frustum` (when given),
    /// and of the rest the `max` nearest to `camera` (the nearest point of
    /// their range, for ranged lights) are kept.
    pub(super) fn select(
        &mut self,
        lights: &Slots<LocalLight>,
        frustum: Option<&Frustum>,
        camera: Vec3,
        max: usize,
    ) {
        self.candidates.clear();
        self.records.clear();
        self.lights.clear();
        self.culled = 0;
        for (slot, _, light) in lights.iter() {
            if !light.is_finite() {
                continue;
            }
            if let (Some(frustum), true) = (frustum, light.range > 0.0)
                && !frustum.intersects_sphere(&BoundingSphere::new(light.position, light.range))
            {
                self.culled += 1;
                continue;
            }
            let distance = (light.position.distance(camera) - light.range).max(0.0);
            self.candidates.push((distance, slot));
        }
        let count = self.candidates.len();
        self.dropped = count.saturating_sub(max) as u32;
        let keep = count.min(max);
        // Slots are visited in ascending index order. Explicitly breaking
        // ties by slot preserves that order with in-place partition and sort.
        let by_distance =
            |a: &(f32, u32), b: &(f32, u32)| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1));
        if keep != 0 {
            if count > keep.saturating_mul(2) {
                self.candidates.select_nth_unstable_by(keep, by_distance);
                self.candidates[..keep].sort_unstable_by(by_distance);
            } else {
                self.candidates.sort_unstable_by(by_distance);
            }
        }
        let selected = self.candidates[..keep]
            .iter()
            .filter_map(|&(_, slot)| lights.get_by_index(slot));
        self.lights.extend(selected.copied());
        self.records
            .extend(self.lights.iter().map(LocalLightRecord::new));
    }

    pub(super) fn selected_slot(&self, index: usize) -> Option<u32> {
        self.lights.get(index)?;
        self.candidates.get(index).map(|&(_, slot)| slot)
    }

    pub(super) fn inventory(&self, collector: &mut super::budget::Collector) {
        collector.vec(&self.candidates);
        collector.vec(&self.records);
        collector.vec(&self.lights);
    }

    pub(super) fn capacities(&self) -> [usize; 3] {
        [
            self.candidates.capacity(),
            self.records.capacity(),
            self.lights.capacity(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::uniforms::{MAX_LOCAL_LIGHTS, MAX_TILED_LIGHTS};
    use engine_core::{Camera, Color};

    fn point(x: f32) -> LocalLight {
        LocalLight::point(Vec3::new(x, 0.0, 0.0), Color::WHITE, 1.0)
    }

    fn slots(lights: impl IntoIterator<Item = LocalLight>) -> Slots<LocalLight> {
        let mut slots = Slots::default();
        for light in lights {
            slots.insert(light);
        }
        slots
    }

    #[test]
    fn keeps_the_nearest_lights() {
        let lights = slots((0..20).rev().map(|i| point(i as f32)));
        let mut s = Selection::default();
        s.select(&lights, None, Vec3::ZERO, MAX_LOCAL_LIGHTS);
        assert_eq!(s.records.len(), MAX_LOCAL_LIGHTS);
        assert_eq!(s.dropped, 4);
        let xs: Vec<f32> = s.records.iter().map(|r| r.position_range[0]).collect();
        assert_eq!(xs, (0..16).map(|i| i as f32).collect::<Vec<_>>());
    }

    #[test]
    fn selection_matches_stable_full_sort_across_caps_and_camera_moves() {
        let camera =
            Camera::perspective(1.0, 0.1, 100.0).looking_at(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let frustum = Frustum::from_view_projection(&camera.view_projection(1.0));
        let make_light = |i: usize| {
            let x = ((i * 577) % 31) as f32 - 15.0;
            let z = ((i * 31) % 13) as f32 - 9.0;
            let light = LocalLight::point(Vec3::new(x, 0.0, z), Color::WHITE, i as f32);
            if i.is_multiple_of(7) {
                light
            } else {
                light.with_range(2.0)
            }
        };

        let mut selection = Selection::default();
        for count in [0, 1, 16, 17, 64, 128, 129, 255, 256, 257, 512, 513, 4096] {
            let mut lights = slots((0..count).map(make_light));
            if count > 1 {
                let (slot, generation, _) = lights.iter().next().unwrap();
                lights.remove(slot, generation).unwrap();
                assert_eq!(lights.insert(make_light(count)).0, slot);
            }
            // A non-finite entry must never count as culled or dropped.
            lights.insert(point(f32::NAN));

            for (frustum, camera) in [
                (None, Vec3::ZERO),
                (None, Vec3::X * 12.0),
                (Some(&frustum), Vec3::ZERO),
            ] {
                let mut expected = Vec::new();
                let mut culled = 0;
                for (_, _, light) in lights.iter().filter(|(_, _, light)| light.is_finite()) {
                    if let Some(frustum) = frustum
                        && light.range > 0.0
                        && !frustum
                            .intersects_sphere(&BoundingSphere::new(light.position, light.range))
                    {
                        culled += 1;
                        continue;
                    }
                    expected.push(*light);
                }
                let distance =
                    |light: &LocalLight| (light.position.distance(camera) - light.range).max(0.0);
                expected.sort_by(|a, b| distance(a).total_cmp(&distance(b)));
                for max in [0, MAX_LOCAL_LIGHTS, MAX_TILED_LIGHTS] {
                    selection.select(&lights, frustum, camera, max);
                    let keep = expected.len().min(max);
                    assert_eq!(selection.culled, culled);
                    assert_eq!(selection.dropped, (expected.len() - keep) as u32);
                    assert_eq!(
                        selection.lights,
                        expected[..keep],
                        "{count} candidates, cap {max}, camera {camera}"
                    );
                    assert!(
                        selection
                            .records
                            .iter()
                            .copied()
                            .eq(expected[..keep].iter().map(LocalLightRecord::new))
                    );
                }
            }
        }
    }

    #[test]
    fn culls_ranged_lights_outside_the_view_and_ignores_bad_ones() {
        // Looking down -Z from the origin.
        let camera =
            Camera::perspective(1.0, 0.1, 100.0).looking_at(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let frustum = Frustum::from_view_projection(&camera.view_projection(1.0));
        let behind = LocalLight::point(Vec3::new(0.0, 0.0, 10.0), Color::WHITE, 1.0);
        let lights = [
            behind.with_range(5.0),
            // Behind the camera but reaching into the view.
            behind.with_range(11.0),
            // Unbounded: never culled.
            behind,
            LocalLight::point(Vec3::splat(f32::NAN), Color::WHITE, 1.0),
        ];
        let lights = slots(lights);
        let mut s = Selection::default();
        s.select(&lights, Some(&frustum), Vec3::ZERO, MAX_LOCAL_LIGHTS);
        assert_eq!((s.records.len(), s.culled, s.dropped), (2, 1, 0));
        // The ranged light is nearer by its range.
        assert_eq!(s.records[0].position_range[3], 11.0);
        s.select(&lights, None, Vec3::ZERO, MAX_LOCAL_LIGHTS);
        assert_eq!((s.records.len(), s.culled), (3, 0));
    }
}
