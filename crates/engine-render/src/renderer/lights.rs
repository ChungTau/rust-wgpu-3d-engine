//! Choosing the local lights a frame shades with.

use engine_core::glam::Vec3;
use engine_core::{BoundingSphere, Frustum, LocalLight};

use crate::uniforms::LocalLightRecord;

/// What [`select`] chose.
#[derive(Debug, Default)]
pub(super) struct Selection {
    /// The records, nearest first.
    pub records: Vec<LocalLightRecord>,
    /// The lights of `records`, in the same order.
    pub lights: Vec<LocalLight>,
    /// Lights left out because more than the maximum could reach the view.
    pub dropped: u32,
    /// Lights left out because their range ends outside the view.
    pub culled: u32,
}

/// Picks the lights to shade with: lights with a non-finite field are
/// ignored, lights with a range are culled against `frustum` (when given),
/// and of the rest the `max` nearest to `camera` (the nearest point of
/// their range, for ranged lights) are kept.
pub(super) fn select<'a>(
    lights: impl Iterator<Item = &'a LocalLight>,
    frustum: Option<&Frustum>,
    camera: Vec3,
    max: usize,
) -> Selection {
    let mut selection = Selection::default();
    let mut candidates: Vec<(f32, &LocalLight)> = Vec::new();
    for light in lights {
        if !light.is_finite() {
            continue;
        }
        if let (Some(frustum), true) = (frustum, light.range > 0.0) {
            if !frustum.intersects_sphere(&BoundingSphere::new(light.position, light.range)) {
                selection.culled += 1;
                continue;
            }
        }
        let distance = (light.position.distance(camera) - light.range).max(0.0);
        candidates.push((distance, light));
    }
    // Stable, so equally near lights keep the scene's order.
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    selection.dropped = candidates.len().saturating_sub(max) as u32;
    candidates.truncate(max);
    selection.records = candidates
        .iter()
        .map(|(_, light)| LocalLightRecord::new(light))
        .collect();
    selection.lights = candidates.iter().map(|(_, light)| **light).collect();
    selection
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::uniforms::MAX_LOCAL_LIGHTS;
    use engine_core::{Camera, Color};

    fn point(x: f32) -> LocalLight {
        LocalLight::point(Vec3::new(x, 0.0, 0.0), Color::WHITE, 1.0)
    }

    #[test]
    fn keeps_the_nearest_lights() {
        let lights: Vec<_> = (0..20).rev().map(|i| point(i as f32)).collect();
        let s = select(lights.iter(), None, Vec3::ZERO, MAX_LOCAL_LIGHTS);
        assert_eq!(s.records.len(), MAX_LOCAL_LIGHTS);
        assert_eq!(s.dropped, 4);
        let xs: Vec<f32> = s.records.iter().map(|r| r.position_range[0]).collect();
        assert_eq!(xs, (0..16).map(|i| i as f32).collect::<Vec<_>>());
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
        let s = select(lights.iter(), Some(&frustum), Vec3::ZERO, MAX_LOCAL_LIGHTS);
        assert_eq!((s.records.len(), s.culled, s.dropped), (2, 1, 0));
        // The ranged light is nearer by its range.
        assert_eq!(s.records[0].position_range[3], 11.0);
        let s = select(lights.iter(), None, Vec3::ZERO, MAX_LOCAL_LIGHTS);
        assert_eq!((s.records.len(), s.culled), (3, 0));
    }
}
