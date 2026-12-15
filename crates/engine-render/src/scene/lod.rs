//! Levels of detail: [`Lod`] and [`LodLevel`], and the distance rule that
//! picks a level.

use crate::handle::MeshHandle;

/// A coarser mesh a node switches to from a distance on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LodLevel {
    /// The mesh drawn at this level.
    pub mesh: MeshHandle,
    /// Distance from the camera, in world units, from which this level is
    /// used (see [`Lod`]).
    pub distance: f32,
}

impl LodLevel {
    /// The level drawing `mesh` from `distance` on.
    #[inline]
    pub fn new(mesh: MeshHandle, distance: f32) -> Self {
        Self { mesh, distance }
    }
}

/// Distance-based level-of-detail selection for a [`Node`](crate::Node).
///
/// Level 0 is the node's own [`Node::mesh`](crate::Node::mesh); each
/// [`LodLevel`] takes over from its distance on, and beyond the optional
/// cull distance the node is not drawn at all. The distance is measured from
/// the camera to the centre of the node's bounds (its mesh's bounds under
/// its transform; the node's origin for instanced nodes and dynamic meshes)
/// and divided by [`Scene::lod_bias`](crate::Scene::lod_bias). Once a
/// level is chosen, the node returns to a finer level only when it comes
/// closer than the boundary by the hysteresis fraction, so a camera moving
/// back and forth around a boundary does not make the mesh flicker.
///
/// The same level is used for the node's shadows. Every level's mesh is a
/// complete mesh of the scene (any vertex layout); the material, transform,
/// tint and instances stay the node's.
#[derive(Clone, Debug, PartialEq)]
pub struct Lod {
    levels: Vec<LodLevel>,
    cull_distance: Option<f32>,
    hysteresis: f32,
    /// A digest of the fields above, so the renderer can tell in O(1) that a
    /// node's levels changed and its previous level no longer applies.
    stamp: u64,
}

/// The default [`Lod::hysteresis`].
pub const DEFAULT_LOD_HYSTERESIS: f32 = 0.05;

impl Lod {
    /// Levels after the node's own mesh, by increasing distance. `None` if
    /// a distance is not positive and finite or the distances do not
    /// strictly increase.
    pub fn new(levels: Vec<LodLevel>) -> Option<Self> {
        let increasing = levels
            .windows(2)
            .all(|pair| pair[0].distance < pair[1].distance);
        let valid = levels
            .iter()
            .all(|l| l.distance.is_finite() && l.distance > 0.0);
        (increasing && valid).then(|| {
            Self {
                levels,
                cull_distance: None,
                hysteresis: DEFAULT_LOD_HYSTERESIS,
                stamp: 0,
            }
            .stamped()
        })
    }

    /// Hides the node from `distance` on. `None` if the distance is not
    /// finite or not beyond the last level's.
    #[must_use]
    pub fn with_cull_distance(mut self, distance: f32) -> Option<Self> {
        let after = self.levels.last().map_or(0.0, |l| l.distance);
        if !distance.is_finite() || distance <= after {
            return None;
        }
        self.cull_distance = Some(distance);
        Some(self.stamped())
    }

    /// Sets the hysteresis fraction, 0 to 0.5 (clamped; NaN is 0).
    #[must_use]
    pub fn with_hysteresis(mut self, hysteresis: f32) -> Self {
        self.hysteresis = if hysteresis.is_nan() {
            0.0
        } else {
            hysteresis.clamp(0.0, 0.5)
        };
        self.stamped()
    }

    /// `self` with its stamp computed from its fields.
    fn stamped(mut self) -> Self {
        // FNV-1a over the bits of every field.
        let mut stamp: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |value: u64| {
            for byte in value.to_le_bytes() {
                stamp ^= u64::from(byte);
                stamp = stamp.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        mix(self.levels.len() as u64);
        for level in &self.levels {
            mix(level.mesh.to_bits());
            mix(u64::from(level.distance.to_bits()));
        }
        mix(self
            .cull_distance
            .map_or(u64::MAX, |d| u64::from(d.to_bits())));
        mix(u64::from(self.hysteresis.to_bits()));
        self.stamp = stamp;
        self
    }

    /// A digest of the levels, cull distance and hysteresis: two `Lod`s with
    /// the same stamp pick the same level for the same distance.
    #[inline]
    pub(crate) fn stamp(&self) -> u64 {
        self.stamp
    }

    /// The levels after the node's own mesh.
    #[inline]
    pub fn levels(&self) -> &[LodLevel] {
        &self.levels
    }

    /// The distance from which the node is hidden, if any.
    #[inline]
    pub fn cull_distance(&self) -> Option<f32> {
        self.cull_distance
    }

    /// How much closer than a boundary a node must come to return to the
    /// finer level, as a fraction of the boundary's distance
    /// ([`DEFAULT_LOD_HYSTERESIS`] by default).
    #[inline]
    pub fn hysteresis(&self) -> f32 {
        self.hysteresis
    }

    /// The level for `distance` (already divided by the bias): 0 for the
    /// node's mesh, `i + 1` for `levels()[i]`, `levels().len() + 1` when
    /// culled. `previous` is the level of the previous frame, if any.
    pub(crate) fn select(&self, distance: f32, previous: Option<usize>) -> usize {
        let boundary = |level: usize| -> Option<f32> {
            // The distance at which `level` starts (level 0 starts at 0).
            match level {
                0 => None,
                l if l <= self.levels.len() => Some(self.levels[l - 1].distance),
                l if l == self.levels.len() + 1 => self.cull_distance,
                _ => None,
            }
        };
        let last = self.levels.len() + usize::from(self.cull_distance.is_some());
        let mut level = previous.unwrap_or(0).min(last);
        let distance = if distance.is_nan() { 0.0 } else { distance };
        while level < last && boundary(level + 1).is_some_and(|b| distance >= b) {
            level += 1;
        }
        let keep = if previous.is_some() {
            1.0 - self.hysteresis
        } else {
            1.0
        };
        while level > 0 && boundary(level).is_some_and(|b| distance < b * keep) {
            level -= 1;
        }
        level
    }

    /// Whether `level` (from [`Lod::select`]) hides the node.
    pub(crate) fn is_culled(&self, level: usize) -> bool {
        level > self.levels.len()
    }

    /// The mesh of `level`, if it is one of the levels (not 0, not culled).
    pub(crate) fn mesh(&self, level: usize) -> Option<MeshHandle> {
        level
            .checked_sub(1)
            .and_then(|i| self.levels.get(i))
            .map(|l| l.mesh)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mesh(i: u32) -> MeshHandle {
        MeshHandle::from_raw_parts(i, 0)
    }

    fn lod() -> Lod {
        Lod::new(vec![
            LodLevel::new(mesh(1), 10.0),
            LodLevel::new(mesh(2), 20.0),
        ])
        .unwrap()
        .with_cull_distance(40.0)
        .unwrap()
        .with_hysteresis(0.1)
    }

    #[test]
    fn levels_must_be_positive_and_increasing() {
        assert!(Lod::new(vec![]).is_some());
        assert!(Lod::new(vec![LodLevel::new(mesh(1), 0.0)]).is_none());
        assert!(Lod::new(vec![LodLevel::new(mesh(1), f32::NAN)]).is_none());
        assert!(Lod::new(vec![LodLevel::new(mesh(1), f32::INFINITY)]).is_none());
        let same = vec![LodLevel::new(mesh(1), 5.0), LodLevel::new(mesh(2), 5.0)];
        assert!(Lod::new(same).is_none());
        let one = Lod::new(vec![LodLevel::new(mesh(1), 5.0)]).unwrap();
        assert!(one.clone().with_cull_distance(5.0).is_none());
        assert!(one.clone().with_cull_distance(f32::INFINITY).is_none());
        assert_eq!(
            one.clone().with_cull_distance(6.0).unwrap().cull_distance(),
            Some(6.0)
        );
        assert!(Lod::new(vec![]).unwrap().with_cull_distance(0.0).is_none());
        assert_eq!(one.with_hysteresis(f32::NAN).hysteresis(), 0.0);
    }

    #[test]
    fn a_first_selection_takes_the_level_of_the_distance() {
        let lod = lod();
        let cases = [
            (0.0, 0),
            (9.99, 0),
            (10.0, 1),
            (19.0, 1),
            (20.0, 2),
            (39.9, 2),
            (40.0, 3),
            (1e9, 3),
            (f32::NAN, 0),
        ];
        for (d, level) in cases {
            assert_eq!(lod.select(d, None), level, "{d}");
        }
        assert!(lod.is_culled(3));
        assert!(!lod.is_culled(2));
        assert_eq!(lod.mesh(0), None);
        assert_eq!(lod.mesh(1), Some(mesh(1)));
        assert_eq!(lod.mesh(2), Some(mesh(2)));
        assert_eq!(lod.mesh(3), None);
    }

    #[test]
    fn returning_to_a_finer_level_needs_the_hysteresis_band() {
        let lod = lod();
        // Coarser as soon as the boundary is reached.
        assert_eq!(lod.select(10.0, Some(0)), 1);
        // Back only below 10 x 0.9.
        assert_eq!(lod.select(9.5, Some(1)), 1);
        assert_eq!(lod.select(9.0, Some(1)), 1);
        assert_eq!(lod.select(8.99, Some(1)), 0);
        // Several levels at once, both ways.
        assert_eq!(lod.select(50.0, Some(0)), 3);
        assert_eq!(lod.select(37.0, Some(3)), 3);
        assert_eq!(lod.select(35.0, Some(3)), 2);
        assert_eq!(lod.select(1.0, Some(3)), 0);
        // A previous level the node no longer has is clamped.
        assert_eq!(lod.select(15.0, Some(9)), 1);
        let none = Lod::new(vec![]).unwrap();
        assert_eq!(none.select(1e6, Some(4)), 0);
    }

    #[test]
    fn the_stamp_follows_every_field() {
        let base = lod();
        assert_eq!(base.stamp(), lod().stamp(), "deterministic");
        let others = [
            Lod::new(vec![
                LodLevel::new(mesh(1), 10.0),
                LodLevel::new(mesh(2), 20.0),
            ])
            .unwrap()
            .with_cull_distance(40.0)
            .unwrap(),
            lod().with_hysteresis(0.2),
            Lod::new(vec![
                LodLevel::new(mesh(1), 10.0),
                LodLevel::new(mesh(3), 20.0),
            ])
            .unwrap()
            .with_cull_distance(40.0)
            .unwrap()
            .with_hysteresis(0.1),
            Lod::new(vec![
                LodLevel::new(mesh(1), 10.0),
                LodLevel::new(mesh(2), 21.0),
            ])
            .unwrap()
            .with_cull_distance(40.0)
            .unwrap()
            .with_hysteresis(0.1),
            Lod::new(vec![
                LodLevel::new(mesh(1), 10.0),
                LodLevel::new(mesh(2), 20.0),
            ])
            .unwrap()
            .with_hysteresis(0.1),
        ];
        for other in others {
            assert_ne!(base.stamp(), other.stamp(), "{other:?}");
        }
    }
}
