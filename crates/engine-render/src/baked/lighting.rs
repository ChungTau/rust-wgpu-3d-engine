//! CPU references for temporal and spatial interpolation.

use engine_core::ShIrradiance;
use engine_core::glam::{Vec2, Vec3};

use super::{BakedError, MAX_CUBE_SIDE, MAX_PROBE_TEXELS, MAX_SH_CELLS, valid_rgb};

/// An ordered atlas/probe/SH layer in the sidecar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TimeOfDay {
    /// Daylight.
    Day,
    /// Dusk.
    Dusk,
    /// Night.
    Night,
}

/// One fixed state or a transition between two adjacent states.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimeBlend {
    a: TimeOfDay,
    b: TimeOfDay,
    factor: f32,
}

impl TimeBlend {
    /// Selects a single state.
    pub const fn at(state: TimeOfDay) -> Self {
        Self {
            a: state,
            b: state,
            factor: 0.0,
        }
    }

    /// Mixes day with dusk, or dusk with night. The first state must precede
    /// the second. `factor` is finite and in [0, 1].
    pub fn between(a: TimeOfDay, b: TimeOfDay, factor: f32) -> Result<Self, BakedError> {
        if !matches!(
            (a, b),
            (TimeOfDay::Day, TimeOfDay::Dusk) | (TimeOfDay::Dusk, TimeOfDay::Night)
        ) || !(0.0..=1.0).contains(&factor)
        {
            return Err(BakedError::Invalid("time transition"));
        }
        Ok(Self { a, b, factor })
    }

    /// Returns the endpoint layer indices and the weight of the second layer.
    pub const fn layers(self) -> ([usize; 2], f32) {
        ([self.a as usize, self.b as usize], self.factor)
    }

    pub(super) fn mix(self, sample: impl Fn(usize) -> Vec3) -> Vec3 {
        let ([a, b], factor) = self.layers();
        match factor {
            0.0 => sample(a),
            1.0 => sample(b),
            _ => sample(a).lerp(sample(b), factor),
        }
    }
}

/// A regular world-space grid of optional day/dusk/night SH samples.
#[derive(Clone, Debug, PartialEq)]
pub struct ShGrid {
    /// Position of sample (0, 0, 0).
    pub origin: Vec3,
    /// Positive world-space spacing between sample positions.
    pub spacing: Vec3,
    /// Number of samples per dimension.
    pub dimensions: [u32; 3],
    /// X fastest, followed by Y then Z. A missing cell always uses global IBL.
    pub cells: Vec<Option<[ShIrradiance; 3]>>,
}

impl ShGrid {
    pub(super) fn validate(&self) -> Result<(), BakedError> {
        let count = grid_size(self.origin, self.spacing, self.dimensions)?;
        if self.cells.len() != count {
            return Err(BakedError::Invalid("SH cell count"));
        }
        if self
            .cells
            .iter()
            .flatten()
            .flatten()
            .flat_map(|sh| sh.coefficients)
            .any(|coefficient| {
                !coefficient.is_finite() || coefficient.abs().max_element() > 1_000_000.0
            })
        {
            return Err(BakedError::Invalid("SH coefficients"));
        }
        Ok(())
    }

    /// Returns temporally blended coefficients in grid order. Missing
    /// cells stay absent so their spatial weights can use global IBL.
    pub fn blended_cells(
        &self,
        time: TimeBlend,
    ) -> impl Iterator<Item = Option<ShIrradiance>> + '_ {
        self.cells.iter().map(move |cell| {
            cell.map(|states| ShIrradiance {
                coefficients: std::array::from_fn(|i| {
                    time.mix(|layer| states[layer].coefficients[i])
                }),
            })
        })
    }

    /// Blends up to eight neighbors. Returns local coefficients already
    /// weighted and the unused weight for global diffuse IBL. Beyond the
    /// grid, missing corners contribute global, including its one-cell
    /// falloff around the edges.
    pub fn blend_at(&self, point: Vec3, time: TimeBlend) -> (ShIrradiance, f32) {
        let mut result = ShIrradiance::default();
        if grid_size(self.origin, self.spacing, self.dimensions).ok() != Some(self.cells.len()) {
            return (result, 1.0);
        }
        let grid_point = (point - self.origin) / self.spacing;
        let dimensions = Vec3::from_array(self.dimensions.map(|n| n as f32));
        if !grid_point.is_finite()
            || grid_point.cmple(Vec3::NEG_ONE).any()
            || grid_point.cmpge(dimensions).any()
        {
            return (result, 1.0);
        }
        let base = grid_point.floor();
        let frac = grid_point - base;
        let [width, height, depth] = self.dimensions.map(i64::from);
        let mut coverage = 0.0;
        for z in 0..=1 {
            for y in 0..=1 {
                for x in 0..=1 {
                    let coordinate = Vec3::new(x as f32, y as f32, z as f32);
                    let [ix, iy, iz] = (base + coordinate).to_array().map(|n| n as i64);
                    if !(0..width).contains(&ix)
                        || !(0..height).contains(&iy)
                        || !(0..depth).contains(&iz)
                    {
                        continue;
                    }
                    let index = (iz * height + iy) * width + ix;
                    if let Some(Some(states)) = self.cells.get(index as usize) {
                        let weights = Vec3::ONE - (coordinate - frac).abs();
                        let weight = weights.x * weights.y * weights.z;
                        for (i, coefficient) in result.coefficients.iter_mut().enumerate() {
                            *coefficient +=
                                weight * time.mix(|layer| states[layer].coefficients[i]);
                        }
                        coverage += weight;
                    }
                }
            }
        }
        (result, (1.0_f32 - coverage).clamp(0.0, 1.0))
    }
}

pub(super) fn grid_size(origin: Vec3, spacing: Vec3, dims: [u32; 3]) -> Result<usize, BakedError> {
    if !origin.is_finite()
        || !spacing.is_finite()
        || !spacing.cmpgt(Vec3::ZERO).all()
        || dims.contains(&0)
        || !(origin + spacing * Vec3::from_array(dims.map(|n| n as f32))).is_finite()
    {
        return Err(BakedError::Invalid("SH grid geometry"));
    }
    dims.into_iter().try_fold(1_usize, |count, dimension| {
        count
            .checked_mul(dimension as usize)
            .filter(|&n| n <= MAX_SH_CELLS)
            .ok_or(BakedError::Limit("SH cells"))
    })
}

/// Position and influence of one local cubemap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeBox {
    /// Stable nonzero ID. Breaks equal-weight and equal-priority ties.
    pub id: u64,
    /// World-space lower box corner.
    pub min: Vec3,
    /// World-space upper box corner.
    pub max: Vec3,
    /// World-space capture center, strictly inside the box.
    pub center: Vec3,
    /// Higher values take precedence before comparing spatial influence.
    pub priority: i32,
    /// Distance from the boundary at which influence becomes full.
    /// Zero gives a hard edge.
    pub fade_distance: f32,
}

impl ProbeBox {
    pub(super) fn validate(self) -> Result<(), BakedError> {
        if self.id == 0
            || !self.min.is_finite()
            || !self.max.is_finite()
            || !self.center.is_finite()
            || !(self.max - self.min).is_finite()
            || !self.center.cmpgt(self.min).all()
            || !self.center.cmplt(self.max).all()
            || !self.fade_distance.is_finite()
            || self.fade_distance < 0.0
        {
            return Err(BakedError::Invalid("probe box"));
        }
        Ok(())
    }

    /// Raw spatial influence. A point outside the box has no influence.
    pub fn weight(self, point: Vec3) -> f32 {
        if !point.is_finite() || !point.cmpge(self.min).all() || !point.cmple(self.max).all() {
            return 0.0;
        }
        if self.fade_distance == 0.0 {
            return 1.0;
        }
        ((point - self.min).min(self.max - point).min_element() / self.fade_distance)
            .clamp(0.0, 1.0)
    }

    /// Unit direction from capture center to the ray's exit point. Parallel
    /// axes are ignored. A zero direction or an outside origin yields `None`.
    pub fn projected_direction(self, point: Vec3, direction: Vec3) -> Option<Vec3> {
        let direction = direction.try_normalize()?;
        if !point.is_finite() || !point.cmpge(self.min).all() || !point.cmple(self.max).all() {
            return None;
        }
        let mut exit = f64::INFINITY;
        for axis in 0..3 {
            let dir = direction[axis];
            if dir != 0.0 {
                let wall = if dir > 0.0 {
                    self.max[axis]
                } else {
                    self.min[axis]
                };
                exit = exit.min((f64::from(wall) - f64::from(point[axis])) / f64::from(dir));
            }
        }
        let delta: [f64; 3] = std::array::from_fn(|i| {
            f64::from(point[i]) + f64::from(direction[i]) * exit - f64::from(self.center[i])
        });
        let length = delta.iter().map(|d| d * d).sum::<f64>().sqrt();
        (length > 0.0 && length.is_finite())
            .then(|| Vec3::from_array(delta.map(|d| (d / length) as f32)))
    }
}

/// Three cubemaps with a matching complete, power-of-two mip chain.
///
/// Each time layer contains mip 0 through 1×1 concatenated. Within a mip,
/// six faces are stored +X, −X, +Y, −Y, +Z, −Z, each row-major from top left.
#[derive(Clone, Debug, PartialEq)]
pub struct ReflectionProbe {
    /// Local box and reflection capture origin.
    pub bounds: ProbeBox,
    /// Side length of each base face.
    pub size: u32,
    /// Prefiltered linear radiance, indexed by time layer.
    pub texels: [Vec<Vec3>; 3],
}

impl ReflectionProbe {
    pub(super) fn validate(&self) -> Result<usize, BakedError> {
        self.bounds.validate()?;
        let count = cube_texels(self.size)?;
        if self
            .texels
            .iter()
            .any(|layer| layer.len() != count || !layer.iter().copied().all(valid_rgb))
        {
            return Err(BakedError::Invalid("probe mip radiance or length"));
        }
        Ok(count)
    }

    /// Largest roughness mip index in a validated cubemap.
    pub fn max_mip(&self) -> u32 {
        self.size.checked_ilog2().unwrap_or(0)
    }

    /// Samples angular radiance with face-edge taps and adjacent mip
    /// interpolation. Roughness must be finite and in [0, 1].
    pub fn sample(&self, direction: Vec3, roughness: f32, time: TimeBlend) -> Option<Vec3> {
        let direction = direction.try_normalize()?;
        let count = cube_texels(self.size).ok()?;
        if !(0.0..=1.0).contains(&roughness) || self.texels.iter().any(|layer| layer.len() != count)
        {
            return None;
        }
        let level = roughness * self.max_mip() as f32;
        let low = level as u32;
        let high = (low + 1).min(self.max_mip());
        Some(time.mix(|layer| {
            let pixels = &self.texels[layer];
            sample_mip(pixels, self.size, low, direction).lerp(
                sample_mip(pixels, self.size, high, direction),
                level - low as f32,
            )
        }))
    }
}

/// One of at most two selected probes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeSample {
    /// Index in the asset's probe array.
    pub index: usize,
    /// Parallax-corrected sample direction.
    pub direction: Vec3,
    /// Normalized influence. The remaining weight belongs to global IBL.
    pub weight: f32,
}

pub(super) fn select_probes(
    probes: &[ReflectionProbe],
    point: Vec3,
    direction: Vec3,
) -> ([Option<ProbeSample>; 2], f32) {
    let mut samples: [Option<ProbeSample>; 2] = [None, None];
    for (index, probe) in probes.iter().enumerate() {
        let weight = probe.bounds.weight(point);
        let Some(direction) = probe
            .bounds
            .projected_direction(point, direction)
            .filter(|_| weight > 0.0)
        else {
            continue;
        };
        let mut candidate = Some(ProbeSample {
            index,
            direction,
            weight,
        });
        for slot in &mut samples {
            let Some(new) = candidate else { break };
            if slot.is_none_or(|old| {
                let first = probe_at(probes, new);
                let second = probe_at(probes, old);
                first
                    .priority
                    .cmp(&second.priority)
                    .then_with(|| new.weight.total_cmp(&old.weight))
                    .then_with(|| second.id.cmp(&first.id))
                    .is_gt()
            }) {
                std::mem::swap(&mut candidate, slot);
            }
        }
    }
    let total = samples
        .iter()
        .flatten()
        .map(|sample| sample.weight)
        .sum::<f32>();
    for sample in samples.iter_mut().flatten() {
        sample.weight /= total.max(1.0);
    }
    (samples, (1.0 - total).max(0.0))
}

fn probe_at(probes: &[ReflectionProbe], sample: ProbeSample) -> ProbeBox {
    probes[sample.index].bounds
}

pub(super) fn cube_texels(size: u32) -> Result<usize, BakedError> {
    if !size.is_power_of_two() || size > MAX_CUBE_SIDE {
        return Err(BakedError::Invalid("probe base size"));
    }
    Ok((0..=size.ilog2())
        .map(|mip| 6 * ((size >> mip) as usize).pow(2))
        .sum())
}

pub(super) fn checked_probe_total(total: usize, count: usize) -> Result<usize, BakedError> {
    total
        .checked_add(count)
        .filter(|&n| n <= MAX_PROBE_TEXELS)
        .ok_or(BakedError::Limit("probe texels"))
}

// GPU cube directions as specified by the major axis equations. uv is in
// [-1,1] from top left and may extend one tap outside a face at a seam.
pub(super) fn face_direction(face: usize, uv: Vec2) -> Vec3 {
    let (u, v) = (uv.x, uv.y);
    match face {
        0 => Vec3::new(1.0, -v, -u),
        1 => Vec3::new(-1.0, -v, u),
        2 => Vec3::new(u, 1.0, v),
        3 => Vec3::new(u, -1.0, -v),
        4 => Vec3::new(u, -v, 1.0),
        _ => Vec3::new(-u, -v, -1.0),
    }
}

fn direction_face(direction: Vec3) -> (usize, Vec2) {
    let Vec3 { x, y, z } = direction;
    let abs = direction.abs();
    let (face, u, v) = if abs.x >= abs.y && abs.x >= abs.z {
        (usize::from(x < 0.0), -z / x, -y / abs.x)
    } else if abs.y >= abs.z {
        (2 + usize::from(y < 0.0), x / abs.y, z / y)
    } else {
        (4 + usize::from(z < 0.0), x / z, -y / abs.z)
    };
    (face, Vec2::new(u, v))
}

fn sample_mip(pixels: &[Vec3], base: u32, mip: u32, direction: Vec3) -> Vec3 {
    let size = base >> mip;
    let offset: usize = (0..mip)
        .map(|level| 6 * ((base >> level) as usize).pow(2))
        .sum();
    let (face, uv) = direction_face(direction);
    let texel = (uv + Vec2::ONE) * (0.5 * size as f32) - Vec2::splat(0.5);
    let start = texel.floor();
    let amount = texel - start;
    let tap = |step: Vec2| {
        let p = start + step;
        let (face, p) = if p.cmpge(Vec2::ZERO).all() && p.cmplt(Vec2::splat(size as f32)).all() {
            (face, p)
        } else {
            let uv = (p + Vec2::splat(0.5)) * (2.0 / size as f32) - Vec2::ONE;
            let (face, uv) = direction_face(face_direction(face, uv));
            let p = ((uv + Vec2::ONE) * (0.5 * size as f32))
                .floor()
                .clamp(Vec2::ZERO, Vec2::splat((size - 1) as f32));
            (face, p)
        };
        let index = offset + (face * size as usize + p.y as usize) * size as usize + p.x as usize;
        pixels.get(index).copied().unwrap_or(Vec3::ZERO)
    };
    tap(Vec2::ZERO)
        .lerp(tap(Vec2::X), amount.x)
        .lerp(tap(Vec2::Y).lerp(tap(Vec2::ONE), amount.x), amount.y)
}
