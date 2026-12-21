//! Validated immutable asset shared by external import and the offline baker.

use super::lighting::{checked_probe_total, select_probes};
use super::{
    BakedError, MAX_ATLAS_TEXELS, MAX_ATLAS_WORK, MAX_CHARTS, MAX_PLACEMENTS, MAX_PROBES,
    MAX_TRIANGLES, MeshSource, ProbeSample, ReflectionProbe, ShGrid, TimeBlend, valid_rgb,
};
use engine_core::glam::{Mat4, Vec2, Vec3, Vec4};
use std::collections::{BTreeMap, BTreeSet};

/// One rectangular UV chart with an exclusive gutter on every side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtlasChart {
    /// Top-left texel of the interior.
    pub origin: [u32; 2],
    /// Interior width and height in texels.
    pub size: [u32; 2],
    /// Owned padding on all four sides, at least one texel.
    pub padding: u32,
}

impl AtlasChart {
    pub(super) fn padded(self, atlas: [u32; 2]) -> Result<PaddedRect, BakedError> {
        if self.padding == 0 || self.padding > 16 || self.size.contains(&0) {
            return Err(BakedError::Invalid("chart padding or size"));
        }
        let mut lo = [0; 2];
        let mut hi = [0; 2];
        for axis in 0..2 {
            lo[axis] = self.origin[axis]
                .checked_sub(self.padding)
                .ok_or(BakedError::Invalid("chart padding outside atlas"))?;
            hi[axis] = self.origin[axis]
                .checked_add(self.size[axis])
                .and_then(|end| end.checked_add(self.padding))
                .filter(|&end| end <= atlas[axis])
                .ok_or(BakedError::Invalid("chart padding outside atlas"))?;
        }
        Ok((lo, hi))
    }

    fn contains(self, atlas: [u32; 2], uv: Vec2) -> bool {
        let size = Vec2::from_array(atlas.map(|n| n as f32));
        let lo = Vec2::from_array(self.origin.map(|n| n as f32)) / size;
        let hi = Vec2::from_array(std::array::from_fn(|axis| {
            (self.origin[axis] + self.size[axis]) as f32
        })) / size;
        uv.is_finite() && uv.cmpge(lo).all() && uv.cmple(hi).all()
    }
}

/// The source vertex and authored atlas UV of one triangle corner.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Uv1Corner {
    /// Original vertex index before optional seam splitting.
    pub source_vertex: u32,
    /// Normalized whole-atlas UV.
    pub uv: Vec2,
}

/// UV1 association in the original triangle and corner order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Uv1Triangle {
    /// Index in the owning placement's chart array.
    pub chart: u32,
    /// The original triangle corners, without reordering.
    pub corners: [Uv1Corner; 3],
}

/// UV charts for one specific static mesh placement.
#[derive(Clone, Debug, PartialEq)]
pub struct BakedPlacement {
    /// Nonzero ID unique within this sidecar.
    pub id: u64,
    /// Stable source identity and revision.
    pub source: MeshSource,
    /// Exact affine placement used for the bake.
    pub world_from_local: Mat4,
    /// Nonintersecting chart interiors with exclusive gutters.
    pub charts: Vec<AtlasChart>,
    /// One UV record for every source triangle in source order.
    pub triangles: Vec<Uv1Triangle>,
}

/// Owned raw input for the shared validation constructor.
#[derive(Clone, Debug, PartialEq)]
pub struct BakedAssetData {
    /// Atlas width and height in texels.
    pub atlas_size: [u32; 2],
    /// Linear RGB row-major data for day/dusk/night respectively.
    pub atlas: [Vec<Vec3>; 3],
    /// Source-verified UV mappings when paired with their live geometry.
    pub placements: Vec<BakedPlacement>,
    /// Optional world-space probe grid.
    pub sh_grid: Option<ShGrid>,
    /// Optional local reflection probes.
    pub probes: Vec<ReflectionProbe>,
}

/// A versioned static lighting asset with validated topology and payloads.
///
/// Verify the source mesh and transform before using a chart for a draw.
/// See [Self::mesh_with_uv1] and [Self::scene_mesh_with_uv1].
#[derive(Clone, Debug, PartialEq)]
pub struct BakedAsset {
    pub(super) data: BakedAssetData,
    placement_index: BTreeMap<u64, usize>,
}

impl BakedAsset {
    /// Validates all shared topology, lengths, payloads and geometry records.
    pub fn new(data: BakedAssetData) -> Result<Self, BakedError> {
        let pixels = atlas_pixels(data.atlas_size)?;
        if data
            .atlas
            .iter()
            .any(|layer| layer.len() != pixels || !layer.iter().copied().all(valid_rgb))
        {
            return Err(BakedError::Invalid("atlas radiance or length"));
        }
        validate_placements(data.placements.iter(), data.atlas_size)?;
        if let Some(grid) = &data.sh_grid {
            grid.validate()?;
        }
        if data.probes.len() > MAX_PROBES {
            return Err(BakedError::Limit("probe count"));
        }
        let mut ids = BTreeSet::new();
        let mut total = 0;
        for probe in &data.probes {
            total = checked_probe_total(total, probe.validate()?)?;
            if !ids.insert(probe.bounds.id) {
                return Err(BakedError::Invalid("duplicate probe ID"));
            }
        }
        let placement_index = data
            .placements
            .iter()
            .enumerate()
            .map(|(i, p)| (p.id, i))
            .collect();
        Ok(Self {
            data,
            placement_index,
        })
    }

    /// Immutable validated data for runtime upload or inspection.
    pub fn data(&self) -> &BakedAssetData {
        &self.data
    }

    /// Returns a chart association by stable placement ID.
    pub fn placement(&self, id: u64) -> Option<&BakedPlacement> {
        self.placement_index
            .get(&id)
            .map(|&i| &self.data.placements[i])
    }

    /// Bilinearly samples the atlas at an authored UV inside the specified
    /// placement and chart. Gutters supply taps at the interior edges.
    pub fn atlas_irradiance(
        &self,
        placement: u64,
        chart: usize,
        uv: Vec2,
        time: TimeBlend,
    ) -> Option<Vec3> {
        let chart = self.placement(placement)?.charts.get(chart)?;
        let size = self.data.atlas_size;
        if !chart.contains(size, uv) {
            return None;
        }
        let texel = uv * Vec2::from_array(size.map(|v| v as f32)) - Vec2::splat(0.5);
        let origin = texel.floor();
        let frac = texel - origin;
        let [x, y] = origin.to_array().map(|v| v as usize);
        let a = y * size[0] as usize + x;
        let b = a + size[0] as usize;
        Some(time.mix(|layer| {
            let data = &self.data.atlas[layer];
            data[a]
                .lerp(data[a + 1], frac.x)
                .lerp(data[b].lerp(data[b + 1], frac.x), frac.y)
        }))
    }

    /// Spatial and temporal diffuse reference with global IBL for any
    /// missing grid weight. The caller evaluates the global irradiance.
    pub fn sh_irradiance(&self, point: Vec3, normal: Vec3, time: TimeBlend, global: Vec3) -> Vec3 {
        let Some(grid) = &self.data.sh_grid else {
            return global;
        };
        let (coefficients, global_weight) = grid.blend_at(point, time);
        coefficients.irradiance(normal) + global * global_weight
    }

    /// At most two box-projected probe samples and the residual global weight.
    pub fn select_probes(&self, point: Vec3, direction: Vec3) -> ([Option<ProbeSample>; 2], f32) {
        select_probes(&self.data.probes, point, direction)
    }

    /// Weighted time-blended local radiance and global specular fallback.
    pub fn reflection(
        &self,
        point: Vec3,
        direction: Vec3,
        roughness: f32,
        time: TimeBlend,
        global: Vec3,
    ) -> Vec3 {
        let (samples, global_weight) = self.select_probes(point, direction);
        let mut radiance = global * global_weight;
        for sample in samples.into_iter().flatten() {
            let rgb = self.data.probes[sample.index]
                .sample(sample.direction, roughness, time)
                .unwrap_or(global);
            radiance += sample.weight * rgb;
        }
        radiance
    }
}

pub(super) fn atlas_pixels(size: [u32; 2]) -> Result<usize, BakedError> {
    if size.contains(&0) || size.into_iter().any(|side| side > 4096) {
        return Err(BakedError::Invalid("atlas dimensions"));
    }
    let pixels = (size[0] as usize) * (size[1] as usize);
    if pixels > MAX_ATLAS_TEXELS {
        return Err(BakedError::Limit("atlas texels"));
    }
    Ok(pixels)
}

pub(super) fn validate_placements<'a>(
    placements: impl ExactSizeIterator<Item = &'a BakedPlacement> + Clone,
    atlas: [u32; 2],
) -> Result<(), BakedError> {
    if placements.len() > MAX_PLACEMENTS
        || placements
            .clone()
            .map(|p| p.charts.len())
            .try_fold(0_usize, usize::checked_add)
            .is_none_or(|n| n > MAX_CHARTS)
        || placements
            .clone()
            .map(|p| p.triangles.len())
            .try_fold(0_usize, usize::checked_add)
            .is_none_or(|n| n > MAX_TRIANGLES)
    {
        return Err(BakedError::Limit("placement, chart or triangle count"));
    }
    let mut ids = BTreeSet::new();
    let mut chart_rects = Vec::new();
    let mut comparisons = 0;
    for placement in placements {
        validate_placement(
            placement,
            atlas,
            &mut ids,
            &mut chart_rects,
            &mut comparisons,
        )?;
    }
    Ok(())
}

type PaddedRect = ([u32; 2], [u32; 2]);

fn validate_placement(
    placement: &BakedPlacement,
    atlas: [u32; 2],
    ids: &mut BTreeSet<u64>,
    rects: &mut Vec<PaddedRect>,
    comparisons: &mut u64,
) -> Result<(), BakedError> {
    if placement.id == 0
        || !ids.insert(placement.id)
        || !placement.source.valid()
        || placement.charts.is_empty()
        || !valid_transform(placement.world_from_local)
    {
        return Err(BakedError::Invalid(
            "placement identity, charts or transform",
        ));
    }
    let mut chart_triangles = vec![Vec::new(); placement.charts.len()];
    for &chart in &placement.charts {
        let rect = chart.padded(atlas)?;
        if rects.iter().any(|other| {
            (0..2).all(|axis| rect.0[axis] < other.1[axis] && other.0[axis] < rect.1[axis])
        }) {
            return Err(BakedError::Invalid("overlapping charts or gutters"));
        }
        rects.push(rect);
    }
    for triangle in &placement.triangles {
        let index = triangle.chart as usize;
        let chart = placement
            .charts
            .get(index)
            .ok_or(BakedError::Invalid("unknown triangle chart"))?;
        if !triangle.corners.iter().all(|c| chart.contains(atlas, c.uv)) {
            return Err(BakedError::Invalid("UV outside chart interior"));
        }
        let points = triangle
            .corners
            .map(|corner| corner.uv.to_array().map(f64::from));
        if edge(points[0], points[1], points[2]) == 0.0 {
            return Err(BakedError::Invalid("degenerate UV triangle"));
        }
        let prior = &mut chart_triangles[index];
        *comparisons += prior.len() as u64;
        if *comparisons > MAX_ATLAS_WORK {
            return Err(BakedError::Limit("UV triangle comparisons"));
        }
        if prior.iter().any(|&other| overlaps(points, other)) {
            return Err(BakedError::Invalid("overlapping UV triangle interiors"));
        }
        prior.push(points);
    }
    if chart_triangles.iter().any(Vec::is_empty) {
        return Err(BakedError::Invalid("empty UV chart"));
    }
    Ok(())
}

pub(super) fn valid_transform(matrix: Mat4) -> bool {
    let determinant = matrix.determinant();
    matrix.is_finite()
        && determinant.is_finite()
        && determinant != 0.0
        && matrix.row(3) == Vec4::W
        && matrix.inverse().is_finite()
}

// Shared edges or vertices are allowed. Test both triangles for edge
// separation using the same winding calculation for shared endpoints.
fn overlaps(a: [[f64; 2]; 3], b: [[f64; 2]; 3]) -> bool {
    let separated = |triangle: [[f64; 2]; 3], other: [[f64; 2]; 3]| {
        let sign = edge(triangle[0], triangle[1], triangle[2]).signum();
        (0..3).any(|i| {
            let first = triangle[i];
            let second = triangle[(i + 1) % 3];
            other.iter().all(|&p| sign * edge(first, second, p) <= 0.0)
        })
    };
    !separated(a, b) && !separated(b, a)
}

pub(super) fn edge(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}
