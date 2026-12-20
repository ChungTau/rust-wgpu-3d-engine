use std::ops::Range;

use engine_core::Aabb;
use engine_core::math::Mat4;

use super::{GeometryNode, GeometryPart, ResourceKey};
use crate::streaming::cluster::PlacementKey;
use crate::streaming::session::SessionError;
use crate::{MeshHandle, NodeHandle};

/// Actual placement in one camera view or submitted shadow layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GeometrySample {
    pub(crate) view: u32,
    pub(crate) mesh: MeshHandle,
    pub(crate) node: NodeHandle,
    pub(crate) instance: u32,
    pub(crate) placement: Option<PlacementKey>,
    pub(crate) population_revision: Option<u64>,
    pub(crate) model: Mat4,
    pub(crate) view_matrix: Mat4,
    pub(crate) projection: Mat4,
    pub(crate) extent: [u32; 2],
    pub(crate) perspective: bool,
    pub(crate) near: f32,
    pub(crate) bias: f32,
    pub(crate) color: bool,
}

/// An unavailable part in the desired cut has identity and bounds, but no draw range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MissingPart {
    pub(crate) key: ResourceKey,
    pub(crate) mesh: MeshHandle,
    pub(crate) node: u32,
    pub(crate) bounds: Aabb,
    pub(crate) error: f32,
}

/// Projection inputs shared by all hierarchy nodes visited for a placement.
pub(super) struct Projection {
    transform: [[f64; 3]; 4],
    scale: f64,
    near: f64,
    perspective: bool,
}

impl Projection {
    pub(super) fn new(sample: GeometrySample) -> Option<Self> {
        let view = affine(sample.view_matrix)?;
        let model = affine(sample.model)?;
        if !sample.projection.is_finite()
            || sample.extent.contains(&0)
            || !sample.bias.is_finite()
            || sample.bias < 0.0
            || (sample.perspective && (!sample.near.is_finite() || sample.near < 0.0))
        {
            return None;
        }
        let transform: [[f64; 3]; 4] = std::array::from_fn(|column| {
            let translation = if column == 3 { view[3] } else { [0.0; 3] };
            map_point(&view, model[column], translation)
        });
        // The largest singular value is bounded by sqrt(||M||1 * ||M||inf).
        // Unlike the largest axis length, this also bounds shear and reflection.
        let axes = &transform[..3];
        let norm_1 = axes
            .iter()
            .map(|column| column.iter().map(|axis| axis.abs()).sum())
            .fold(0.0, f64::max);
        let norm_inf = (0..3)
            .map(|row| axes.iter().map(|column| column[row].abs()).sum())
            .fold(0.0, f64::max);
        let stretch = norm_1.sqrt() * norm_inf.sqrt();
        let viewport_scale = (f64::from(sample.extent[0])
            * f64::from(sample.projection.x_axis.x).abs())
        .max(f64::from(sample.extent[1]) * f64::from(sample.projection.y_axis.y).abs());
        let scale = stretch * viewport_scale * f64::from(sample.bias) * 0.5;
        scale.is_finite().then_some(Self {
            transform,
            scale,
            near: f64::from(sample.near),
            perspective: sample.perspective,
        })
    }

    /// Project the positional error or the footprint of an exactly flat
    /// branch that may still carry authored appearance detail.
    pub(super) fn demand(
        projection: Option<&Self>,
        node: &GeometryNode,
        has_split_below: bool,
    ) -> f64 {
        if node.children.is_empty() || !has_split_below {
            return 0.0;
        }
        let bounds = node.bounds;
        let size = if node.error != 0.0 {
            f64::from(node.error)
        } else {
            if !valid_bounds(bounds) {
                return f64::INFINITY;
            }
            let [x, y, z] = std::array::from_fn(|axis| {
                f64::from(bounds.max[axis]) - f64::from(bounds.min[axis])
            });
            let diagonal = x.hypot(y).hypot(z);
            if diagonal == 0.0 {
                return f64::INFINITY;
            }
            diagonal
        };
        Self::error(projection, bounds, size)
    }

    fn error(projection: Option<&Self>, bounds: Aabb, error: f64) -> f64 {
        if error == 0.0 {
            return 0.0;
        }
        let Some(projection) = projection else {
            return f64::INFINITY;
        };
        if !error.is_finite() || error < 0.0 || !valid_bounds(bounds) {
            return f64::INFINITY;
        }
        let error = error * projection.scale;
        if !projection.perspective {
            return error;
        }
        let [min, max] = [bounds.min, bounds.max];
        let mut nearest = f64::INFINITY;
        let mut lateral = [0.0_f64; 2];
        for x in [min.x, max.x] {
            for y in [min.y, max.y] {
                for z in [min.z, max.z] {
                    let p = map_point(
                        &projection.transform,
                        [x, y, z].map(f64::from),
                        projection.transform[3],
                    );
                    nearest = nearest.min(-p[2]);
                    lateral[0] = lateral[0].max(p[0].abs());
                    lateral[1] = lateral[1].max(p[1].abs());
                }
            }
        }
        if !nearest.is_finite() || nearest <= projection.near.max(0.0) {
            return f64::INFINITY;
        }
        // Bound the perspective derivative over the enclosing transformed box.
        // The lateral term accounts for the apparent motion due to depth change.
        let distortion = 1.0_f64.hypot((lateral[0] / nearest).hypot(lateral[1] / nearest));
        let pixels = error / nearest * distortion;
        if pixels.is_finite() {
            pixels
        } else {
            f64::INFINITY
        }
    }
}

fn affine(matrix: Mat4) -> Option<[[f64; 3]; 4]> {
    let columns = matrix.to_cols_array_2d();
    let last_row = columns.map(|column| column[3]);
    (matrix.is_finite() && last_row == [0.0, 0.0, 0.0, 1.0])
        .then(|| columns.map(|[x, y, z, _]| [x, y, z].map(f64::from)))
}

fn map_point(matrix: &[[f64; 3]; 4], point: [f64; 3], translation: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|row| {
        translation[row]
            + matrix[0][row] * point[0]
            + matrix[1][row] * point[1]
            + matrix[2][row] * point[2]
    })
}

fn valid_bounds(bounds: Aabb) -> bool {
    bounds.min.is_finite() && bounds.max.is_finite() && !bounds.is_empty()
}

/// Classify a branch from validated part counts during the reverse install walk.
/// An authored replacement keeps each triangle or replaces it with three. Equal
/// total counts alone imply an identity edge only once the sibling proof succeeds.
pub(super) fn has_split_below(
    node: &GeometryNode,
    nodes: &[GeometryNode],
    parts: &[GeometryPart],
    child_has_split: impl Fn(u32) -> bool,
) -> bool {
    if node.children.is_empty() {
        return false;
    }
    let Some(parent_indices) = part_index_count(parts, &node.parts) else {
        return true;
    };
    let child_indices = node.children.clone().try_fold(0_u64, |count, id| {
        let child = nodes.get(id as usize)?;
        if child_has_split(id) {
            return None;
        }
        count.checked_add(part_index_count(parts, &child.parts)?)
    });
    child_indices != Some(parent_indices)
}

fn part_index_count(parts: &[GeometryPart], range: &Range<u32>) -> Option<u64> {
    let first = range.start.checked_sub(1)? as usize;
    let end = range.end.checked_sub(1)? as usize;
    let count = parts
        .get(first..end)?
        .iter()
        .try_fold(0_u64, |count, part| {
            count.checked_add(u64::from(part.index_count))
        })?;
    (count != 0).then_some(count)
}

pub(super) fn should_refine(previous: bool, pixels: f64) -> bool {
    pixels > 2.0 || previous && pixels >= 1.0
}

/// Two epoch-tagged planes allow a sweep to continue without clearing or
/// publishing its partial results. Views use their own two-plane slots.
#[derive(Clone, Copy, Default)]
pub(super) struct DemandNode {
    values: [DemandValue; 2],
}

#[derive(Clone, Copy, Default)]
struct DemandValue {
    epoch: u64,
    pixels: [f64; 2],
}

impl DemandNode {
    pub(super) fn accumulate(&mut self, plane: usize, epoch: u64, pixels: f64, color: bool) {
        let value = &mut self.values[plane];
        if value.epoch != epoch {
            *value = DemandValue {
                epoch,
                pixels: [0.0; 2],
            };
        }
        let domain = &mut value.pixels[usize::from(color)];
        *domain = domain.max(pixels);
    }

    pub(super) fn pixels(&self, plane: usize, epoch: u64, color: bool) -> f64 {
        let value = self.values[plane];
        if value.epoch == epoch {
            value.pixels[usize::from(color)]
        } else {
            0.0
        }
    }
}

/// Walk each root-to-leaf path exactly once. Refine only when the external
/// predicate has proved the entire immediate sibling group can replace it.
pub(super) fn walk_cut(
    nodes: &[GeometryNode],
    roots: Range<u32>,
    scratch: &mut Vec<u32>,
    mut refine: impl FnMut(u32, &GeometryNode) -> bool,
    mut emit: impl FnMut(u32, &GeometryNode) -> Result<(), SessionError>,
) -> Result<(), SessionError> {
    scratch.clear();
    push_reverse(scratch, roots)?;
    while let Some(id) = scratch.pop() {
        let node = nodes
            .get(id as usize)
            .ok_or(SessionError::InvalidResource)?;
        if !node.children.is_empty() && refine(id, node) {
            push_reverse(scratch, node.children.clone())?;
        } else {
            emit(id, node)?;
        }
    }
    Ok(())
}

fn push_reverse(scratch: &mut Vec<u32>, range: Range<u32>) -> Result<(), SessionError> {
    if range.len() > scratch.capacity() - scratch.len() {
        return Err(SessionError::Capacity);
    }
    scratch.extend(range.rev());
    Ok(())
}

#[cfg(test)]
mod tests;
