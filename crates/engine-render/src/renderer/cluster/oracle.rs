//! Scalar clip-space reference for the fixed-slot draw path.

use engine_core::{Aabb, glam::Mat4};

type Columns = [[f64; 4]; 4];

/// Retain a box unless all eight corners are provably outside one WebGPU
/// clip plane. The comparison operates on homogeneous coordinates.
pub(super) fn oracle_visible(view_proj: Mat4, model: Mat4, bounds: Aabb, cull: bool) -> bool {
    if !cull
        || !view_proj.is_finite()
        || !model.is_finite()
        || model.row(3).to_array() != [0.0, 0.0, 0.0, 1.0]
    {
        return true;
    }
    let lo = bounds.min.to_array().map(f64::from);
    let hi = bounds.max.to_array().map(f64::from);
    if lo
        .iter()
        .zip(hi)
        .any(|(&low, high)| !low.is_finite() || !high.is_finite() || low > high)
    {
        return true;
    }
    let model = model.to_cols_array_2d().map(|column| column.map(f64::from));
    let view_proj = view_proj
        .to_cols_array_2d()
        .map(|column| column.map(f64::from));
    let magnitude = [
        lo[0].abs().max(hi[0].abs()),
        lo[1].abs().max(hi[1].abs()),
        lo[2].abs().max(hi[2].abs()),
        1.0,
    ];
    let world_bound = map(&model, magnitude, f64::abs);
    let clip_bound = map(&view_proj, world_bound, f64::abs);
    let safe_max = f64::from(f32::MAX) * 0.25;
    if world_bound
        .iter()
        .chain(&clip_bound)
        .any(|&value| value > safe_max)
    {
        return true;
    }

    // Include cancellation within each matrix product and the final plane sum.
    // The relatively wide safety margin allows the shader's f32 evaluation to
    // use a different operation order and remain conservative.
    let [bx, by, bz, bw] = clip_bound;
    let rounding_margin = |magnitude: f64| 64.0 * f64::from(f32::EPSILON) * magnitude.max(1.0);
    let margins = [bx + bw, bx + bw, by + bw, by + bw, bz, bz + bw].map(rounding_margin);
    let mut outside = [true; 6];
    for corner in 0..8 {
        let object = [
            if corner & 1 == 0 { lo[0] } else { hi[0] },
            if corner & 2 == 0 { lo[1] } else { hi[1] },
            if corner & 4 == 0 { lo[2] } else { hi[2] },
            1.0,
        ];
        let world = map(&model, object, |value| value);
        let [x, y, z, w] = map(&view_proj, world, |value| value);
        // Stable negative w is safe for homogeneous plane tests without
        // dividing. Retain ambiguous eye and near plane evaluations like WGSL.
        if w.abs() <= rounding_margin(bw) || z.abs() <= rounding_margin(bz) {
            return true;
        }
        for (plane, distance) in [x + w, w - x, y + w, w - y, z, w - z]
            .into_iter()
            .enumerate()
        {
            outside[plane] &= distance < -margins[plane];
        }
    }
    outside.into_iter().all(|plane| !plane)
}

fn map(columns: &Columns, point: [f64; 4], coefficient: impl Fn(f64) -> f64) -> [f64; 4] {
    std::array::from_fn(|row| {
        columns
            .iter()
            .zip(point)
            .map(|(column, value)| coefficient(column[row]) * value)
            .sum()
    })
}

/// The independent CPU equivalent of a five-word indexed indirect record.
pub(super) fn direct_args(table: &super::table::ClusterTable, vp: Mat4, slot: u32) -> [u32; 5] {
    let Some(slot) = table.slots.get(slot as usize) else {
        return [0; 5];
    };
    let run = &table.runs[slot.run as usize];
    let placement = &table.placements[run.placement as usize];
    let draw = oracle_visible(vp, placement.model, slot.meshlet.bounds, placement.cull);
    [
        slot.meshlet.index_count,
        u32::from(draw),
        slot.meshlet.first_index,
        0,
        0,
    ]
}

#[cfg(test)]
mod tests {
    use engine_core::glam::{Vec3, Vec4};

    use super::*;

    fn bounds() -> Aabb {
        Aabb {
            min: Vec3::new(-0.25, -0.25, 0.25),
            max: Vec3::new(0.25, 0.25, 0.75),
        }
    }

    #[test]
    fn each_common_homogeneous_plane_and_no_cull() {
        let bounds = bounds();
        assert!(oracle_visible(Mat4::IDENTITY, Mat4::IDENTITY, bounds, true));
        for shift in [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z] {
            let model = Mat4::from_translation(shift * 2.0);
            assert!(!oracle_visible(Mat4::IDENTITY, model, bounds, true));
            assert!(oracle_visible(Mat4::IDENTITY, model, bounds, false));
        }
    }

    #[test]
    fn boundary_ambiguous_and_non_affine_cases_are_retained() {
        let bounds = bounds();
        for x in [1.25 - f32::EPSILON, 1.25, 1.25 + f32::EPSILON] {
            assert!(oracle_visible(
                Mat4::IDENTITY,
                Mat4::from_translation(Vec3::new(x, 0.0, 0.0)),
                bounds,
                true
            ));
        }
        let mut non_affine = Mat4::from_translation(Vec3::X * 5.0);
        non_affine.x_axis.w = 0.1;
        assert!(oracle_visible(Mat4::IDENTITY, non_affine, bounds, true));
        let mut eye_crossing = Mat4::IDENTITY;
        eye_crossing.x_axis.w = 1.0;
        eye_crossing.w_axis.w = 0.0;
        assert!(oracle_visible(eye_crossing, Mat4::IDENTITY, bounds, true));
        let mut invalid = Mat4::IDENTITY;
        invalid.w_axis = Vec4::splat(f32::NAN);
        assert!(oracle_visible(Mat4::IDENTITY, invalid, bounds, true));
    }

    #[test]
    fn combined_model_and_view_prove_mirrored_shear_outside() {
        let model = Mat4::from_cols(
            Vec4::new(-1.0, 0.25, 0.0, 0.0),
            Vec4::new(1.0, 1.0, 0.0, 0.0),
            Vec4::Z,
            Vec4::new(3.0, 0.0, 0.0, 1.0),
        );
        assert!(!oracle_visible(Mat4::IDENTITY, model, bounds(), true));
        let vp = Mat4::from_translation(Vec3::X * -3.0);
        assert!(oracle_visible(vp, model, bounds(), true));
    }
}
