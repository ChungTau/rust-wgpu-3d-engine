//! CPU admission proof for bounded reconstruction of the actual uploaded triangles.

use engine_core::glam::Mat4;

use crate::visibility::VisibilityReason;

#[derive(Clone, Copy)]
struct Bound {
    value: f64,
    error: f64,
}

const F32_MARGIN: f64 = 32.0 * f32::EPSILON as f64;
const F32_FLUSH: f64 = 8.0 * f32::MIN_POSITIVE as f64;
const RASTER_SUBPIXEL: f64 = 1.0 / 128.0;
// Keep this rounded to the same f32 threshold as resolve.wgsl.
const MIN_RESOLVE_Q: f64 = 1e-12_f32 as f64;

impl Bound {
    fn exact(value: f32) -> Self {
        Self {
            value: f64::from(value),
            error: F32_FLUSH,
        }
    }

    fn valid(self) -> bool {
        (self.value.abs() + self.error) < f64::from(f32::MAX)
    }

    fn lower(self) -> f64 {
        self.value - self.error
    }

    fn upper(self) -> f64 {
        self.value + self.error
    }

    fn scale(self, scalar: f64) -> Self {
        Self {
            value: self.value * scalar,
            error: self.error * scalar.abs(),
        }
    }

    fn add(self, other: Self) -> Self {
        Self {
            value: self.value + other.value,
            error: self.error + other.error,
        }
    }

    fn sub(self, other: Self) -> Self {
        self.add(other.scale(-1.0))
    }

    fn product(self, other: Self) -> Self {
        Self {
            value: self.value * other.value,
            error: self.value.abs() * other.error
                + other.value.abs() * self.error
                + self.error * other.error,
        }
    }

    fn quotient(self, positive: Self) -> Self {
        let value = self.value / positive.value;
        Self {
            value,
            error: (self.error + value.abs() * positive.error) / positive.lower()
                + F32_MARGIN * value.abs(),
        }
    }
}

fn multiply(matrix: [[f32; 4]; 4], input: [Bound; 4]) -> [Bound; 4] {
    std::array::from_fn(|axis| {
        let mut absolute = 0.0;
        let mut sum = Bound::exact(0.0);
        for column in 0..4 {
            let coefficient = f64::from(matrix[column][axis]);
            let component = input[column].scale(coefficient);
            absolute += component.value.abs() + component.error;
            sum = sum.add(component);
        }
        sum.error += absolute * F32_MARGIN + F32_FLUSH;
        sum
    })
}

pub(super) struct Projection {
    model: [[f32; 4]; 4],
    vp: [[f32; 4]; 4],
    extent: [u32; 2],
}

impl Projection {
    pub(super) fn new(model: Mat4, vp: Mat4, extent: [u32; 2]) -> Result<Self, VisibilityReason> {
        let columns = model.to_cols_array_2d();
        if extent.contains(&0)
            || !model.is_finite()
            || !vp.is_finite()
            || columns.map(|col| col[3]) != [0.0, 0.0, 0.0, 1.0]
        {
            return Err(VisibilityReason::Degenerate);
        }
        let [a, b, c, _] = columns.map(|[x, y, z, _]| [x, y, z].map(f64::from));
        let length = |[x, y, z]: [f64; 3]| x.hypot(y).hypot(z);
        let scale = length(a).max(length(b)).max(length(c));
        let det = a[0] * (b[1] * c[2] - b[2] * c[1])
            + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0]);
        if !(1.0e-6..=1.0e6).contains(&scale) || det.abs() <= scale.powi(3) * 1.0e-6 {
            return Err(VisibilityReason::Degenerate);
        }
        Ok(Self {
            model: columns,
            vp: vp.to_cols_array_2d(),
            extent,
        })
    }

    pub(super) fn triangle(&self, triangle: &[[f32; 3]; 3]) -> Result<(), VisibilityReason> {
        let clip = triangle.map(|[x, y, z]| {
            let position = [x, y, z, 1.0].map(Bound::exact);
            multiply(self.vp, multiply(self.model, position))
        });
        if clip.iter().flatten().any(|value| !value.valid())
            || clip.iter().any(|position| position[3].lower() <= 1.0e-6)
        {
            return Err(VisibilityReason::Clipping);
        }

        let planes = clip.map(|[x, y, z, w]| [w.add(x), w.sub(x), w.add(y), w.sub(y), z, w.sub(z)]);
        // A wholly rejected primitive is safe. No clipping or resynthesis is
        // needed, and the fixed slot remains in the table and arguments.
        if (0..6).any(|plane| planes.iter().all(|v| v[plane].upper() < 0.0)) {
            return Ok(());
        }
        if planes.iter().flatten().any(|plane| plane.lower() <= 0.0) {
            return Err(VisibilityReason::Clipping);
        }

        let [a, b, c] = clip.map(|[x, y, _, w]| {
            [
                Bound::exact(1.0).add(x.quotient(w)),
                Bound::exact(1.0).sub(y.quotient(w)),
            ]
        });
        let screen = |r: [Bound; 2]| {
            std::array::from_fn::<_, 2, _>(|axis| {
                let mut value = r[axis].scale(f64::from(self.extent[axis]) * 0.5);
                // Include target rounding and subpixel raster quantization.
                value.error += value.value.abs() * F32_MARGIN + RASTER_SUBPIXEL;
                value
            })
        };
        let [a, b, c] = [a, b, c].map(screen);
        let bx = b[0].sub(a[0]);
        let by = b[1].sub(a[1]);
        let cx = c[0].sub(a[0]);
        let cy = c[1].sub(a[1]);
        let edge = [bx, by, cx, cy]
            .into_iter()
            .map(|v| v.value.abs() + v.error)
            .fold(0.0, f64::max);
        let det = bx.product(cy).sub(by.product(cx));
        // Bound both products before their subtraction. Cancellation can
        // leave a nonzero f64 determinant whose f32 inverse is unreliable.
        let determinant_roundoff = F32_MARGIN * edge * edge + F32_FLUSH;
        let minimum = det.value.abs() - det.error - determinant_roundoff;
        if !minimum.is_finite() || minimum <= 1.0e-4 {
            return Err(VisibilityReason::Degenerate);
        }
        let nearest = clip
            .iter()
            .map(|v| v[3].lower())
            .fold(f64::INFINITY, f64::min);
        let farthest = clip.iter().map(|v| v[3].upper()).fold(0.0, f64::max);
        if farthest / nearest > 128.0 {
            return Err(VisibilityReason::Degenerate);
        }

        let gradient = edge / minimum;
        let screen_error = [a, b, c]
            .into_iter()
            .flatten()
            .map(|axis| axis.error)
            .fold(0.0, f64::max);
        // A covered pixel is a convex combination of raster positions.
        // Each position and its resolve reconstruction can be on opposite
        // sides of the screen bound. The two solved barycentrics each use
        // two coordinates; the first weight inherits both errors.
        let separation = 2.0 * screen_error + F32_MARGIN * edge;
        let expansion = 8.0 * gradient * separation;
        // Bound subtraction, determinant inversion and the barycentric
        // multiply-adds by their condition number before cancellation.
        let lambda_roundoff = F32_MARGIN * (1.0 + edge * gradient) * (1.0 + expansion);
        let weight_error = expansion + lambda_roundoff;

        // The exact convex reciprocal-w sum is at least 1/farthest.
        // Extrapolation and rounding can shift each weight by its error
        // times the largest possible reciprocal-w, 1/nearest.
        let dot_roundoff = F32_MARGIN * (1.0 + 2.0 * weight_error) / nearest + F32_FLUSH;
        let q_lower = 1.0 / farthest - weight_error / nearest - dot_roundoff;
        if !(weight_error / nearest < 0.25 / farthest && q_lower > MIN_RESOLVE_Q) {
            return Err(VisibilityReason::Degenerate);
        }
        let depth = clip.map(|[_, _, z, w]| z.quotient(w));
        let min_z = depth
            .iter()
            .map(|z| z.lower())
            .fold(f64::INFINITY, f64::min);
        let max_z = depth.iter().map(|z| z.upper()).fold(0.0, f64::max);
        let depth_margin = (max_z - min_z) * weight_error
            + depth.iter().map(|z| z.error).sum::<f64>()
            + F32_MARGIN;
        if depth_margin >= 0.0002 {
            return Err(VisibilityReason::Degenerate);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_inside_or_wholly_outside_primitives_admit_without_clip_reconstruction() {
        let projection = Projection::new(Mat4::IDENTITY, Mat4::IDENTITY, [96, 72]).unwrap();
        let triangle = [[-0.25, -0.2, 0.5], [0.25, -0.2, 0.5], [0.0, 0.25, 0.5]];
        assert!(projection.triangle(&triangle).is_ok());
        let outside = triangle.map(|[x, y, z]| [x + 2.0, y, z]);
        assert!(projection.triangle(&outside).is_ok());
        let mut crossing = triangle;
        crossing[2][0] = 1.5;
        assert_eq!(
            projection.triangle(&crossing),
            Err(VisibilityReason::Clipping)
        );
        crossing = triangle;
        crossing[2][2] = -0.01;
        assert_eq!(
            projection.triangle(&crossing),
            Err(VisibilityReason::Clipping)
        );
    }

    #[test]
    fn resolve_denominator_requires_an_absolute_lower_bound() {
        let triangle = [[-0.4, -0.35, 0.0], [0.4, -0.35, 0.0], [0.0, 0.4, 0.0]];
        let at_distance = |distance: f32| {
            let vp = engine_core::Projection::Perspective {
                fov_y: 1e-6,
                near: distance * 0.5,
                far: distance * 2.0,
            }
            .matrix(1.0);
            let model = Mat4::from_translation(engine_core::glam::Vec3::new(0.0, 0.0, -distance))
                * Mat4::from_scale(engine_core::glam::Vec3::splat(distance / 4e6));
            Projection::new(model, vp, [96, 96]).unwrap()
        };
        assert_eq!(
            at_distance(4e12).triangle(&triangle),
            Err(VisibilityReason::Degenerate)
        );
        assert_eq!(
            at_distance(1e12).triangle(&triangle),
            Err(VisibilityReason::Degenerate)
        );
        assert!(at_distance(5e11).triangle(&triangle).is_ok());

        // A wholly outside triangle never reaches reconstruction.
        let outside = triangle.map(|[x, y, z]| [x + 3.0, y, z]);
        assert!(at_distance(4e12).triangle(&outside).is_ok());
    }

    #[test]
    fn ordinary_perspective_admits_varying_positive_w() {
        let vp = engine_core::Projection::Perspective {
            fov_y: 0.8,
            near: 0.1,
            far: 50.0,
        }
        .matrix(1.0);
        let model = Mat4::from_translation(engine_core::glam::Vec3::new(0.0, 0.0, -3.0));
        let projection = Projection::new(model, vp, [96, 96]).unwrap();
        let triangle = [[-0.6, -0.5, 0.1], [0.6, -0.5, -0.15], [0.0, 0.5, 0.3]];
        assert!(projection.triangle(&triangle).is_ok());
    }

    #[test]
    fn tiny_and_singular_triangles_use_forward() {
        let projection = Projection::new(Mat4::IDENTITY, Mat4::IDENTITY, [96, 72]).unwrap();
        let near_line = [[-0.2, 0.0, 0.5], [0.2, 0.0, 0.5], [0.0, 1e-7, 0.5]];
        assert_eq!(
            projection.triangle(&near_line),
            Err(VisibilityReason::Degenerate)
        );
        let singular = Mat4::from_scale(engine_core::glam::Vec3::new(1.0, 1.0, 0.0));
        assert!(matches!(
            Projection::new(singular, Mat4::IDENTITY, [96, 72]),
            Err(VisibilityReason::Degenerate)
        ));
    }
}
