//! UV texel-center rasterization and chart-constrained dilation.

use engine_core::Ray;
use engine_core::glam::Vec3;

use super::{BakeConfig, BakePlacement, BakeState, World, hemisphere};
use crate::baked::asset::edge;
use crate::baked::{AtlasChart, BakedError, MAX_ATLAS_WORK, MAX_RADIANCE, Uv1Triangle};

pub(super) fn plan(placements: &[BakePlacement<'_>], size: [u32; 2]) -> Result<u64, BakedError> {
    let mut raster_work = 0;
    let mut covered_upper_bound = 0;
    for input in placements {
        for triangle in &input.placement.triangles {
            let t = RasterTriangle::new(triangle, size);
            raster_work += u64::from(t.upper[0] - t.lower[0]) * u64::from(t.upper[1] - t.lower[1]);
            if raster_work > MAX_ATLAS_WORK {
                return Err(BakedError::Limit("atlas rasterization"));
            }
        }
        for chart in &input.placement.charts {
            covered_upper_bound += u64::from(chart.size[0]) * u64::from(chart.size[1]);
        }
    }
    Ok(covered_upper_bound)
}

pub(super) fn render(
    world: &World,
    config: BakeConfig,
    pixels: usize,
    placements: &[BakePlacement<'_>],
    states: &[BakeState; 3],
) -> Result<[Vec<Vec3>; 3], BakedError> {
    let mut layers = std::array::from_fn(|_| vec![Vec3::ZERO; pixels]);
    let mut covered = vec![false; pixels];
    let size = config.atlas_size;
    let stride = size[0] as usize;
    let mut world_triangle = 0;
    for input in placements {
        for triangle in &input.placement.triangles {
            let raster = RasterTriangle::new(triangle, size);
            let surface = world.triangles[world_triangle];
            for y in raster.lower[1]..raster.upper[1] {
                for x in raster.lower[0]..raster.upper[0] {
                    let Some(weights) = raster.weights(x, y) else {
                        continue;
                    };
                    let index = y as usize * stride + x as usize;
                    if std::mem::replace(&mut covered[index], true) {
                        return Err(BakedError::Invalid("conflicting atlas texel coverage"));
                    }
                    let normal = surface.normal(weights);
                    let origin = surface.point(weights) + normal * world.epsilon;
                    let mut radiance = [Vec3::ZERO; 3];
                    for i in 0..config.hemisphere_samples {
                        let direction = hemisphere(normal, i, config.hemisphere_samples, 1.0);
                        let ray = Ray::new(origin, direction);
                        for (sum, &state) in radiance.iter_mut().zip(states) {
                            *sum += world.incoming(ray, Some(world_triangle), state);
                        }
                    }
                    for (layer, sum) in layers.iter_mut().zip(radiance) {
                        layer[index] = (sum / config.hemisphere_samples as f32)
                            .clamp(Vec3::ZERO, Vec3::splat(MAX_RADIANCE));
                    }
                }
            }
            world_triangle += 1;
        }
    }
    for chart in placements.iter().flat_map(|input| &input.placement.charts) {
        dilate(*chart, size, &mut covered, &mut layers)?;
    }
    Ok(layers)
}

struct RasterTriangle {
    points: [[f64; 2]; 3],
    lower: [u32; 2],
    upper: [u32; 2],
}
impl RasterTriangle {
    fn new(triangle: &Uv1Triangle, size: [u32; 2]) -> Self {
        let points = triangle.corners.map(|corner| {
            let [u, v] = corner.uv.to_array().map(f64::from);
            [u * f64::from(size[0]), v * f64::from(size[1])]
        });
        let min = |i: usize| points[0][i].min(points[1][i]).min(points[2][i]);
        let max = |i: usize| points[0][i].max(points[1][i]).max(points[2][i]);
        Self {
            points,
            lower: std::array::from_fn(|i| min(i).floor() as u32),
            upper: std::array::from_fn(|i| max(i).ceil().min(f64::from(size[i])) as u32),
        }
    }

    fn weights(&self, x: u32, y: u32) -> Option<Vec3> {
        let [a, b, c] = self.points;
        let area = edge(a, b, c);
        let p = [f64::from(x) + 0.5, f64::from(y) + 0.5];
        let mut weights = [0.0; 3];
        for ([first, second], weight) in [[b, c], [c, a], [a, b]].into_iter().zip(&mut weights) {
            let (start, end) = if area > 0.0 {
                (first, second)
            } else {
                (second, first)
            };
            let dx = end[0] - start[0];
            let dy = end[1] - start[1];
            // Canonical endpoint order gives bit-identical magnitudes on
            // shared edges, even when adjacent winding differs.
            let forward = dy > 0.0 || (dy == 0.0 && dx > 0.0);
            let value = if forward {
                edge(start, end, p)
            } else {
                -edge(end, start, p)
            };
            let top_left = dy < 0.0 || (dy == 0.0 && dx > 0.0);
            if value < 0.0 || (value == 0.0 && !top_left) {
                return None;
            }
            *weight = (value / area.abs()) as f32;
        }
        Some(Vec3::from_array(weights))
    }
}

fn dilate(
    chart: AtlasChart,
    size: [u32; 2],
    covered: &mut [bool],
    layers: &mut [Vec<Vec3>; 3],
) -> Result<(), BakedError> {
    let (lower, upper) = chart.padded(size)?;
    let stride = size[0] as usize;
    let [left, top] = lower.map(|n| n as usize);
    let [right, bottom] = upper.map(|n| n as usize);
    let mut front = Vec::with_capacity((right - left) * (bottom - top));
    for y in top..bottom {
        for x in left..right {
            let i = y * stride + x;
            if covered[i] {
                front.push(i);
            }
        }
    }
    if front.is_empty() {
        return Err(BakedError::Invalid("chart has no covered texel centers"));
    }
    let mut head = 0;
    while let Some(&here) = front.get(head) {
        head += 1;
        let x = here % stride;
        let y = here / stride;
        let neighbors = [
            (x > left).then(|| here - 1),
            (x + 1 < right).then(|| here + 1),
            (y > top).then(|| here - stride),
            (y + 1 < bottom).then(|| here + stride),
        ];
        for next in neighbors.into_iter().flatten() {
            if !std::mem::replace(&mut covered[next], true) {
                front.push(next);
                for layer in &mut *layers {
                    layer[next] = layer[here];
                }
            }
        }
    }
    Ok(())
}
