//! Image-based lighting maths, GPU-free: the equirectangular mapping of
//! environment images, a procedural gradient sky, the irradiance of an
//! environment as second-order spherical harmonics, and the split-sum
//! environment BRDF table.
//!
//! Directions are world-space unit vectors with +Y up. An equirectangular
//! ("latitude-longitude") image covers every direction: its top row looks
//! straight up (+Y), its bottom row straight down, its centre column looks
//! along -Z and its column at three quarters of the width along +X, so the
//! image is seen unmirrored from inside the sphere by a camera looking
//! along -Z with +Y up.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use glam::Vec3;

use crate::color::Color;
use crate::image::ImageData;

/// The direction at equirectangular coordinates `(u, v)`, both 0..=1 from the
/// image's left and top edges.
pub fn equirect_direction(u: f32, v: f32) -> Vec3 {
    let theta = v * PI;
    let phi = (u - 0.5) * TAU;
    let (sin_t, cos_t) = theta.sin_cos();
    let (sin_p, cos_p) = phi.sin_cos();
    Vec3::new(sin_t * sin_p, cos_t, -sin_t * cos_p)
}

/// The equirectangular coordinates `(u, v)` of direction `d` (any length;
/// the inverse of [`equirect_direction`]).
pub fn equirect_uv(d: Vec3) -> (f32, f32) {
    let d = d.normalize_or(Vec3::NEG_Z);
    let u = d.x.atan2(-d.z) / TAU + 0.5;
    let v = d.y.clamp(-1.0, 1.0).acos() / PI;
    (u, v)
}

/// A procedural sky: `horizon` at the horizon, blending linearly with the
/// elevation angle to `zenith` straight up and to `ground` straight down.
/// Colours are linear radiance (alpha is ignored).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyGradient {
    /// Radiance straight up.
    pub zenith: Color,
    /// Radiance at the horizon.
    pub horizon: Color,
    /// Radiance straight down.
    pub ground: Color,
}

impl SkyGradient {
    /// The same radiance in every direction.
    pub fn uniform(color: Color) -> Self {
        Self {
            zenith: color,
            horizon: color,
            ground: color,
        }
    }

    /// Linear radiance seen along direction `d` (any length).
    pub fn radiance(&self, d: Vec3) -> Vec3 {
        let rgb = |c: Color| Vec3::new(c.r, c.g, c.b);
        let y = d.normalize_or(Vec3::NEG_Z).y.clamp(-1.0, 1.0);
        let elevation = y.asin() / FRAC_PI_2;
        if elevation >= 0.0 {
            rgb(self.horizon).lerp(rgb(self.zenith), elevation)
        } else {
            rgb(self.horizon).lerp(rgb(self.ground), -elevation)
        }
    }

    /// Whether every colour channel is finite and not negative.
    pub fn is_valid(&self) -> bool {
        [self.zenith, self.horizon, self.ground]
            .iter()
            .all(|c| [c.r, c.g, c.b].iter().all(|v| v.is_finite() && *v >= 0.0))
    }
}

/// The nine real spherical harmonics of bands 0 to 2 at unit direction `d`.
fn sh_basis(d: Vec3) -> [f32; 9] {
    let (x, y, z) = (d.x, d.y, d.z);
    [
        0.282_095,
        0.488_603 * y,
        0.488_603 * z,
        0.488_603 * x,
        1.092_548 * x * y,
        1.092_548 * y * z,
        0.315_392 * (3.0 * z * z - 1.0),
        1.092_548 * x * z,
        0.546_274 * (x * x - y * y),
    ]
}

/// The diffuse light of an environment as nine spherical-harmonic
/// coefficients (Ramamoorthi and Hanrahan, "An Efficient Representation for
/// Irradiance Environment Maps", 2001).
///
/// The coefficients are already convolved with the cosine lobe and divided
/// by π, so [`ShIrradiance::irradiance`] returns the radiance a white
/// Lambert surface facing a direction reflects: for an environment of
/// uniform radiance `L` it is `L` everywhere, the same as an ambient light
/// of `L`. Second-order harmonics reproduce irradiance to within a few
/// percent for any environment, but cannot represent sharp changes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShIrradiance {
    /// Linear RGB coefficients, in the order Y00, Y1-1 (y), Y10 (z), Y11 (x),
    /// Y2-2 (xy), Y2-1 (yz), Y20 (3z² - 1), Y21 (xz), Y22 (x² - y²).
    pub coefficients: [Vec3; 9],
}

impl ShIrradiance {
    /// Projects the radiance `f(direction)` sampled at the centres of a
    /// `width × height` equirectangular grid.
    pub fn from_fn(width: u32, height: u32, mut f: impl FnMut(Vec3) -> Vec3) -> Self {
        let mut projection = Projection::default();
        for j in 0..height {
            let v = (j as f32 + 0.5) / height as f32;
            for i in 0..width {
                let u = (i as f32 + 0.5) / width as f32;
                let d = equirect_direction(u, v);
                projection.add(d, f(d), (v * PI).sin());
            }
        }
        projection.finish()
    }

    /// Projects an equirectangular image of linear radiance (any format;
    /// sRGB images are decoded, alpha is ignored), using every pixel. Costs
    /// a few nanoseconds per pixel.
    pub fn from_equirect(image: &ImageData) -> Self {
        let mut projection = Projection::default();
        for j in 0..image.height {
            let v = (j as f32 + 0.5) / image.height as f32;
            let weight = (v * PI).sin();
            for i in 0..image.width {
                let u = (i as f32 + 0.5) / image.width as f32;
                if let Some([r, g, b, _]) = image.linear_rgba(i, j) {
                    projection.add(equirect_direction(u, v), Vec3::new(r, g, b), weight);
                }
            }
        }
        projection.finish()
    }

    /// The radiance a white Lambert surface with unit normal `n` reflects
    /// (irradiance / π), clamped at zero.
    pub fn irradiance(&self, n: Vec3) -> Vec3 {
        sh_basis(n.normalize_or(Vec3::Y))
            .iter()
            .zip(&self.coefficients)
            .map(|(y, c)| *c * *y)
            .sum::<Vec3>()
            .max(Vec3::ZERO)
    }

    /// The coefficients scaled by `factor`.
    pub fn scaled(&self, factor: f32) -> Self {
        Self {
            coefficients: self.coefficients.map(|c| c * factor),
        }
    }
}

/// Accumulates a projection onto the basis, weighted by solid angle.
#[derive(Default)]
struct Projection {
    sums: [Vec3; 9],
    weight: f32,
}

impl Projection {
    fn add(&mut self, d: Vec3, radiance: Vec3, weight: f32) {
        if !radiance.is_finite() {
            return;
        }
        for (sum, y) in self.sums.iter_mut().zip(sh_basis(d)) {
            *sum += radiance * (y * weight);
        }
        self.weight += weight;
    }

    fn finish(self) -> ShIrradiance {
        if self.weight <= 0.0 {
            return ShIrradiance::default();
        }
        // The weights sum to the sphere's 4π steradians; normalising by
        // their sum removes the grid's quadrature error from the constant
        // term.
        let solid_angle = 4.0 * PI / self.weight;
        // Cosine-lobe convolution per band (π, 2π/3, π/4), divided by π.
        let band = [
            1.0,
            2.0 / 3.0,
            2.0 / 3.0,
            2.0 / 3.0,
            0.25,
            0.25,
            0.25,
            0.25,
            0.25,
        ];
        let mut coefficients = [Vec3::ZERO; 9];
        for ((c, sum), a) in coefficients.iter_mut().zip(self.sums).zip(band) {
            *c = sum * (solid_angle * a);
        }
        ShIrradiance { coefficients }
    }
}

/// The `i`-th of `n` points of the Hammersley set in the unit square.
fn hammersley(i: u32, n: u32) -> (f32, f32) {
    (
        i as f32 / n as f32,
        i.reverse_bits() as f32 * 2.328_306_4e-10,
    )
}

/// The scale and bias `(A, B)` of the split-sum environment BRDF (Brian
/// Karis, "Real Shading in Unreal Engine 4", 2013): the specular light of
/// an environment of uniform radiance `L` reflected by a GGX surface with
/// Schlick Fresnel `F0` is `L × (F0 × A + B)`. Integrated by importance
/// sampling the GGX distribution with `samples` points, with the
/// height-correlated Smith visibility term of the built-in PBR shader.
/// `roughness` is perceptual (squared for GGX).
pub fn split_sum_brdf(n_dot_v: f32, roughness: f32, samples: u32) -> (f32, f32) {
    let n_dot_v = n_dot_v.clamp(1e-4, 1.0);
    let a = (roughness * roughness).clamp(1e-4, 1.0);
    let a2 = a * a;
    let v = Vec3::new((1.0 - n_dot_v * n_dot_v).sqrt(), 0.0, n_dot_v);
    let (mut scale, mut bias) = (0.0, 0.0);
    let samples = samples.max(1);
    for i in 0..samples {
        let (e1, e2) = hammersley(i, samples);
        let phi = TAU * e1;
        let cos_t = ((1.0 - e2) / (1.0 + (a2 - 1.0) * e2)).sqrt();
        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
        let h = Vec3::new(sin_t * phi.cos(), sin_t * phi.sin(), cos_t);
        let v_dot_h = v.dot(h);
        let l = 2.0 * v_dot_h * h - v;
        let (n_dot_l, n_dot_h) = (l.z, h.z);
        if n_dot_l <= 0.0 || v_dot_h <= 0.0 {
            continue;
        }
        let gv = n_dot_l * (n_dot_v * n_dot_v * (1.0 - a2) + a2).sqrt();
        let gl = n_dot_v * (n_dot_l * n_dot_l * (1.0 - a2) + a2).sqrt();
        let visibility = 0.5 / (gv + gl).max(1e-5);
        // BRDF × cos / pdf with pdf = D × NdotH / (4 VdotH).
        let g = visibility * 4.0 * n_dot_l * v_dot_h / n_dot_h;
        let fc = (1.0 - v_dot_h).powi(5);
        scale += (1.0 - fc) * g;
        bias += fc * g;
    }
    (scale / samples as f32, bias / samples as f32)
}

/// A `size × size` table of [`split_sum_brdf`]: texel `(i, j)` holds the
/// value at `n_dot_v = (i + 0.5) / size` and `roughness = (j + 0.5) / size`,
/// rows by roughness, row 0 smoothest.
pub fn split_sum_table(size: u32, samples: u32) -> Vec<(f32, f32)> {
    let mut table = Vec::with_capacity((size * size) as usize);
    for j in 0..size {
        let roughness = (j as f32 + 0.5) / size as f32;
        for i in 0..size {
            table.push(split_sum_brdf(
                (i as f32 + 0.5) / size as f32,
                roughness,
                samples,
            ));
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equirect_mapping_round_trips_and_follows_the_convention() {
        let close = |a: Vec3, b: Vec3| (a - b).length() < 1e-5;
        assert!(close(equirect_direction(0.5, 0.5), Vec3::NEG_Z));
        assert!(close(equirect_direction(0.75, 0.5), Vec3::X));
        assert!(close(equirect_direction(0.25, 0.5), Vec3::NEG_X));
        assert!(close(equirect_direction(0.0, 0.5), Vec3::Z));
        assert!(close(equirect_direction(0.3, 0.0), Vec3::Y));
        assert!(close(equirect_direction(0.3, 1.0), Vec3::NEG_Y));
        for (u, v) in [(0.1, 0.2), (0.5, 0.5), (0.9, 0.7), (0.62, 0.05)] {
            let (u2, v2) = equirect_uv(equirect_direction(u, v));
            assert!((u - u2).abs() < 1e-5 && (v - v2).abs() < 1e-5, "{u},{v}");
        }
        assert_eq!(equirect_uv(Vec3::new(0.0, 0.0, -3.0)), (0.5, 0.5));
    }

    #[test]
    fn gradient_blends_by_elevation() {
        let sky = SkyGradient {
            zenith: Color::rgb(0.0, 0.0, 4.0),
            horizon: Color::rgb(1.0, 1.0, 1.0),
            ground: Color::rgb(0.2, 0.0, 0.0),
        };
        let close = |a: Vec3, b: Vec3| (a - b).length() < 1e-5;
        assert!(close(sky.radiance(Vec3::Y), Vec3::new(0.0, 0.0, 4.0)));
        assert!(close(sky.radiance(Vec3::X * 5.0), Vec3::ONE));
        assert!(close(sky.radiance(Vec3::NEG_Y), Vec3::new(0.2, 0.0, 0.0)));
        // 30° up is a third of the way.
        let up30 = sky.radiance(Vec3::new(30f32.to_radians().cos(), 0.5, 0.0));
        assert!(
            (up30 - Vec3::new(2.0 / 3.0, 2.0 / 3.0, 2.0)).length() < 1e-5,
            "{up30}"
        );
        assert!(sky.is_valid());
        assert!(!SkyGradient::uniform(Color::rgb(-1.0, 0.0, 0.0)).is_valid());
    }

    #[test]
    fn uniform_light_reflects_its_radiance_everywhere() {
        // Exact up to the grid's quadrature error in the higher bands.
        let sh = ShIrradiance::from_fn(64, 32, |_| Vec3::new(1.0, 0.5, 2.0));
        for n in [Vec3::Y, Vec3::NEG_Y, Vec3::X, Vec3::new(0.3, -0.5, 0.8)] {
            let e = sh.irradiance(n);
            assert!(
                (e / Vec3::new(1.0, 0.5, 2.0) - 1.0).abs().max_element() < 2e-3,
                "{n}: {e}"
            );
        }
        let image = ImageData::from_rgba_f32(64, 32, &[[0.25, 0.25, 0.25, 1.0]; 2048]).unwrap();
        let e = ShIrradiance::from_equirect(&image).irradiance(Vec3::X);
        assert!((e - Vec3::splat(0.25)).length() < 1e-3, "{e}");
    }

    #[test]
    fn hemisphere_light_matches_the_analytic_irradiance() {
        // Radiance 1 from the upper hemisphere: E/π is 1 facing up, 0 facing
        // down and (1 + sin θ) / 2 at elevation θ of the normal. Order-2
        // harmonics stay within about 0.06 of it.
        let sh = ShIrradiance::from_fn(256, 128, |d| Vec3::splat(f32::from(u8::from(d.y > 0.0))));
        for elevation in [-90.0f32, -45.0, 0.0, 30.0, 90.0] {
            let t = elevation.to_radians();
            let n = Vec3::new(t.cos(), t.sin(), 0.0);
            let expected = (1.0 + t.sin()) * 0.5;
            let e = sh.irradiance(n).x;
            assert!(
                (e - expected).abs() < 0.07,
                "{elevation}°: {e} vs {expected}"
            );
        }
        // The same light from an image agrees with the function.
        let (w, h) = (64, 32);
        let texels: Vec<[f32; 4]> = (0..w * h)
            .map(|k| {
                if k / w < h / 2 {
                    [1.0, 1.0, 1.0, 1.0]
                } else {
                    [0.0, 0.0, 0.0, 1.0]
                }
            })
            .collect();
        let image = ImageData::from_rgba_f32(w, h, &texels).unwrap();
        let from_image = ShIrradiance::from_equirect(&image);
        for n in [Vec3::Y, Vec3::X, Vec3::NEG_Y] {
            let (a, b) = (from_image.irradiance(n).x, sh.irradiance(n).x);
            assert!((a - b).abs() < 0.03, "{n}: {a} vs {b}");
        }
    }

    #[test]
    fn a_bright_spot_lights_the_side_facing_it() {
        // A small bright patch towards +X (as the sun would be): the side
        // facing it receives far more than the opposite side, and the total
        // matches the patch's power.
        let sh = ShIrradiance::from_fn(512, 256, |d| {
            if d.dot(Vec3::X) > 0.99 {
                Vec3::splat(100.0)
            } else {
                Vec3::ZERO
            }
        });
        let towards = sh.irradiance(Vec3::X).x;
        let away = sh.irradiance(Vec3::NEG_X).x;
        // Solid angle of the patch: 2π(1 - 0.99); E/π facing it ≈ 100 × Ω / π.
        let expected = 100.0 * TAU * 0.01 / PI;
        assert!(
            (towards - expected).abs() < expected * 0.15,
            "{towards} vs {expected}"
        );
        assert!(away < towards * 0.1, "{away}");
    }

    #[test]
    fn split_sum_has_the_known_limits() {
        // Smooth, head-on: the whole reflection is F0.
        let (a, b) = split_sum_brdf(1.0, 0.0, 64);
        assert!((a - 1.0).abs() < 1e-3 && b.abs() < 1e-3, "{a} {b}");
        // Values stay in 0..1 and darken with roughness at normal incidence.
        let mut previous = f32::MAX;
        for r in [0.1, 0.3, 0.5, 0.7, 1.0] {
            let (a, b) = split_sum_brdf(1.0, r, 512);
            assert!((0.0..=1.0).contains(&a) && (0.0..=1.0).contains(&b));
            assert!(a + b <= previous + 1e-3, "{r}: {}", a + b);
            previous = a + b;
        }
        // Grazing angles move energy from the scale to the bias (Fresnel).
        let (a_grazing, b_grazing) = split_sum_brdf(0.05, 0.3, 512);
        let (a_head_on, b_head_on) = split_sum_brdf(1.0, 0.3, 512);
        assert!(b_grazing > b_head_on && a_grazing < a_head_on);
        // Agrees with a brute-force integral of the same BRDF over a grid of
        // light directions: A + B = ∫ D V cos (F0 = 1), B = ∫ D V Fc cos.
        let brute = |n_dot_v: f32, r: f32| {
            let a2 = (r * r).powi(2);
            let v = Vec3::new((1.0 - n_dot_v * n_dot_v).sqrt(), 0.0, n_dot_v);
            let (steps_t, steps_p) = (800, 800);
            let (mut total, mut bias) = (0.0f64, 0.0f64);
            for it in 0..steps_t {
                let t = (it as f32 + 0.5) / steps_t as f32 * FRAC_PI_2;
                for ip in 0..steps_p {
                    let p = (ip as f32 + 0.5) / steps_p as f32 * TAU;
                    let l = Vec3::new(t.sin() * p.cos(), t.sin() * p.sin(), t.cos());
                    let h = (l + v).normalize();
                    let (n_dot_l, n_dot_h, v_dot_h) = (l.z, h.z, v.dot(h));
                    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
                    let dist = a2 / (PI * d * d);
                    let gv = n_dot_l * (n_dot_v * n_dot_v * (1.0 - a2) + a2).sqrt();
                    let gl = n_dot_v * (n_dot_l * n_dot_l * (1.0 - a2) + a2).sqrt();
                    let vis = 0.5 / (gv + gl).max(1e-5);
                    let d_omega = t.sin() * (FRAC_PI_2 / steps_t as f32) * (TAU / steps_p as f32);
                    let f = f64::from(dist * vis * n_dot_l * d_omega);
                    total += f;
                    bias += f * f64::from((1.0 - v_dot_h).powi(5));
                }
            }
            ((total - bias) as f32, bias as f32)
        };
        for (n_dot_v, r) in [(0.9, 0.5), (0.5, 0.7), (0.3, 1.0)] {
            let (a, b) = split_sum_brdf(n_dot_v, r, 2048);
            let (ba, bb) = brute(n_dot_v, r);
            assert!(
                (a - ba).abs() < 0.01 && (b - bb).abs() < 0.01,
                "{n_dot_v} {r}: {a} {b} vs {ba} {bb}"
            );
        }
        let table = split_sum_table(4, 16);
        assert_eq!(table.len(), 16);
        assert_eq!(table[5], split_sum_brdf(0.375, 0.375, 16));
    }
}
