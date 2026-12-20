use engine_render::streaming::manifest::WrapMode;

use super::{
    AlphaMode, Audit, Fault, Options, Outcome, Request, TextureRole as R,
    coverage::Coverage,
    fail, reserve,
    samples::{self, Extent, Pixel, Source},
};

#[derive(Clone, Copy)]
pub(super) enum Stage {
    Resize,
    Storage,
}

pub(super) struct Check<'a> {
    pub(super) level: u32,
    pub(super) stage: Stage,
    failure: Option<String>,
    audit: &'a mut dyn Audit,
}

impl<'a> Check<'a> {
    pub(super) fn new(level: u32, stage: Stage, audit: &'a mut dyn Audit) -> Self {
        Self {
            level,
            stage,
            failure: None,
            audit,
        }
    }

    pub(super) fn finish(self) -> Outcome<()> {
        match self.failure {
            Some(detail) => Err(fail(Fault::Quality, detail)),
            None => Ok(()),
        }
    }

    pub(super) fn max(&mut self, name: &str, value: f64, limit: f64, count: usize) -> Outcome<()> {
        self.metric(name, value, Some(limit), value <= limit, count)
    }

    pub(super) fn informational(&mut self, name: &str, value: f64, count: usize) -> Outcome<()> {
        self.metric(name, value, None, true, count)
    }

    fn metric(
        &mut self,
        name: &str,
        value: f64,
        limit: Option<f64>,
        pass: bool,
        count: usize,
    ) -> Outcome<()> {
        let stage = match self.stage {
            Stage::Resize => "resize",
            Stage::Storage => "storage",
        };
        let limit_text = limit.map_or_else(|| "not_applicable".into(), |n| n.to_string());
        let pass_text = limit.map_or("not_applicable", |_| if pass { "true" } else { "false" });
        self.audit.record(
            "metric",
            &[
                ("level", &self.level.to_string()),
                ("stage", stage),
                ("name", name),
                ("measured", &value.to_string()),
                ("limit", &limit_text),
                ("pass", pass_text),
                ("sample_count", &count.to_string()),
            ],
        )?;
        if !pass && self.failure.is_none() {
            self.failure = Some(format!(
                "level {} {stage} {name} measured {value}, limit {limit_text}",
                self.level
            ));
        }
        Ok(())
    }

    pub(super) fn coverage(
        &mut self,
        coverage: &Coverage,
        count: usize,
        actual: impl Fn(usize) -> Pixel,
        raw_discrete: bool,
    ) -> Outcome<()> {
        let hits = (0..count)
            .filter(|&i| coverage.covered(actual(i)[coverage.lane]))
            .count();
        let actual = hits as f64 / count as f64;
        let error = (actual - coverage.target()).abs();
        let limit = 0.02f64.max(1.0 / count as f64);
        self.informational("effective_alpha_coverage", actual, count)?;
        if raw_discrete && error > limit + f64::EPSILON {
            self.audit.record(
                "coverage_unreachable",
                &[
                    ("level", &self.level.to_string()),
                    ("closest_attainable", &actual.to_string()),
                    ("target", &coverage.target().to_string()),
                    ("measured_error", &error.to_string()),
                    ("limit", &limit.to_string()),
                    ("pass", "false"),
                    ("sample_count", &count.to_string()),
                ],
            )?;
            // This raw mip is the closest attainable authored coverage.
            // Keep the failed gate visible without rejecting a usable raw chain.
            self.informational("alpha_coverage_unattainable_error", error, count)
        } else {
            self.max("alpha_coverage_error", error, limit + f64::EPSILON, count)
        }
    }
}

pub(super) struct Comparison<'a> {
    pub(super) req: Request<'a>,
    pub(super) source: &'a Source,
    pub(super) opt: &'a Options,
    pub(super) size: Extent,
    pub(super) count: usize,
}

impl Comparison<'_> {
    pub(super) fn check(
        &self,
        pairs: impl Fn(usize) -> (Pixel, Pixel),
        check: &mut Check<'_>,
    ) -> Outcome<()> {
        let length = self.count;
        match self.req.role {
            R::BaseColor | R::Emissive => {
                let weighted = |p: Pixel| {
                    let a = if self.source.has_alpha {
                        f64::from(p[3])
                    } else {
                        1.0
                    };
                    p.map(|x| f64::from(x) * a)
                };
                let mut sum = 0.0;
                let mut edge_error: f64 = 0.0;
                for i in 0..length {
                    let (a, b) = pairs(i);
                    let (wa, wb) = (weighted(a), weighted(b));
                    for channel in 0..3 {
                        let error = (wa[channel] - wb[channel]).abs();
                        sum += error * error;
                        if a[3] < 1.0 || b[3] < 1.0 {
                            edge_error = edge_error.max(error);
                        }
                    }
                }
                let mse = sum / (length as f64 * 3.0);
                check.max("linear_rgb_mse", mse, 10.0f64.powf(-3.5), length)?;
                check.informational("linear_rgb_psnr_db", -10.0 * mse.log10(), length)?;
                if self.source.has_alpha {
                    check.informational("transparent_edge_linear_max", edge_error, length)?;
                }
                if self.source.has_alpha && self.req.alpha == AlphaMode::Blend {
                    let error = percentile(length, |i| {
                        let (a, b) = pairs(i);
                        (a[3] - b[3]).abs()
                    })?;
                    check.max("blend_alpha_p95", f64::from(error), 0.03, length)?;
                }
                self.gradient(&pairs, &[0, 1, 2], 1.0, check)
            }
            R::Normal => {
                let error = percentile(length, |i| {
                    let (a, b) = pairs(i);
                    angle(a, b, self.req.normal_scale) as f32
                })?;
                check.max("normal_angle_p95_degrees", f64::from(error), 5.0, length)?;
                self.gradient(&pairs, &[0, 1, 2], 1.0, check)
            }
            R::Height | R::Displacement => {
                let scale = f64::from(self.opt.height_scale);
                let (mut min_a, mut min_b, mut max_a, mut max_b, mut max_error) = (
                    f32::INFINITY,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                    0.0f64,
                );
                for i in 0..length {
                    let (a, b) = pairs(i);
                    min_a = min_a.min(a[0]);
                    min_b = min_b.min(b[0]);
                    max_a = max_a.max(a[0]);
                    max_b = max_b.max(b[0]);
                    max_error = max_error.max((f64::from(a[0]) - f64::from(b[0])).abs() * scale);
                }
                if self.opt.height_error == 0.0 && check.level > 0 {
                    // Exact provenance applies to level zero. Lower mips are
                    // correctly rounded to the variant's raw scalar format.
                    check.informational("height_world_max_rounded_mip", max_error, length)?;
                } else {
                    check.max(
                        "height_world_max",
                        max_error,
                        f64::from(self.opt.height_error),
                        length,
                    )?;
                }
                check.informational(
                    "height_world_min_error",
                    (f64::from(min_a) - f64::from(min_b)).abs() * scale,
                    length,
                )?;
                check.informational(
                    "height_world_peak_error",
                    (f64::from(max_a) - f64::from(max_b)).abs() * scale,
                    length,
                )?;
                self.gradient(&pairs, &[0], scale, check)
            }
            R::EnvironmentHdr => self.hdr(pairs, check),
            R::MetallicRoughness
            | R::Orm
            | R::Occlusion
            | R::AlphaMask
            | R::Roughness
            | R::Metallic => {
                let lanes: &[usize] = match self.req.role {
                    R::MetallicRoughness => &[1, 2],
                    R::Orm => &[0, 1, 2],
                    _ => &[0],
                };
                let names = ["data_r_p95", "data_g_p95", "data_b_p95"];
                for &channel in lanes {
                    let error = percentile(length, |i| {
                        let (a, b) = pairs(i);
                        (a[channel] - b[channel]).abs()
                    })?;
                    check.max(names[channel], f64::from(error), 0.03, length)?;
                }
                self.gradient(&pairs, lanes, 1.0, check)
            }
            _ => Err(fail(Fault::Unsupported, "unknown texture role")),
        }
    }

    fn gradient(
        &self,
        pairs: &impl Fn(usize) -> (Pixel, Pixel),
        lanes: &[usize],
        scale: f64,
        check: &mut Check<'_>,
    ) -> Outcome<()> {
        let width = self.size[0] as usize;
        let mut squared = 0.0;
        let mut peak = 0.0f64;
        let mut seam_peak = 0.0f64;
        let mut samples = 0;
        let mut seam_samples = 0;
        let height = self.size[1] as usize;
        for i in 0..self.count {
            let (a, b) = pairs(i);
            let x = i % width;
            let y = i / width;
            let neighbors = [
                (x != 0).then(|| (i - 1, false)),
                (y != 0).then(|| (i - width, false)),
                (x == 0 && width > 1 && self.req.wrap[0] == WrapMode::Repeat)
                    .then(|| (i + width - 1, true)),
                (y == 0 && height > 1 && self.req.wrap[1] == WrapMode::Repeat)
                    .then(|| (i + width * (height - 1), true)),
            ];
            for (other, seam) in neighbors.into_iter().flatten() {
                let (prev_a, prev_b) = pairs(other);
                for &lane in lanes {
                    let delta_a = f64::from(a[lane]) - f64::from(prev_a[lane]);
                    let delta_b = f64::from(b[lane]) - f64::from(prev_b[lane]);
                    let error = (delta_a - delta_b).abs() * scale;
                    if seam {
                        seam_peak = seam_peak.max(error);
                        seam_samples += 1;
                    } else {
                        squared += error * error;
                        peak = peak.max(error);
                        samples += 1;
                    }
                }
            }
        }
        let rms = if samples == 0 {
            0.0
        } else {
            (squared / samples as f64).sqrt()
        };
        check.informational("gradient_rmse", rms, samples)?;
        check.informational("gradient_max_error", peak, samples)?;
        if seam_samples != 0 {
            check.informational("repeat_seam_gradient_max_error", seam_peak, seam_samples)?;
        }
        Ok(())
    }

    fn hdr(&self, pairs: impl Fn(usize) -> (Pixel, Pixel), check: &mut Check<'_>) -> Outcome<()> {
        let log_luma = |sample: Pixel| {
            let luma = [0.2126, 0.7152, 0.0722]
                .into_iter()
                .zip(sample)
                .map(|(weight, channel)| weight * f64::from(channel))
                .sum::<f64>();
            luma.signum() * luma.abs().ln_1p() / std::f64::consts::LN_2
        };
        let length = self.count;
        let mut low_a = [f32::INFINITY; 3];
        let mut high_a = [f32::NEG_INFINITY; 3];
        let mut low_b = low_a;
        let mut high_b = high_a;
        let error = percentile(length, |i| {
            let (a, b) = pairs(i);
            for c in 0..3 {
                low_a[c] = low_a[c].min(a[c]);
                high_a[c] = high_a[c].max(a[c]);
                low_b[c] = low_b[c].min(b[c]);
                high_b[c] = high_b[c].max(b[c]);
            }
            (log_luma(a) - log_luma(b)).abs() as f32
        })?;
        check.max(
            "hdr_signed_log_luminance_p95_stops",
            f64::from(error),
            0.10,
            length,
        )?;
        for c in 0..3 {
            check.informational(
                ["hdr_r_source_min", "hdr_g_source_min", "hdr_b_source_min"][c],
                f64::from(low_a[c]),
                length,
            )?;
            check.informational(
                ["hdr_r_actual_min", "hdr_g_actual_min", "hdr_b_actual_min"][c],
                f64::from(low_b[c]),
                length,
            )?;
            check.informational(
                [
                    "hdr_r_source_peak",
                    "hdr_g_source_peak",
                    "hdr_b_source_peak",
                ][c],
                f64::from(high_a[c]),
                length,
            )?;
            check.informational(
                [
                    "hdr_r_actual_peak",
                    "hdr_g_actual_peak",
                    "hdr_b_actual_peak",
                ][c],
                f64::from(high_b[c]),
                length,
            )?;
        }
        let signed_mismatch = (0..3).any(|c| (low_a[c] < 0.0) != (low_b[c] < 0.0));
        let bright_lost = (0..3).any(|c| high_a[c] > 1.0 && high_b[c] <= 1.0);
        check.max(
            "hdr_signed_range_lost",
            if signed_mismatch { 1.0 } else { 0.0 },
            0.0,
            length,
        )?;
        check.max(
            "hdr_peaks_above_one_lost",
            if bright_lost { 1.0 } else { 0.0 },
            0.0,
            length,
        )?;
        if check.level == 0 {
            let reference = samples::sh(self.size, (0..length).map(|i| pairs(i).0));
            let actual = samples::sh(self.size, (0..length).map(|i| pairs(i).1));
            let mut squared = 0.0;
            let mut energy = 0.0;
            for (a, b) in reference
                .into_iter()
                .flatten()
                .zip(actual.into_iter().flatten())
            {
                let (a, b) = (f64::from(a), f64::from(b));
                squared += (a - b).powi(2);
                energy += a * a;
            }
            // Relative vector energy, with an absolute floor for black or
            // cancelling signed radiance. Nonfinite coefficients fail.
            check.max(
                "hdr_sh_relative_energy_error",
                squared.sqrt() / energy.sqrt().max(1e-6),
                0.02,
                length,
            )?;
        }
        self.gradient(&pairs, &[0, 1, 2], 1.0, check)
    }
}

fn percentile(length: usize, f: impl FnMut(usize) -> f32) -> Outcome<f32> {
    let mut values = reserve(length, "p95 working samples")?;
    values.extend((0..length).map(f));
    let index = (length - length / 20) - 1;
    let (_, value, _) = values.select_nth_unstable_by(index, f32::total_cmp);
    Ok(*value)
}

fn angle(a: Pixel, b: Pixel, scale: f32) -> f64 {
    let scaled = |p: Pixel| {
        let scale = f64::from(scale);
        let vector = [
            f64::from(p[0]) * scale,
            f64::from(p[1]) * scale,
            f64::from(p[2]),
        ];
        let len = vector.iter().map(|x| x * x).sum::<f64>().sqrt();
        if len == 0.0 {
            [0.0, 0.0, 1.0]
        } else {
            vector.map(|x| x / len)
        }
    };
    let (a, b) = (scaled(a), scaled(b));
    let dot = a
        .into_iter()
        .zip(b)
        .map(|(a, b)| a * b)
        .sum::<f64>()
        .clamp(-1.0, 1.0);
    dot.acos().to_degrees()
}
