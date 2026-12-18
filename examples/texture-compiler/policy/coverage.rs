use super::{
    reserve,
    samples::{quantize, Pixel},
    AlphaMode, Audit, Outcome, Request, TextureRole,
};

pub(super) struct Coverage {
    pub(super) cutoff: f32,
    pub(super) factor: f32,
    pub(super) lane: usize,
    hits: usize,
    count: usize,
}

impl Coverage {
    pub(super) fn new(req: Request<'_>, source: &[Pixel]) -> Option<Self> {
        let AlphaMode::Mask(cutoff) = req.alpha else {
            return None;
        };
        let lane = usize::from(req.role != TextureRole::AlphaMask) * 3;
        let mut result = Self {
            cutoff,
            factor: req.alpha_factor,
            lane,
            hits: 0,
            count: source.len(),
        };
        result.hits = source.iter().filter(|p| result.covered(p[lane])).count();
        Some(result)
    }

    pub(super) fn target(&self) -> f64 {
        self.hits as f64 / self.count as f64
    }

    pub(super) fn covered(&self, value: f32) -> bool {
        value * self.factor >= self.cutoff
    }

    pub(super) fn scaled(&self, pixel: Pixel, scale: f32) -> Pixel {
        let mut pixel = pixel;
        pixel[self.lane] = (pixel[self.lane] * scale).min(1.0);
        pixel
    }

    fn quantized_hits(&self, source: &[Pixel], scale: f32) -> usize {
        source
            .iter()
            .filter(|p| self.covers_at(p[self.lane], scale))
            .count()
    }

    fn covers_at(&self, alpha: f32, scale: f32) -> bool {
        self.covered(f32::from(quantize(alpha * scale)) / 255.0)
    }

    fn distance(&self, hits: usize, count: usize) -> u128 {
        ((hits as u128) * self.count as u128).abs_diff((self.hits as u128) * count as u128)
    }

    pub(super) fn adjust(
        &self,
        source: &[Pixel],
        keep_original: bool,
        level: u32,
        audit: &mut dyn Audit,
    ) -> Outcome<f32> {
        let count = source.len();
        let unscaled_hits = self.quantized_hits(source, 1.0);
        let mut best = (self.distance(unscaled_hits, count), 1.0f32, unscaled_hits);
        if !keep_original && best.0 != 0 && self.covered(1.0) && !self.covered(0.0) {
            // The alpha at the desired rank identifies the single coverage
            // transition that straddles the target, including tied texels.
            let want = ((self.hits as u128) * count as u128)
                .div_ceil(self.count as u128)
                .max(1) as usize;
            let mut ranked = reserve(count, "alpha coverage ranking")?;
            ranked.extend(source.iter().map(|p| p[self.lane]));
            let (_, &mut pivot, _) = ranked.select_nth_unstable_by(want - 1, |a, b| b.total_cmp(a));
            let (minimum, maximum) = (0.0f32, f32::MAX);
            // Also consider the plateaus at the ends (e.g. a zero alpha
            // silhouette or a target fraction of zero).
            let crossing = if self.covers_at(pivot, maximum) {
                self.first_scale(pivot)
            } else {
                maximum
            };
            for scale in [
                minimum,
                maximum,
                crossing,
                f32::from_bits(crossing.to_bits().saturating_sub(1)),
            ] {
                let hits = self.quantized_hits(source, scale);
                let error = self.distance(hits, count);
                if error <= best.0 {
                    let scale = self.closest_scale(source, scale, hits, unscaled_hits);
                    if error < best.0
                        || (f64::from(scale) - 1.0).abs() < (f64::from(best.1) - 1.0).abs()
                        || ((f64::from(scale) - 1.0).abs() == (f64::from(best.1) - 1.0).abs()
                            && scale < best.1)
                    {
                        best = (error, scale, hits);
                    }
                }
            }
        }
        audit.record(
            "coverage",
            &[
                ("level", &level.to_string()),
                ("source", &self.target().to_string()),
                (
                    "closest_quantized",
                    &(best.2 as f64 / count as f64).to_string(),
                ),
                ("scale", &best.1.to_string()),
                ("sample_count", &count.to_string()),
                ("vertex_alpha", "draw_test_required"),
            ],
        )?;
        Ok(best.1)
    }

    fn closest_scale(
        &self,
        source: &[Pixel],
        attained_scale: f32,
        attained: usize,
        unscaled: usize,
    ) -> f32 {
        if attained == unscaled {
            return 1.0;
        }
        let values = source.iter().map(|p| p[self.lane]);
        if attained > unscaled {
            let pivot = values
                .filter(|&a| self.covers_at(a, attained_scale))
                .fold(f32::INFINITY, f32::min);
            self.first_scale(pivot)
        } else {
            let pivot = values
                .filter(|&a| !self.covers_at(a, attained_scale))
                .fold(0.0f32, f32::max);
            f32::from_bits(self.first_scale(pivot).to_bits() - 1)
        }
    }

    fn first_scale(&self, alpha: f32) -> f32 {
        let mut low = 0;
        let mut high = f32::MAX.to_bits();
        while low + 1 < high {
            let middle = low + (high - low) / 2;
            if self.covers_at(alpha, f32::from_bits(middle)) {
                high = middle;
            } else {
                low = middle;
            }
        }
        f32::from_bits(high)
    }
}
