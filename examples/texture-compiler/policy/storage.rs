use engine_core::half::{f16_bits_to_f32, f32_to_f16_bits};
use engine_render::streaming::codec::{Decode, TextureFormat as F};

use super::{
    Audit, Encoder, Fault, Input, Level, Options, Outcome, PixelKind, Pixels, Quality, Request,
    TextureRole as R,
    coverage::Coverage,
    fail,
    layout::{self, Encoding, Footprint, Shape},
    metrics::{Check, Comparison, Stage},
    reserve,
    samples::{self, Extent, Pixel, Source},
};
use std::borrow::Cow;

pub(super) struct Trial<'a> {
    pub(super) req: Request<'a>,
    pub(super) source: &'a Source,
    pub(super) options: &'a Options,
    pub(super) coverage: Option<&'a Coverage>,
    pub(super) shape: Shape,
    pub(super) encoding: Encoding,
    pub(super) footprint: Footprint,
    pub(super) quality: Quality,
    pub(super) work_bytes: u64,
    pub(super) output_bytes: u64,
}

impl Trial<'_> {
    pub(super) fn fit(&self) -> Outcome<()> {
        let source = self.source_bytes();
        let base = pixel_bytes(self.shape.base, 16);
        let reference_pixels = if self.encoding.format.is_compressed() {
            16
        } else {
            0
        };
        let working = source.and_then(|source| {
            // Charges the optional filtered base/current, next, encoder or
            // coverage/metric buffers, previously accumulated blocks and the
            // final canonical write's simultaneous allocations.
            let base = base?;
            let next = pixel_bytes(layout::mip(self.shape.base, 1), 16)?;
            let copy = if self.shape.base == self.source.size {
                0
            } else {
                base
            };
            let mut work = source
                .checked_add(copy)?
                .checked_add(next)?
                .checked_add(self.footprint.blocks)?;
            if !self.encoding.format.is_compressed() && samples::height_role(self.req.role) {
                work = work
                    .checked_add(pixel_bytes(self.source.size, 8)?)?
                    .checked_add(pixel_bytes(self.shape.base, 8)?)?
                    .checked_add(pixel_bytes(layout::mip(self.shape.base, 1), 8)?)?;
            }
            let scratch = pixel_bytes(self.shape.base, 4 + reference_pixels)?;
            let build = work.checked_add(scratch)?;
            let resize = source
                .checked_add(copy)?
                .checked_add(pixel_bytes(self.source.size, 4)?)?;
            let write = source
                .checked_add(self.footprint.blocks)?
                .checked_add(self.footprint.blob)?;
            Some(build.max(resize).max(write))
        });
        if working.is_none_or(|bytes| bytes > self.work_bytes) {
            return Err(fail(
                Fault::Limit,
                "mip, metric and writer scratch exceeds transient budget",
            ));
        }
        Ok(())
    }

    pub(super) fn preflight_encoder(&self, encoder: &dyn Encoder) -> Outcome<()> {
        let format = self.encoding.format;
        let input = self.pixel_kind();
        let mut blocks = 0u64;
        for level in 0..layout::mip_count(self.shape.base) {
            let size = layout::mip(self.shape.base, level);
            let scratch = || {
                fail(
                    Fault::Limit,
                    format!("level {level}: encoder scratch allowance"),
                )
            };
            let current = if level == 0 && size == self.source.size {
                0
            } else {
                pixel_bytes(size, 16).ok_or_else(scratch)?
            };
            let staging = match input {
                PixelKind::Rgba8 => pixel_bytes(size, 4).ok_or_else(scratch)?,
                PixelKind::Float => 0,
            };
            let live = self.live_work(current, blocks).ok_or_else(scratch)?;
            let available = self.encoder_allowance(live, staging).ok_or_else(scratch)?;
            let required = encoder
                .required_work(format, size, input, self.options.ktx)
                .map_err(|error| fail(error.kind, format!("level {level}: {}", error.detail)))?;
            if required > available {
                return Err(fail(
                    Fault::Limit,
                    format!(
                        "level {level}: encoder requires {required} work bytes, {available} available"
                    ),
                ));
            }
            blocks = format
                .block_layout(size[0], size[1])
                .and_then(|layout| blocks.checked_add(layout.bytes))
                .ok_or_else(scratch)?;
        }
        Ok(())
    }

    pub(super) fn build(
        &self,
        encode: Option<&mut dyn Encoder>,
        audit: &mut dyn Audit,
    ) -> Outcome<Vec<Vec<u8>>> {
        self.fit()?;
        let mut encode = encode;
        let mut levels = reserve(layout::mip_count(self.shape.base) as usize, "mip payloads")?;
        let premult = samples::premultiply(self.req, self.source);
        let mut size = self.shape.base;
        let mut pixels = if size == self.source.size {
            Cow::Borrowed(self.source.pixels.as_slice())
        } else {
            Cow::Owned(samples::area(
                &self.source.pixels,
                self.source.size,
                size,
                self.req.role,
                premult,
            )?)
        };
        let mut resize = Check::new(0, Stage::Resize, audit);
        let comparison = Comparison {
            req: self.req,
            source: self.source,
            opt: self.options,
            size: self.source.size,
            count: self.source.pixels.len(),
        };
        comparison.check(
            |i| {
                (
                    self.source.pixels[i],
                    samples::reconstruct(&pixels, size, self.source.size, i, self.req.wrap),
                )
            },
            &mut resize,
        )?;
        resize.finish()?;

        let count = layout::mip_count(size);
        let mut bytes = 0u64;
        let mut height = if encode.is_none() && samples::height_role(self.req.role) {
            Some(HeightBase::new(self.req.input, self.source.size, size)?)
        } else {
            None
        };
        for level in 0..count {
            let keep = (level == 0 && size == self.source.size)
                || (self.req.role == R::BaseColor && !self.source.has_alpha);
            let alpha = match self.coverage {
                Some(mask) => mask.adjust(&pixels, keep, level, audit)?,
                None => 1.0,
            };
            let stage = |p| self.coverage.map_or(p, |mask| mask.scaled(p, alpha));
            let comparison = Comparison {
                req: self.req,
                source: self.source,
                opt: self.options,
                size,
                count: pixels.len(),
            };
            let expected = self
                .encoding
                .format
                .block_layout(size[0], size[1])
                .ok_or_else(|| fail(Fault::Limit, "mip block layout"))?
                .bytes;
            let payload = if let Some(encoder) = encode.as_deref_mut() {
                let current = match &pixels {
                    Cow::Owned(data) => (data.capacity() as u64)
                        .checked_mul(16)
                        .ok_or_else(|| fail(Fault::Limit, "current mip pixel capacity"))?,
                    Cow::Borrowed(_) => 0,
                };
                let live_work = self
                    .live_work(current, bytes)
                    .ok_or_else(|| fail(Fault::Limit, "mip coexistence bytes"))?;
                let hdr = self.pixel_kind() == PixelKind::Float;
                let mut rgba = Vec::new();
                let input = if hdr {
                    Pixels::Float(&pixels)
                } else {
                    rgba = reserve(
                        pixels
                            .len()
                            .checked_mul(4)
                            .ok_or_else(|| fail(Fault::Limit, "RGBA staging bytes"))?,
                        "RGBA8 staging",
                    )?;
                    for &pixel in pixels.iter() {
                        rgba.extend(self.stored_rgba(stage(pixel)));
                    }
                    Pixels::Rgba8(&rgba)
                };
                let rgba_bytes = u64::try_from(rgba.capacity()).unwrap_or(u64::MAX);
                let available = self
                    .encoder_allowance(live_work, rgba_bytes)
                    .ok_or_else(|| fail(Fault::Limit, "encoder scratch allowance"))?;
                audit.record(
                    "level",
                    &[
                        ("level", &level.to_string()),
                        ("vk", &self.encoding.format.vk_format().to_string()),
                        ("width", &size[0].to_string()),
                        ("height", &size[1].to_string()),
                    ],
                )?;
                let mut result = encoder
                    .encode(
                        Level {
                            size,
                            pixels: input,
                            format: self.encoding.format,
                            quality: self.quality,
                            wrap: self.req.wrap,
                            work_bytes: available,
                            ktx: self.options.ktx,
                        },
                        audit,
                    )
                    .map_err(|error| {
                        fail(error.kind, format!("level {level}: {}", error.detail))
                    })?;
                drop(rgba);
                if result.blocks.len() as u64 != expected || result.reference.len() != pixels.len()
                {
                    return Err(fail(
                        Fault::InvalidOutput,
                        format!("level {level}: encoder block or reference length mismatch"),
                    ));
                }
                let returned = (result.reference.capacity() as u64)
                    .checked_mul(16)
                    .and_then(|samples| samples.checked_add(result.blocks.capacity() as u64));
                if returned.is_none_or(|n| {
                    n > available
                        || n.checked_add(live_work)
                            .and_then(|n| n.checked_add(pixel_bytes(size, 4)?))
                            .is_none_or(|n| n > self.work_bytes)
                }) {
                    return Err(fail(
                        Fault::Limit,
                        format!("level {level}: decoded reference exceeds transient budget"),
                    ));
                }
                // Subsequent filtering and the KTX2 writer coexist with the
                // entire chain, whose preflight uses the exact block sizes.
                if result.blocks.capacity() as u64 != expected {
                    return Err(fail(
                        Fault::InvalidOutput,
                        format!("level {level}: encoder block capacity exceeds payload length"),
                    ));
                }
                for sample in &mut result.reference {
                    if sample
                        .iter()
                        .any(|x| !x.is_finite() || (!hdr && !(0.0..=1.0).contains(x)))
                    {
                        return Err(fail(
                            Fault::InvalidOutput,
                            format!("level {level}: invalid diagnostic pixel sample"),
                        ));
                    }
                    *sample = self.reconstruct_stored(*sample);
                }
                self.check_storage(
                    &comparison,
                    level,
                    |i| (stage(pixels[i]), result.reference[i]),
                    false,
                    audit,
                )?;
                result.blocks
            } else {
                let payload = self.raw_level(&pixels, height.as_ref(), stage, expected, level)?;
                self.check_storage(
                    &comparison,
                    level,
                    |i| (stage(pixels[i]), self.raw_pixel(&payload, i)),
                    level > 0,
                    audit,
                )?;
                payload
            };
            bytes = bytes
                .checked_add(payload.capacity() as u64)
                .ok_or_else(|| fail(Fault::Limit, "mip payload budget"))?;
            levels.push(payload);
            if level + 1 < count {
                let next = layout::mip(size, 1);
                if let Some(height) = &mut height {
                    height.downsample(size, next)?;
                    let mut buffer = reserve(height.values.len(), "height metric samples")?;
                    buffer.extend(
                        height
                            .values
                            .iter()
                            .map(|&value| [(value / height.divisor) as f32, 0.0, 0.0, 1.0]),
                    );
                    pixels = Cow::Owned(buffer);
                } else {
                    pixels =
                        Cow::Owned(samples::area(&pixels, size, next, self.req.role, premult)?);
                }
                size = next;
            }
        }
        Ok(levels)
    }

    fn source_bytes(&self) -> Option<u64> {
        (self.source.pixels.capacity() as u64).checked_mul(16)
    }

    fn live_work(&self, current: u64, blocks: u64) -> Option<u64> {
        self.source_bytes()?
            .checked_add(current)?
            .checked_add(blocks)
    }

    fn encoder_allowance(&self, live: u64, staging: u64) -> Option<u64> {
        self.work_bytes.checked_sub(live)?.checked_sub(staging)
    }

    fn pixel_kind(&self) -> PixelKind {
        if self.req.role == R::EnvironmentHdr {
            PixelKind::Float
        } else {
            PixelKind::Rgba8
        }
    }

    pub(super) fn admit_written_blob(&self, capacity: usize) -> Outcome<()> {
        let capacity = capacity as u64;
        let writer = self
            .live_work(0, self.footprint.blocks)
            .and_then(|n| n.checked_add(capacity));
        if capacity > self.output_bytes || writer.is_none_or(|n| n > self.work_bytes) {
            return Err(fail(
                Fault::Limit,
                "canonical KTX2 capacity exceeds output or work budget",
            ));
        }
        Ok(())
    }

    fn check_storage(
        &self,
        comparison: &Comparison<'_>,
        level: u32,
        pairs: impl Fn(usize) -> (Pixel, Pixel),
        raw_discrete: bool,
        audit: &mut dyn Audit,
    ) -> Outcome<()> {
        let mut check = Check::new(level, Stage::Storage, audit);
        comparison.check(&pairs, &mut check)?;
        if let Some(coverage) = self.coverage {
            check.coverage(coverage, comparison.count, |i| pairs(i).1, raw_discrete)?;
        }
        check.finish()
    }

    fn stored_rgba(&self, pixel: Pixel) -> [u8; 4] {
        let [r, g, b, a] = pixel;
        let rgb = if self.encoding.format.is_srgb() {
            [r, g, b].map(samples::oetf)
        } else if self.req.role == R::Normal {
            [r, g, b].map(|x| x * 0.5 + 0.5)
        } else {
            [r, g, b]
        };
        [rgb[0], rgb[1], rgb[2], a].map(samples::quantize)
    }

    fn reconstruct_stored(&self, [r, g, b, a]: Pixel) -> Pixel {
        match self.encoding.decode {
            Decode::NormalXyUnorm => {
                let (x, y) = (2.0 * r - 1.0, 2.0 * g - 1.0);
                let z = (1.0 - x * x - y * y).max(0.0).sqrt();
                let [x, y, z] = samples::normalize([x, y, z]);
                [x, y, z, 1.0]
            }
            Decode::NormalXyzUnorm => {
                let [x, y, z] = samples::normalize([r, g, b].map(|v| 2.0 * v - 1.0));
                [x, y, z, 1.0]
            }
            Decode::ScalarRed => [r, 0.0, 0.0, 1.0],
            _ if self.encoding.format.is_srgb() => [
                samples::eotf(r),
                samples::eotf(g),
                samples::eotf(b),
                if self.source.has_alpha { a } else { 1.0 },
            ],
            _ => [r, g, b, 1.0],
        }
    }

    fn raw_level(
        &self,
        pixels: &[Pixel],
        height: Option<&HeightBase>,
        stage: impl Fn(Pixel) -> Pixel,
        bytes: u64,
        level: u32,
    ) -> Outcome<Vec<u8>> {
        let mut output = reserve(
            usize::try_from(bytes).map_err(|_| fail(Fault::Limit, "raw level address space"))?,
            "raw mip payload",
        )?;
        let height_values = height.map(|plane| plane.values.as_slice());
        for (i, &pixel) in pixels.iter().enumerate() {
            if level == 0 && self.shape.base == self.source.size && height.is_some() {
                self.exact_base(i, &mut output)?;
                continue;
            }
            let sample = stage(pixel);
            let scalar = height_values.map_or_else(|| f64::from(sample[0]), |values| values[i]);
            match self.encoding.format {
                F::R8Unorm if height.is_none() => output.push(samples::quantize(sample[0])),
                F::R8Unorm => output.push(scalar.round() as u8),
                F::Rg8Unorm => output.extend((scalar.round() as u16).to_le_bytes()),
                F::Rgba8Unorm | F::Rgba8UnormSrgb => output.extend(self.stored_rgba(sample)),
                F::R16Float => output.extend(f32_to_f16_bits(scalar as f32).to_le_bytes()),
                F::R32Float => output.extend((scalar as f32).to_le_bytes()),
                F::Rgba16Float => {
                    for value in sample {
                        output.extend(f32_to_f16_bits(value).to_le_bytes());
                    }
                }
                F::Rgba32Float => {
                    for value in sample {
                        output.extend(value.to_le_bytes());
                    }
                }
                _ => return Err(fail(Fault::Unsupported, "unknown raw storage format")),
            }
        }
        if output.len() as u64 != bytes {
            return Err(fail(Fault::Verify, "raw mip byte count"));
        }
        if output.capacity() as u64 != bytes {
            return Err(fail(Fault::Limit, "raw mip capacity exceeds planned bytes"));
        }
        Ok(output)
    }

    fn exact_base(&self, i: usize, output: &mut Vec<u8>) -> Outcome<()> {
        match (self.req.input, self.encoding.format) {
            (Input::Ldr { decoded, .. }, F::R8Unorm | F::Rg8Unorm) => {
                let stride = decoded.pixels.len() / self.source.pixels.len();
                let offset = i * stride;
                if self.encoding.format == F::R8Unorm {
                    output.push(decoded.pixels[offset]);
                } else {
                    let value =
                        u16::from_ne_bytes([decoded.pixels[offset], decoded.pixels[offset + 1]]);
                    output.extend(value.to_le_bytes());
                }
            }
            (Input::Float(image), F::R16Float) => {
                output.extend(f32_to_f16_bits(image.pixels[i][0]).to_le_bytes());
            }
            (Input::Float(image), F::R32Float) => {
                output.extend(image.pixels[i][0].to_le_bytes());
            }
            _ => return Err(fail(Fault::Verify, "exact scalar output encoding")),
        }
        Ok(())
    }

    fn raw_pixel(&self, bytes: &[u8], i: usize) -> Pixel {
        let format = self.encoding.format;
        let word = format.block_bytes() as usize;
        let start = i * word;
        let sample = &bytes[start..start + word];
        let half = |channel: usize| {
            let at = 2 * channel;
            f16_bits_to_f32(u16::from_le_bytes([sample[at], sample[at + 1]]))
        };
        let single = |channel: usize| {
            let at = 4 * channel;
            f32::from_le_bytes([sample[at], sample[at + 1], sample[at + 2], sample[at + 3]])
        };
        let stored = match format {
            F::R8Unorm => [f32::from(sample[0]) / 255.0, 0.0, 0.0, 1.0],
            F::Rg8Unorm => [
                f32::from(u16::from_le_bytes([sample[0], sample[1]])) / 65535.0,
                0.0,
                0.0,
                1.0,
            ],
            F::Rgba8Unorm | F::Rgba8UnormSrgb => {
                std::array::from_fn(|i| f32::from(sample[i]) / 255.0)
            }
            F::R16Float => [half(0), 0.0, 0.0, 1.0],
            F::R32Float => [single(0), 0.0, 0.0, 1.0],
            F::Rgba16Float => std::array::from_fn(half),
            F::Rgba32Float => std::array::from_fn(single),
            // Output creation has already rejected any unsupported format.
            _ => unreachable!("unrecognized raw format after validating storage"),
        };
        self.reconstruct_stored(stored)
    }
}

fn pixel_bytes(size: Extent, bytes_per_pixel: u64) -> Option<u64> {
    u64::from(size[0])
        .checked_mul(u64::from(size[1]))?
        .checked_mul(bytes_per_pixel)
}

struct HeightBase {
    values: Vec<f64>,
    divisor: f64,
}

impl HeightBase {
    fn new(input: Input<'_>, size: Extent, base: Extent) -> Outcome<Self> {
        let len = super::count(size)?;
        let mut values = reserve(len, "high precision height samples")?;
        let divisor = match input {
            Input::Ldr { info, decoded, .. } => {
                let stride = decoded.pixels.len() / len;
                values.extend(decoded.pixels.chunks_exact(stride).map(|p| {
                    if info.bits_per_sample == 16 {
                        f64::from(u16::from_ne_bytes([p[0], p[1]]))
                    } else {
                        f64::from(p[0])
                    }
                }));
                if info.bits_per_sample == 16 {
                    65535.0
                } else {
                    255.0
                }
            }
            Input::Float(image) => {
                values.extend(image.pixels.iter().map(|sample| f64::from(sample[0])));
                1.0
            }
        };
        let mut field = Self { values, divisor };
        if base != size {
            field.downsample(size, base)?;
        }
        Ok(field)
    }

    fn downsample(&mut self, size: Extent, next: Extent) -> Outcome<()> {
        let mut values = reserve(super::count(next)?, "filtered high precision heights")?;
        let total = f64::from(size[0]) * f64::from(size[1]);
        for y in 0..next[1] {
            for x in 0..next[0] {
                let mut sum = 0.0;
                samples::area_weights(size, next, [x, y], |index, weight| {
                    sum += self.values[index] * weight;
                });
                values.push(sum / total);
            }
        }
        self.values = values;
        Ok(())
    }
}
