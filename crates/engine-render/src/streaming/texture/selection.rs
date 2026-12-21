use std::sync::Arc;

use super::Rejection;
use crate::streaming::codec::{NativeEncoding, Sampling, TextureCapabilities, TextureFormat};
use crate::streaming::ktx2::{self, PackedTexture};
use crate::streaming::manifest::{CookedTexture, GpuCaps, TextureVariant};
use crate::streaming::{Consumer, ResourceKey, SourceId};

/// Value-only device feature policy. The production constructor only receives negotiated caps.
pub(super) struct DeviceFormats {
    pub(super) wanted: wgpu::Features,
    pub(super) caps: GpuCaps,
    formats: [wgpu::TextureFormatFeatures; TextureFormat::ALL.len()],
}

impl DeviceFormats {
    pub(super) fn new(snapshot: TextureCapabilities) -> Self {
        Self {
            wanted: snapshot.wanted(),
            caps: snapshot.caps(),
            formats: std::array::from_fn(|index| {
                TextureFormat::ALL[index].wgpu_format().map_or(
                    wgpu::TextureFormatFeatures {
                        allowed_usages: wgpu::TextureUsages::empty(),
                        flags: wgpu::TextureFormatFeatureFlags::empty(),
                    },
                    |format| snapshot.format_features(format),
                )
            }),
        }
    }

    pub(super) fn features(&self, format: wgpu::TextureFormat) -> wgpu::TextureFormatFeatures {
        TextureFormat::ALL
            .iter()
            .zip(&self.formats)
            .find_map(|(native, flags)| (native.wgpu_format() == Some(format)).then_some(*flags))
            .unwrap_or(wgpu::TextureFormatFeatures {
                allowed_usages: wgpu::TextureUsages::empty(),
                flags: wgpu::TextureFormatFeatureFlags::empty(),
            })
    }

    #[cfg(test)]
    pub(super) fn guaranteed(caps: GpuCaps) -> Self {
        Self {
            wanted: caps.adapter_features,
            caps,
            formats: std::array::from_fn(|index| {
                TextureFormat::ALL[index].wgpu_format().map_or(
                    wgpu::TextureFormatFeatures {
                        allowed_usages: wgpu::TextureUsages::empty(),
                        flags: wgpu::TextureFormatFeatureFlags::empty(),
                    },
                    |format| format.guaranteed_format_features(caps.device_features),
                )
            }),
        }
    }
}

pub(super) fn select(
    texture: &CookedTexture,
    index: usize,
    supports_pbr: bool,
    caps: &DeviceFormats,
    consumer: &Consumer,
    source: SourceId,
    limits: ktx2::Limits,
) -> Result<Option<TextureVariant>, Rejection> {
    let Some(variant) = texture
        .preferred
        .get(index)
        .or_else(|| (index == texture.preferred.len()).then_some(&texture.fallback))
    else {
        return Ok(None);
    };
    let native = texture
        .native_candidate(variant, caps.caps, |format| caps.features(format))
        .map_err(|error| Rejection::Variant(Arc::new(error)))?;
    if !can_sample(native.encoding, supports_pbr) {
        return Err(Rejection::UnsupportedSampling);
    }
    variant
        .preflight(limits, |key| consumer.entry(ResourceKey { source, key }))
        .map_err(|error| Rejection::Variant(Arc::new(error)))?;
    Ok(Some(*variant))
}

fn can_sample(encoding: NativeEncoding, pbr: bool) -> bool {
    if pbr {
        encoding.sampling == Sampling::Filtering
    } else {
        matches!(encoding.sampling, Sampling::Filtering | Sampling::TexelLoad)
    }
}

pub(super) fn source_base(
    packed: &PackedTexture,
    variant: TextureVariant,
    current: Option<u32>,
    desired: u32,
) -> Option<u32> {
    let Some(current) = current else {
        return packed
            .metadata()
            .can_be_gpu_base(variant.tail_base as usize)
            .then_some(variant.tail_base);
    };
    let desired = desired.min(variant.tail_base);
    if desired < current {
        ((0..current).rev()).find(|&base| packed.metadata().can_be_gpu_base(base as usize))
    } else {
        (current.saturating_add(1)..=desired)
            .find(|&base| packed.metadata().can_be_gpu_base(base as usize))
    }
}

pub(super) fn coverage_base(dimensions: [u32; 2], pixels: [f32; 2], uv: [f32; 2]) -> u32 {
    if pixels.iter().chain(&uv).any(|value| !value.is_finite()) || uv.contains(&0.0) {
        return 0;
    }
    let ratios =
        [0, 1].map(|axis| dimensions[axis] as f32 * uv[axis].abs() / pixels[axis].abs().max(1.0));
    ratios[0].min(ratios[1]).log2().floor().max(0.0) as u32
}
