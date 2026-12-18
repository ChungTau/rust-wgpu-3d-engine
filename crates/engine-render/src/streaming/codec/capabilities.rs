use wgpu::{
    DownlevelFlags, Features, TextureFormatFeatureFlags, TextureFormatFeatures, TextureUsages,
};

use super::super::manifest::GpuCaps;
use super::TextureFormat;

/// Returns the optional cooked texture features both requested and offered by the adapter.
pub fn optional_texture_features(wanted: Features, offered: Features) -> Features {
    wanted
        & offered
        & (Features::TEXTURE_COMPRESSION_ASTC
            | Features::TEXTURE_COMPRESSION_ASTC_HDR
            | Features::TEXTURE_COMPRESSION_BC
            | Features::TEXTURE_COMPRESSION_ETC2
            | Features::FLOAT32_FILTERABLE)
}

const NO_FORMAT_FEATURES: TextureFormatFeatures = TextureFormatFeatures {
    allowed_usages: TextureUsages::empty(),
    flags: TextureFormatFeatureFlags::empty(),
};

/// Device capabilities for native cooked textures, captured after device creation.
///
/// This snapshot keeps no GPU handles. Backend code supplies the adapter that created
/// the device and uses the snapshot only for that device's generation.
#[derive(Clone, Debug)]
pub struct TextureCapabilities {
    wanted: Features,
    caps: GpuCaps,
    formats: [TextureFormatFeatures; TextureFormat::ALL.len()],
}

impl TextureCapabilities {
    /// Queries the effective native texture support on a device and its supplying adapter.
    ///
    /// `wanted` records the logical request. It has no effect on the live device.
    pub fn query(adapter: &wgpu::Adapter, device: &wgpu::Device, wanted: Features) -> Self {
        let caps = GpuCaps {
            adapter_features: adapter.features(),
            device_features: device.features(),
            max_texture_dimension_2d: device.limits().max_texture_dimension_2d,
        };
        let downlevel = adapter.get_downlevel_capabilities();
        let use_adapter_features = caps
            .device_features
            .contains(Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
            || !downlevel
                .flags
                .contains(DownlevelFlags::WEBGPU_TEXTURE_FORMAT_SUPPORT);
        let formats = std::array::from_fn(|index| {
            TextureFormat::ALL[index]
                .wgpu_format()
                .map_or(NO_FORMAT_FEATURES, |format| {
                    effective_format_features(
                        format,
                        caps.device_features,
                        use_adapter_features,
                        |format| adapter.get_texture_format_features(format),
                    )
                })
        });
        Self {
            wanted,
            caps,
            formats,
        }
    }

    /// The requested optional features before intersecting with adapter support.
    pub fn wanted(&self) -> Features {
        self.wanted
    }

    /// Offered and enabled features, and the effective device texture limit.
    pub fn caps(&self) -> GpuCaps {
        self.caps
    }

    /// The effective usages and flags for a known native format on this device.
    ///
    /// Unsupported formats and formats outside the native codec table return empty flags
    /// and usages.
    pub fn format_features(&self, format: wgpu::TextureFormat) -> TextureFormatFeatures {
        TextureFormat::ALL
            .iter()
            .position(|native| native.wgpu_format() == Some(format))
            .map_or(NO_FORMAT_FEATURES, |index| self.formats[index])
    }
}

fn effective_format_features(
    format: wgpu::TextureFormat,
    enabled: Features,
    use_adapter_features: bool,
    adapter_features: impl FnOnce(wgpu::TextureFormat) -> TextureFormatFeatures,
) -> TextureFormatFeatures {
    if !enabled.contains(format.required_features()) {
        return NO_FORMAT_FEATURES;
    }
    if !use_adapter_features {
        return format.guaranteed_format_features(enabled);
    }

    // Match wgpu-core's device format description, including the mask that
    // get_texture_format_features applies to the adapter result.
    let mut features = adapter_features(format);
    if matches!(
        format,
        wgpu::TextureFormat::R32Float
            | wgpu::TextureFormat::Rg32Float
            | wgpu::TextureFormat::Rgba32Float
    ) && !enabled.contains(Features::FLOAT32_FILTERABLE)
    {
        features.flags.remove(TextureFormatFeatureFlags::FILTERABLE);
    }
    features
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streaming::codec::{GpuUnsupported, Sampling};

    #[test]
    fn optional_texture_features_require_request_and_offer_for_each_whitelisted_bit() {
        let families = [
            Features::TEXTURE_COMPRESSION_ASTC,
            Features::TEXTURE_COMPRESSION_ASTC_HDR,
            Features::TEXTURE_COMPRESSION_BC,
            Features::TEXTURE_COMPRESSION_ETC2,
            Features::FLOAT32_FILTERABLE,
        ];
        let allowed = families
            .iter()
            .fold(Features::empty(), |mask, bit| mask | *bit);
        assert_eq!(
            optional_texture_features(Features::all(), Features::all()),
            allowed
        );
        for bit in families {
            assert_eq!(optional_texture_features(allowed, bit), bit);
            assert_eq!(optional_texture_features(bit, allowed), bit);
            assert_eq!(
                optional_texture_features(bit, allowed - bit),
                Features::empty()
            );
            assert_eq!(
                optional_texture_features(allowed - bit, bit),
                Features::empty()
            );
        }
    }

    #[test]
    fn effective_features_never_query_an_adapter_for_a_disabled_format() {
        let hdr = TextureFormat::Astc5x5Hdr;
        let offered = Features::TEXTURE_COMPRESSION_ASTC_HDR;
        let format = hdr.wgpu_format().unwrap();
        for use_adapter in [false, true] {
            let features = effective_format_features(
                format,
                Features::TEXTURE_COMPRESSION_ASTC,
                use_adapter,
                |_| panic!("adapter queried for a device-disabled format"),
            );
            assert_eq!(features, NO_FORMAT_FEATURES);
            assert_eq!(
                hdr.gpu_eligibility(Sampling::Filtering, offered, Features::empty(), features),
                Err(GpuUnsupported::DisabledOnDevice(offered))
            );
        }
        assert_eq!(
            effective_format_features(format, offered, false, |_| panic!("uses guaranteed flags")),
            format.guaranteed_format_features(offered)
        );
    }

    #[test]
    fn effective_adapter_features_preserve_usage_and_mask_unenabled_float32_filtering() {
        let advertised = TextureFormatFeatures {
            allowed_usages: TextureUsages::TEXTURE_BINDING,
            flags: TextureFormatFeatureFlags::FILTERABLE | TextureFormatFeatureFlags::BLENDABLE,
        };
        let format = wgpu::TextureFormat::R32Float;
        let filtering = Features::FLOAT32_FILTERABLE;
        let effective = effective_format_features(format, Features::empty(), true, |native| {
            assert_eq!(native, format);
            advertised
        });
        assert_eq!(effective.allowed_usages, advertised.allowed_usages);
        assert_eq!(effective.flags, TextureFormatFeatureFlags::BLENDABLE);
        let unfilterable = effective_format_features(format, filtering, true, |_| effective);
        assert_eq!(unfilterable, effective);
        assert_eq!(
            effective_format_features(format, filtering, true, |_| advertised),
            advertised
        );
        assert_eq!(
            TextureFormat::R32Float.gpu_eligibility(
                Sampling::Filtering,
                filtering,
                filtering,
                advertised
            ),
            Err(GpuUnsupported::FormatUsage(TextureUsages::COPY_DST))
        );
        let no_filter = TextureFormatFeatures {
            allowed_usages: TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
            ..unfilterable
        };
        assert_eq!(
            TextureFormat::R32Float.gpu_eligibility(
                Sampling::Filtering,
                filtering,
                filtering,
                no_filter
            ),
            Err(GpuUnsupported::Unfilterable)
        );
    }
}
