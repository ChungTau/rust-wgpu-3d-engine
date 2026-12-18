//! Contract checks for native texture format and decoding identities.

use engine_render::streaming::codec::{
    Decode, EncodingError, GpuUnsupported, Sampling, TextureEncoding, TextureFormat,
};
use wgpu::{Features, TextureFormatFeatureFlags, TextureFormatFeatures, TextureUsages};

#[test]
fn all_vulkan_formats_match_wgpu_block_geometry_and_capabilities() {
    let mut previous = 0;
    for &format in TextureFormat::ALL {
        let vk = format.vk_format();
        assert!(vk > previous);
        assert_eq!(TextureFormat::from_vk_format(vk), Some(format));
        previous = vk;
        let Some(native) = format.wgpu_format() else {
            assert!([23, 106].contains(&vk));
            assert_eq!(format.required_features(), None);
            assert!(!format.can_be_gpu_base(12, 12));
            continue;
        };
        assert_eq!(TextureFormat::from_wgpu(native), Some(format));
        assert_eq!(format.block_dimensions(), native.block_dimensions());
        assert_eq!(Some(format.block_bytes()), native.block_copy_size(None));
        assert_eq!(format.is_srgb(), native.has_srgb_suffix());
        let features = match vk {
            139..=146 => Features::TEXTURE_COMPRESSION_BC,
            147..=155 => Features::TEXTURE_COMPRESSION_ETC2,
            157..=172 => Features::TEXTURE_COMPRESSION_ASTC,
            1000066000..=1000066007 => Features::TEXTURE_COMPRESSION_ASTC_HDR,
            _ => Features::empty(),
        };
        assert_eq!(format.required_features(), Some(features));
        let actual = native.guaranteed_format_features(features);
        assert_eq!(
            format.gpu_eligibility(Sampling::TexelLoad, features, features, actual),
            Ok(native)
        );
    }
    for vk in [0, 12, 140, 142, 149, 150, 154, 156, 159, u32::MAX] {
        assert_eq!(TextureFormat::from_vk_format(vk), None);
    }
    assert_eq!(
        TextureFormat::from_wgpu(wgpu::TextureFormat::Bc5RgSnorm),
        None
    );
}

#[test]
fn partial_blocks_are_valid_mip_data_without_being_valid_gpu_bases() {
    let astc = TextureFormat::Astc6x6Unorm;
    let level = astc.block_layout(15, 9).unwrap();
    assert_eq!((level.width, level.height), (15, 9));
    assert_eq!((level.copy_width, level.copy_height), (18, 12));
    assert_eq!(
        (level.bytes_per_row, level.block_rows, level.bytes),
        (48, 2, 96)
    );
    assert!(!astc.can_be_gpu_base(15, 9));
    assert!(astc.can_be_gpu_base(30, 18));

    let tail = astc.block_layout(1, 1).unwrap();
    assert_eq!((tail.copy_width, tail.copy_height, tail.bytes), (6, 6, 16));
    assert!(!astc.can_be_gpu_base(1, 1));
    assert_eq!(astc.block_layout(0, 1), None);
    assert_eq!(astc.block_layout(u32::MAX, 1), None);
    assert!(TextureFormat::Rgba8Unorm.can_be_gpu_base(1, 1));
    assert_eq!(TextureFormat::Rgba32Float.block_layout(u32::MAX, 2), None);
}

#[test]
fn feature_failure_tells_apart_adapter_device_and_format_capabilities() {
    let hdr = TextureFormat::Astc5x5Hdr;
    let astc = Features::TEXTURE_COMPRESSION_ASTC;
    let required = Features::TEXTURE_COMPRESSION_ASTC_HDR;
    let native = hdr.wgpu_format().unwrap();
    let caps = native.guaranteed_format_features(required);
    assert_eq!(
        hdr.gpu_eligibility(Sampling::Filtering, astc, astc, caps),
        Err(GpuUnsupported::UnsupportedFeature(required))
    );
    assert_eq!(
        hdr.gpu_eligibility(Sampling::Filtering, astc | required, astc, caps),
        Err(GpuUnsupported::DisabledOnDevice(required))
    );
    assert_eq!(
        hdr.gpu_eligibility(Sampling::Filtering, required, required, caps),
        Ok(native)
    );
    let no_copy = TextureFormatFeatures {
        allowed_usages: TextureUsages::TEXTURE_BINDING,
        ..caps
    };
    assert_eq!(
        hdr.gpu_eligibility(Sampling::Filtering, required, required, no_copy),
        Err(GpuUnsupported::FormatUsage(TextureUsages::COPY_DST))
    );
    let no_filter = TextureFormatFeatures {
        flags: TextureFormatFeatureFlags::empty(),
        ..caps
    };
    assert_eq!(
        hdr.gpu_eligibility(Sampling::Filtering, required, required, no_filter),
        Err(GpuUnsupported::Unfilterable)
    );

    let r32 = TextureFormat::R32Float;
    let native = r32.wgpu_format().unwrap();
    let unsupported = native.guaranteed_format_features(Features::empty());
    let filtering = Features::FLOAT32_FILTERABLE;
    assert_eq!(
        r32.gpu_eligibility(
            Sampling::TexelLoad,
            Features::empty(),
            Features::empty(),
            unsupported
        ),
        Ok(native)
    );
    assert_eq!(
        r32.gpu_eligibility(
            Sampling::Filtering,
            filtering,
            Features::empty(),
            unsupported
        ),
        Err(GpuUnsupported::DisabledOnDevice(filtering))
    );
    assert_eq!(
        r32.gpu_eligibility(
            Sampling::Filtering,
            filtering,
            filtering,
            native.guaranteed_format_features(filtering),
        ),
        Ok(native)
    );
    assert_eq!(
        TextureFormat::Rgb32Float.gpu_eligibility(Sampling::TexelLoad, required, required, caps),
        Err(GpuUnsupported::OfflineFormat)
    );
}

#[test]
fn encoding_identity_distinguishes_payload_decode_and_sampling() {
    let xy = TextureEncoding::native(
        TextureFormat::Bc5RgUnorm,
        Decode::NormalXyUnorm,
        Sampling::Filtering,
    );
    let direct = TextureEncoding {
        decode: Decode::Direct as u16,
        ..xy
    };
    assert_ne!(xy, direct);
    assert_eq!(xy.validate_native().unwrap().decode, Decode::NormalXyUnorm);
    for (identity, reason) in [
        (
            TextureEncoding { version: 2, ..xy },
            EncodingError::Version(2),
        ),
        (TextureEncoding { codec: 2, ..xy }, EncodingError::Codec(2)),
        (
            TextureEncoding { payload: 140, ..xy },
            EncodingError::Payload(140),
        ),
        (
            TextureEncoding { payload: 106, ..xy },
            EncodingError::Payload(106),
        ),
        (
            TextureEncoding { decode: 100, ..xy },
            EncodingError::Decode(100),
        ),
        (
            TextureEncoding {
                sampling: 100,
                ..xy
            },
            EncodingError::Sampling(100),
        ),
        (TextureEncoding { decode: 1, ..xy }, EncodingError::Contract),
        (
            TextureEncoding { payload: 158, ..xy },
            EncodingError::Contract,
        ),
    ] {
        assert_eq!(identity.validate_native(), Err(reason));
    }
    let height = TextureEncoding::native(
        TextureFormat::Rg8Unorm,
        Decode::HeightU16Rg8,
        Sampling::TexelLoad,
    );
    assert_eq!(
        height.validate_native().unwrap().format,
        TextureFormat::Rg8Unorm
    );
    assert_eq!(
        TextureEncoding {
            sampling: 0,
            ..height
        }
        .validate_native(),
        Err(EncodingError::Contract)
    );
    assert_eq!(
        TextureEncoding {
            payload: 37,
            ..height
        }
        .validate_native(),
        Err(EncodingError::Contract)
    );
}
