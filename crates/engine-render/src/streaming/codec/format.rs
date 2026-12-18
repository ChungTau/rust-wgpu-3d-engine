use super::Sampling;
use wgpu::{
    AstcBlock, AstcChannel, Features, TextureFormat as WgpuFormat, TextureFormatFeatureFlags,
    TextureFormatFeatures, TextureUsages,
};

macro_rules! formats {
    ($($name:ident = $vk:literal => $native:tt, $width:literal, $height:literal, $bytes:literal, $ty:literal, $srgb:literal;)*) => {
        /// Whitelisted native KTX2 format, identified by its Vulkan number.
        ///
        /// The RGB8 and RGB32F formats exist for offline diagnostics only.
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        #[non_exhaustive]
        #[repr(u32)]
        pub enum TextureFormat {
            $(#[doc = concat!(stringify!($name), ", Vulkan ID ", stringify!($vk), ".")]
            $name = $vk,)*
        }

        impl TextureFormat {
            /// All admitted Vulkan IDs, including offline diagnostics.
            pub const ALL: &'static [Self] = &[$(Self::$name,)*];

            /// Interpret a whitelisted Vulkan format number.
            pub const fn from_vk_format(format: u32) -> Option<Self> {
                match format {
                    $($vk => Some(Self::$name),)*
                    _ => None,
                }
            }

            /// Explicit Vulkan format number stored in a native KTX2 header.
            pub const fn vk_format(self) -> u32 {
                self as u32
            }

            /// Native GPU format, when a direct wgpu upload exists.
            pub const fn wgpu_format(self) -> Option<WgpuFormat> {
                match self {
                    $(Self::$name => formats!(@wgpu $native),)*
                }
            }

            /// Resolve a supported native format without using wgpu discriminants.
            pub fn from_wgpu(format: WgpuFormat) -> Option<Self> {
                Self::ALL.iter().copied().find(|native| native.wgpu_format() == Some(format))
            }

            /// Width and height of a physical texel block, including 1×1 for raw formats.
            pub const fn block_dimensions(self) -> (u32, u32) {
                match self {
                    $(Self::$name => ($width, $height),)*
                }
            }

            /// Bytes occupied by one complete block.
            pub const fn block_bytes(self) -> u32 {
                match self {
                    $(Self::$name => $bytes,)*
                }
            }

            /// Size of one data component or 1 for compressed payloads.
            pub const fn type_size(self) -> u32 {
                match self {
                    $(Self::$name => $ty,)*
                }
            }

            /// Whether the hardware transfer decodes RGB from sRGB.
            pub const fn is_srgb(self) -> bool {
                match self {
                    $(Self::$name => $srgb,)*
                }
            }
        }
    };
    (@wgpu diagnostic) => { None };
    (@wgpu ($block:ident, $channel:ident)) => {
        Some(WgpuFormat::Astc { block: AstcBlock::$block, channel: AstcChannel::$channel })
    };
    (@wgpu $native:ident) => { Some(WgpuFormat::$native) };
}

formats! {
    R8Unorm = 9 => R8Unorm, 1, 1, 1, 1, false;
    Rg8Unorm = 16 => Rg8Unorm, 1, 1, 2, 1, false;
    Rgb8Unorm = 23 => diagnostic, 1, 1, 3, 1, false;
    Rgba8Unorm = 37 => Rgba8Unorm, 1, 1, 4, 1, false;
    Rgba8UnormSrgb = 43 => Rgba8UnormSrgb, 1, 1, 4, 1, true;
    R16Float = 76 => R16Float, 1, 1, 2, 2, false;
    Rg16Float = 83 => Rg16Float, 1, 1, 4, 2, false;
    Rgba16Float = 97 => Rgba16Float, 1, 1, 8, 2, false;
    R32Float = 100 => R32Float, 1, 1, 4, 4, false;
    Rgb32Float = 106 => diagnostic, 1, 1, 12, 4, false;
    Rgba32Float = 109 => Rgba32Float, 1, 1, 16, 4, false;
    Bc4RUnorm = 139 => Bc4RUnorm, 4, 4, 8, 1, false;
    Bc5RgUnorm = 141 => Bc5RgUnorm, 4, 4, 16, 1, false;
    Bc6hRgbUfloat = 143 => Bc6hRgbUfloat, 4, 4, 16, 1, false;
    Bc6hRgbFloat = 144 => Bc6hRgbFloat, 4, 4, 16, 1, false;
    Bc7RgbaUnorm = 145 => Bc7RgbaUnorm, 4, 4, 16, 1, false;
    Bc7RgbaUnormSrgb = 146 => Bc7RgbaUnormSrgb, 4, 4, 16, 1, true;
    Etc2Rgb8Unorm = 147 => Etc2Rgb8Unorm, 4, 4, 8, 1, false;
    Etc2Rgb8UnormSrgb = 148 => Etc2Rgb8UnormSrgb, 4, 4, 8, 1, true;
    Etc2Rgba8Unorm = 151 => Etc2Rgba8Unorm, 4, 4, 16, 1, false;
    Etc2Rgba8UnormSrgb = 152 => Etc2Rgba8UnormSrgb, 4, 4, 16, 1, true;
    EacR11Unorm = 153 => EacR11Unorm, 4, 4, 8, 1, false;
    EacRg11Unorm = 155 => EacRg11Unorm, 4, 4, 16, 1, false;
    Astc4x4Unorm = 157 => (B4x4, Unorm), 4, 4, 16, 1, false;
    Astc4x4UnormSrgb = 158 => (B4x4, UnormSrgb), 4, 4, 16, 1, true;
    Astc5x5Unorm = 161 => (B5x5, Unorm), 5, 5, 16, 1, false;
    Astc5x5UnormSrgb = 162 => (B5x5, UnormSrgb), 5, 5, 16, 1, true;
    Astc6x6Unorm = 165 => (B6x6, Unorm), 6, 6, 16, 1, false;
    Astc6x6UnormSrgb = 166 => (B6x6, UnormSrgb), 6, 6, 16, 1, true;
    Astc8x8Unorm = 171 => (B8x8, Unorm), 8, 8, 16, 1, false;
    Astc8x8UnormSrgb = 172 => (B8x8, UnormSrgb), 8, 8, 16, 1, true;
    Astc4x4Hdr = 1000066000 => (B4x4, Hdr), 4, 4, 16, 1, false;
    Astc5x5Hdr = 1000066002 => (B5x5, Hdr), 5, 5, 16, 1, false;
    Astc6x6Hdr = 1000066004 => (B6x6, Hdr), 6, 6, 16, 1, false;
    Astc8x8Hdr = 1000066007 => (B8x8, Hdr), 8, 8, 16, 1, false;
}

impl TextureFormat {
    /// Whether this format stores blocks larger than one texel.
    pub const fn is_compressed(self) -> bool {
        self.block_dimensions().0 != 1
    }

    /// The format feature that must be enabled when creating the wgpu device.
    pub fn required_features(self) -> Option<Features> {
        self.wgpu_format().map(|format| format.required_features())
    }

    /// Check native eligibility using adapter support, enabled device features
    /// and the device's effective format capabilities.
    pub fn gpu_eligibility(
        self,
        sampling: Sampling,
        offered: Features,
        enabled: Features,
        capabilities: TextureFormatFeatures,
    ) -> Result<WgpuFormat, GpuUnsupported> {
        let format = self.wgpu_format().ok_or(GpuUnsupported::OfflineFormat)?;
        let mut required = format.required_features();
        if sampling == Sampling::Filtering && matches!(self, Self::R32Float | Self::Rgba32Float) {
            required |= Features::FLOAT32_FILTERABLE;
        }
        if !offered.contains(required) {
            return Err(GpuUnsupported::UnsupportedFeature(required - offered));
        }
        if !enabled.contains(required) {
            return Err(GpuUnsupported::DisabledOnDevice(required - enabled));
        }
        let usage = TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING;
        if !capabilities.allowed_usages.contains(usage) {
            return Err(GpuUnsupported::FormatUsage(
                usage - capabilities.allowed_usages,
            ));
        }
        if sampling == Sampling::Filtering
            && !capabilities
                .flags
                .contains(TextureFormatFeatureFlags::FILTERABLE)
        {
            return Err(GpuUnsupported::Unfilterable);
        }
        Ok(format)
    }

    /// Whether these dimensions may be used to allocate a wgpu texture.
    ///
    /// This tests only physical base alignment. Device limits and feature
    /// availability are separate. Partial compressed blocks remain valid in
    /// the container and at lower levels of an aligned GPU allocation.
    pub fn can_be_gpu_base(self, width: u32, height: u32) -> bool {
        let (bw, bh) = self.block_dimensions();
        self.wgpu_format().is_some()
            && width != 0
            && height != 0
            && width.is_multiple_of(bw)
            && height.is_multiple_of(bh)
    }

    /// Checked layout for a tightly packed level. Width and height are logical.
    pub fn block_layout(self, width: u32, height: u32) -> Option<BlockLayout> {
        if width == 0 || height == 0 {
            return None;
        }
        let (bw, bh) = self.block_dimensions();
        let columns = width.div_ceil(bw);
        let rows = height.div_ceil(bh);
        let bytes_per_row = columns.checked_mul(self.block_bytes())?;
        Some(BlockLayout {
            width,
            height,
            copy_width: columns.checked_mul(bw)?,
            copy_height: rows.checked_mul(bh)?,
            bytes_per_row,
            block_rows: rows,
            bytes: u64::from(bytes_per_row) * u64::from(rows),
        })
    }

    pub(super) fn has_linear_unorm_xyz(self) -> bool {
        matches!(
            self.wgpu_format(),
            Some(
                WgpuFormat::Rgba8Unorm
                    | WgpuFormat::Bc7RgbaUnorm
                    | WgpuFormat::Etc2Rgb8Unorm
                    | WgpuFormat::Etc2Rgba8Unorm
                    | WgpuFormat::Astc {
                        channel: AstcChannel::Unorm,
                        ..
                    }
            )
        )
    }

    pub(super) fn has_linear_unorm_xy(self) -> bool {
        self.has_linear_unorm_xyz()
            || matches!(self, Self::Rg8Unorm | Self::Bc5RgUnorm | Self::EacRg11Unorm)
    }
}

/// Calculated byte stride and virtual/physical extents of one 2D mip.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct BlockLayout {
    /// Logical sampling width.
    pub width: u32,
    /// Logical sampling height.
    pub height: u32,
    /// Width rounded up to full blocks for a GPU copy.
    pub copy_width: u32,
    /// Height rounded up to full blocks for a GPU copy.
    pub copy_height: u32,
    /// Tightly packed bytes per block row.
    pub bytes_per_row: u32,
    /// Number of physical block rows.
    pub block_rows: u32,
    /// Total tightly packed length.
    pub bytes: u64,
}

/// Typed reason to consider another cooked texture variant.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum GpuUnsupported {
    /// No direct wgpu texture layout for this diagnostic format.
    OfflineFormat,
    /// Adapter does not offer the required compression feature.
    UnsupportedFeature(Features),
    /// Feature was offered but was not enabled on this device.
    DisabledOnDevice(Features),
    /// Effective format capabilities do not allow all required usages.
    FormatUsage(TextureUsages),
    /// The actual format does not support the requested filtering.
    Unfilterable,
}

impl std::fmt::Display for GpuUnsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OfflineFormat => f.write_str("no native wgpu format"),
            Self::UnsupportedFeature(features) => write!(f, "adapter lacks {features:?}"),
            Self::DisabledOnDevice(features) => write!(f, "device did not enable {features:?}"),
            Self::FormatUsage(usage) => write!(f, "format lacks usage {usage:?}"),
            Self::Unfilterable => f.write_str("format cannot be filtered"),
        }
    }
}

impl std::error::Error for GpuUnsupported {}
